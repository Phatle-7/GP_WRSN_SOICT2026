#include "WRSN_Env.h"

#include <algorithm>
#include <limits>

namespace {

void moveTowards(Global::Point& from, const Global::Point& to,
                 double max_dist, double& actual_dist) {
    const double dist = Global::distance(from, to);
    if (dist <= 1e-9) { actual_dist = 0.0; return; }
    actual_dist = std::min(max_dist, dist);
    if (actual_dist >= dist) { from = to; return; }
    const double ratio = actual_dist / dist;
    from.x += (to.x - from.x) * ratio;
    from.y += (to.y - from.y) * ratio;
}

double maxTravelDistanceByEnergy(const Global::MC& mc) {
    if (Global::P_MOVE <= 1e-12) return std::numeric_limits<double>::infinity();
    return std::max(0.0, mc.energy / Global::P_MOVE);
}

}  // namespace

WRSN_Env::WRSN_Env(const std::vector<Global::Sensor>& s) {
    initial_sensors = s;
    num_mcs = Global::M_MCS;
    precomputeDistances();
    reset();
}

void WRSN_Env::precomputeDistances() {
    const int N = static_cast<int>(initial_sensors.size());
    sensor_dist.assign(N, std::vector<double>(N, 0.0));
    sensor_dist_to_base.assign(N, 0.0);
    const Global::Point base = Global::depotPoint();
    for (int i = 0; i < N; ++i) {
        sensor_dist_to_base[i] = Global::distance(initial_sensors[i].pos, base);
        for (int j = i + 1; j < N; ++j) {
            const double d = Global::distance(initial_sensors[i].pos,
                                              initial_sensors[j].pos);
            sensor_dist[i][j] = d;
            sensor_dist[j][i] = d;
        }
    }
}

void WRSN_Env::reset() {
    sensors = initial_sensors;
    mcs.clear();
    for (int i = 0; i < num_mcs; ++i) {
        Global::MC mc{};
        mc.id = i;
        mc.pos = Global::depotPoint();
        mc.energy = Global::E_MC_MAX;
        mc.is_idle = true;
        mc.is_returning_to_base = false;
        mc.target_sensor_id = -1;
        mc.arrival_time = 0.0;
        mc.serve_request_time = 0.0;
        mcs.push_back(mc);
    }
    current_time = 0;
    dead_sensor_count = 0;
    fnd_time = -1;
    const int N = static_cast<int>(sensors.size());
    parent.assign(N, -1);
    routing_depth.assign(N, -1);
    connected_to_base.assign(N, false);
    relay_bits.assign(N, 0.0);
    num_children.assign(N, 0);
    min_energy_seen.assign(N, Global::E_MAX);
    latency_samples.clear();
    mc_total_served_J = 0.0;
    mc_total_move_J = 0.0;
    topology_dirty = true;
}

void WRSN_Env::enableMCLogging(std::ofstream* f, int interval_steps) {
    mc_log_file = f;
    mc_log_interval_steps = interval_steps;
}

void WRSN_Env::resetMinEnergyTracking() {
    for (size_t i = 0; i < sensors.size(); ++i)
        min_energy_seen[i] = sensors[i].energy;
}

void WRSN_Env::step(int dt) {
    current_time += dt;
    if (topology_dirty) {
        buildRoutingTree();
        computeRelayBits();
        topology_dirty = false;
    }
    communicationRound(dt);
    updateMCs(dt);
    if (mc_log_file && mc_log_interval_steps > 0) {
        const int step_idx = current_time / Global::TIME_STEP;
        if (step_idx % mc_log_interval_steps == 0) logMCsLine();
    }
}

void WRSN_Env::buildRoutingTree() {
    const int N = static_cast<int>(sensors.size());
    parent.assign(N, -2);
    routing_depth.assign(N, -1);
    connected_to_base.assign(N, false);

    // Dung BFS theo lop; nguong ket noi 2 * R_C (giong generate_scenarios.py)
    std::vector<int> current_layer;
    for (int i = 0; i < N; ++i) {
        if (sensors[i].is_dead) continue;
        if (sensor_dist_to_base[i] <= 2.0 * Global::R_C) {
            parent[i] = -1;
            routing_depth[i] = 1;
            connected_to_base[i] = true;
            current_layer.push_back(i);
        }
    }
    while (!current_layer.empty()) {
        std::vector<int> next_layer;
        for (int v = 0; v < N; ++v) {
            if (sensors[v].is_dead || connected_to_base[v]) continue;
            int    best_parent = -2;
            double best_energy = -1.0;
            double best_dist   = std::numeric_limits<double>::infinity();
            for (int u : current_layer) {
                const double d = sensor_dist[u][v];
                if (d > 2.0 * Global::R_C) continue;
                const double e_u = sensors[u].energy;
                if (e_u > best_energy + 1e-9 ||
                    (std::abs(e_u - best_energy) < 1e-9 && d < best_dist)) {
                    best_parent = u;
                    best_energy = e_u;
                    best_dist = d;
                }
            }
            if (best_parent != -2) {
                parent[v] = best_parent;
                routing_depth[v] = routing_depth[best_parent] + 1;
                connected_to_base[v] = true;
                next_layer.push_back(v);
            }
        }
        current_layer.swap(next_layer);
    }
}

void WRSN_Env::computeRelayBits() {
    const int N = static_cast<int>(sensors.size());
    relay_bits.assign(N, 0.0);
    num_children.assign(N, 0);
    for (int v = 0; v < N; ++v) {
        if (sensors[v].is_dead || !connected_to_base[v]) continue;
        const int p = parent[v];
        if (p >= 0) num_children[p]++;
    }

    std::vector<int> order;
    order.reserve(N);
    for (int i = 0; i < N; ++i)
        if (!sensors[i].is_dead && connected_to_base[i]) order.push_back(i);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const int da = routing_depth[a];
        const int db = routing_depth[b];
        if (da < 0 && db >= 0) return false;
        if (da >= 0 && db < 0) return true;
        if (da < 0 && db < 0) return false;
        return da > db;
    });
    for (int v : order) {
        relay_bits[v] += Global::PACKAGE_SIZE;
        const int p = parent[v];
        if (p >= 0) relay_bits[p] += relay_bits[v];
    }
}

void WRSN_Env::communicationRound(int dt) {
    // idle + RX/DA tu con truc tiep + TX 1 goi k bit (gop goi tai moi nut)
    const double rounds = static_cast<double>(dt) / static_cast<double>(Global::TIME_STEP);
    const double k = Global::PACKAGE_SIZE;
    for (auto& s : sensors) {
        if (s.is_dead) continue;
        double energy_step = Global::IDLE_CONSUMPTION * static_cast<double>(dt);
        if (connected_to_base[s.id]) {
            const int n_ch = num_children[s.id];
            if (n_ch > 0)
                energy_step += k * n_ch * (Global::ET + Global::E_DA) * rounds;
            double d = 0.0;
            const int p = parent[s.id];
            if (p == -1) d = sensor_dist_to_base[s.id];
            else if (p >= 0 && p < static_cast<int>(sensor_dist.size()))
                d = sensor_dist[s.id][p];
            if (d > 0.0) energy_step += Global::txEnergy(k, d) * rounds;
        }
        s.energy -= energy_step;
        if (s.energy < min_energy_seen[s.id])
            min_energy_seen[s.id] = std::max(0.0, s.energy);
        if (s.energy <= Global::E_DEAD) {
            s.energy = 0.0;
            s.is_dead = true;
            ++dead_sensor_count;
            if (fnd_time < 0) fnd_time = current_time;
            s.in_queue = false;
            s.assigned_mc_id = -1;
            topology_dirty = true;
            continue;
        }
        if (s.energy <= Global::E_REQUEST && s.request_time <= 0.0)
            s.request_time = static_cast<double>(current_time);
    }
}

void WRSN_Env::updateMCs(int dt) {
    constexpr double SAFETY_RESERVE = 50.0; // buffer (J) to return to depot

    for (auto& mc : mcs) {
        if (mc.queue.empty()) continue;
        mc.queue.erase(std::remove_if(mc.queue.begin(), mc.queue.end(),
            [&](int sid) {
                return sid < 0 || sid >= static_cast<int>(sensors.size()) ||
                       sensors[sid].is_dead;
            }), mc.queue.end());
    }

    const Global::Point base = Global::depotPoint();
    for (auto& mc : mcs) {
        if (mc.is_returning_to_base) {
            double moved = 0.0;
            const double max_dist = std::min(Global::V_M * dt,
                                             maxTravelDistanceByEnergy(mc));
            moveTowards(mc.pos, base, max_dist, moved);
            mc.energy -= moved * Global::P_MOVE;
            mc_total_move_J += moved * Global::P_MOVE;
            if (mc.energy < 1e-9) mc.energy = 0.0;
            if (Global::distance(mc.pos, base) <= 1e-6) {
                mc.pos = base;
                mc.energy = Global::E_MC_MAX;
                mc.is_returning_to_base = false;
                mc.is_idle = true;
                mc.target_sensor_id = -1;
                mc.serve_request_time = 0.0;
            }
            continue;
        }
        if (mc.is_idle && mc.energy < Global::MC_RETURN_THRESHOLD &&
            Global::distance(mc.pos, base) > 1e-6) {
            mc.is_returning_to_base = true;
            mc.is_idle = false;
            mc.target_sensor_id = -1;
            mc.serve_request_time = 0.0;
            continue;
        }
        if (mc.is_idle || mc.target_sensor_id == -1) continue;
        if (mc.target_sensor_id < 0 ||
            mc.target_sensor_id >= static_cast<int>(sensors.size())) {
            mc.target_sensor_id = -1;
            mc.is_idle = true;
            mc.serve_request_time = 0.0;
            continue;
        }

        Global::Sensor& target = sensors[mc.target_sensor_id];
        if (target.is_dead) {
            mc.target_sensor_id = -1;
            mc.is_idle = true;
            mc.serve_request_time = 0.0;
            continue;
        }

        const double reserve_back = sensor_dist_to_base[target.id] * Global::P_MOVE + SAFETY_RESERVE;
        if (mc.energy < reserve_back) {
            mc.is_returning_to_base = true;
            mc.is_idle = false;
            mc.target_sensor_id = -1;
            mc.serve_request_time = 0.0;
            continue;
        }

        if (Global::distance(mc.pos, target.pos) > 1e-6) {
            double moved = 0.0;
            const double max_dist = std::min(Global::V_M * dt,
                                             maxTravelDistanceByEnergy(mc));
            moveTowards(mc.pos, target.pos, max_dist, moved);
            mc.energy -= moved * Global::P_MOVE;
            mc_total_move_J += moved * Global::P_MOVE;
            if (mc.energy < 1e-9) mc.energy = 0.0;
            continue;
        }

        if (mc.serve_request_time <= 0.0 && target.request_time > 0.0)
            mc.serve_request_time = target.request_time;

        const double missing = std::max(0.0, Global::E_MAX - target.energy);
        const double charge = std::min({Global::R_CHARGE * dt, missing, mc.energy});
        if (mc.energy - charge < reserve_back) {
            mc.is_returning_to_base = true;
            mc.is_idle = false;
            mc.target_sensor_id = -1;
            mc.serve_request_time = 0.0;
            continue;
        }
        mc.energy -= charge;
        target.energy += charge;
        mc_total_served_J += charge;
        if (target.energy >= Global::E_MAX - 1e-9) {
            target.energy = Global::E_MAX;
            target.request_time = 0.0;
            target.in_queue = false;
            target.assigned_mc_id = -1;
            if (mc.serve_request_time > 0.0) {
                const double lat = static_cast<double>(current_time) - mc.serve_request_time;
                if (lat > 0.0) latency_samples.push_back(lat);
                mc.serve_request_time = 0.0;
            }
            mc.is_idle = true;
            mc.target_sensor_id = -1;
        }
    }
}

bool WRSN_Env::isDone(int max_time) const {
    return current_time >= max_time;
}

double WRSN_Env::expectedConsumptionRate(int sensor_id) const {
    const auto& s = sensors[sensor_id];
    if (s.is_dead) return 0.0;
    double per_second = Global::IDLE_CONSUMPTION;
    if (connected_to_base[sensor_id]) {
        const double k = Global::PACKAGE_SIZE;
        const int n_ch = (sensor_id >= 0 && sensor_id < static_cast<int>(num_children.size()))
                          ? num_children[sensor_id] : 0;
        if (n_ch > 0)
            per_second += k * n_ch * (Global::ET + Global::E_DA)
                        / static_cast<double>(Global::TIME_STEP);
        double d = 0.0;
        const int p = parent[sensor_id];
        if (p == -1) d = sensor_dist_to_base[sensor_id];
        else if (p >= 0 && p < static_cast<int>(sensor_dist.size()))
            d = sensor_dist[sensor_id][p];
        if (d > 0.0)
            per_second += Global::txEnergy(k, d)
                        / static_cast<double>(Global::TIME_STEP);
    }
    return per_second;
}

double WRSN_Env::estimateRemainingLifetime(int sensor_id) const {
    const auto& s = sensors[sensor_id];
    if (s.is_dead) return 0.0;
    const double usable = s.energy - Global::E_DEAD;
    if (usable <= 0.0) return 0.0;
    const double rate = expectedConsumptionRate(sensor_id);
    if (rate <= 1e-12) return 1e18;
    return usable / rate;
}

void WRSN_Env::logMCsLine() const {
    if (!mc_log_file || !mc_log_file->is_open()) return;
    const Global::Point base = Global::depotPoint();
    for (const auto& mc : mcs) {
        std::string state;
        if (mc.is_returning_to_base) state = "returning";
        else if (mc.is_idle) state = "idle";
        else if (mc.target_sensor_id == -1) state = "no_task";
        else {
            const auto& tgt = sensors[mc.target_sensor_id];
            if (tgt.is_dead) state = "target_dead";
            else if (Global::distance(mc.pos, tgt.pos) > 1e-6) state = "traveling";
            else state = "charging";
        }
        const double dist_base = Global::distance(mc.pos, base);
        (*mc_log_file) << current_time << ',' << mc.id << ','
                       << mc.pos.x << ',' << mc.pos.y << ','
                       << mc.energy << ',' << state << ','
                       << mc.target_sensor_id << ',' << mc.queue.size() << ','
                       << dist_base << '\n';
    }
}
