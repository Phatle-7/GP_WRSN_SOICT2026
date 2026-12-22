#include "HeuristicPolicy.h"
#include "BaselinePolicy.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {

bool canServeAndReturn(const Global::MC& mc, const Global::Sensor& s,
                       const WRSN_Env& env) {
    const double move_to   = Global::distance(mc.pos, s.pos) * Global::P_MOVE;
    const double move_back = env.sensor_dist_to_base[s.id]   * Global::P_MOVE;
    const double charge    = std::max(0.0, Global::E_MAX - s.energy);
    return mc.energy >= (move_to + charge + move_back);
}

void eraseFromVector(std::vector<int>& v, int target) {
    v.erase(std::remove(v.begin(), v.end(), target), v.end());
}

int countCommNeighbors(const WRSN_Env& env, int sid) {
    int deg = 0;
    for (const auto& o : env.sensors) {
        if (o.id == sid || o.is_dead) continue;
        if (env.sensor_dist[sid][o.id] <= 2.0 * Global::R_C) ++deg;
    }
    return deg;
}

// MC selection rules
int H1_MC_TRAVEL(const WRSN_Env& env, int sid) {
    const auto& s = env.sensors[sid];
    int best_mc = -1;
    double best_d = std::numeric_limits<double>::infinity();
    for (const auto& mc : env.mcs) {
        if (!canServeAndReturn(mc, s, env)) continue;
        const double d = Global::distance(mc.pos, s.pos);
        if (d < best_d) { best_d = d; best_mc = mc.id; }
    }
    return best_mc;
}

int H1_MC_WORKLOAD(const WRSN_Env& env, int sid) {
    const auto& s = env.sensors[sid];
    int best_mc = -1;
    double best_w = std::numeric_limits<double>::infinity();
    for (const auto& mc : env.mcs) {
        if (!canServeAndReturn(mc, s, env)) continue;
        const double w = static_cast<double>(mc.queue.size())
                       + ((mc.target_sensor_id != -1) ? 1.0 : 0.0);
        if (w < best_w) { best_w = w; best_mc = mc.id; }
    }
    return best_mc;
}

int H1_MC_ENERGY(const WRSN_Env& env, int sid) {
    const auto& s = env.sensors[sid];
    int best_mc = -1;
    double best_e = -1.0;
    for (const auto& mc : env.mcs) {
        if (!canServeAndReturn(mc, s, env)) continue;
        if (mc.energy > best_e) { best_e = mc.energy; best_mc = mc.id; }
    }
    return best_mc;
}

int H1_MC_COST(const WRSN_Env& env, int sid) {
    const auto& s = env.sensors[sid];
    int best_mc = -1;
    double best_val = -1.0;
    for (const auto& mc : env.mcs) {
        if (!canServeAndReturn(mc, s, env)) continue;
        const double d_sm = Global::distance(mc.pos, s.pos);
        const double cost = (Global::E_MAX - s.energy) / (d_sm * Global::P_MOVE + 1.0);
        if (cost > best_val) { best_val = cost; best_mc = mc.id; }
    }
    return best_mc;
}

int H1_SAFETY_MARGIN(const WRSN_Env& env, int sid) {
    const auto& s = env.sensors[sid];
    int best_mc = -1;
    double best_val = -1.0;
    for (const auto& mc : env.mcs) {
        if (!canServeAndReturn(mc, s, env)) continue;
        const double d_sm = Global::distance(mc.pos, s.pos);
        const double d_sb = env.sensor_dist_to_base[sid];
        const double safety = mc.energy / (d_sm + d_sb + 1e-9);
        if (safety > best_val) { best_val = safety; best_mc = mc.id; }
    }
    return best_mc;
}

int H1_MC_MAX_RANGE(const WRSN_Env& env, int sid) {
    const auto& s = env.sensors[sid];
    int best_mc = -1;
    double best_range = -1.0;
    for (const auto& mc : env.mcs) {
        if (!canServeAndReturn(mc, s, env)) continue;
        const double range = mc.energy / Global::P_MOVE;
        if (range > best_range) { best_range = range; best_mc = mc.id; }
    }
    return best_mc;
}

// Charging-order rules
int H2_WAIT_TIME(const WRSN_Env& env, int /*mc_id*/,
                 const std::vector<int>& cands) {
    int best = -1;
    double best_w = -1.0;
    for (int sid : cands) {
        const double w = (env.sensors[sid].request_time > 0.0)
                       ? (env.current_time - env.sensors[sid].request_time) : 0.0;
        if (w > best_w) { best_w = w; best = sid; }
    }
    if (best == -1 && !cands.empty()) return cands.front();
    return best;
}

int H2_SENSOR_COST(const WRSN_Env& env, int mc_id,
                   const std::vector<int>& cands) {
    const auto& mc = env.mcs[mc_id];
    int best = -1;
    double best_v = -1.0;
    for (int sid : cands) {
        const double d = Global::distance(mc.pos, env.sensors[sid].pos);
        const double cost = (Global::E_MAX - env.sensors[sid].energy)
                          / (d * Global::P_MOVE + 1.0);
        if (cost > best_v) { best_v = cost; best = sid; }
    }
    return best;
}

int H2_NEIGHBOR_RC(const WRSN_Env& env, int /*mc_id*/,
                   const std::vector<int>& cands) {
    int best = -1;
    int best_n = -1;
    for (int sid : cands) {
        const int n = countCommNeighbors(env, sid);
        if (n > best_n) { best_n = n; best = sid; }
    }
    if (best == -1 && !cands.empty()) return cands.front();
    return best;
}

int H2_DISTANCE_AWAY(const WRSN_Env& env, int mc_id,
                     const std::vector<int>& cands) {
    const auto& mc = env.mcs[mc_id];
    int best = -1;
    double best_d = std::numeric_limits<double>::infinity();
    for (int sid : cands) {
        const double d = Global::distance(mc.pos, env.sensors[sid].pos);
        if (d < best_d) { best_d = d; best = sid; }
    }
    return best;
}

int H2_DIST_DEPOT(const WRSN_Env& env, int /*mc_id*/,
                  const std::vector<int>& cands) {
    int best = -1;
    double best_d = -1.0;
    for (int sid : cands) {
        const double d = env.sensor_dist_to_base[sid];
        if (d > best_d) { best_d = d; best = sid; }
    }
    return best;
}

typedef int (*H1Func)(const WRSN_Env&, int);
typedef int (*H2Func)(const WRSN_Env&, int, const std::vector<int>&);

H1Func pickH1(HeuristicID hid) {
    switch (hid) {
        case H1_TRAVEL_WAIT:       return &H1_MC_TRAVEL;
        case H2_ENERGY_COST:       return &H1_MC_ENERGY;
        case H3_WORKLOAD_NEIGHBOR: return &H1_MC_WORKLOAD;
        case H4_SAFETY_WAIT:       return &H1_SAFETY_MARGIN;
        case H5_COST_NEAREST:      return &H1_MC_COST;
        case H6_RANGE_DEPOT:       return &H1_MC_MAX_RANGE;
        default:                   return &H1_MC_TRAVEL;
    }
}

H2Func pickH2(HeuristicID hid) {
    switch (hid) {
        case H1_TRAVEL_WAIT:       return &H2_WAIT_TIME;
        case H2_ENERGY_COST:       return &H2_SENSOR_COST;
        case H3_WORKLOAD_NEIGHBOR: return &H2_NEIGHBOR_RC;
        case H4_SAFETY_WAIT:       return &H2_WAIT_TIME;
        case H5_COST_NEAREST:      return &H2_DISTANCE_AWAY;
        case H6_RANGE_DEPOT:       return &H2_DIST_DEPOT;
        default:                   return &H2_WAIT_TIME;
    }
}

void rebalanceRequestsHeuristic(WRSN_Env& env, H1Func h1) {
    for (size_t i = 0; i < env.sensors.size(); ++i) {
        auto& s = env.sensors[i];
        if (s.is_dead || s.in_queue || s.energy > Global::E_REQUEST) continue;

        if (s.request_time <= 0.0)
            s.request_time = static_cast<double>(env.current_time);

        const int best_mc = h1(env, static_cast<int>(i));
        if (best_mc == -1) continue;
        env.mcs[best_mc].queue.push_back(static_cast<int>(i));
        s.in_queue = true;
        s.assigned_mc_id = best_mc;
    }
}

void dispatchIdleMCsHeuristic(WRSN_Env& env, H2Func h2) {
    const Global::Point base = Global::depotPoint();
    for (auto& mc : env.mcs) {
        if (!mc.is_idle) continue;

        if (mc.queue.empty()) {
            if (Global::distance(mc.pos, base) > 1e-6 &&
                mc.energy < Global::E_MC_MAX) {
                mc.is_idle = false;
                mc.is_returning_to_base = true;
                mc.target_sensor_id = -1;
            }
            continue;
        }

        std::vector<int> candidates;
        for (int sid : mc.queue) {
            if (sid < 0 || sid >= static_cast<int>(env.sensors.size())) continue;
            if (!env.sensors[sid].is_dead) candidates.push_back(sid);
        }
        if (candidates.empty()) {
            for (int sid : mc.queue) {
                env.sensors[sid].in_queue = false;
                env.sensors[sid].assigned_mc_id = -1;
            }
            mc.queue.clear();
            mc.is_idle = false;
            mc.is_returning_to_base = true;
            continue;
        }

        const int chosen = h2(env, mc.id, candidates);
        if (chosen == -1) continue;

        eraseFromVector(mc.queue, chosen);
        mc.target_sensor_id = chosen;
        mc.is_idle = false;
        mc.is_returning_to_base = false;
    }
}

void stepHeuristic(WRSN_Env& env, HeuristicID hid, H1Func h1, H2Func h2) {
    if (hid == H0_BASELINE) {
        BaselinePolicy::stepOnce(env);
        return;
    }
    rebalanceRequestsHeuristic(env, h1);
    dispatchIdleMCsHeuristic(env, h2);
    env.step(Global::TIME_STEP);
}

std::vector<int> makeCheckpointTimes(int T) {
    std::vector<int> times;
    auto addPct = [&](double p) {
        int t = static_cast<int>(std::round(T * p / 100.0));
        t = ((t + Global::TIME_STEP - 1) / Global::TIME_STEP) * Global::TIME_STEP;
        times.push_back(t);
    };
    for (int p = 0; p <= 20; p += 1)  addPct(static_cast<double>(p));
    for (int p = 25; p <= 60; p += 5) addPct(static_cast<double>(p));
    for (int p = 70; p <= 100; p += 10) addPct(static_cast<double>(p));
    return times;
}

}  // namespace

std::string HeuristicPolicy::nameOf(HeuristicID id) {
    switch (id) {
        case H0_BASELINE:          return "H0_BaselinePolicy";
        case H1_TRAVEL_WAIT:       return "H1_MC_TRAVEL+WAIT_TIME";
        case H2_ENERGY_COST:       return "H2_MC_ENERGY+SENSOR_COST";
        case H3_WORKLOAD_NEIGHBOR: return "H3_MC_WORKLOAD+NEIGHBOR_RC";
        case H4_SAFETY_WAIT:       return "H4_SAFETY_MARGIN+WAIT_TIME";
        case H5_COST_NEAREST:      return "H5_MC_COST+DISTANCE_AWAY";
        case H6_RANGE_DEPOT:       return "H6_MC_MAX_RANGE+DIST_DEPOT";
        default:                   return "Unknown";
    }
}

HeuristicStats HeuristicPolicy::runPolicy(HeuristicID hid,
                                          const WRSN_Env& env_snapshot,
                                          int t_a, int t_b, int t_c) {
    HeuristicStats s;
    if (env_snapshot.initial_sensors.empty()) return s;

    WRSN_Env env(env_snapshot.initial_sensors);
    env.enableMCLogging(nullptr, 0);

    const H1Func h1 = pickH1(hid);
    const H2Func h2 = pickH2(hid);

    while (env.current_time < t_a) {
        BaselinePolicy::stepOnce(env);
    }
    s.dead_warmup = env.dead_sensor_count;

    const std::vector<int> checkpoints = makeCheckpointTimes(t_c);
    s.dead_at_pct.assign(checkpoints.size(), 0);
    int next_cp_idx = 0;

    auto recordCheckpoints = [&]() {
        while (next_cp_idx < static_cast<int>(checkpoints.size()) &&
               env.current_time >= checkpoints[next_cp_idx]) {
            s.dead_at_pct[next_cp_idx] = env.dead_sensor_count;
            ++next_cp_idx;
        }
    };

    while (env.current_time < t_b) {
        stepHeuristic(env, hid, h1, h2);
        recordCheckpoints();
    }
    s.dead_in_train = env.dead_sensor_count - s.dead_warmup;
    const int dead_at_t_b = env.dead_sensor_count;

    while (env.current_time < t_c) {
        stepHeuristic(env, hid, h1, h2);
        recordCheckpoints();
    }
    s.dead_in_test = env.dead_sensor_count - dead_at_t_b;

    for (int i = next_cp_idx; i < static_cast<int>(checkpoints.size()); ++i)
        s.dead_at_pct[i] = env.dead_sensor_count;

    if (!env.latency_samples.empty()) {
        double sum_lat = 0.0;
        for (double v : env.latency_samples) sum_lat += v;
        s.latency_avg_s = sum_lat / env.latency_samples.size();
    } else {
        s.latency_avg_s = -1.0;
    }

    s.total_served_J  = env.mc_total_served_J;
    s.total_mc_dist_m = env.mc_total_move_J / Global::P_MOVE;
    s.mc_efficiency   = (env.mc_total_move_J > 0.0)
                      ? (env.mc_total_served_J / env.mc_total_move_J)
                      : 0.0;

    int alive = 0;
    double sum_e = 0.0;
    double min_e = std::numeric_limits<double>::infinity();
    for (const auto& sr : env.sensors) {
        if (sr.is_dead) continue;
        ++alive;
        sum_e += sr.energy;
        if (sr.energy < min_e) min_e = sr.energy;
    }
    s.avg_residual_J  = (alive > 0) ? (sum_e / alive) : 0.0;
    s.min_energy_at_T = std::isfinite(min_e) ? min_e : 0.0;
    s.fnd_s           = env.fnd_time;
    s.total_dead_by_T = env.dead_sensor_count;
    return s;
}
