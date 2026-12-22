#include "BaselinePolicy.h"

#include <algorithm>
#include <limits>

namespace {

// du pin de di + sac + ve depot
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

}  // namespace

void BaselinePolicy::rebalanceRequests(WRSN_Env& env) {
    for (size_t i = 0; i < env.sensors.size(); ++i) {
        auto& s = env.sensors[i];
        if (s.is_dead || s.in_queue || s.energy > Global::E_REQUEST) continue;

        if (s.request_time <= 0.0)
            s.request_time = static_cast<double>(env.current_time);

        int    best_mc     = -1;
        double best_energy = -1.0;
        for (auto& mc : env.mcs) {
            if (!canServeAndReturn(mc, s, env)) continue;
            if (mc.energy > best_energy) {
                best_energy = mc.energy;
                best_mc = mc.id;
            }
        }
        if (best_mc == -1) continue;

        env.mcs[best_mc].queue.push_back(static_cast<int>(i));
        s.in_queue = true;
        s.assigned_mc_id = best_mc;
    }
}

void BaselinePolicy::dispatchIdleMCs(WRSN_Env& env) {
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

        int    chosen    = -1;
        double best_dist = std::numeric_limits<double>::infinity();
        for (int sid : mc.queue) {
            if (env.sensors[sid].is_dead) continue;
            const double d = Global::distance(mc.pos, env.sensors[sid].pos);
            if (d < best_dist) {
                best_dist = d;
                chosen = sid;
            }
        }

        if (chosen == -1) {
            for (int sid : mc.queue) {
                env.sensors[sid].in_queue = false;
                env.sensors[sid].assigned_mc_id = -1;
            }
            mc.queue.clear();
            mc.is_idle = false;
            mc.is_returning_to_base = true;
            continue;
        }

        eraseFromVector(mc.queue, chosen);
        mc.target_sensor_id = chosen;
        mc.is_idle = false;
        mc.is_returning_to_base = false;
    }
}

void BaselinePolicy::stepOnce(WRSN_Env& env) {
    rebalanceRequests(env);
    dispatchIdleMCs(env);
    env.step(Global::TIME_STEP);
}
