#include "INMA_Policy.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace INMA_Policy {

namespace {
bool g_enable_proactive_pick = false;
}

bool getEnableProactivePick() { return g_enable_proactive_pick; }
void setEnableProactivePick(bool v) { g_enable_proactive_pick = v; }

namespace {

double rate(const WRSN_Env& env, int sid) {
    return std::max(1e-12, env.expectedConsumptionRate(sid));
}

double chargeTime(const WRSN_Env& env, const Global::MC& mc, int sid) {
    const auto& s = env.sensors[sid];
    const double travel = Global::distance(mc.pos, s.pos) / Global::V_M;
    const double at_arrival = std::max(0.0, s.energy - rate(env, sid) * travel);
    return travel + std::max(0.0, Global::E_MAX - at_arrival) / Global::R_CHARGE;
}

double waitIfFirst(const WRSN_Env& env, const Global::MC& mc, int first, int sid) {
    const auto& s = env.sensors[first];
    const double to_first = Global::distance(mc.pos, s.pos) / Global::V_M;
    const double at_arrival = std::max(0.0, s.energy - rate(env, first) * to_first);
    const double service = std::max(0.0, Global::E_MAX - at_arrival) / Global::R_CHARGE;
    const double between = Global::distance(s.pos, env.sensors[sid].pos) / Global::V_M;
    return to_first + service + between;
}

bool feasible(const WRSN_Env& env, const Global::MC& mc, int sid) {
    const auto& s = env.sensors[sid];
    const double travel_time = Global::distance(mc.pos, s.pos) / Global::V_M;
    const double to = Global::distance(mc.pos, s.pos) * Global::P_MOVE;
    const double back = env.sensor_dist_to_base[sid] * Global::P_MOVE;
    const double arrival_energy = std::max(0.0, s.energy - rate(env, sid) * travel_time);
    const double charge = std::max(0.0, Global::E_MAX - arrival_energy);
    return mc.energy - to - charge >= back;
}

// Khi queue rong, chon sensor co remaining lifetime ngan nhat duoi E_REQUEST
void proactivePick(WRSN_Env& env, Global::MC& mc) {
    int chosen = -1;
    double min_lifetime = std::numeric_limits<double>::infinity();
    for (int sid = 0; sid < static_cast<int>(env.sensors.size()); ++sid) {
        const auto& s = env.sensors[sid];
        if (s.is_dead || s.in_queue) continue;
        if (s.energy >= Global::E_REQUEST) continue;
        if (!feasible(env, mc, sid)) continue;

        const double lt = env.estimateRemainingLifetime(sid);
        if (lt < min_lifetime) {
            min_lifetime = lt;
            chosen = sid;
        } else if (std::abs(lt - min_lifetime) < 1e-9 && chosen >= 0) {
            const double d_new = Global::distance(mc.pos, s.pos);
            const double d_old = Global::distance(mc.pos, env.sensors[chosen].pos);
            if (d_new < d_old) chosen = sid;
        }
    }
    if (chosen < 0) return;

    mc.queue.push_back(chosen);
    env.sensors[chosen].in_queue = true;
    env.sensors[chosen].assigned_mc_id = mc.id;
    mc.target_sensor_id = chosen;
    mc.is_idle = false;
    mc.is_returning_to_base = false;
}

}  // namespace

void dispatch(WRSN_Env& env, Global::MC& mc) {
    if (!mc.is_idle) return;

    std::vector<int> q;
    for (int sid : mc.queue)
        if (sid >= 0 && sid < static_cast<int>(env.sensors.size()) && !env.sensors[sid].is_dead)
            q.push_back(sid);
    mc.queue = q;
    if (q.empty()) {
        if (g_enable_proactive_pick) proactivePick(env, mc);
        return;
    }

    // Remove expired requests
    q.erase(std::remove_if(q.begin(), q.end(), [&](int sid) {
        const auto& s = env.sensors[sid];
        return s.request_time > 0.0 &&
               (s.energy / rate(env, sid) + s.request_time - env.current_time) <= 0.0;
    }), q.end());
    mc.queue = q;
    if (q.empty()) {
        if (g_enable_proactive_pick) proactivePick(env, mc);
        return;
    }

    std::vector<int> candidates;
    std::vector<int> failures(q.size(), 0);
    for (size_t a = 0; a < q.size(); ++a) {
        bool safe = true;
        for (size_t b = 0; b < q.size(); ++b) {
            if (a == b) continue;
            const auto& s = env.sensors[q[b]];
            const double latency = s.energy / rate(env, q[b]) + s.request_time - env.current_time;
            if (latency < waitIfFirst(env, mc, q[a], q[b])) {
                safe = false;
                ++failures[a];
            }
        }
        if (safe) candidates.push_back(q[a]);
    }

    int chosen = -1;
    if (!candidates.empty()) {
        double best = std::numeric_limits<double>::infinity();
        for (int sid : candidates) {
            if (!feasible(env, mc, sid)) continue;
            const double t = chargeTime(env, mc, sid);
            if (t < best || (std::abs(t - best) < 1e-9 && (chosen < 0 || sid < chosen))) {
                best = t;
                chosen = sid;
            }
        }
    } else {
        int best_fail = std::numeric_limits<int>::max();
        for (size_t i = 0; i < q.size(); ++i) {
            if (!feasible(env, mc, q[i])) continue;
            if (failures[i] < best_fail ||
                (failures[i] == best_fail && (chosen < 0 || q[i] < chosen))) {
                best_fail = failures[i];
                chosen = q[i];
            }
        }
    }

    if (chosen < 0) {
        double best_dist = std::numeric_limits<double>::infinity();
        for (int sid : q) {
            if (!feasible(env, mc, sid)) continue;
            const double d = Global::distance(mc.pos, env.sensors[sid].pos);
            if (d < best_dist) { best_dist = d; chosen = sid; }
        }
    }
    if (chosen < 0) {
        mc.is_idle = false;
        mc.is_returning_to_base = true;
        mc.target_sensor_id = -1;
        return;
    }

    mc.queue.erase(std::remove(mc.queue.begin(), mc.queue.end(), chosen), mc.queue.end());
    env.sensors[chosen].in_queue = true;
    env.sensors[chosen].assigned_mc_id = mc.id;
    mc.target_sensor_id = chosen;
    mc.is_idle = false;
    mc.is_returning_to_base = false;
}

}  // namespace INMA_Policy
