#ifndef HEURISTIC_POLICY_H
#define HEURISTIC_POLICY_H

#include "WRSN_Env.h"
#include <string>
#include <vector>

// Baseline heuristic combinations (H0-H6)
enum HeuristicID {
    H0_BASELINE          = 0, // Highest MC energy + nearest sensor
    H1_TRAVEL_WAIT       = 1, // Shortest travel + longest wait
    H2_ENERGY_COST       = 2, // Highest MC energy + max charge/cost ratio
    H3_WORKLOAD_NEIGHBOR = 3, // Lowest MC workload + most neighbors
    H4_SAFETY_WAIT       = 4, // Largest safety margin + longest wait
    H5_COST_NEAREST      = 5, // Max charge/cost ratio + nearest sensor
    H6_RANGE_DEPOT       = 6  // Max reachable range + farthest from depot
};

struct HeuristicStats {
    int    fnd_s           = -1;
    int    total_dead_by_T = 0;
    int    dead_warmup     = 0;
    int    dead_in_train   = 0;
    int    dead_in_test    = 0;
    double avg_residual_J  = 0.0;
    double min_energy_at_T = 0.0;
    double total_served_J  = 0.0;
    double total_mc_dist_m = 0.0;
    double latency_avg_s   = 0.0;
    double mc_efficiency   = 0.0;
    std::vector<int> dead_at_pct;
};

namespace HeuristicPolicy {
    std::string nameOf(HeuristicID id);
    HeuristicStats runPolicy(HeuristicID hid,
                             const WRSN_Env& env_snapshot,
                             int t_a, int t_b, int t_c);
}

#endif
