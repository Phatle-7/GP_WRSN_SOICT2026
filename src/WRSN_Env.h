#ifndef WRSN_ENV_H
#define WRSN_ENV_H

#include "Global.h"
#include <fstream>
#include <vector>

class WRSN_Env {
public:
    std::vector<Global::Sensor> sensors;
    std::vector<Global::MC>     mcs;

    int current_time;
    int dead_sensor_count;
    int fnd_time;

    // Routing tree (rebuilt when topology_dirty is true)
    std::vector<int>    parent;
    std::vector<int>    routing_depth;
    std::vector<bool>   connected_to_base;
    std::vector<double> relay_bits;     // PACKAGE_SIZE * subtree size
    std::vector<int>    num_children;   // direct children count
    bool                topology_dirty;

    std::vector<double> min_energy_seen;
    std::vector<double> latency_samples;

    double mc_total_served_J = 0.0;
    double mc_total_move_J   = 0.0;

    std::ofstream* mc_log_file = nullptr;
    int            mc_log_interval_steps = 0;

    std::vector<Global::Sensor>      initial_sensors;
    int                              num_mcs;
    std::vector<std::vector<double>> sensor_dist;
    std::vector<double>              sensor_dist_to_base;

    explicit WRSN_Env(const std::vector<Global::Sensor>& s);

    void reset();
    void step(int dt = Global::TIME_STEP);

    void buildRoutingTree();
    void computeRelayBits();
    void communicationRound(int dt);
    void updateMCs(int dt);

    bool   isDone(int max_time) const;
    double estimateRemainingLifetime(int sensor_id) const;
    double expectedConsumptionRate(int sensor_id) const;

    void resetMinEnergyTracking();
    void enableMCLogging(std::ofstream* f, int interval_steps);
    void logMCsLine() const;

private:
    void precomputeDistances();
};

#endif
