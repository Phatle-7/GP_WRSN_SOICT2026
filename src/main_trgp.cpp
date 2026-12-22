#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "BaselinePolicy.h"
#include "GP_Core.h"
#include "Global.h"
#include "WRSN_Env.h"

using namespace std;

static int ceilToStep(int t, int step) {
    return ((t + step - 1) / step) * step;
}

static string derivePrefix(const string& scenario_path) {
    string p = scenario_path;
    const size_t slash = p.find_last_of("/\\");
    if (slash != string::npos) p = p.substr(slash + 1);
    const size_t dot = p.find_last_of('.');
    if (dot != string::npos) p = p.substr(0, dot);
    return p;
}

static void logProgress(const string& tag, const WRSN_Env& env) {
    int alive = 0;
    double sum_e = 0.0, min_e = 1e18;
    int min_id = -1;
    for (const auto& s : env.sensors) {
        if (s.is_dead) continue;
        ++alive;
        sum_e += s.energy;
        if (s.energy < min_e) { min_e = s.energy; min_id = s.id; }
    }
    if (!alive) { min_e = 0.0; min_id = -1; }
    cout << "[t=" << env.current_time << "s] " << tag
         << " dead=" << env.dead_sensor_count
         << " alive=" << alive
         << " avg_E=" << (alive ? (sum_e / alive) : 0.0)
         << " min_E=" << min_e;
    if (min_id >= 0) cout << "@s#" << min_id;
    cout << "\n";
}

int main(int argc, char** argv) {
    using clock_t = chrono::steady_clock;
    const auto t_wall_start = clock_t::now();

    const string scenario_path = (argc > 1) ? string(argv[1])
                                            : string("scenarios/S_Uni_10_30_1.txt");
    unsigned int gp_seed = 0;
    bool log_mc = false;
    for (int i = 2; i < argc; ++i) {
        const string arg = argv[i];
        if (arg == "--log-mc") {
            log_mc = true;
        } else {
            try { gp_seed = static_cast<unsigned int>(std::stoul(arg)); }
            catch (const std::exception&) {
                cerr << "[WARN] Invalid seed '" << arg << "', using 0\n";
                gp_seed = 0;
            }
        }
    }

    GP_Core::setSeed(gp_seed);

    vector<Global::Sensor> sensors;
    Global::ScenarioMetadata meta;
    if (!Global::loadScenario(scenario_path, meta, sensors)) {
        cerr << "[ERROR] Cannot load " << scenario_path << "\n";
        return 1;
    }

    const string prefix = derivePrefix(scenario_path);
    const int T   = Global::TEST_MAX_TIME;
    const int t_a = ceilToStep(static_cast<int>(Global::WARMUP_END_FRACTION * T), Global::TIME_STEP);
    const int t_b = ceilToStep(static_cast<int>(Global::TRAIN_END_FRACTION  * T), Global::TIME_STEP);
    const int t_c = ceilToStep(static_cast<int>(Global::TEST_END_FRACTION   * T), Global::TIME_STEP);

    cout << "Scenario: " << scenario_path
         << " | N=" << sensors.size()
         << " | R_C=" << meta.communication_range
         << " | M=" << Global::M_MCS
         << " | seed=" << gp_seed << "\n";
    cout << "T=" << T << "s | t_a=" << t_a << "s | t_b=" << t_b << "s | t_c=" << t_c << "s\n";

    WRSN_Env env(sensors);

    const string out_csv       = "output_"   + prefix + ".csv";
    const string out_dead_snap = "GP_dead_"  + prefix + ".csv";
    const string out_mc_log    = "MCs_info_" + prefix + ".csv";

    ofstream csv(out_csv);
    if (!csv.is_open()) {
        cerr << "[ERROR] Cannot open " << out_csv << " for writing\n";
        return 2;
    }

    ofstream mc_log;
    if (log_mc) {
        mc_log.open(out_mc_log);
        if (!mc_log.is_open()) {
            cerr << "[ERROR] Cannot open " << out_mc_log << " for writing\n";
            return 3;
        }
        mc_log << "time_s,mc_id,x,y,energy,state,target_sensor_id,queue_size,dist_to_base\n";
        env.enableMCLogging(&mc_log, 200);
        env.logMCsLine();
    }

    ofstream dead_snapshot(out_dead_snap);
    if (dead_snapshot.is_open()) {
        dead_snapshot << "# time_s,dead_count,event\n";
    }

    vector<int> checkpoints;
    auto addPct = [&](double p) {
        int t = static_cast<int>(std::round(T * p / 100.0));
        t = ((t + Global::TIME_STEP - 1) / Global::TIME_STEP) * Global::TIME_STEP;
        checkpoints.push_back(t);
    };
    for (int p = 0; p <= 20; p += 1)  addPct(p);
    for (int p = 25; p <= 60; p += 5) addPct(p);
    for (int p = 70; p <= 100; p += 10) addPct(p);

    int next_cp_idx = 0;
    int last_dead_count = env.dead_sensor_count;
    if (dead_snapshot.is_open() && !checkpoints.empty() && checkpoints[0] == 0) {
        dead_snapshot << 0 << "," << env.dead_sensor_count << ",checkpoint\n";
        next_cp_idx = 1;
    }

    auto trySnapshot = [&](ofstream& snap, int& cp_idx, int current_time, int dead, int& last_dead) {
        if (dead > last_dead && last_dead >= 0) {
            snap << current_time << "," << dead << ",dead_event\n";
        }
        while (cp_idx < static_cast<int>(checkpoints.size()) &&
               current_time >= checkpoints[cp_idx]) {
            snap << checkpoints[cp_idx] << "," << dead << ",checkpoint\n";
            ++cp_idx;
        }
        last_dead = dead;
    };

    // Phase 1: Warm-up [0, t_a]
    cout << "Phase 1: warmup [0 -> " << t_a << "s]\n";
    while (env.current_time < t_a) {
        BaselinePolicy::stepOnce(env);
        if (dead_snapshot.is_open())
            trySnapshot(dead_snapshot, next_cp_idx, env.current_time,
                        env.dead_sensor_count, last_dead_count);
    }
    if (dead_snapshot.is_open())
        trySnapshot(dead_snapshot, next_cp_idx, env.current_time,
                    env.dead_sensor_count, last_dead_count);
    logProgress("warmup end", env);

    const int dead_after_warmup = env.dead_sensor_count;
    const int fnd_after_warmup  = env.fnd_time;

    // Phase 2: GP training [t_a, t_b]
    WRSN_Env snapshot = env;
    GP_Core gp;
    gp.initializePopulation();
    gp.trainOnWindow(snapshot, t_a, t_b, csv);

    csv << "\n# Section 2: Best formulas\n";
    csv << "Type,Formula\n";
    csv << "GP1,\"" << gp.getBestGP1Formula() << "\"\n";
    csv << "GP2,\"" << gp.getBestGP2Formula() << "\"\n";

    // Phase 3: Apply best individual [t_a, t_c]
    cout << "Phase 3: apply best [" << t_a << " -> " << t_c << "s]\n";
    auto cb = [&](WRSN_Env& e) {
        if (dead_snapshot.is_open())
            trySnapshot(dead_snapshot, next_cp_idx, e.current_time,
                        e.dead_sensor_count, last_dead_count);
    };
    auto r_in = gp.applyBest(env, t_a, t_b, cb);
    logProgress("train replay end", env);

    auto r_out = gp.applyBest(env, t_b, t_c, cb);
    logProgress("test replay end", env);

    csv << "\n# Section 3: Phase results\n";
    csv << "Phase,Time_Start,Time_End,Dead_Count,FND_Offset,Min_Energy_End,Avg_Energy_End\n";
    csv << "Warmup,0," << t_a << "," << dead_after_warmup << ","
        << (fnd_after_warmup >= 0 ? fnd_after_warmup : -1) << ",-,-\n";
    csv << "TrainInSample," << t_a << "," << t_b << ","
        << r_in.dead_in_window << "," << r_in.fnd_offset << ","
        << r_in.min_energy_end << "," << r_in.avg_energy_end << "\n";
    csv << "TestOutSample," << t_b << "," << t_c << ","
        << r_out.dead_in_window << "," << r_out.fnd_offset << ","
        << r_out.min_energy_end << "," << r_out.avg_energy_end << "\n";

    double sum_e = 0.0;
    int alive = 0;
    for (const auto& s : env.sensors) {
        if (!s.is_dead) { sum_e += s.energy; ++alive; }
    }
    const double avg_E_global = (alive > 0) ? (sum_e / alive) : 0.0;

    double mean_latency = -1.0;
    if (!env.latency_samples.empty()) {
        double s = 0.0;
        for (double v : env.latency_samples) s += v;
        mean_latency = s / env.latency_samples.size();
    }
    const double mc_eff = (env.mc_total_move_J > 0.0)
        ? (env.mc_total_served_J / env.mc_total_move_J)
        : 0.0;
    const int n_charges = static_cast<int>(env.latency_samples.size());
    const double avg_charge_J = (n_charges > 0)
        ? (env.mc_total_served_J / n_charges)
        : 0.0;

    csv << "\n# Section 3b: Global GP metrics\n";
    csv << "Metric,Value\n";
    csv << "Dead_Warmup," << dead_after_warmup << "\n";
    csv << "FND_Warmup," << (fnd_after_warmup >= 0 ? fnd_after_warmup : -1) << "\n";
    csv << "Total_Dead," << env.dead_sensor_count << "\n";
    csv << "Total_Alive," << alive << "\n";
    csv << "AvgEnergy_End," << avg_E_global << "\n";
    csv << "FND_Global," << (env.fnd_time >= 0 ? env.fnd_time : -1) << "\n";
    csv << "Latency_Avg_s," << mean_latency << "\n";
    csv << "Latency_Samples," << env.latency_samples.size() << "\n";
    csv << "MC_Total_Served_J," << env.mc_total_served_J << "\n";
    csv << "MC_Total_Move_J," << env.mc_total_move_J << "\n";
    csv << "MC_Efficiency," << mc_eff << "\n";
    csv << "MC_Charge_Trips," << n_charges << "\n";
    csv << "MC_Avg_Charge_J," << avg_charge_J << "\n";

    csv << "\n# Section 4: Final metrics\n";
    csv << "Metric,Value\n";
    csv << "Network_FND_global," << (env.fnd_time >= 0 ? env.fnd_time : -1) << "\n";
    csv << "Total_Dead_by_T," << env.dead_sensor_count << "\n";
    csv << "Total_Sensors," << env.sensors.size() << "\n";
    csv << "Best_Fitness_Train_Window," << gp.getBestFitness() << "\n";

    if (dead_snapshot.is_open()) {
        while (next_cp_idx < static_cast<int>(checkpoints.size())) {
            dead_snapshot << checkpoints[next_cp_idx] << "," << env.dead_sensor_count << ",checkpoint\n";
            ++next_cp_idx;
        }
        dead_snapshot.close();
    }
    csv.close();
    if (log_mc) mc_log.close();

    const auto wall = chrono::duration_cast<chrono::seconds>(clock_t::now() - t_wall_start).count();
    cout << "Done in " << wall << "s | FND=" << env.fnd_time
         << "s | dead=" << env.dead_sensor_count << "/" << env.sensors.size()
         << " | out=" << out_csv << "\n";
    return 0;
}
