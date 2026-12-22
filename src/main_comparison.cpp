#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "BaselinePolicy.h"
#include "Global.h"
#include "HeuristicPolicy.h"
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

struct GPResult {
    int    fnd_s          = -1;
    int    total_dead     = 0;
    int    dead_warmup    = 0;
    int    dead_train     = 0;
    int    dead_test      = 0;
    double best_fitness   = 0.0;
    double avg_energy_end = 0.0;
    double min_energy_end = 0.0;
    bool   valid          = false;

    double latency_avg_s  = -1.0;
    double mc_efficiency  = -1.0;
    double avg_residual_J = -1.0;
    double total_served_J = 0.0;
    double total_move_J   = 0.0;
    int    total_alive    = 0;
};

static GPResult parseOutputCsv(const string& path) {
    GPResult r;
    ifstream f(path);
    if (!f.is_open()) {
        cerr << "[WARN] Cannot open " << path << "\n";
        return r;
    }

    bool found_dead = false;
    string line;
    while (getline(f, line)) {
        string key, val;
        istringstream is(line);
        if (!getline(is, key, ',')) continue;
        if (!getline(is, val)) continue;
        size_t p = key.find_first_not_of(" \t\r\n#");
        if (p != string::npos) key = key.substr(p);

        try {
            if (key == "Network_FND_global" || key == "Network FND")
                r.fnd_s = stoi(val);
            else if (key == "Total_Dead_by_T" || key == "Total dead by T") {
                r.total_dead = stoi(val);
                found_dead = true;
            } else if (key == "Dead_Warmup")
                r.dead_warmup = stoi(val);
            else if (key == "BestFitness_Train_Window" || key == "Best_Fitness_Train_Window")
                r.best_fitness = stod(val);
            else if (key == "AvgEnergy_End" || key == "avg_energy_end")
                r.avg_energy_end = stod(val);
            else if (key == "MinEnergy_End" || key == "min_energy_end")
                r.min_energy_end = stod(val);
            else if (key == "Latency_Avg_s")
                r.latency_avg_s = stod(val);
            else if (key == "MC_Efficiency")
                r.mc_efficiency = stod(val);
            else if (key == "MC_Total_Served_J")
                r.total_served_J = stod(val);
            else if (key == "MC_Total_Move_J")
                r.total_move_J = stod(val);
            else if (key == "Total_Alive")
                r.total_alive = stoi(val);
        } catch (const std::exception&) {}

        if (line.find("TrainInSample,") == 0) {
            istringstream ps(line);
            string phase;
            int t1 = 0, t2 = 0, dead_count = 0;
            char comma = 0;
            getline(ps, phase, ',');
            ps >> t1 >> comma >> t2 >> comma >> dead_count;
            r.dead_train = dead_count;
        } else if (line.find("TestOutSample,") == 0) {
            istringstream ps(line);
            string phase;
            int t1 = 0, t2 = 0, dead_count = 0;
            char comma = 0;
            getline(ps, phase, ',');
            ps >> t1 >> comma >> t2 >> comma >> dead_count;
            r.dead_test = dead_count;
        }
    }

    r.valid = found_dead;
    return r;
}

static vector<int> buildCheckpointTimes(int T) {
    vector<int> out;
    auto addPct = [&](double p) {
        int t = static_cast<int>(std::round(T * p / 100.0));
        t = ((t + Global::TIME_STEP - 1) / Global::TIME_STEP) * Global::TIME_STEP;
        out.push_back(t);
    };
    for (int p = 0; p <= 20; p += 1)  addPct(static_cast<double>(p));
    for (int p = 25; p <= 60; p += 5) addPct(static_cast<double>(p));
    for (int p = 70; p <= 100; p += 10) addPct(static_cast<double>(p));
    return out;
}

static void getDeadAtCheckpointsFromEnv(WRSN_Env& env, int T, vector<int>& out) {
    const vector<int> checkpoints = buildCheckpointTimes(T);
    out.assign(checkpoints.size(), 0);
    size_t cp_idx = 0;
    while (cp_idx < checkpoints.size() && env.current_time < T) {
        const int target_t = checkpoints[cp_idx];
        while (env.current_time < target_t && env.current_time < T) {
            BaselinePolicy::stepOnce(env);
        }
        out[cp_idx] = env.dead_sensor_count;
        ++cp_idx;
    }
}

int main(int argc, char** argv) {
    using clock_t = chrono::steady_clock;
    const auto t_wall_start = clock_t::now();

    const string scenario_path = (argc > 1) ? string(argv[1])
                                            : string("scenarios/S_Uni_10_30_1.txt");
    vector<Global::Sensor> sensors;
    if (!Global::loadScenario(scenario_path, sensors)) {
        cerr << "[ERROR] Cannot load " << scenario_path << "\n";
        return 1;
    }

    const string prefix           = derivePrefix(scenario_path);
    const string gp_out_csv       = "output_"     + prefix + ".csv";
    const string gp_dead_snapshot = "GP_dead_"    + prefix + ".csv";
    const string comp_out         = "comparison_" + prefix + ".csv";

    const int T   = Global::TEST_MAX_TIME;
    const int t_a = ceilToStep(static_cast<int>(Global::WARMUP_END_FRACTION * T), Global::TIME_STEP);
    const int t_b = ceilToStep(static_cast<int>(Global::TRAIN_END_FRACTION  * T), Global::TIME_STEP);
    const int t_c = ceilToStep(static_cast<int>(Global::TEST_END_FRACTION   * T), Global::TIME_STEP);

    cout << "Comparison: " << scenario_path << " | N=" << sensors.size() << "\n";

    const GPResult gp = parseOutputCsv(gp_out_csv);
    if (gp.valid) {
        cout << "Loaded GP from " << gp_out_csv
             << " (FND=" << gp.fnd_s << "s, dead=" << gp.total_dead << ")\n";
    } else {
        cout << "[WARN] No valid GP output in " << gp_out_csv << "\n";
    }

    WRSN_Env env_warmup(sensors);
    env_warmup.enableMCLogging(nullptr, 0);
    while (env_warmup.current_time < t_a) {
        BaselinePolicy::stepOnce(env_warmup);
    }

    const HeuristicID all_ids[] = {
        H0_BASELINE,
        H1_TRAVEL_WAIT,
        H2_ENERGY_COST,
        H3_WORKLOAD_NEIGHBOR,
        H4_SAFETY_WAIT,
        H5_COST_NEAREST,
        H6_RANGE_DEPOT,
    };
    constexpr int N_POLICIES = 7;
    vector<HeuristicStats> results(N_POLICIES);

    for (int k = 0; k < N_POLICIES; ++k) {
        const HeuristicID hid = all_ids[k];
        results[k] = HeuristicPolicy::runPolicy(hid, env_warmup, t_a, t_b, t_c);
        cout << "  " << HeuristicPolicy::nameOf(hid)
             << " -> dead=" << results[k].total_dead_by_T
             << " FND=" << results[k].fnd_s << "s\n";
    }

    const vector<int> checkpoints_all = buildCheckpointTimes(T);
    const int N_CP = static_cast<int>(checkpoints_all.size());
    vector<int> gp_dead_pct(N_CP, -1);

    ifstream snap_in(gp_dead_snapshot);
    if (snap_in.is_open()) {
        string line;
        vector<int> found_dead(N_CP, -1);
        vector<int> found_diff(N_CP, INT_MAX);
        while (getline(snap_in, line)) {
            if (line.empty() || line[0] == '#') continue;
            istringstream is(line);
            int t_val = 0, dead_count = 0;
            char comma = 0;
            string event;
            is >> t_val >> comma >> dead_count >> comma;
            std::getline(is, event);
            for (int i = 0; i < N_CP; ++i) {
                const int diff = std::abs(t_val - checkpoints_all[i]);
                const int bias = (event == "checkpoint") ? 0 : 1;
                const int total_diff = diff * 10 + bias;
                if (total_diff < found_diff[i]) {
                    found_diff[i] = total_diff;
                    found_dead[i] = dead_count;
                }
            }
        }
        for (int i = 0; i < N_CP; ++i) {
            if (found_dead[i] >= 0) gp_dead_pct[i] = found_dead[i];
        }
    } else if (gp.valid) {
        vector<int> baseline_dead(N_CP, 0);
        WRSN_Env env_tmp(sensors);
        env_tmp.enableMCLogging(nullptr, 0);
        getDeadAtCheckpointsFromEnv(env_tmp, T, baseline_dead);

        int idx_at_ta = 0;
        for (int i = 0; i < N_CP; ++i) {
            if (checkpoints_all[i] <= t_a) idx_at_ta = i;
        }
        const int dead_at_ta = baseline_dead[idx_at_ta];
        for (int i = 0; i < N_CP; ++i) {
            const int cp = checkpoints_all[i];
            if (cp <= t_a) {
                gp_dead_pct[i] = baseline_dead[i];
            } else {
                const double ratio = static_cast<double>(cp - t_a) / (T - t_a);
                int val = dead_at_ta + static_cast<int>(ratio * (gp.total_dead - dead_at_ta));
                if (val > gp.total_dead) val = gp.total_dead;
                gp_dead_pct[i] = val;
            }
        }
    }

    ofstream out(comp_out);
    if (!out.is_open()) {
        cerr << "[ERROR] Cannot open " << comp_out << " for writing\n";
        return 2;
    }

    out << "# Section A: Summary table\n";
    out << "Policy_ID,Policy_Name,FND_s,Dead_by_T,Dead_Warmup,"
        << "Avg_ResidualEnergy_J,Latency_Avg_s,MC_Efficiency,MC_Total_Move_J,Notes\n";

    const double gp_avg_res = gp.avg_energy_end > 0 ? gp.avg_energy_end : gp.avg_residual_J;
    out << "GP_MY,GP_DualGP_Evolved,"
        << gp.fnd_s << ","
        << gp.total_dead << ","
        << gp.dead_warmup << ","
        << gp_avg_res << ","
        << (gp.latency_avg_s >= 0 ? gp.latency_avg_s : -1.0) << ","
        << (gp.mc_efficiency >= 0 ? gp.mc_efficiency : -1.0) << ","
        << gp.total_move_J << ","
        << "\"TRGP\"\n";

    // 7 heuristic policies (H0-H6)
    for (int k = 0; k < N_POLICIES; ++k) {
        const HeuristicID hid = all_ids[k];
        const auto& s = results[k];
        out << static_cast<int>(hid) << ","
            << "\"" << HeuristicPolicy::nameOf(hid) << "\","
            << s.fnd_s << ","
            << s.total_dead_by_T << ","
            << s.dead_warmup << ","
            << s.avg_residual_J << ","
            << s.latency_avg_s << ","
            << s.mc_efficiency << ","
            << (s.total_mc_dist_m * Global::P_MOVE) << ","
            << "\"heuristic\"\n";
    }

    out << "\n# Section B: Dead count at non-linear checkpoints\n";
    out << "Policy_ID";
    for (int cp : checkpoints_all) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.1f", 100.0 * cp / T);
        out << "," << buf << "%";
    }
    out << "\n";

    out << "GP_MY";
    for (int i = 0; i < N_CP; ++i) out << "," << gp_dead_pct[i];
    out << "\n";

    for (int k = 0; k < N_POLICIES; ++k) {
        out << static_cast<int>(all_ids[k]);
        for (int i = 0; i < N_CP; ++i) out << "," << results[k].dead_at_pct[i];
        out << "\n";
    }
    out.close();

    const auto wall = chrono::duration_cast<chrono::seconds>(clock_t::now() - t_wall_start).count();
    cout << "Done in " << wall << "s | out=" << comp_out << "\n";
    return 0;
}
