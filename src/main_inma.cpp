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
    if (dot != string::npos) p.resize(dot);
    return p;
}

int main(int argc, char** argv) {
    const string scenario = (argc > 1) ? string(argv[1])
                                       : string("scenarios/S_Uni_10_30_1.txt");

    unsigned int gp_seed = 0;
    int first_named_arg = 2;
    if (argc > 2 && argv[2][0] != '-') {
        try { gp_seed = static_cast<unsigned int>(std::stoul(argv[2])); }
        catch (const std::exception&) { gp_seed = 0; }
        first_named_arg = 3;
    }

    // Variant B (default): GP1 + INMA with proactive pick when queue is empty
    // Variant A: GP1 + INMA without proactive pick
    bool use_variant_a = false;
    for (int i = first_named_arg; i < argc; ++i) {
        const string arg = argv[i];
        if (arg == "--variant" && i + 1 < argc) {
            const string v = argv[i + 1];
            if (v == "A" || v == "a") {
                use_variant_a = true;
                ++i;
            } else if (v == "B" || v == "b") {
                use_variant_a = false;
                ++i;
            } else {
                cerr << "[ERROR] Unknown variant '" << v << "'. Use A or B.\n";
                return 1;
            }
        }
    }

    GP_Core::setSeed(gp_seed);

    vector<Global::Sensor> sensors;
    Global::ScenarioMetadata meta;
    if (!Global::loadScenario(scenario, meta, sensors)) {
        cerr << "[ERROR] Cannot load " << scenario << "\n";
        return 1;
    }

    const int T   = Global::TEST_MAX_TIME;
    const int t_a = ceilToStep(static_cast<int>(Global::WARMUP_END_FRACTION * T), Global::TIME_STEP);
    const int t_b = ceilToStep(static_cast<int>(Global::TRAIN_END_FRACTION  * T), Global::TIME_STEP);
    const int t_c = ceilToStep(static_cast<int>(Global::TEST_END_FRACTION   * T), Global::TIME_STEP);

    WRSN_Env env(sensors);
    while (env.current_time < t_a) {
        BaselinePolicy::stepOnce(env);
    }
    const int dead_after_warmup = env.dead_sensor_count;
    const int fnd_after_warmup  = env.fnd_time;

    const string out_csv = string("hybrid_") + (use_variant_a ? "A_" : "B_") + derivePrefix(scenario) + ".csv";
    ofstream csv(out_csv);
    if (!csv.is_open()) {
        cerr << "[ERROR] Cannot open " << out_csv << " for writing\n";
        return 2;
    }

    cout << "Scenario: " << scenario
         << " | N=" << sensors.size()
         << " | M=" << Global::M_MCS
         << " | variant=" << (use_variant_a ? "A" : "B")
         << " | seed=" << gp_seed << "\n";

    WRSN_Env snapshot = env;
    GP_Core gp;
    gp.setUseINMADispatchForTraining(true);
    gp.setEnableProactivePick(!use_variant_a);
    gp.initializePopulation();
    gp.trainOnWindow(snapshot, t_a, t_b, csv);

    gp.applyBestINMA(env, t_a, t_b);
    gp.applyBestINMA(env, t_b, t_c);

    double sum_e = 0.0;
    int alive = 0;
    for (const auto& s : env.sensors) {
        if (!s.is_dead) { sum_e += s.energy; ++alive; }
    }
    double latency = -1.0;
    if (!env.latency_samples.empty()) {
        latency = 0.0;
        for (double x : env.latency_samples) latency += x;
        latency /= env.latency_samples.size();
    }
    const double mc_eff = (env.mc_total_move_J > 0.0)
        ? (env.mc_total_served_J / env.mc_total_move_J)
        : 0.0;
    const int n_charges = static_cast<int>(env.latency_samples.size());
    const double avg_charge_J = (n_charges > 0)
        ? (env.mc_total_served_J / n_charges)
        : 0.0;

    csv << "Metric,Value\n"
        << "Network_FND_global," << (env.fnd_time >= 0 ? env.fnd_time : -1) << "\n"
        << "Total_Dead_by_T," << env.dead_sensor_count << "\n"
        << "Total_Sensors," << env.sensors.size() << "\n"
        << "Dead_Warmup," << dead_after_warmup << "\n"
        << "FND_Warmup," << (fnd_after_warmup >= 0 ? fnd_after_warmup : -1) << "\n"
        << "AvgEnergy_End," << (alive ? (sum_e / alive) : 0.0) << "\n"
        << "Latency_Avg_s," << latency << "\n"
        << "Latency_Samples," << n_charges << "\n"
        << "Travel_Cost_Distance_m," << (Global::P_MOVE > 0 ? env.mc_total_move_J / Global::P_MOVE : 0.0) << "\n"
        << "MC_Total_Served_J," << env.mc_total_served_J << "\n"
        << "MC_Total_Move_J," << env.mc_total_move_J << "\n"
        << "MC_Efficiency," << mc_eff << "\n"
        << "MC_Charge_Trips," << n_charges << "\n"
        << "MC_Avg_Charge_J," << avg_charge_J << "\n"
        << "GP1,\"" << gp.getBestGP1Formula() << "\"\n";
    csv.close();

    cout << "Done | FND=" << env.fnd_time
         << "s | dead=" << env.dead_sensor_count << "/" << env.sensors.size()
         << " | out=" << out_csv << "\n";
    return 0;
}
