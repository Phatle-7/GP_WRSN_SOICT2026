#ifndef GLOBAL_H
#define GLOBAL_H

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace Global {

struct ScenarioMetadata {
    std::string type = "L";
    int map_size = 500;
    double depot_x = 250.0;
    double depot_y = 250.0;
    double communication_range = 30.0;
    int num_sensors = 50;
    std::string distribution = "Uniform";
    int instance = 1;
};

// Updated when loadScenario() runs
extern double DEPOT_X;
extern double DEPOT_Y;
extern double R_C;
extern int N_SENSORS;
extern int M_MCS;

// Sensor energy parameters (J)
constexpr double E_MAX     = 120.0;
constexpr double E_DEAD    = 5.0;
constexpr double E_REQUEST = 50.0;

// Mobile charger count by map size
constexpr int M_MCS_SMALL  = 2;   // 100x100
constexpr int M_MCS_MEDIUM = 3;   // 200x200
constexpr int M_MCS_LARGE  = 5;   // 500x500

inline int mcsForMapSize(int map_size) {
    if (map_size <= 100) return M_MCS_SMALL;
    if (map_size <= 200) return M_MCS_MEDIUM;
    return M_MCS_LARGE;
}

// Mobile charger parameters
constexpr double E_MC_MAX            = 5000.0;
constexpr double V_M                 = 5.0;
constexpr double R_CHARGE            = 5.0;
constexpr double P_MOVE              = 3.0;
constexpr double MC_RETURN_THRESHOLD = 0.15 * E_MC_MAX;

// First-order radio energy model
constexpr double PACKAGE_SIZE     = 3000.0;
constexpr double IDLE_CONSUMPTION = 0.002;   // J/s
constexpr double ET               = 5.0e-4;  // J/bit
constexpr double EFS              = 1.0e-8;  // J/(bit*m^2)
constexpr double EMP              = 1.3e-11; // J/(bit*m^4)
constexpr double E_DA             = 5.0e-7;  // J/bit

inline double commD0() { return std::sqrt(EFS / EMP); }

inline double txEnergy(double bits, double d) {
    const double d0 = commD0();
    if (d <= d0) return bits * (ET + EFS * d * d);
    return bits * (ET + EMP * d * d * d * d);
}

// Simulation horizon and 3-phase split
constexpr int    TIME_STEP           = 60;
constexpr int    TEST_MAX_TIME       = 604800; // 7 days
constexpr double WARMUP_END_FRACTION = 0.05;
constexpr double TRAIN_END_FRACTION  = 0.60;
constexpr double TEST_END_FRACTION   = 1.00;

// GP stopping limits
constexpr int EARLY_STOP_STALL = 8;
constexpr int GP_MAX_GEN_HARD  = 40;

struct Point {
    double x, y;
    Point() : x(0.0), y(0.0) {}
    Point(double _x, double _y) : x(_x), y(_y) {}
};

inline double distance(const Point& p1, const Point& p2) {
    return std::sqrt((p1.x - p2.x) * (p1.x - p2.x) +
                     (p1.y - p2.y) * (p1.y - p2.y));
}

inline Point depotPoint() { return Point(DEPOT_X, DEPOT_Y); }

struct Sensor {
    int    id;
    Point  pos;
    double energy;
    double request_time;
    bool   is_dead;
    bool   in_queue;
    int    assigned_mc_id;
};

struct MC {
    int    id;
    Point  pos;
    double energy;
    bool   is_idle;
    bool   is_returning_to_base;
    int    target_sensor_id;
    double arrival_time;
    double serve_request_time;
    std::vector<int> queue;
};

inline std::string trim(const std::string& str) {
    const size_t first = str.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    const size_t last = str.find_last_not_of(" \t\r\n");
    return str.substr(first, last - first + 1);
}

inline double safeStod(const std::string& s, double fallback = 0.0) {
    if (s.empty()) return fallback;
    try {
        return std::stod(s);
    } catch (...) {
        return fallback;
    }
}

bool loadScenario(const std::string& filename,
                  ScenarioMetadata& meta,
                  std::vector<Sensor>& sensors);

inline bool loadScenario(const std::string& filename,
                         std::vector<Sensor>& sensors) {
    ScenarioMetadata meta;
    return loadScenario(filename, meta, sensors);
}

}  // namespace Global

#endif
