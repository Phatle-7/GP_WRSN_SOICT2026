#include "Global.h"

namespace Global {

double DEPOT_X = 250.0;
double DEPOT_Y = 250.0;
double R_C = 30.0;
int N_SENSORS = 50;
int M_MCS = M_MCS_LARGE;

bool loadScenario(const std::string& filename,
                  ScenarioMetadata& meta,
                  std::vector<Sensor>& sensors) {
    std::ifstream file(filename);
    if (!file.is_open()) return false;

    meta = ScenarioMetadata();
    sensors.clear();

    std::string line;
    bool in_sensors = false;
    int sensor_count = 0;

    while (std::getline(file, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#') continue;

        if (line.find("type:") == 0) {
            meta.type = trim(line.substr(5));
            continue;
        }
        if (line.find("map_size:") == 0) {
            try {
                meta.map_size = std::stoi(trim(line.substr(9)));
            } catch (...) {}
            continue;
        }
        if (line.find("depot:") == 0) {
            size_t start = line.find('[');
            size_t comma = line.find(',', start);
            size_t end = line.find(']', comma);
            if (start != std::string::npos && comma != std::string::npos && end != std::string::npos) {
                meta.depot_x = safeStod(trim(line.substr(start + 1, comma - start - 1)));
                meta.depot_y = safeStod(trim(line.substr(comma + 1, end - comma - 1)));
            }
            continue;
        }
        if (line.find("communication_range:") == 0) {
            meta.communication_range = safeStod(trim(line.substr(20)));
            continue;
        }
        if (line.find("num_sensors:") == 0) {
            try {
                meta.num_sensors = std::stoi(trim(line.substr(12)));
            } catch (...) {}
            continue;
        }
        if (line.find("distribution:") == 0) {
            meta.distribution = trim(line.substr(13));
            continue;
        }
        if (line.find("instance:") == 0) {
            try {
                meta.instance = std::stoi(trim(line.substr(9)));
            } catch (...) {}
            continue;
        }
        if (line.find("sensors:") == 0) {
            in_sensors = true;
            continue;
        }

        if (in_sensors && line[0] == '-' && line.find('[') != std::string::npos) {
            size_t start = line.find('[');
            size_t comma = line.find(',', start);
            size_t end = line.find(']', comma);
            if (comma != std::string::npos && end != std::string::npos) {
                double x = safeStod(trim(line.substr(start + 1, comma - start - 1)));
                double y = safeStod(trim(line.substr(comma + 1, end - comma - 1)));
                Sensor s{};
                s.id = sensor_count++;
                s.pos = Point(x, y);
                s.energy = E_MAX;
                s.request_time = 0.0;
                s.is_dead = false;
                s.in_queue = false;
                s.assigned_mc_id = -1;
                sensors.push_back(s);
            }
        } else if (in_sensors && line[0] != '-') {
            in_sensors = false;
        }
    }

    DEPOT_X = meta.depot_x;
    DEPOT_Y = meta.depot_y;
    R_C = meta.communication_range;
    N_SENSORS = static_cast<int>(sensors.size());
    M_MCS = mcsForMapSize(meta.map_size);

    return !sensors.empty();
}

}  // namespace Global
