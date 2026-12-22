#include "GP_Core.h"
#include "BaselinePolicy.h"
#include "INMA_Policy.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>

using std::string;
using std::vector;

static std::mt19937 rng;
static std::uniform_real_distribution<double> rand_double(0.0, 1.0);
static std::uniform_int_distribution<int>     rand_op(0, 5);

void GP_Core::setSeed(unsigned int seed) {
    rng.seed(seed);
    std::cout << "[GP_Core] Random seed = " << seed << "\n";
}

namespace {

constexpr int    TOURNAMENT_SIZE       = 7;
constexpr int    ELITE_COUNT           = 4;
constexpr double RANDOM_IMMIGRANT_RATE = 0.15;
constexpr int    MAX_TREE_DEPTH        = 15;

const string GP1_NAMES[] = {
    "MC_SAFETY_MARGIN", "MC_WORKLOAD", "MC_ENERGY_RATIO", "COST_EFFICIENCY",
    "TRAVEL_TIME", "MC_MAX_RANGE",
    "D_DSM", "SAFETY_RATIO",
    "QUEUE_MIN_LIFETIME", "QUEUE_AVG_ENERGY", "QUEUE_SIZE"
};

const string GP2_NAMES[] = {
    "REMAIN_TIME", "WAIT_TIME", "COST_EFFICIENCY", "NEIGHBOR_RC", "DA",
    "RELAY_SUBTREE", "BATTERY_RATIO", "DIST_DEPOT",
    "URGENCY", "ENERGY_DEFICIT",
    "LOOKAHEAD_FAILS", "SLACK", "QUEUE_SIZE", "CHARGE_TIME"
};

int getTreeDepth(Node* root) {
    if (!root) return 0;
    if (!root->left && !root->right) return 1;
    return 1 + std::max(getTreeDepth(root->left), getTreeDepth(root->right));
}

void collectNodes(Node*& node, vector<Node**>& list) {
    if (!node) return;
    list.push_back(&node);
    collectNodes(node->left, list);
    collectNodes(node->right, list);
}

void eraseFromVector(vector<int>& v, int target) {
    v.erase(std::remove(v.begin(), v.end(), target), v.end());
}

}  // namespace

GP_Core::GP_Core(int p_size, int m_gen, int m_depth)
    : pop_size(p_size), max_gen(m_gen), max_depth(m_depth),
      cross_rate(0.8), mut_rate(0.3) {}

GP_Core::~GP_Core() {
    for (auto& ind : population) {
        deleteTree(ind.gp1_root);
        deleteTree(ind.gp2_root);
    }
    deleteTree(best_individual.gp1_root);
    deleteTree(best_individual.gp2_root);
}

void GP_Core::deleteTree(Node* root) {
    if (!root) return;
    deleteTree(root->left);
    deleteTree(root->right);
    delete root;
}

Node* GP_Core::cloneTree(Node* root) {
    if (!root) return nullptr;
    Node* n = new Node(root->type);
    n->term_idx = root->term_idx;
    n->value    = root->value;
    n->left     = cloneTree(root->left);
    n->right    = cloneTree(root->right);
    return n;
}

Node* GP_Core::generateTree(int depth, bool is_gp1) {
    const int num_term  = is_gp1 ? GP1_NUM_TERMINALS : GP2_NUM_TERMINALS;
    const int const_idx = is_gp1 ? GP1_CONST_IDX     : GP2_CONST_IDX;

    if (depth >= max_depth || (depth > 1 && rand_double(rng) < 0.3)) {
        Node* leaf = new Node(TERMINAL);
        std::uniform_int_distribution<int> rand_term(0, num_term - 1);
        leaf->term_idx = rand_term(rng);
        if (leaf->term_idx == const_idx) {
            std::uniform_real_distribution<double> rand_const(-1.0, 1.0);
            leaf->value = rand_const(rng);
        }
        return leaf;
    }
    Node* op = new Node(static_cast<NodeType>(rand_op(rng)));
    op->left  = generateTree(depth + 1, is_gp1);
    op->right = generateTree(depth + 1, is_gp1);
    return op;
}

double GP_Core::evaluateTree(Node* root, const vector<double>& vars,
                             bool is_gp1) const {
    if (!root) return 0.0;
    constexpr int EVAL_DEPTH_LIMIT = 256;
    return evaluateTreeImpl(root, vars, is_gp1, 0, EVAL_DEPTH_LIMIT);
}

double GP_Core::evaluateTreeImpl(Node* root, const vector<double>& vars,
                                 bool is_gp1, int depth, int depth_limit) const {
    if (!root || depth > depth_limit) return 0.0;
    const int const_idx = is_gp1 ? GP1_CONST_IDX : GP2_CONST_IDX;

    if (root->type == TERMINAL) {
        if (root->term_idx == const_idx) return root->value;
        if (root->term_idx >= 0 &&
            root->term_idx < static_cast<int>(vars.size())) {
            return vars[root->term_idx];
        }
        return 0.0;
    }

    double l = evaluateTreeImpl(root->left,  vars, is_gp1, depth + 1, depth_limit);
    double r = evaluateTreeImpl(root->right, vars, is_gp1, depth + 1, depth_limit);
    if (std::isnan(l) || std::isinf(l)) l = 0.0;
    if (std::isnan(r) || std::isinf(r)) r = 0.0;

    switch (root->type) {
        case OP_ADD: return l + r;
        case OP_SUB: return l - r;
        case OP_MUL: return l * r;
        case OP_DIV: return (std::abs(r) < 1e-6) ? l : (l / r);
        case OP_MIN: return std::min(l, r);
        case OP_MAX: return std::max(l, r);
        default:     return 0.0;
    }
}

string GP_Core::treeToString(Node* root, bool is_gp1) const {
    if (!root) return "";
    const int const_idx = is_gp1 ? GP1_CONST_IDX : GP2_CONST_IDX;

    if (root->type == TERMINAL) {
        if (root->term_idx == const_idx) {
            std::ostringstream os;
            os << root->value;
            return os.str();
        }
        if (is_gp1) {
            if (root->term_idx >= 0 &&
                root->term_idx < static_cast<int>(sizeof(GP1_NAMES) / sizeof(string)))
                return GP1_NAMES[root->term_idx];
        } else {
            if (root->term_idx >= 0 &&
                root->term_idx < static_cast<int>(sizeof(GP2_NAMES) / sizeof(string)))
                return GP2_NAMES[root->term_idx];
        }
        return "VAR?";
    }

    const string a = treeToString(root->left,  is_gp1);
    const string b = treeToString(root->right, is_gp1);
    switch (root->type) {
        case OP_ADD: return "(" + a + " + " + b + ")";
        case OP_SUB: return "(" + a + " - " + b + ")";
        case OP_MUL: return "(" + a + " * " + b + ")";
        case OP_DIV: return "(" + a + " / " + b + ")";
        case OP_MIN: return "Min(" + a + ", " + b + ")";
        case OP_MAX: return "Max(" + a + ", " + b + ")";
        default:     return "";
    }
}

double GP_Core::requiredMcEnergy(const Global::MC& mc,
                                 const Global::Sensor& s,
                                 const WRSN_Env& env) const {
    const double move_to   = Global::distance(mc.pos, s.pos) * Global::P_MOVE;
    const double move_back = env.sensor_dist_to_base[s.id]   * Global::P_MOVE;
    const double charge    = std::max(0.0, Global::E_MAX - s.energy);
    return move_to + charge + move_back;
}

bool GP_Core::canServeAndReturn(const Global::MC& mc,
                                const Global::Sensor& s,
                                const WRSN_Env& env) const {
    return mc.energy >= requiredMcEnergy(mc, s, env);
}

int GP_Core::countCommNeighbors(const WRSN_Env& env, int sid) const {
    int deg = 0;
    for (const auto& o : env.sensors) {
        if (o.id == sid || o.is_dead) continue;
        if (env.sensor_dist[sid][o.id] <= 2.0 * Global::R_C) ++deg;
    }
    return deg;
}

bool GP_Core::assignSensorToBestMC(WRSN_Env& env,
                                   const Individual& ind, int sid) {
    auto& s = env.sensors[sid];
    if (s.is_dead) return false;

    if (s.assigned_mc_id >= 0 && s.assigned_mc_id < static_cast<int>(env.mcs.size())) {
        eraseFromVector(env.mcs[s.assigned_mc_id].queue, sid);
    }
    s.assigned_mc_id = -1;
    s.in_queue = false;

    double best_score = -1e18;
    int    best_mc    = -1;

    for (auto& mc : env.mcs) {
        if (!canServeAndReturn(mc, s, env)) continue;

        const double dist_sm     = Global::distance(mc.pos, s.pos);
        const double charge_need = std::max(0.0, Global::E_MAX - s.energy);
        const double d_sb        = env.sensor_dist_to_base[s.id];
        const double safety = mc.energy
                            - (dist_sm * Global::P_MOVE)
                            - charge_need
                            - (d_sb * Global::P_MOVE);
        const double safety_ratio = mc.energy / (dist_sm + d_sb + 1e-6);

        double q_min_lifetime = 1e18;
        double q_avg_energy   = 0.0;
        const int q_size = static_cast<int>(mc.queue.size());
        for (int qsid : mc.queue) {
            if (qsid < 0 || qsid >= static_cast<int>(env.sensors.size())) continue;
            const auto& qs = env.sensors[qsid];
            if (qs.is_dead) continue;
            const double lt = env.estimateRemainingLifetime(qsid);
            if (lt < q_min_lifetime) q_min_lifetime = lt;
            q_avg_energy += qs.energy;
        }
        if (q_size > 0) q_avg_energy /= q_size;
        else q_avg_energy = Global::E_MAX;
        if (!std::isfinite(q_min_lifetime)) q_min_lifetime = 1e18;

        vector<double> vars(GP1_NUM_TERMINALS, 0.0);
        vars[T1_SAFETY]             = safety;
        vars[T1_WORKLOAD]           = static_cast<double>(mc.queue.size())
                                    + ((mc.target_sensor_id != -1) ? 1.0 : 0.0);
        vars[T1_ENERGY]             = mc.energy / Global::E_MC_MAX;
        vars[T1_COST]               = charge_need / (dist_sm * Global::P_MOVE + 1.0);
        vars[T1_TRAVEL]             = dist_sm / Global::V_M;
        vars[T1_MAX_RANGE]          = mc.energy / Global::P_MOVE;
        vars[T1_D_DSM]              = dist_sm;
        vars[T1_SAFETY_RATIO]       = safety_ratio;
        vars[T1_QUEUE_MIN_LIFETIME] = std::min(q_min_lifetime, 1e9);
        vars[T1_QUEUE_AVG_ENERGY]   = q_avg_energy / Global::E_MAX;
        vars[T1_QUEUE_SIZE]         = static_cast<double>(q_size);

        const double score = evaluateTree(ind.gp1_root, vars, true);
        if (score > best_score) {
            best_score = score;
            best_mc = mc.id;
        }
    }

    if (best_mc == -1) {
        s.in_queue = false;
        s.assigned_mc_id = -1;
        return false;
    }
    env.mcs[best_mc].queue.push_back(sid);
    s.in_queue = true;
    s.assigned_mc_id = best_mc;
    return true;
}

void GP_Core::rebalanceRequests(WRSN_Env& env, const Individual& ind) {
    vector<std::pair<double, int>> pending;
    pending.reserve(env.sensors.size());
    for (int sid = 0; sid < static_cast<int>(env.sensors.size()); ++sid) {
        const auto& s = env.sensors[sid];
        if (s.is_dead || s.energy > Global::E_REQUEST || s.in_queue) continue;
        double remaining = env.estimateRemainingLifetime(sid);
        if (!std::isfinite(remaining)) remaining = 1e18;
        pending.push_back({remaining, sid});
    }
    std::sort(pending.begin(), pending.end(), [](const auto& a, const auto& b) {
        if (std::abs(a.first - b.first) > 1e-9) return a.first < b.first;
        return a.second < b.second;
    });

    for (const auto& item : pending) {
        const int sid = item.second;
        auto& s = env.sensors[sid];
        if (s.request_time <= 0.0)
            s.request_time = static_cast<double>(env.current_time);
        assignSensorToBestMC(env, ind, sid);
    }
}

void GP_Core::dispatchIdleMCs(WRSN_Env& env, const Individual& ind) {
    const Global::Point base = Global::depotPoint();

    for (auto& mc : env.mcs) {
        if (!mc.is_idle) continue;

        if (mc.energy < Global::MC_RETURN_THRESHOLD &&
            Global::distance(mc.pos, base) > 1e-6) {
            mc.is_idle = false;
            mc.is_returning_to_base = true;
            mc.target_sensor_id = -1;
            continue;
        }

        vector<int> candidates;
        if (!mc.queue.empty()) {
            for (int sid : mc.queue) {
                if (sid < 0 || sid >= static_cast<int>(env.sensors.size())) continue;
                if (!env.sensors[sid].is_dead) candidates.push_back(sid);
            }
        } else {
            // Queue rong thi xem xet cac sensor dang duoi nguong E_REQUEST
            for (int sid = 0; sid < static_cast<int>(env.sensors.size()); ++sid) {
                const auto& s = env.sensors[sid];
                if (s.is_dead) continue;
                if (s.energy < Global::E_REQUEST) candidates.push_back(sid);
            }
        }

        if (candidates.empty()) {
            if (Global::distance(mc.pos, base) > 1e-6 &&
                mc.energy < Global::E_MC_MAX) {
                mc.is_idle = false;
                mc.is_returning_to_base = true;
                mc.target_sensor_id = -1;
            }
            continue;
        }

        const int queue_size = static_cast<int>(mc.queue.size());
        vector<double> sid_lifetime(candidates.size(), 0.0);
        vector<double> sid_charge_time(candidates.size(), 0.0);
        double min_queue_lifetime = std::numeric_limits<double>::infinity();

        if (!mc.queue.empty()) {
            for (int qsid : mc.queue) {
                if (qsid < 0 || qsid >= static_cast<int>(env.sensors.size())) continue;
                if (env.sensors[qsid].is_dead) continue;
                const double lt = env.estimateRemainingLifetime(qsid);
                if (lt < min_queue_lifetime) min_queue_lifetime = lt;
            }
        }
        if (!std::isfinite(min_queue_lifetime)) min_queue_lifetime = 1e6;

        for (size_t ci = 0; ci < candidates.size(); ++ci) {
            const int sid = candidates[ci];
            const auto& s = env.sensors[sid];
            sid_lifetime[ci] = env.estimateRemainingLifetime(sid);
            const double travel = Global::distance(mc.pos, s.pos) / Global::V_M;
            const double arrival_e = std::max(0.0, s.energy - env.expectedConsumptionRate(sid) * travel);
            const double charge_amount = std::max(0.0, Global::E_MAX - arrival_e);
            sid_charge_time[ci] = travel + charge_amount / Global::R_CHARGE;
        }

        double best_score = -1e18;
        int    chosen     = -1;
        for (size_t ci = 0; ci < candidates.size(); ++ci) {
            const int sid = candidates[ci];
            auto& s = env.sensors[sid];
            if (!canServeAndReturn(mc, s, env)) continue;

            int lookahead_fails = 0;
            const double my_charge_time = sid_charge_time[ci];
            const Global::Point my_pos_after = s.pos;
            for (size_t cj = 0; cj < candidates.size(); ++cj) {
                if (cj == ci) continue;
                const int other_sid = candidates[cj];
                const auto& other_s = env.sensors[other_sid];
                if (other_s.is_dead) continue;
                const double travel_to_other =
                    Global::distance(my_pos_after, other_s.pos) / Global::V_M;
                if (sid_lifetime[cj] < my_charge_time + travel_to_other)
                    ++lookahead_fails;
            }

            const double lifetime = sid_lifetime[ci];
            const double urgency = 1.0 / (1.0 + std::min(lifetime, 1e6));
            const double energy_deficit = (Global::E_MAX - s.energy) / Global::E_MAX;

            vector<double> vars(GP2_NUM_TERMINALS, 0.0);
            vars[T2_REMAIN]          = lifetime;
            vars[T2_WAIT]            = (s.request_time > 0.0)
                                     ? (env.current_time - s.request_time) : 0.0;
            vars[T2_COST]            = (Global::E_MAX - s.energy)
                                     / (Global::distance(mc.pos, s.pos) * Global::P_MOVE + 1.0);
            vars[T2_NEIGHBOR_RC]     = static_cast<double>(countCommNeighbors(env, sid));
            vars[T2_DA]              = Global::distance(mc.pos, s.pos);
            vars[T2_RELAY_SUBTREE]   = env.relay_bits[sid] / Global::PACKAGE_SIZE;
            vars[T2_BATTERY]         = s.energy / Global::E_MAX;
            vars[T2_DIST_DEPOT]      = env.sensor_dist_to_base[sid];
            vars[T2_URGENCY]         = urgency;
            vars[T2_ENERGY_DEFICIT]  = energy_deficit;
            vars[T2_LOOKAHEAD_FAILS] = static_cast<double>(lookahead_fails);
            vars[T2_SLACK]           = min_queue_lifetime;
            vars[T2_QUEUE_SIZE]      = static_cast<double>(queue_size);
            vars[T2_CHARGE_TIME]     = my_charge_time;

            const double score = evaluateTree(ind.gp2_root, vars, false);
            if (score > best_score) {
                best_score = score;
                chosen = sid;
            }
        }

        if (chosen == -1) continue;

        bool chosen_from_queue = false;
        for (int qsid : mc.queue) {
            if (qsid == chosen) { chosen_from_queue = true; break; }
        }
        if (chosen_from_queue) eraseFromVector(mc.queue, chosen);

        env.sensors[chosen].in_queue = true;
        env.sensors[chosen].assigned_mc_id = mc.id;
        mc.target_sensor_id = chosen;
        mc.is_idle = false;
        mc.is_returning_to_base = false;
    }
}

void GP_Core::runWithGP(WRSN_Env& env, const Individual& ind, int t_end) {
    while (env.current_time < t_end) {
        rebalanceRequests(env, ind);
        INMA_Policy::setEnableProactivePick(enable_proactive_pick);
        if (use_inma_dispatch) {
            for (auto& mc : env.mcs) INMA_Policy::dispatch(env, mc);
        } else {
            dispatchIdleMCs(env, ind);
        }
        env.step(Global::TIME_STEP);
    }
}

double GP_Core::evaluateOnWindow(const Individual& ind,
                                 const WRSN_Env& snapshot, int t_end,
                                 int* out_dead_count) {
    if (snapshot.initial_sensors.empty()) {
        if (out_dead_count)
            *out_dead_count = static_cast<int>(snapshot.sensors.size());
        return static_cast<double>(snapshot.sensors.size()) + 1.0;
    }

    // Replay warmup de dung lai trang thai tai snapshot.current_time
    WRSN_Env env(snapshot.initial_sensors);
    env.enableMCLogging(nullptr, 0);
    while (env.current_time < snapshot.current_time) {
        BaselinePolicy::stepOnce(env);
    }
    const int dead_at_start = env.dead_sensor_count;
    env.resetMinEnergyTracking();

    runWithGP(env, ind, t_end);

    const int n_total = static_cast<int>(env.sensors.size());
    const int new_dead = env.dead_sensor_count - dead_at_start;
    const double dead_norm = (n_total > 0)
        ? static_cast<double>(new_dead) / static_cast<double>(n_total)
        : 0.0;

    double min_e_seen = Global::E_MAX;
    for (size_t i = 0; i < env.sensors.size(); ++i) {
        if (env.min_energy_seen[i] < min_e_seen)
            min_e_seen = env.min_energy_seen[i];
    }
    const double min_energy_norm = std::min(1.0, std::max(0.0, min_e_seen / Global::E_MAX));

    double total_e = 0.0;
    int alive_count = 0;
    for (const auto& s : env.sensors) {
        if (!s.is_dead) { total_e += s.energy; ++alive_count; }
    }
    const double max_total_e = static_cast<double>(n_total) * Global::E_MAX;
    const double mean_energy_norm = (max_total_e > 0.0)
        ? std::min(1.0, std::max(0.0, total_e / max_total_e))
        : 0.0;
    const double energy_norm = 0.7 * min_energy_norm + 0.3 * mean_energy_norm;

    double fnd_penalty_norm = 0.0;
    if (env.fnd_time >= 0) {
        const double window_len = static_cast<double>(t_end - snapshot.current_time);
        if (window_len > 0.0) {
            const double fnd_offset = env.fnd_time - snapshot.current_time;
            const double t_frac = std::min(1.0, std::max(0.0, fnd_offset / window_len));
            fnd_penalty_norm = 1.0 - t_frac;
        } else {
            fnd_penalty_norm = 1.0;
        }
    }

    const double alive_ratio = (n_total > 0)
        ? static_cast<double>(alive_count) / static_cast<double>(n_total)
        : 1.0;
    double alive_zone_penalty = 0.0;
    if (alive_ratio < 0.95 && alive_ratio > 0.50) {
        alive_zone_penalty = (0.95 - alive_ratio) * 4.0;
    }

    if (out_dead_count) *out_dead_count = new_dead;

    return fit_cfg.w_dead   * dead_norm
         + fit_cfg.w_energy * (1.0 - energy_norm)
         + fit_cfg.w_fnd    * fnd_penalty_norm
         + fit_cfg.w_alive  * alive_zone_penalty;
}

void GP_Core::evaluatePopulationOnSnapshot(const WRSN_Env& snapshot, int t_end) {
    for (int i = 0; i < pop_size; ++i) {
        population[i].fitness = evaluateOnWindow(population[i], snapshot, t_end,
                                                 &population[i].dead_count);
    }
}

int GP_Core::tournamentSelection() {
    int    best_idx = -1;
    double best_fit = 1e18;
    std::uniform_int_distribution<int> rand_pop(0, pop_size - 1);
    for (int i = 0; i < TOURNAMENT_SIZE; ++i) {
        const int idx = rand_pop(rng);
        if (population[idx].fitness < best_fit) {
            best_fit = population[idx].fitness;
            best_idx = idx;
        }
    }
    return best_idx;
}

void GP_Core::subtreeCrossover() {
    vector<Individual> new_pop;

    vector<int> idx_sorted(pop_size);
    for (int i = 0; i < pop_size; ++i) idx_sorted[i] = i;
    std::sort(idx_sorted.begin(), idx_sorted.end(), [this](int a, int b) {
        return population[a].fitness < population[b].fitness;
    });
    for (int k = 0; k < ELITE_COUNT && k < pop_size; ++k) {
        const int src = idx_sorted[k];
        Individual elite;
        elite.gp1_root   = cloneTree(population[src].gp1_root);
        elite.gp2_root   = cloneTree(population[src].gp2_root);
        elite.fitness    = population[src].fitness;
        elite.dead_count = population[src].dead_count;
        new_pop.push_back(elite);
    }

    while (static_cast<int>(new_pop.size()) < pop_size) {
        const int p1 = tournamentSelection();
        const int p2 = tournamentSelection();

        Individual c1, c2;
        c1.gp1_root = cloneTree(population[p1].gp1_root);
        c1.gp2_root = cloneTree(population[p1].gp2_root);
        c2.gp1_root = cloneTree(population[p2].gp1_root);
        c2.gp2_root = cloneTree(population[p2].gp2_root);

        if (rand_double(rng) < cross_rate) {
            vector<Node**> n1, n2;
            collectNodes(c1.gp1_root, n1);
            collectNodes(c2.gp1_root, n2);
            if (!n1.empty() && !n2.empty()) {
                const int r1 = std::uniform_int_distribution<int>(0, static_cast<int>(n1.size()) - 1)(rng);
                const int r2 = std::uniform_int_distribution<int>(0, static_cast<int>(n2.size()) - 1)(rng);
                std::swap(*n1[r1], *n2[r2]);
                if (getTreeDepth(c1.gp1_root) > MAX_TREE_DEPTH ||
                    getTreeDepth(c2.gp1_root) > MAX_TREE_DEPTH)
                    std::swap(*n1[r1], *n2[r2]);
            }
        }
        if (rand_double(rng) < cross_rate) {
            vector<Node**> n1, n2;
            collectNodes(c1.gp2_root, n1);
            collectNodes(c2.gp2_root, n2);
            if (!n1.empty() && !n2.empty()) {
                const int r1 = std::uniform_int_distribution<int>(0, static_cast<int>(n1.size()) - 1)(rng);
                const int r2 = std::uniform_int_distribution<int>(0, static_cast<int>(n2.size()) - 1)(rng);
                std::swap(*n1[r1], *n2[r2]);
                if (getTreeDepth(c1.gp2_root) > MAX_TREE_DEPTH ||
                    getTreeDepth(c2.gp2_root) > MAX_TREE_DEPTH)
                    std::swap(*n1[r1], *n2[r2]);
            }
        }

        new_pop.push_back(c1);
        if (static_cast<int>(new_pop.size()) < pop_size) {
            new_pop.push_back(c2);
        } else {
            deleteTree(c2.gp1_root);
            deleteTree(c2.gp2_root);
        }
    }

    for (auto& ind : population) {
        deleteTree(ind.gp1_root);
        deleteTree(ind.gp2_root);
    }
    population = new_pop;
}

void GP_Core::subtreeMutation() {
    for (int i = 1; i < pop_size; ++i) {
        if (rand_double(rng) < mut_rate) {
            vector<Node**> ns;
            collectNodes(population[i].gp1_root, ns);
            if (!ns.empty()) {
                const int r = std::uniform_int_distribution<int>(0, static_cast<int>(ns.size()) - 1)(rng);
                Node* old = *ns[r];
                *ns[r] = generateTree(1, true);
                if (getTreeDepth(population[i].gp1_root) > MAX_TREE_DEPTH) {
                    deleteTree(*ns[r]);
                    *ns[r] = old;
                } else {
                    deleteTree(old);
                }
            }
        }
        if (rand_double(rng) < mut_rate) {
            vector<Node**> ns;
            collectNodes(population[i].gp2_root, ns);
            if (!ns.empty()) {
                const int r = std::uniform_int_distribution<int>(0, static_cast<int>(ns.size()) - 1)(rng);
                Node* old = *ns[r];
                *ns[r] = generateTree(1, false);
                if (getTreeDepth(population[i].gp2_root) > MAX_TREE_DEPTH) {
                    deleteTree(*ns[r]);
                    *ns[r] = old;
                } else {
                    deleteTree(old);
                }
            }
        }
    }
}

void GP_Core::initializePopulation() {
    population.clear();
    for (int i = 0; i < pop_size; ++i) {
        Individual ind;
        ind.gp1_root = generateTree(1, true);
        ind.gp2_root = generateTree(1, false);
        population.push_back(ind);
    }
}

void GP_Core::trainOnWindow(const WRSN_Env& snapshot, int t_a, int t_b,
                            std::ofstream& csv) {
    (void)t_a;
    std::cout << "Phase 2: GP train [" << snapshot.current_time << " -> " << t_b
              << "s] (max_gen=" << max_gen << ", pop=" << pop_size << ")\n";

    csv << "# Section 1: GP evolution\n";
    csv << "Generation,Best_Fitness,Avg_Fitness,Best_Dead,Avg_Dead,"
           "Best_Depth_GP1,Best_Depth_GP2\n";

    constexpr double FITNESS_EPS = 1e-9;
    int stall_count = 0;
    bool stopped_early = false;

    for (int gen = 1; gen <= max_gen; ++gen) {
        evaluatePopulationOnSnapshot(snapshot, t_b);

        int best_idx = 0;
        for (int i = 1; i < pop_size; ++i) {
            if (population[i].fitness < population[best_idx].fitness)
                best_idx = i;
        }

        if (population[best_idx].fitness < best_individual.fitness - FITNESS_EPS) {
            deleteTree(best_individual.gp1_root);
            deleteTree(best_individual.gp2_root);
            best_individual.gp1_root   = cloneTree(population[best_idx].gp1_root);
            best_individual.gp2_root   = cloneTree(population[best_idx].gp2_root);
            best_individual.fitness    = population[best_idx].fitness;
            best_individual.dead_count = population[best_idx].dead_count;
            stall_count = 0;
        } else {
            ++stall_count;
        }

        double total = 0.0;
        double total_dead = 0.0;
        for (const auto& ind : population) {
            total += ind.fitness;
            total_dead += static_cast<double>(ind.dead_count);
        }
        const double avg = total / pop_size;
        const double avg_dead = total_dead / static_cast<double>(pop_size);
        const int d1 = getTreeDepth(best_individual.gp1_root);
        const int d2 = getTreeDepth(best_individual.gp2_root);

        std::cout << "[Gen " << gen << "/" << max_gen
                  << "] best=" << best_individual.fitness
                  << " avg=" << avg
                  << " best_dead=" << best_individual.dead_count
                  << " avg_dead=" << avg_dead
                  << " stall=" << stall_count << "/" << Global::EARLY_STOP_STALL
                  << " d1=" << d1 << " d2=" << d2 << "\n";
        csv << gen << "," << best_individual.fitness << "," << avg
            << "," << best_individual.dead_count << "," << avg_dead
            << "," << d1 << "," << d2 << "\n";

        if (stall_count >= Global::EARLY_STOP_STALL || gen >= Global::GP_MAX_GEN_HARD) {
            stopped_early = true;
            std::cout << "[STOP] gen=" << gen
                      << " best=" << best_individual.fitness << "\n";
            break;
        }

        if (gen < max_gen) {
            subtreeCrossover();
            subtreeMutation();
            const int immigrant_count = std::max(1, static_cast<int>(pop_size * RANDOM_IMMIGRANT_RATE));
            for (int off = 0; off < immigrant_count; ++off) {
                const int idx = pop_size - 1 - off;
                deleteTree(population[idx].gp1_root);
                deleteTree(population[idx].gp2_root);
                population[idx].gp1_root = generateTree(1, true);
                population[idx].gp2_root = generateTree(1, false);
                population[idx].fitness = 1e18;
                population[idx].dead_count = 0;
            }
        }
    }

    if (!stopped_early) {
        std::cout << "[DONE] Completed " << max_gen << " generations.\n";
    }
    std::cout << "[BEST GP1] " << getBestGP1Formula() << "\n";
    std::cout << "[BEST GP2] " << getBestGP2Formula() << "\n";
}

GP_Core::ApplyResult GP_Core::applyBest(WRSN_Env& env, int t_start, int t_end,
                                        StepCallback step_cb) {
    const int dead_at_start = env.dead_sensor_count;
    const int fnd_at_start  = env.fnd_time;
    env.resetMinEnergyTracking();

    while (env.current_time < t_end) {
        rebalanceRequests(env, best_individual);
        dispatchIdleMCs(env, best_individual);
        env.step(Global::TIME_STEP);
        if (step_cb) step_cb(env);
    }

    double min_e = std::numeric_limits<double>::infinity();
    double sum_e = 0.0;
    int alive = 0;
    for (size_t i = 0; i < env.sensors.size(); ++i) {
        if (env.min_energy_seen[i] < min_e) min_e = env.min_energy_seen[i];
        if (!env.sensors[i].is_dead) { sum_e += env.sensors[i].energy; ++alive; }
    }
    if (!std::isfinite(min_e)) min_e = 0.0;

    ApplyResult r;
    r.dead_in_window = env.dead_sensor_count - dead_at_start;
    r.fnd_offset     = (env.fnd_time != fnd_at_start && env.fnd_time >= 0) ? (env.fnd_time - t_start) : -1;
    r.min_energy_end = min_e;
    r.avg_energy_end = (alive > 0) ? (sum_e / alive) : 0.0;
    return r;
}

GP_Core::ApplyResult GP_Core::applyBestINMA(WRSN_Env& env, int t_start, int t_end,
                                            StepCallback step_cb) {
    const int dead_at_start = env.dead_sensor_count;
    const int fnd_at_start  = env.fnd_time;
    env.resetMinEnergyTracking();
    INMA_Policy::setEnableProactivePick(enable_proactive_pick);

    while (env.current_time < t_end) {
        rebalanceRequests(env, best_individual);
        for (auto& mc : env.mcs) INMA_Policy::dispatch(env, mc);
        env.step(Global::TIME_STEP);
        if (step_cb) step_cb(env);
    }

    double min_e = std::numeric_limits<double>::infinity();
    double sum_e = 0.0;
    int alive = 0;
    for (size_t i = 0; i < env.sensors.size(); ++i) {
        min_e = std::min(min_e, env.min_energy_seen[i]);
        if (!env.sensors[i].is_dead) { sum_e += env.sensors[i].energy; ++alive; }
    }
    if (!std::isfinite(min_e)) min_e = 0.0;

    return {
        env.dead_sensor_count - dead_at_start,
        (env.fnd_time != fnd_at_start && env.fnd_time >= 0) ? (env.fnd_time - t_start) : -1,
        min_e,
        alive ? (sum_e / alive) : 0.0
    };
}

string GP_Core::getBestGP1Formula() const {
    return treeToString(best_individual.gp1_root, true);
}

string GP_Core::getBestGP2Formula() const {
    return treeToString(best_individual.gp2_root, false);
}
