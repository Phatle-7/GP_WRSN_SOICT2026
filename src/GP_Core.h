#ifndef GP_CORE_H
#define GP_CORE_H

#include "WRSN_Env.h"
#include <fstream>
#include <functional>
#include <string>
#include <vector>

enum NodeType { OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_MIN, OP_MAX, TERMINAL };

// GP1: assign a charging request to a feasible MC (11 features + 1 const)
enum TerminalGP1 {
    T1_SAFETY = 0,
    T1_WORKLOAD,
    T1_ENERGY,
    T1_COST,
    T1_TRAVEL,
    T1_MAX_RANGE,
    T1_D_DSM,
    T1_SAFETY_RATIO,
    T1_QUEUE_MIN_LIFETIME,
    T1_QUEUE_AVG_ENERGY,
    T1_QUEUE_SIZE,
    T1_CONST
};
constexpr int GP1_NUM_TERMINALS = 12;
constexpr int GP1_CONST_IDX     = 11;

// GP2: select next sensor from MC queue (14 features + 1 const)
enum TerminalGP2 {
    T2_REMAIN = 0,
    T2_WAIT,
    T2_COST,
    T2_NEIGHBOR_RC,
    T2_DA,
    T2_RELAY_SUBTREE,
    T2_BATTERY,
    T2_DIST_DEPOT,
    T2_URGENCY,
    T2_ENERGY_DEFICIT,
    T2_LOOKAHEAD_FAILS,
    T2_SLACK,
    T2_QUEUE_SIZE,
    T2_CHARGE_TIME,
    T2_CONST
};
constexpr int GP2_NUM_TERMINALS = 15;
constexpr int GP2_CONST_IDX     = 14;

struct Node {
    NodeType type;
    int      term_idx;
    double   value;
    Node*    left;
    Node*    right;
    explicit Node(NodeType t)
        : type(t), term_idx(-1), value(0.0), left(nullptr), right(nullptr) {}
};

struct Individual {
    Node*  gp1_root;
    Node*  gp2_root;
    double fitness;
    int    dead_count;
    Individual()
        : gp1_root(nullptr), gp2_root(nullptr), fitness(1e18), dead_count(0) {}
};

struct FitnessConfig {
    double w_dead   = 100.0;
    double w_energy = 5.0;
    double w_fnd    = 20.0;
    double w_alive  = 20.0;
};

class GP_Core {
private:
    int pop_size;
    int max_gen;
    int max_depth;
    double cross_rate;
    double mut_rate;
    FitnessConfig fit_cfg;
    bool use_inma_dispatch = false;
    bool enable_proactive_pick = false;

    std::vector<Individual> population;
    Individual best_individual;

    Node* cloneTree(Node* root);
    void  deleteTree(Node* root);
    Node* generateTree(int depth, bool is_gp1);
    double evaluateTree(Node* root, const std::vector<double>& vars,
                        bool is_gp1) const;
    double evaluateTreeImpl(Node* root, const std::vector<double>& vars,
                            bool is_gp1, int depth, int depth_limit) const;
    std::string treeToString(Node* root, bool is_gp1) const;

    double evaluateOnWindow(const Individual& ind,
                            const WRSN_Env& snapshot, int t_end,
                            int* out_dead_count = nullptr);
    void   runWithGP(WRSN_Env& env, const Individual& ind, int t_end);
    void   rebalanceRequests(WRSN_Env& env, const Individual& ind);
    void   dispatchIdleMCs(WRSN_Env& env, const Individual& ind);
    bool   assignSensorToBestMC(WRSN_Env& env, const Individual& ind, int sid);

    bool   canServeAndReturn(const Global::MC& mc, const Global::Sensor& s,
                             const WRSN_Env& env) const;
    double requiredMcEnergy(const Global::MC& mc, const Global::Sensor& s,
                            const WRSN_Env& env) const;
    int    countCommNeighbors(const WRSN_Env& env, int sid) const;

    void  evaluatePopulationOnSnapshot(const WRSN_Env& snapshot, int t_end);
    int   tournamentSelection();
    void  subtreeCrossover();
    void  subtreeMutation();

public:
    explicit GP_Core(int p_size = 120, int m_gen = 80, int m_depth = 10);
    ~GP_Core();

    void initializePopulation();
    void trainOnWindow(const WRSN_Env& snapshot, int t_a, int t_b,
                       std::ofstream& csv);

    struct ApplyResult {
        int    dead_in_window;
        int    fnd_offset;
        double min_energy_end;
        double avg_energy_end;
    };

    using StepCallback = std::function<void(WRSN_Env&)>;
    ApplyResult applyBest(WRSN_Env& env, int t_start, int t_end,
                          StepCallback step_cb = nullptr);
    ApplyResult applyBestINMA(WRSN_Env& env, int t_start, int t_end,
                              StepCallback step_cb = nullptr);

    std::string getBestGP1Formula() const;
    std::string getBestGP2Formula() const;
    double      getBestFitness()    const { return best_individual.fitness; }

    void setUseINMADispatchForTraining(bool v) { use_inma_dispatch = v; }
    bool getUseINMADispatchForTraining() const  { return use_inma_dispatch; }

    void setEnableProactivePick(bool v) { enable_proactive_pick = v; }
    bool getEnableProactivePick() const  { return enable_proactive_pick; }

    static void setSeed(unsigned int seed);
};

#endif
