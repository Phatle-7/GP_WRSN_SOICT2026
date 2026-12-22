#ifndef BASELINE_POLICY_H
#define BASELINE_POLICY_H

#include "WRSN_Env.h"

// H0: highest remaining MC energy + nearest sensor in queue
namespace BaselinePolicy {
    void rebalanceRequests(WRSN_Env& env);
    void dispatchIdleMCs(WRSN_Env& env);
    void stepOnce(WRSN_Env& env);
}

#endif
