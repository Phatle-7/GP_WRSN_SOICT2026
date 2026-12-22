#ifndef INMA_POLICY_H
#define INMA_POLICY_H

#include "WRSN_Env.h"

// Multi-MC extension of INMA charging-order selection
namespace INMA_Policy {
    void setEnableProactivePick(bool v);
    bool getEnableProactivePick();
    void dispatch(WRSN_Env& env, Global::MC& mc);
}

#endif
