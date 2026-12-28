#pragma once

#include "rl_controllers/RLControllerBase.h"

namespace legged {

/** Modular X2Studio ros2_control controller plugin.
 *  Registers task-specific policy states (Walk, DreamWaQ, ...) on top of the shared FSM.
 */
class X2Controller : public RLControllerBase {
 public:
  X2Controller() = default;

 protected:
  bool configurePolicies() override;
};

}  // namespace legged
