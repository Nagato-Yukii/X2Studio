#pragma once

#include <memory>

#include "rl_controllers/RLControllerBase.h"
#include "rl_controllers/WalkState.h"

namespace legged {

/** Modular X2Studio ros2_control controller plugin.
 *  Owns task-specific policy states (starting with WalkState) on top of the shared FSM.
 */
class X2Controller : public RLControllerBase {
 public:
  X2Controller() = default;

 protected:
  bool configurePolicies() override;
  void onEnterWalk(bool hot_switch) override;
  void handleWalkMode() override;

 private:
  std::unique_ptr<WalkState> walk_state_;
};

}  // namespace legged
