#include "rl_controllers/X2Controller.h"

#include <memory>

#include <pluginlib/class_list_macros.hpp>

#include "rl_controllers/DreamWaqState.h"
#include "rl_controllers/DuetState.h"
#include "rl_controllers/WalkState.h"

namespace legged {

bool X2Controller::configurePolicies() {
  if (!registerPolicy("/walk_mode", /*joy_button=*/2, std::make_unique<WalkState>())) {
    return false;
  }
  if (!registerPolicy("/dreamwaq_mode", /*joy_button=*/0, std::make_unique<DreamWaqState>())) {
    return false;
  }
  if (!registerPolicy("/duet_mode", /*joy_button=*/1, std::make_unique<DuetState>())) {
    return false;
  }
  return true;
}

}  // namespace legged

PLUGINLIB_EXPORT_CLASS(legged::X2Controller, controller_interface::ControllerInterface)
