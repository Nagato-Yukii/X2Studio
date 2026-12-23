#include "rl_controllers/X2Controller.h"

#include <pluginlib/class_list_macros.hpp>

namespace legged {

bool X2Controller::configurePolicies() {
  walk_state_ = std::make_unique<WalkState>();
  return walk_state_->configure(get_node());
}

void X2Controller::onEnterWalk(bool hot_switch) {
  if (walk_state_) {
    walk_state_->onEnter(get_node()->now(), hot_switch);
  }
}

void X2Controller::handleWalkMode() {
  if (!walk_state_ || !walk_state_->enabled()) {
    RCLCPP_ERROR_STREAM(get_node()->get_logger(), "[X2Controller] WalkState unavailable; returning to STAND.");
    mode_ = Mode::STAND;
    return;
  }
  walk_state_->step(get_node()->now(), propri_, rawCommand_, hybridJointHandles_);
}

}  // namespace legged

PLUGINLIB_EXPORT_CLASS(legged::X2Controller, controller_interface::ControllerInterface)
