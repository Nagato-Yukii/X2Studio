#include "rl_controllers/DreamWaqState.h"

#include <cmath>
#include <limits>

namespace legged {

DreamWaqState::DreamWaqState() {
  ang_vel_scale_ = 1.0F;
  dof_vel_scale_ = 1.0F;
  cmd_vx_min_ = -0.5F;
  cmd_vx_max_ = 0.8F;
  cmd_vy_max_ = 0.35F;
  cmd_wz_max_ = 1.0F;
  cmd_deadzone_ = 0.05F;
}

bool DreamWaqState::loadPolicySpecificCfg(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node) {
  const std::string p = cfgPrefix() + ".";
  declareIfMissing<double>(node, p + "control_dt_s", control_dt_s_);
  declareIfMissing<double>(node, p + "gait_period_s", gait_period_s_);
  declareIfMissing<double>(node, p + "obs_clip", static_cast<double>(obs_clip_));

  double tmp = 0.0;
  if (node->get_parameter(p + "control_dt_s", tmp)) control_dt_s_ = tmp;
  if (node->get_parameter(p + "gait_period_s", tmp)) gait_period_s_ = tmp;
  if (node->get_parameter(p + "obs_clip", tmp)) obs_clip_ = static_cast<float>(tmp);

  if (!std::isfinite(control_dt_s_) || !std::isfinite(gait_period_s_) || !std::isfinite(obs_clip_) ||
      control_dt_s_ <= 0.0 || gait_period_s_ <= 0.0 || obs_clip_ < 0.0F) {
    RCLCPP_ERROR_STREAM(node->get_logger(),
                        "[" << policyName() << "] Invalid DreamWaQ timing/clip parameters (control_dt_s="
                            << control_dt_s_ << ", gait_period_s=" << gait_period_s_ << ", obs_clip=" << obs_clip_
                            << ").");
    return false;
  }

  DreamWaqObsBuilder::Config cfg;
  cfg.policy_to_mujoco_idx = policy_to_mujoco_idx_;
  cfg.default_pos = default_pos_;
  cfg.ang_vel_scale = ang_vel_scale_;
  cfg.dof_vel_scale = dof_vel_scale_;
  cfg.obs_clip = obs_clip_;
  cfg.control_dt_s = control_dt_s_;
  cfg.gait_period_s = gait_period_s_;
  obs_builder_.configure(cfg);
  return true;
}

void DreamWaqState::resetPolicyState() {
  obs_builder_.reset();
}

void DreamWaqState::buildAndFlattenObservation(
    const Proprioception& propri,
    const Command& raw_command,
    const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles,
    std::vector<float>& obs_flat) {
  const std::array<float, 3> ang_vel{static_cast<float>(propri.baseAngVel(0)),
                                     static_cast<float>(propri.baseAngVel(1)),
                                     static_cast<float>(propri.baseAngVel(2))};
  const std::array<float, 3> gravity{static_cast<float>(propri.projectedGravity(0)),
                                     static_cast<float>(propri.projectedGravity(1)),
                                     static_cast<float>(propri.projectedGravity(2))};
  const std::array<float, 3> cmd = computeClampedCommand(raw_command);

  std::array<float, kNumRobotJoints> q_mj{};
  std::array<float, kNumRobotJoints> qd_mj{};
  q_mj.fill(std::numeric_limits<float>::quiet_NaN());
  for (int j = 0; j < kNumRobotJoints; ++j) {
    if (joint_handles[j]) {
      q_mj[j] = static_cast<float>(joint_handles[j]->getPosCurr());
      qd_mj[j] = static_cast<float>(joint_handles[j]->getVelCurr());
    }
  }

  obs_builder_.buildStep(ang_vel, gravity, cmd, q_mj, qd_mj, last_action_, obs_flat.data());
  first_obs_ = false;
}

}  // namespace legged
