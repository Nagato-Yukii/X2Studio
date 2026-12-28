#include "rl_controllers/WalkState.h"

namespace legged {

WalkState::WalkState() {
  ang_vel_scale_ = 0.2F;
  dof_vel_scale_ = 0.05F;
  cmd_vx_min_ = -0.8F;
  cmd_vx_max_ = 1.0F;
  cmd_vy_max_ = 0.30F;
  cmd_wz_max_ = 1.0F;
  cmd_deadzone_ = 0.05F;
  resetPolicyState();
}

void WalkState::resetPolicyState() {
  for (auto& f : hist_ang_vel_) f.fill(0.0F);
  for (auto& f : hist_gravity_) f = {0.0F, 0.0F, -1.0F};
  for (auto& f : hist_cmd_) f.fill(0.0F);
  for (auto& f : hist_q_rel_) f.fill(0.0F);
  for (auto& f : hist_qd_rel_) f.fill(0.0F);
  for (auto& f : hist_last_act_) f.fill(0.0F);
}

void WalkState::buildAndFlattenObservation(
    const Proprioception& propri,
    const Command& raw_command,
    const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles,
    std::vector<float>& obs_flat) {
  const std::array<float, 3> cur_cmd = computeClampedCommand(raw_command);
  const std::array<float, 3> cur_ang_vel{
      sanitizeFinite(static_cast<float>(propri.baseAngVel(0)) * ang_vel_scale_, 0.0F),
      sanitizeFinite(static_cast<float>(propri.baseAngVel(1)) * ang_vel_scale_, 0.0F),
      sanitizeFinite(static_cast<float>(propri.baseAngVel(2)) * ang_vel_scale_, 0.0F)};
  const std::array<float, 3> cur_gravity{
      sanitizeFinite(static_cast<float>(propri.projectedGravity(0)), 0.0F),
      sanitizeFinite(static_cast<float>(propri.projectedGravity(1)), 0.0F),
      sanitizeFinite(static_cast<float>(propri.projectedGravity(2)), -1.0F)};

  std::array<float, kActionSize> cur_q_rel{};
  std::array<float, kActionSize> cur_qd_rel{};
  std::array<float, kActionSize> cur_last_act{};
  for (int i = 0; i < kActionSize; ++i) {
    const int mj_idx = policy_to_mujoco_idx_[i];
    const float q = joint_handles[mj_idx]
                        ? sanitizeFinite(static_cast<float>(joint_handles[mj_idx]->getPosCurr()), default_pos_[i])
                        : default_pos_[i];
    const float qd = joint_handles[mj_idx]
                         ? sanitizeFinite(static_cast<float>(joint_handles[mj_idx]->getVelCurr()), 0.0F)
                         : 0.0F;
    cur_q_rel[i] = q - default_pos_[i];
    cur_qd_rel[i] = qd * dof_vel_scale_;
    cur_last_act[i] = first_obs_ ? 0.0F : sanitizeFinite(last_action_[i], 0.0F);
  }

  if (first_obs_) {
    for (int h = 0; h < kHistorySize; ++h) {
      hist_ang_vel_[h] = cur_ang_vel;
      hist_gravity_[h] = cur_gravity;
      hist_cmd_[h] = cur_cmd;
      hist_q_rel_[h] = cur_q_rel;
      hist_qd_rel_[h] = cur_qd_rel;
      hist_last_act_[h] = cur_last_act;
    }
    first_obs_ = false;
  } else {
    for (int h = 0; h < kHistorySize - 1; ++h) {
      hist_ang_vel_[h] = hist_ang_vel_[h + 1];
      hist_gravity_[h] = hist_gravity_[h + 1];
      hist_cmd_[h] = hist_cmd_[h + 1];
      hist_q_rel_[h] = hist_q_rel_[h + 1];
      hist_qd_rel_[h] = hist_qd_rel_[h + 1];
      hist_last_act_[h] = hist_last_act_[h + 1];
    }
    hist_ang_vel_[kHistorySize - 1] = cur_ang_vel;
    hist_gravity_[kHistorySize - 1] = cur_gravity;
    hist_cmd_[kHistorySize - 1] = cur_cmd;
    hist_q_rel_[kHistorySize - 1] = cur_q_rel;
    hist_qd_rel_[kHistorySize - 1] = cur_qd_rel;
    hist_last_act_[kHistorySize - 1] = cur_last_act;
  }

  // Flatten term-major [0:15, 15:30, 30:45, 45:160, 160:275, 275:390]
  std::size_t offset = 0;
  for (int h = 0; h < kHistorySize; ++h)
    for (int j = 0; j < 3; ++j) obs_flat[offset++] = hist_ang_vel_[h][j];
  for (int h = 0; h < kHistorySize; ++h)
    for (int j = 0; j < 3; ++j) obs_flat[offset++] = hist_gravity_[h][j];
  for (int h = 0; h < kHistorySize; ++h)
    for (int j = 0; j < 3; ++j) obs_flat[offset++] = hist_cmd_[h][j];
  for (int h = 0; h < kHistorySize; ++h)
    for (int j = 0; j < kActionSize; ++j) obs_flat[offset++] = hist_q_rel_[h][j];
  for (int h = 0; h < kHistorySize; ++h)
    for (int j = 0; j < kActionSize; ++j) obs_flat[offset++] = hist_qd_rel_[h][j];
  for (int h = 0; h < kHistorySize; ++h)
    for (int j = 0; j < kActionSize; ++j) obs_flat[offset++] = hist_last_act_[h][j];
}

}  // namespace legged
