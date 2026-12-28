#pragma once

#include <array>
#include <string>
#include <vector>

#include "rl_controllers/PolicyStateBase.h"

namespace legged {

/** X2-Walk-v0 (spec v1.3.0) 23-DoF omnidirectional + hand-guided walking policy:
 *  - 23 policy-controlled joints: leg(12) + waist(3) + shoulder/elbow(8),
 *    policy_to_mujoco_idx = [0..18, 22..25]
 *  - 8 passive pure-damping joints (6 wrist + 2 head):
 *    passive_mujoco_idx = [19, 20, 21, 26, 27, 28, 29, 30], Kp = 0.0, Kd = 1.5
 *  - Observation: 390 = 78 * 5 (term_major, oldest_first), EmpiricalNormalization fused in ONNX
 *  - Action: 23 unclipped joint targets: q_target = default_pos + action_scale * action
 */
class WalkState final : public PolicyStateBase {
 public:
  static constexpr int kFrameDim = 78;
  static constexpr int kHistorySize = 5;
  static constexpr int kInputSize = kFrameDim * kHistorySize;  // 390

  WalkState();

  std::string policyName() const override { return "Walk"; }
  std::string cfgPrefix() const override { return "WalkCfg"; }
  int inputSize() const override { return kInputSize; }

 protected:
  void resetPolicyState() override;
  void buildAndFlattenObservation(
      const Proprioception& propri,
      const Command& raw_command,
      const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles,
      std::vector<float>& obs_flat) override;

 private:
  // Term-major oldest-first history buffers (index 0 oldest, index 4 latest)
  std::array<std::array<float, 3>, kHistorySize> hist_ang_vel_{};
  std::array<std::array<float, 3>, kHistorySize> hist_gravity_{};
  std::array<std::array<float, 3>, kHistorySize> hist_cmd_{};
  std::array<std::array<float, kActionSize>, kHistorySize> hist_q_rel_{};
  std::array<std::array<float, kActionSize>, kHistorySize> hist_qd_rel_{};
  std::array<std::array<float, kActionSize>, kHistorySize> hist_last_act_{};
};

}  // namespace legged
