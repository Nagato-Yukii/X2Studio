#pragma once

#include <string>
#include <vector>

#include "rl_controllers/DreamWaqObsBuilder.h"
#include "rl_controllers/PolicyStateBase.h"

namespace legged {

/** DreamWaQ (X2-DreamWaQ-v0, model_19999) blind rough-terrain & stair locomotion policy:
 *  - 23 active policy joints + 8 passive pure-damping joints (Kp = 0.0, Kd = 1.5)
 *  - Observation: 410 = 82 * 5 (step_major, oldest_first), clipped to [-100, 100],
 *    including 4-dim gait_phase clock (period 0.8 s, dt 0.02 s) and unity vel scales
 *  - Action: 23 unclipped joint targets: q_target = default_pos + action_scale * action
 *  - Conservative deploy clamps: vx in [-0.5, 0.8] m/s, vy in [-0.35, 0.35] m/s, wz in [-1.0, 1.0] rad/s
 */
class DreamWaqState final : public PolicyStateBase {
 public:
  static constexpr int kFrameDim = DreamWaqObsBuilder::kFrameDim;        // 82
  static constexpr int kHistorySize = DreamWaqObsBuilder::kHistorySize;  // 5
  static constexpr int kInputSize = DreamWaqObsBuilder::kInputSize;      // 410

  DreamWaqState();

  std::string policyName() const override { return "DreamWaQ"; }
  std::string cfgPrefix() const override { return "DreamWaQCfg"; }
  int inputSize() const override { return kInputSize; }

 protected:
  bool loadPolicySpecificCfg(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node) override;
  void resetPolicyState() override;
  void buildAndFlattenObservation(
      const Proprioception& propri,
      const Command& raw_command,
      const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles,
      std::vector<float>& obs_flat) override;

 private:
  double control_dt_s_{0.02};
  double gait_period_s_{0.8};
  float obs_clip_{100.0F};
  DreamWaqObsBuilder obs_builder_;
};

}  // namespace legged
