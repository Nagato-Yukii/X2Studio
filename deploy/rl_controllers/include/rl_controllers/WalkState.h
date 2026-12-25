#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "rl_controllers/RLControllerBase.h"

namespace legged {

/** X2-Walk-v0 (spec v1.3.0) 23-DoF omnidirectional + hand-guided walking policy:
 *  - 23 policy-controlled joints: leg(12) + waist(3) + shoulder/elbow(8),
 *    policy_to_mujoco_idx = [0..18, 22..25]
 *  - 8 passive pure-damping joints (6 wrist + 2 head):
 *    passive_mujoco_idx = [19, 20, 21, 26, 27, 28, 29, 30], Kp = 0.0, Kd = 1.5
 *  - Observation: 390 = 78 * 5 (term_major, oldest_first), EmpiricalNormalization fused in ONNX
 *  - Action: 23 unclipped joint targets: q_target = default_pos + action_scale * action
 */
class WalkState {
 public:
  static constexpr int kNumRobotJoints = 31;
  static constexpr int kActionSize = 23;
  static constexpr int kPassiveSize = 8;
  static constexpr int kFrameDim = 78;
  static constexpr int kHistorySize = 5;
  static constexpr int kInputSize = kFrameDim * kHistorySize;  // 390

  WalkState();

  bool configure(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node);
  void onEnter(const rclcpp::Time& now, bool hot_switch = false);
  void step(const rclcpp::Time& now,
            const Proprioception& propri,
            const Command& raw_command,
            const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles);

  bool enabled() const { return enabled_; }

 private:
  bool loadCfg(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node);
  bool loadModel(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node);
  void buildAndFlattenObservation(const Proprioception& propri,
                                  const Command& raw_command,
                                  const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles);
  void runInference();
  void applyCommands(const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles);

  bool enabled_{true};
  bool model_loaded_{false};
  bool first_obs_{true};
  bool pending_cold_start_{false};
  int cold_start_wait_loops_{0};
  bool inference_error_logged_{false};
  bool invalid_value_logged_{false};

  std::string policy_file_path_;
  std::shared_ptr<Ort::Env> onnx_env_;
  std::unique_ptr<Ort::Session> session_;
  std::vector<const char*> input_names_;
  std::vector<const char*> output_names_;
  std::vector<Ort::AllocatedStringPtr> input_name_storage_;
  std::vector<Ort::AllocatedStringPtr> output_name_storage_;
  Ort::MemoryInfo memory_info_;

  // Term-major oldest-first history buffers (index 0 oldest, index 4 latest)
  std::array<std::array<float, 3>, kHistorySize> hist_ang_vel_{};
  std::array<std::array<float, 3>, kHistorySize> hist_gravity_{};
  std::array<std::array<float, 3>, kHistorySize> hist_cmd_{};
  std::array<std::array<float, kActionSize>, kHistorySize> hist_q_rel_{};
  std::array<std::array<float, kActionSize>, kHistorySize> hist_qd_rel_{};
  std::array<std::array<float, kActionSize>, kHistorySize> hist_last_act_{};
  std::array<float, kInputSize> obs_flat_{};

  std::array<float, kActionSize> action_{};
  std::array<float, kActionSize> last_action_{};
  std::array<float, kActionSize> target_q_{};

  std::array<int, kActionSize> policy_to_mujoco_idx_{
      0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 22, 23, 24, 25};
  std::array<int, kPassiveSize> passive_mujoco_idx_{19, 20, 21, 26, 27, 28, 29, 30};

  std::array<float, kActionSize> default_pos_{};
  std::array<float, kActionSize> kp_{};
  std::array<float, kActionSize> kd_{};
  std::array<float, kActionSize> action_scale_{};

  float passive_kd_{1.5F};
  float ang_vel_scale_{0.2F};
  float dof_vel_scale_{0.05F};
  float cmd_vx_min_{-0.8F};
  float cmd_vx_max_{1.0F};
  float cmd_vy_max_{0.30F};
  float cmd_wz_max_{1.0F};
  float cmd_deadzone_{0.05F};
  int decimation_{10};
  int loop_count_{0};
};

}  // namespace legged
