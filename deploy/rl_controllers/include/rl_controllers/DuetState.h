#pragma once

#include <array>
#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <std_msgs/msg/float32.hpp>

#include "rl_controllers/PolicyStateBase.h"
#include "rl_controllers/UpperBodyCompensator.h"

namespace legged {

/** X2-Duet-v0 decoupled upper/lower-body policy (425 = 85 x 5 term-major -> 13-DoF RL).
 *
 *  - 13-DoF RL lower body (12 leg joints + waist_yaw) controlled by ONNX policy @ 50 Hz.
 *  - 17-DoF upper body (waist_pitch/roll + 14 arm joints + head_yaw) driven smoothly between
 *    default posture and outstretched horizontal arms ("arm extend") via /duet_arm_extend.
 *  - 1-DoF dummy head_pitch_joint held at 0.0 (pure damping by default).
 *  - Body height target via /duet_body_height, clamped separately for standing vs walking.
 */
class DuetState : public PolicyStateBase {
 public:
  static constexpr int kHistorySize = 5;
  static constexpr int kObsJointSize = 30;
  static constexpr int kRlActionSize = 13;
  static constexpr int kUpperJointSize = 17;
  static constexpr int kFrameSize = 3 + 3 + 3 + 1 + 2 + kObsJointSize + kObsJointSize + kRlActionSize;  // 85
  static constexpr int kInputSize = kFrameSize * kHistorySize;                                          // 425

  DuetState();

  bool configure(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node) override;
  void onEnter(const rclcpp::Time& now, bool hot_switch = false) override;
  void step(const rclcpp::Time& now,
            const Proprioception& propri,
            const Command& raw_command,
            const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles) override;

  bool enabled() const override { return duet_enabled_; }
  bool isColdStartPending() const override { return duet_pending_cold_start_; }
  std::string policyName() const override { return "DUET"; }
  std::string cfgPrefix() const override { return "DuetCfg"; }
  int inputSize() const override { return kInputSize; }

 protected:
  void resetPolicyState() override;
  void buildAndFlattenObservation(
      const Proprioception& propri,
      const Command& raw_command,
      const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles,
      std::vector<float>& obs_flat) override;

 private:
  bool loadDuetCfg(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node);
  bool loadDuetModel();
  std::array<float, 3> computeDuetCommand(const Command& raw_command) const;
  void updateTargetsAndObservation(
      const Proprioception& propri,
      const Command& raw_command,
      const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles);
  void runDuetInference();
  void applyDuetCommands(const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles);

  rclcpp::Logger duet_logger_{rclcpp::get_logger("rl_controllers")};
  bool duet_enabled_{true};
  bool duet_model_loaded_{false};
  bool duet_pending_cold_start_{false};
  int duet_cold_start_wait_loops_{0};
  bool duet_inference_error_logged_{false};
  bool duet_invalid_value_logged_{false};
  int duet_loop_count_{0};
  int duet_policy_step_{0};
  bool duet_first_obs_{true};

  // Config parameters
  std::string duet_policy_file_;
  int duet_decimation_{10};
  float control_dt_s_{0.02F};
  int gait_period_steps_{40};
  float duet_ang_vel_scale_{0.2F};
  float duet_dof_vel_scale_{0.05F};
  float duet_cmd_vx_min_{-0.6F};
  float duet_cmd_vx_max_{0.8F};
  float duet_cmd_vy_max_{0.30F};
  float duet_cmd_wz_max_{0.8F};
  float duet_cmd_deadzone_{0.05F};
  float moving_norm_threshold_{0.10F};

  float stand_height_min_{0.42F};
  float stand_height_max_{0.65F};
  float walk_height_min_{0.50F};
  float walk_height_max_{0.60F};
  float default_stand_height_{0.65F};
  float height_slew_rate_{0.25F};
  float upper_slew_rate_{1.20F};

  int dummy_mujoco_idx_{30};
  float dummy_kp_{0.0F};
  float dummy_kd_{1.5F};

  // Exact entity-order -> MuJoCo hardware index maps (from models/duet/deploy_manifest.yaml)
  std::array<int, kObsJointSize> obs_to_mujoco_idx_{};
  std::array<int, kRlActionSize> rl_to_mujoco_idx_{};
  std::array<int, kUpperJointSize> upper_to_mujoco_idx_{};

  std::array<float, kObsJointSize> obs_default_pos_{};
  std::array<float, kRlActionSize> rl_default_pos_{};
  std::array<float, kRlActionSize> rl_kp_{};
  std::array<float, kRlActionSize> rl_kd_{};
  std::array<float, kRlActionSize> rl_action_scale_{};

  std::array<float, kUpperJointSize> upper_default_pos_{};
  std::array<float, kUpperJointSize> arm_extend_pos_{};
  std::array<float, kUpperJointSize> upper_kp_{};
  std::array<float, kUpperJointSize> upper_kd_{};
  UpperBodyCompensator<kUpperJointSize> upper_comp_;
  float upper_comp_dt_s_{0.002F};
  int waist_pitch_upper_idx_{-1};
  bool world_level_enabled_{true};
  float world_level_max_rad_{0.26F};
  float world_level_lpf_hz_{3.0F};
  float world_level_pitch_lp_{0.0F};

  // Live runtime state
  std::atomic<float> requested_height_{0.65F};
  std::atomic<bool> arm_extend_requested_{false};
  float current_height_cmd_{0.65F};
  std::array<float, kRlActionSize> rl_action_{};
  std::array<float, kRlActionSize> rl_last_action_{};
  std::array<float, kRlActionSize> rl_target_q_{};
  std::array<float, kUpperJointSize> upper_target_q_{};

  // Term-major history buffers (oldest-first)
  std::array<std::array<float, 3>, kHistorySize> hist_ang_vel_{};
  std::array<std::array<float, 3>, kHistorySize> hist_gravity_{};
  std::array<std::array<float, 3>, kHistorySize> hist_cmd_{};
  std::array<float, kHistorySize> hist_height_{};
  std::array<std::array<float, 2>, kHistorySize> hist_phase_{};
  std::array<std::array<float, kObsJointSize>, kHistorySize> hist_q_rel_{};
  std::array<std::array<float, kObsJointSize>, kHistorySize> hist_qd_rel_{};
  std::array<std::array<float, kRlActionSize>, kHistorySize> hist_last_act_{};

  // ROS 2 subscribers for DUET height & arm-extend toggle
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr height_sub_;
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr arm_extend_sub_;

  // ONNX Runtime session
  std::unique_ptr<Ort::Session> duet_session_;
  std::vector<const char*> duet_input_names_;
  std::vector<const char*> duet_output_names_;
  std::vector<Ort::AllocatedStringPtr> duet_input_name_storage_;
  std::vector<Ort::AllocatedStringPtr> duet_output_name_storage_;
  Ort::MemoryInfo duet_memory_info_;
  std::vector<float> duet_obs_flat_;
};

}  // namespace legged
