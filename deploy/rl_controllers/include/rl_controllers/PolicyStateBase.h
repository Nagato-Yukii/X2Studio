#pragma once

#include <array>
#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>

#include "rl_controllers/HybridJointHandle.h"
#include "rl_controllers/Types.h"

namespace legged {

struct Proprioception {
  vector_t jointPos;
  vector_t jointVel;
  vector3_t baseAngVel;
  vector3_t baseEulerXyz;
  vector3_t projectedGravity;
  quaternion_t baseQuat{1.0, 0.0, 0.0, 0.0};
};

struct Command {
  std::atomic<scalar_t> x{0.0};
  std::atomic<scalar_t> y{0.0};
  std::atomic<scalar_t> yaw{0.0};
};

/** Shared base for X2 Ultra (31-DoF = 23 active + 8 pure-damping passive) ONNX RL policies.
 *
 *  Centralizes hardware SSOT joint defaults, ROS 2 parameter loading, ONNX Runtime session
 *  initialization with strict I/O tensor shape & dtype checks, cold-start upright/posture
 *  guard, decimation loop, NaN sanitization, and 23-active + 8-passive command dispatch.
 */
class PolicyStateBase {
 public:
  static constexpr int kNumRobotJoints = 31;
  static constexpr int kActionSize = 23;
  static constexpr int kPassiveSize = 8;

  PolicyStateBase();
  virtual ~PolicyStateBase() = default;

  virtual bool configure(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node);
  virtual void onEnter(const rclcpp::Time& now, bool hot_switch = false);
  virtual void step(const rclcpp::Time& now,
                    const Proprioception& propri,
                    const Command& raw_command,
                    const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles);

  virtual bool enabled() const { return enabled_; }
  virtual bool isColdStartPending() const { return pending_cold_start_; }
  virtual std::string policyName() const = 0;
  virtual std::string cfgPrefix() const = 0;
  virtual int inputSize() const = 0;

 protected:
  virtual bool loadPolicySpecificCfg(const rclcpp_lifecycle::LifecycleNode::SharedPtr& /*node*/) { return true; }
  virtual void resetPolicyState() = 0;
  virtual void buildAndFlattenObservation(
      const Proprioception& propri,
      const Command& raw_command,
      const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles,
      std::vector<float>& obs_flat) = 0;

  static float sanitizeFinite(float v, float fallback);
  std::array<float, 3> computeClampedCommand(const Command& raw_command) const;

  template <typename T>
  static void declareIfMissing(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node,
                               const std::string& name,
                               const T& default_value) {
    if (!node->has_parameter(name)) {
      node->declare_parameter<T>(name, default_value);
    }
  }

  bool first_obs_{true};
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
  float ang_vel_scale_{1.0F};
  float dof_vel_scale_{1.0F};
  float cmd_vx_min_{-0.8F};
  float cmd_vx_max_{1.0F};
  float cmd_vy_max_{0.30F};
  float cmd_wz_max_{1.0F};
  float cmd_deadzone_{0.05F};
  int decimation_{10};

 private:
  bool loadCommonCfg(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node);
  bool loadModel(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node);
  void runInference();
  void applyCommands(const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles);

  rclcpp::Logger logger_{rclcpp::get_logger("rl_controllers")};
  bool enabled_{true};
  bool model_loaded_{false};
  bool pending_cold_start_{false};
  int cold_start_wait_loops_{0};
  bool inference_error_logged_{false};
  bool invalid_value_logged_{false};
  int loop_count_{0};

  std::string policy_file_path_;
  std::unique_ptr<Ort::Session> session_;
  std::vector<const char*> input_names_;
  std::vector<const char*> output_names_;
  std::vector<Ort::AllocatedStringPtr> input_name_storage_;
  std::vector<Ort::AllocatedStringPtr> output_name_storage_;
  Ort::MemoryInfo memory_info_;
  std::vector<float> obs_flat_;
};

}  // namespace legged
