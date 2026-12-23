#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <controller_interface/controller_interface.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joy.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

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

/** Unified ROS 2 ros2_control FSM base for AgiBot X2 Ultra (31-DoF).
 *
 *  Transport-agnostic: communicates identically with AimRT MuJoCo simulation
 *  and the real X2 Ultra hardware through legged_system + aimdk_msgs.
 *
 *  States:
 *    DEFAULT  -> safe light damping on all 31 joints
 *    LIE      -> smooth 2 s interpolation to default flat-foot posture
 *    STAND    -> PD hold at default flat-foot posture
 *    WALK     -> active RL policy (dispatched to WalkState)
 *    DAMPING  -> pure damping fallback (tilt protection / emergency stop)
 */
class RLControllerBase : public controller_interface::ControllerInterface {
 public:
  enum class Mode : uint8_t { DEFAULT, LIE, STAND, WALK, DAMPING };
  static constexpr int kNumRobotJoints = 31;

  RLControllerBase();

  controller_interface::InterfaceConfiguration command_interface_configuration() const override;
  controller_interface::InterfaceConfiguration state_interface_configuration() const override;
  controller_interface::return_type update(const rclcpp::Time& time, const rclcpp::Duration& period) override;
  controller_interface::CallbackReturn on_init() override;
  controller_interface::CallbackReturn on_configure(const rclcpp_lifecycle::State& previous_state) override;
  controller_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State& previous_state) override;
  controller_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State& previous_state) override;
  controller_interface::CallbackReturn on_cleanup(const rclcpp_lifecycle::State& previous_state) override;
  controller_interface::CallbackReturn on_error(const rclcpp_lifecycle::State& previous_state) override;
  controller_interface::CallbackReturn on_shutdown(const rclcpp_lifecycle::State& previous_state) override;

 protected:
  virtual bool configurePolicies() { return true; }
  virtual void onEnterWalk(bool /*hot_switch*/) {}
  virtual void handleWalkMode() {}

  virtual void handleDefaultMode();
  virtual void handleDampingMode();
  virtual void handleLieMode();
  virtual void handleStandMode();
  virtual void starting();
  virtual void updateStateEstimation(const rclcpp::Time& time, const rclcpp::Duration& period);

  void cmdVelCallback(const geometry_msgs::msg::Twist::SharedPtr msg);
  void joyInfoCallback(const sensor_msgs::msg::Joy::SharedPtr msg);
  bool loadStandCfg();
  bool checkTiltProtection();

  std::vector<std::string> joint_names_;
  std::vector<std::string> command_interface_types_;
  std::vector<std::string> state_interface_types_;

  std::vector<std::unique_ptr<HybridJointHandle>> hybridJointHandles_;

  Mode mode_{Mode::DEFAULT};
  int64_t loopCount_{0};
  Command rawCommand_;
  Proprioception propri_;
  sensor_msgs::msg::Imu imuData_;

  // 31-DoF stand/lie targets and safe PD gains (from StandCfg in YAML)
  std::vector<double> standTargetPos_;
  std::vector<double> standKp_;
  std::vector<double> standKd_;
  std::vector<double> interpStartPos_;
  double interpPercent_{0.0};
  double interpStep_{0.001};  // 2.0 s at 500 Hz -> 1/1000 per cycle

  // Latched FSM inputs
  std::atomic_bool emergency_stop_{false};
  std::atomic_bool start_control_{false};
  std::atomic_bool start_control_latched_{false};
  std::atomic_bool switch_mode_latched_{false};
  std::atomic_bool walk_mode_latched_{false};
  std::atomic_bool position_control_latched_{false};
  rclcpp::Time switchTime_{0, 0, RCL_ROS_TIME};

  // ROS 2 subscriptions & telemetry publishers
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr cmdVelSub_;
  rclcpp::Subscription<sensor_msgs::msg::Joy>::SharedPtr joyInfoSub_;
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr emgStopSub_;
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr startCtrlSub_;
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr switchModeSub_;
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr walkModeSub_;
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr positionCtrlSub_;

  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr realJointPosPublisher_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr realJointVelPublisher_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr realJointTorquePublisher_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr rlPlannedJointPosPublisher_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr rlPlannedJointVelPublisher_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr rlPlannedTorquePublisher_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr realImuAngularVelPublisher_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr realImuLinearAccPublisher_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr realImuEulerXyzPublisher_;
  rclcpp::Publisher<std_msgs::msg::Empty>::SharedPtr simResetPublisher_;

  // Tilt / fall safety guard
  bool tiltProtectionEnabled_{true};
  double maxTiltDeg_{60.0};
  double maxTiltCos_{0.5};
  int tiltHoldCycles_{5};
  double fallDampingKd_{3.0};
  double defaultDampingKd_{0.5};
  bool tiltProtectionArmed_{false};
  int tiltExceedCount_{0};
};

}  // namespace legged
