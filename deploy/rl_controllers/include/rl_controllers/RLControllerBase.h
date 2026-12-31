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
#include "rl_controllers/PolicyStateBase.h"
#include "rl_controllers/Types.h"

namespace legged {

/** Unified ROS 2 ros2_control FSM base for AgiBot X2 Ultra (31-DoF).
 *
 *  Transport-agnostic: communicates identically with AimRT MuJoCo simulation
 *  and the real X2 Ultra hardware through legged_system + aimdk_msgs.
 *
 *  States:
 *    DEFAULT  -> safe light damping on all 31 joints
 *    LIE      -> smooth 2 s interpolation to default flat-foot posture
 *    STAND    -> PD hold at default flat-foot posture
 *    POLICY   -> active registered RL policy (cold-start from STAND, hot-switch between policies)
 *    DAMPING  -> pure damping fallback (tilt protection / emergency stop)
 */
class RLControllerBase : public controller_interface::ControllerInterface {
 public:
  enum class Mode : uint8_t { DEFAULT, LIE, STAND, POLICY, DAMPING };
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
  struct RegisteredPolicy {
    std::string name;
    std::string topic;
    int joy_button{-1};
    std::unique_ptr<PolicyStateBase> state;
    std::atomic_bool latched{false};
    rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr sub;
  };

  virtual bool configurePolicies() { return true; }
  bool registerPolicy(const std::string& topic, int joy_button, std::unique_ptr<PolicyStateBase> state);

  virtual void handleDefaultMode();
  virtual void handleDampingMode();
  virtual void handleLieMode();
  virtual void handleStandMode();
  virtual void handlePolicyMode(const rclcpp::Time& time);
  virtual void starting();
  virtual void updateStateEstimation(const rclcpp::Time& time, const rclcpp::Duration& period);

  void cmdVelCallback(const geometry_msgs::msg::Twist::SharedPtr msg);
  void joyInfoCallback(const sensor_msgs::msg::Joy::SharedPtr msg);
  bool loadStandCfg();
  bool checkTiltProtection();
  void processPendingModeRequests(const rclcpp::Time& time);
  void captureInterpStartPos();
  void clearPendingRequests();
  void zeroVelocityCommand();
  void enforceCommandWatchdog();

  std::vector<std::string> joint_names_;
  std::vector<std::string> command_interface_types_;
  std::vector<std::string> state_interface_types_;

  std::vector<std::unique_ptr<HybridJointHandle>> hybridJointHandles_;

  Mode mode_{Mode::DEFAULT};
  int active_policy_idx_{-1};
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

  // Lock-free FSM request handoff from subscription callbacks to the 500 Hz RT update loop
  std::atomic_bool emergency_stop_{false};
  std::atomic_bool start_control_latched_{false};
  std::atomic_bool switch_mode_latched_{false};
  std::atomic_bool position_control_latched_{false};
  std::atomic_bool pending_start_ctrl_{false};
  std::atomic_bool pending_switch_mode_{false};
  std::atomic_bool pending_position_ctrl_{false};
  std::atomic<int> pending_policy_idx_{-1};

  bool start_control_{false};
  rclcpp::Clock steadyClock_{RCL_STEADY_TIME};
  rclcpp::Time switchTime_{0, 0, RCL_STEADY_TIME};

  // Lock-free velocity command deadman + timeout watchdog
  std::atomic<int64_t> last_cmd_vel_ns_{0};
  std::atomic_bool joy_deadman_pressed_{false};

  // Tilt / fall safety guard & command watchdog
  bool tiltProtectionEnabled_{true};
  double maxTiltDeg_{60.0};
  double maxTiltCos_{0.5};
  int tiltHoldCycles_{5};
  double fallDampingKd_{3.0};
  double defaultDampingKd_{0.5};
  double cmdVelTimeoutSec_{0.5};
  int64_t cmdVelTimeoutNs_{500000000LL};
  int joyDeadmanButton_{4};
  bool tiltProtectionArmed_{false};
  int tiltExceedCount_{0};

  // Telemetry publishers (optional; disabled onboard to save 4500 DDS msg/s)
  bool enableDebugTelemetry_{true};
  int targetRateHz_{500};
  int64_t rtWindowStartNs_{0};
  int64_t rtPrevStepNs_{0};
  int64_t rtMaxDtNs_{0};
  int rtStepCount_{0};
  bool rtInitialLogged_{false};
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

  // Registered policies and subscriptions declared LAST so subscriptions tear down before state/atomics.
  std::vector<std::unique_ptr<RegisteredPolicy>> policies_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr cmdVelSub_;
  rclcpp::Subscription<sensor_msgs::msg::Joy>::SharedPtr joyInfoSub_;
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr emgStopSub_;
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr startCtrlSub_;
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr switchModeSub_;
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr positionCtrlSub_;
};

}  // namespace legged
