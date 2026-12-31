#include "rl_controllers/RLControllerBase.h"

#include <algorithm>
#include <cmath>
#include <map>

#include "rl_controllers/RotationTools.h"
#include "rl_controllers/Utilities.h"

namespace legged {

namespace {

constexpr int64_t kModeSwitchDebounceNs = 500000000LL;  // 0.5 s
constexpr size_t kModeSubQosDepth = 10;

std::vector<double> defaultStandPos31() {
  return {
      // leg (12): flat-foot stance from x2_ultra_spec.yaml
      -0.25, 0.0, 0.0, 0.45, -0.20, 0.0,
      -0.25, 0.0, 0.0, 0.45, -0.20, 0.0,
      // waist (3)
      0.0, 0.0, 0.0,
      // left arm (7): shoulder(3), elbow(1), wrist(3)
      0.40, 0.20, 0.0, -1.20, 0.0, 0.0, 0.0,
      // right arm (7): shoulder(3), elbow(1), wrist(3)
      0.40, -0.20, 0.0, -1.20, 0.0, 0.0, 0.0,
      // head (2)
      0.0, 0.0,
  };
}

std::vector<double> defaultStandKp31() {
  return {
      150.0, 150.0, 120.0, 150.0, 40.0, 20.0,
      150.0, 150.0, 120.0, 150.0, 40.0, 20.0,
      120.0, 40.0, 40.0,
      40.0, 40.0, 20.0, 20.0, 0.0, 0.0, 0.0,
      40.0, 40.0, 20.0, 20.0, 0.0, 0.0, 0.0,
      0.0, 0.0,
  };
}

std::vector<double> defaultStandKd31() {
  return {
      8.0, 8.0, 6.0, 8.0, 2.5, 1.5,
      8.0, 8.0, 6.0, 8.0, 2.5, 1.5,
      8.0, 2.0, 2.0,
      2.5, 2.5, 1.5, 1.5, 1.5, 1.5, 1.5,
      2.5, 2.5, 1.5, 1.5, 1.5, 1.5, 1.5,
      1.5, 1.5,
  };
}

}  // namespace

using config_type = controller_interface::interface_configuration_type;

RLControllerBase::RLControllerBase() : controller_interface::ControllerInterface() {}

bool RLControllerBase::loadStandCfg() {
  standTargetPos_ = auto_declare<std::vector<double>>("StandCfg.default_pos", defaultStandPos31());
  standKp_ = auto_declare<std::vector<double>>("StandCfg.kp", defaultStandKp31());
  standKd_ = auto_declare<std::vector<double>>("StandCfg.kd", defaultStandKd31());
  const double interp_sec = std::max(0.2, auto_declare<double>("StandCfg.interp_duration_s", 2.0));
  targetRateHz_ = std::max(1, static_cast<int>(auto_declare<int>("StandCfg.update_rate", 500)));
  interpStep_ = 1.0 / (interp_sec * std::max(50, targetRateHz_));

  const size_t n = joint_names_.size();
  if (standTargetPos_.size() != n || standKp_.size() != n || standKd_.size() != n) {
    RCLCPP_ERROR_STREAM(get_node()->get_logger(),
                        "[StandCfg] Size mismatch: joints=" << n << " pos=" << standTargetPos_.size()
                                                            << " kp=" << standKp_.size() << " kd=" << standKd_.size());
    return false;
  }
  return true;
}

bool RLControllerBase::registerPolicy(const std::string& topic,
                                      int joy_button,
                                      std::unique_ptr<PolicyStateBase> state) {
  if (!state) {
    return false;
  }
  const std::string name = state->policyName();
  if (!state->configure(get_node())) {
    RCLCPP_ERROR_STREAM(get_node()->get_logger(), "[RLControllerBase] Failed to configure policy [" << name << "].");
    return false;
  }

  auto entry = std::make_unique<RegisteredPolicy>();
  entry->name = name;
  entry->topic = topic;
  entry->joy_button = joy_button;
  entry->state = std::move(state);

  const int policy_idx = static_cast<int>(policies_.size());
  RegisteredPolicy* raw_entry = entry.get();
  entry->sub = get_node()->create_subscription<std_msgs::msg::Float32>(
      topic, kModeSubQosDepth, [this, raw_entry, policy_idx](const std_msgs::msg::Float32::SharedPtr msg) {
        if (msg && msg->data <= 0.0F) {
          raw_entry->latched.store(false);
          return;
        }
        if (raw_entry->latched.exchange(true)) {
          return;
        }
        pending_policy_idx_.store(policy_idx);
      });

  policies_.push_back(std::move(entry));
  RCLCPP_INFO_STREAM(get_node()->get_logger(),
                     "[RLControllerBase] Registered policy [" << name << "] on topic " << topic
                                                              << " (joy_button=" << joy_button << ", enabled="
                                                              << (policies_.back()->state->enabled() ? "true" : "false")
                                                              << ")");
  return true;
}

controller_interface::CallbackReturn RLControllerBase::on_init() {
  joint_names_ = auto_declare<std::vector<std::string>>("joints", joint_names_);
  command_interface_types_ = auto_declare<std::vector<std::string>>("command_interfaces", command_interface_types_);
  state_interface_types_ = auto_declare<std::vector<std::string>>("state_interfaces", state_interface_types_);

  tiltProtectionEnabled_ = auto_declare<bool>("SafetyCfg.tilt_protection_enabled", true);
  maxTiltDeg_ = auto_declare<double>("SafetyCfg.max_tilt_deg", 60.0);
  tiltHoldCycles_ = std::max(1, static_cast<int>(auto_declare<int>("SafetyCfg.tilt_hold_cycles", 5)));
  fallDampingKd_ = std::max(0.0, auto_declare<double>("SafetyCfg.damping_kd", 3.0));
  defaultDampingKd_ = std::max(0.0, auto_declare<double>("SafetyCfg.default_damping_kd", 0.5));
  cmdVelTimeoutSec_ = std::max(0.0, auto_declare<double>("SafetyCfg.cmd_vel_timeout_s", 0.5));
  cmdVelTimeoutNs_ = static_cast<int64_t>(cmdVelTimeoutSec_ * 1.0e9);
  joyDeadmanButton_ = static_cast<int>(auto_declare<int>("SafetyCfg.joy_deadman_button", 4));
  maxTiltCos_ = std::cos(std::clamp(maxTiltDeg_, 1.0, 89.0) * M_PI / 180.0);

  RCLCPP_INFO_STREAM(get_node()->get_logger(),
                     "[SafetyCfg] tilt_protection=" << (tiltProtectionEnabled_ ? "ON" : "OFF")
                                                    << ", max_tilt_deg=" << maxTiltDeg_
                                                    << ", hold_cycles=" << tiltHoldCycles_
                                                    << ", damping_kd=" << fallDampingKd_
                                                    << ", cmd_vel_timeout_s=" << cmdVelTimeoutSec_
                                                    << ", joy_deadman_button=" << joyDeadmanButton_);

  if (static_cast<int>(joint_names_.size()) != kNumRobotJoints) {
    RCLCPP_ERROR_STREAM(get_node()->get_logger(),
                        "[RLControllerBase] Expected " << kNumRobotJoints << " joints, got " << joint_names_.size());
    return CallbackReturn::FAILURE;
  }
  policies_.clear();
  if (!loadStandCfg() || !configurePolicies()) {
    policies_.clear();
    return CallbackReturn::FAILURE;
  }

  switchTime_ = steadyClock_.now();
  interpStartPos_.assign(joint_names_.size(), 0.0);

  // Optional 500 Hz debug telemetry (disable onboard via enable_debug_telemetry:=false)
  enableDebugTelemetry_ = auto_declare<bool>("enable_debug_telemetry", true);
  if (enableDebugTelemetry_) {
    realJointPosPublisher_ = get_node()->create_publisher<std_msgs::msg::Float64MultiArray>("data_analysis/real_joint_pos", 1);
    realJointVelPublisher_ = get_node()->create_publisher<std_msgs::msg::Float64MultiArray>("data_analysis/real_joint_vel", 1);
    realJointTorquePublisher_ = get_node()->create_publisher<std_msgs::msg::Float64MultiArray>("data_analysis/real_joint_torque", 1);
    rlPlannedJointPosPublisher_ = get_node()->create_publisher<std_msgs::msg::Float64MultiArray>("data_analysis/rl_planned_joint_pos", 1);
    rlPlannedJointVelPublisher_ = get_node()->create_publisher<std_msgs::msg::Float64MultiArray>("data_analysis/rl_planned_joint_vel", 1);
    rlPlannedTorquePublisher_ = get_node()->create_publisher<std_msgs::msg::Float64MultiArray>("data_analysis/rl_planned_joint_torque", 1);
    realImuAngularVelPublisher_ = get_node()->create_publisher<std_msgs::msg::Float64MultiArray>("data_analysis/imu_angular_vel", 1);
    realImuLinearAccPublisher_ = get_node()->create_publisher<std_msgs::msg::Float64MultiArray>("data_analysis/imu_linear_acc", 1);
    realImuEulerXyzPublisher_ = get_node()->create_publisher<std_msgs::msg::Float64MultiArray>("data_analysis/imu_euler_xyz", 1);
  }
  simResetPublisher_ = get_node()->create_publisher<std_msgs::msg::Empty>("/aima/sim/reset", 1);

  // Subscriptions
  cmdVelSub_ = get_node()->create_subscription<geometry_msgs::msg::Twist>(
      "/cmd_vel", 1, std::bind(&RLControllerBase::cmdVelCallback, this, std::placeholders::_1));
  joyInfoSub_ = get_node()->create_subscription<sensor_msgs::msg::Joy>(
      "/joy", 1, std::bind(&RLControllerBase::joyInfoCallback, this, std::placeholders::_1));

  emgStopSub_ = get_node()->create_subscription<std_msgs::msg::Float32>(
      "/emergency_stop", kModeSubQosDepth, [this](const std_msgs::msg::Float32::SharedPtr msg) {
        if (!msg || msg->data > 0.0F) {
          emergency_stop_.store(true);
          RCLCPP_WARN_STREAM(get_node()->get_logger(), "Emergency Stop triggered -> DAMPING");
        }
      });

  // DEFAULT/DAMPING -> LIE (smooth ramp), ANY active mode -> DEFAULT
  startCtrlSub_ = get_node()->create_subscription<std_msgs::msg::Float32>(
      "/start_control", kModeSubQosDepth, [this](const std_msgs::msg::Float32::SharedPtr msg) {
        if (msg && msg->data <= 0.0F) {
          start_control_latched_.store(false);
          return;
        }
        if (start_control_latched_.exchange(true)) {
          return;
        }
        pending_start_ctrl_.store(true);
      });

  // LIE <-> STAND
  switchModeSub_ = get_node()->create_subscription<std_msgs::msg::Float32>(
      "/switch_mode", kModeSubQosDepth, [this](const std_msgs::msg::Float32::SharedPtr msg) {
        if (msg && msg->data <= 0.0F) {
          switch_mode_latched_.store(false);
          return;
        }
        if (switch_mode_latched_.exchange(true)) {
          return;
        }
        pending_switch_mode_.store(true);
      });

  // POLICY -> STAND (safe policy exit) or DEFAULT -> LIE
  positionCtrlSub_ = get_node()->create_subscription<std_msgs::msg::Float32>(
      "/position_control", kModeSubQosDepth, [this](const std_msgs::msg::Float32::SharedPtr msg) {
        if (msg && msg->data <= 0.0F) {
          position_control_latched_.store(false);
          return;
        }
        if (position_control_latched_.exchange(true)) {
          return;
        }
        pending_position_ctrl_.store(true);
      });

  RCLCPP_INFO_STREAM(get_node()->get_logger(),
                     "[RLControllerBase] Initialized cleanly with " << policies_.size() << " registered policies.");
  return CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn RLControllerBase::on_configure(const rclcpp_lifecycle::State&) {
  return CallbackReturn::SUCCESS;
}

controller_interface::InterfaceConfiguration RLControllerBase::command_interface_configuration() const {
  controller_interface::InterfaceConfiguration conf = {config_type::INDIVIDUAL, {}};
  conf.names.reserve(joint_names_.size() * command_interface_types_.size());
  for (const auto& joint_name : joint_names_) {
    for (const auto& interface_type : command_interface_types_) {
      conf.names.push_back(joint_name + "/" + interface_type);
    }
  }
  return conf;
}

controller_interface::InterfaceConfiguration RLControllerBase::state_interface_configuration() const {
  controller_interface::InterfaceConfiguration conf = {config_type::INDIVIDUAL, {}};
  conf.names.reserve(joint_names_.size() * state_interface_types_.size() + 10);
  for (const auto& joint_name : joint_names_) {
    for (const auto& interface_type : state_interface_types_) {
      conf.names.push_back(joint_name + "/" + interface_type);
    }
  }
  conf.names.push_back("imu/orientation.x");
  conf.names.push_back("imu/orientation.y");
  conf.names.push_back("imu/orientation.z");
  conf.names.push_back("imu/orientation.w");
  conf.names.push_back("imu/angular_velocity.x");
  conf.names.push_back("imu/angular_velocity.y");
  conf.names.push_back("imu/angular_velocity.z");
  conf.names.push_back("imu/linear_acceleration.x");
  conf.names.push_back("imu/linear_acceleration.y");
  conf.names.push_back("imu/linear_acceleration.z");
  return conf;
}

controller_interface::CallbackReturn RLControllerBase::on_activate(const rclcpp_lifecycle::State&) {
  hybridJointHandles_.clear();
  std::map<std::string, std::vector<int>> state_indices;
  for (int i = 0; i < static_cast<int>(state_interfaces_.size()); ++i) {
    state_indices[state_interfaces_[i].get_prefix_name()].push_back(i);
  }
  std::map<std::string, std::vector<int>> cmd_indices;
  for (int i = 0; i < static_cast<int>(command_interfaces_.size()); ++i) {
    cmd_indices[command_interfaces_[i].get_prefix_name()].push_back(i);
  }

  for (const auto& joint_name : joint_names_) {
    const int s0 = state_indices.at(joint_name).at(0);
    const int c0 = cmd_indices.at(joint_name).at(0);
    hybridJointHandles_.push_back(std::make_unique<HybridJointHandle>(
        std::ref(state_interfaces_[s0]),
        std::ref(state_interfaces_[s0 + 1]),
        std::ref(state_interfaces_[s0 + 2]),
        std::ref(command_interfaces_[c0]),
        std::ref(command_interfaces_[c0 + 1]),
        std::ref(command_interfaces_[c0 + 2]),
        std::ref(command_interfaces_[c0 + 3]),
        std::ref(command_interfaces_[c0 + 4])));
  }

  starting();
  return CallbackReturn::SUCCESS;
}

void RLControllerBase::captureInterpStartPos() {
  interpPercent_ = 0.0;
  for (size_t i = 0; i < hybridJointHandles_.size(); ++i) {
    interpStartPos_[i] = hybridJointHandles_[i]->getPosCurr();
  }
}

void RLControllerBase::clearPendingRequests() {
  pending_start_ctrl_.store(false);
  pending_switch_mode_.store(false);
  pending_position_ctrl_.store(false);
  pending_policy_idx_.store(-1);
}

void RLControllerBase::starting() {
  updateStateEstimation(get_node()->now(), rclcpp::Duration::from_seconds(0.002));
  captureInterpStartPos();
  clearPendingRequests();
  emergency_stop_.store(false);
  mode_ = Mode::DEFAULT;
  active_policy_idx_ = -1;
  start_control_ = false;
  switchTime_ = steadyClock_.now();
  tiltProtectionArmed_ = false;
  tiltExceedCount_ = 0;
  rtPrevStepNs_ = 0;
  rtMaxDtNs_ = 0;
  rtStepCount_ = 0;
  rtInitialLogged_ = false;
  joy_deadman_pressed_.store(false);
  zeroVelocityCommand();
}

void RLControllerBase::processPendingModeRequests(const rclcpp::Time& time) {
  const bool req_start = pending_start_ctrl_.exchange(false);
  const bool req_pos = pending_position_ctrl_.exchange(false);
  const bool req_switch = pending_switch_mode_.exchange(false);
  const int req_policy = pending_policy_idx_.exchange(-1);

  if (!req_start && !req_pos && !req_switch && req_policy < 0) {
    return;
  }

  const auto now = steadyClock_.now();
  if (now - switchTime_ <= rclcpp::Duration(0, kModeSwitchDebounceNs)) {
    return;
  }

  if (req_start) {
    if (!start_control_) {
      start_control_ = true;
      active_policy_idx_ = -1;
      captureInterpStartPos();
      mode_ = Mode::LIE;
      RCLCPP_INFO_STREAM(get_node()->get_logger(), "Start Control -> LIE");
    } else {
      start_control_ = false;
      active_policy_idx_ = -1;
      zeroVelocityCommand();
      mode_ = Mode::DEFAULT;
      RCLCPP_INFO_STREAM(get_node()->get_logger(), "Stop Control -> DEFAULT");
    }
    switchTime_ = now;
    return;
  }

  if (req_pos) {
    if (mode_ == Mode::POLICY) {
      captureInterpStartPos();
      active_policy_idx_ = -1;
      zeroVelocityCommand();
      mode_ = Mode::STAND;
      RCLCPP_INFO_STREAM(get_node()->get_logger(), "POLICY -> STAND");
      switchTime_ = now;
      return;
    }
    if (mode_ == Mode::DEFAULT) {
      start_control_ = true;
      active_policy_idx_ = -1;
      captureInterpStartPos();
      mode_ = Mode::LIE;
      RCLCPP_INFO_STREAM(get_node()->get_logger(), "DEFAULT -> LIE");
      switchTime_ = now;
      return;
    }
  }

  if (req_switch && start_control_) {
    if (mode_ == Mode::STAND) {
      captureInterpStartPos();
      mode_ = Mode::LIE;
      RCLCPP_INFO_STREAM(get_node()->get_logger(), "STAND -> LIE");
      switchTime_ = now;
      return;
    }
    if (mode_ == Mode::LIE) {
      captureInterpStartPos();
      tiltProtectionArmed_ = false;
      tiltExceedCount_ = 0;
      mode_ = Mode::STAND;
      RCLCPP_INFO_STREAM(get_node()->get_logger(), "LIE -> STAND");
      switchTime_ = now;
      return;
    }
  }

  if (req_policy >= 0 && req_policy < static_cast<int>(policies_.size())) {
    if (mode_ != Mode::STAND && mode_ != Mode::POLICY) {
      return;
    }
    auto& target = *policies_[static_cast<std::size_t>(req_policy)];
    if (!target.state || !target.state->enabled()) {
      RCLCPP_ERROR_STREAM(get_node()->get_logger(),
                          "[RLControllerBase] Policy [" << target.name << "] is disabled or unavailable.");
      return;
    }
    if (mode_ == Mode::STAND) {
      simResetPublisher_->publish(std_msgs::msg::Empty{});
      tiltProtectionArmed_ = false;
      tiltExceedCount_ = 0;
      zeroVelocityCommand();
      active_policy_idx_ = req_policy;
      target.state->onEnter(time, /*hot_switch=*/false);
      mode_ = Mode::POLICY;
      switchTime_ = now;
      RCLCPP_INFO_STREAM(get_node()->get_logger(), "STAND -> " << target.name << " (published /aima/sim/reset)");
    } else if (active_policy_idx_ != req_policy) {
      const bool prev_valid =
          (active_policy_idx_ >= 0 && active_policy_idx_ < static_cast<int>(policies_.size()) &&
           policies_[static_cast<std::size_t>(active_policy_idx_)]->state != nullptr);
      const std::string prev_name =
          prev_valid ? policies_[static_cast<std::size_t>(active_policy_idx_)]->name : "UNKNOWN";
      // Preserve cold-start upright/posture guard if the outgoing policy has not completed cold start yet.
      const bool hot_switch =
          prev_valid && !policies_[static_cast<std::size_t>(active_policy_idx_)]->state->isColdStartPending();
      active_policy_idx_ = req_policy;
      target.state->onEnter(time, hot_switch);
      switchTime_ = now;
      RCLCPP_INFO_STREAM(get_node()->get_logger(),
                         (hot_switch ? "Hot-switch " : "Cold-switch ") << prev_name << " -> " << target.name);
    }
  }
}

controller_interface::return_type RLControllerBase::update(const rclcpp::Time& time, const rclcpp::Duration& period) {
  const int64_t step_ns = steadyClock_.now().nanoseconds();
  if (rtPrevStepNs_ == 0) {
    rtWindowStartNs_ = step_ns;
  } else {
    rtMaxDtNs_ = std::max(rtMaxDtNs_, step_ns - rtPrevStepNs_);
    ++rtStepCount_;
  }
  rtPrevStepNs_ = step_ns;
  const int64_t win_ns = step_ns - rtWindowStartNs_;
  if (win_ns >= 5000000000LL) {
    const double hz = static_cast<double>(rtStepCount_) * 1.0e9 / static_cast<double>(win_ns);
    const double max_ms = static_cast<double>(rtMaxDtNs_) * 1.0e-6;
    if (!rtInitialLogged_) {
      RCLCPP_INFO(get_node()->get_logger(), "[RT] Control loop: %.1f Hz (max dt=%.2f ms, telemetry=%s)",
                  hz, max_ms, enableDebugTelemetry_ ? "ON" : "OFF");
      rtInitialLogged_ = true;
    } else if (hz < 0.9 * targetRateHz_ || max_ms > 4000.0 / targetRateHz_) {
      RCLCPP_WARN(get_node()->get_logger(), "[RT] Loop underrun/jitter: %.1f Hz (max dt=%.2f ms)", hz, max_ms);
    }
    rtWindowStartNs_ = step_ns;
    rtMaxDtNs_ = 0;
    rtStepCount_ = 0;
  }

  const size_t imu_offset = joint_names_.size() * state_interface_types_.size();
  imuData_.orientation.x = state_interfaces_[imu_offset + 0].get_value();
  imuData_.orientation.y = state_interfaces_[imu_offset + 1].get_value();
  imuData_.orientation.z = state_interfaces_[imu_offset + 2].get_value();
  imuData_.orientation.w = state_interfaces_[imu_offset + 3].get_value();
  imuData_.angular_velocity.x = state_interfaces_[imu_offset + 4].get_value();
  imuData_.angular_velocity.y = state_interfaces_[imu_offset + 5].get_value();
  imuData_.angular_velocity.z = state_interfaces_[imu_offset + 6].get_value();
  imuData_.linear_acceleration.x = state_interfaces_[imu_offset + 7].get_value();
  imuData_.linear_acceleration.y = state_interfaces_[imu_offset + 8].get_value();
  imuData_.linear_acceleration.z = state_interfaces_[imu_offset + 9].get_value();

  updateStateEstimation(time, period);

  if (emergency_stop_.exchange(false)) {
    clearPendingRequests();
    zeroVelocityCommand();
    start_control_ = false;
    active_policy_idx_ = -1;
    tiltProtectionArmed_ = false;
    tiltExceedCount_ = 0;
    mode_ = Mode::DAMPING;
  } else if (checkTiltProtection()) {
    clearPendingRequests();
    zeroVelocityCommand();
    start_control_ = false;
    active_policy_idx_ = -1;
    tiltProtectionArmed_ = false;
    tiltExceedCount_ = 0;
    mode_ = Mode::DAMPING;
  } else {
    processPendingModeRequests(time);
  }

  switch (mode_) {
    case Mode::DEFAULT:
      handleDefaultMode();
      break;
    case Mode::DAMPING:
      handleDampingMode();
      break;
    case Mode::LIE:
      handleLieMode();
      break;
    case Mode::STAND:
      handleStandMode();
      break;
    case Mode::POLICY:
      handlePolicyMode(time);
      break;
  }

  return controller_interface::return_type::OK;
}

void RLControllerBase::handleDefaultMode() {
  for (size_t j = 0; j < hybridJointHandles_.size(); ++j) {
    const double kd = (j >= 29) ? std::min(defaultDampingKd_, 0.2) : defaultDampingKd_;
    hybridJointHandles_[j]->setCommand(0.0, 0.0, 0.0, kd, 0.0);
  }
}

void RLControllerBase::handleDampingMode() {
  for (size_t j = 0; j < hybridJointHandles_.size(); ++j) {
    const double kd = (j >= 29) ? std::min(fallDampingKd_, 0.5) : fallDampingKd_;
    hybridJointHandles_[j]->setCommand(0.0, 0.0, 0.0, kd, 0.0);
  }
}

void RLControllerBase::handleLieMode() {
  interpPercent_ = std::min(1.0, interpPercent_ + interpStep_);
  for (size_t j = 0; j < hybridJointHandles_.size(); ++j) {
    const double pos_des = interpStartPos_[j] * (1.0 - interpPercent_) + standTargetPos_[j] * interpPercent_;
    hybridJointHandles_[j]->setCommand(pos_des, 0.0, standKp_[j], standKd_[j], 0.0);
  }
}

void RLControllerBase::handleStandMode() {
  interpPercent_ = std::min(1.0, interpPercent_ + interpStep_);
  for (size_t j = 0; j < hybridJointHandles_.size(); ++j) {
    const double pos_des = interpStartPos_[j] * (1.0 - interpPercent_) + standTargetPos_[j] * interpPercent_;
    hybridJointHandles_[j]->setCommand(pos_des, 0.0, standKp_[j], standKd_[j], 0.0);
  }
}

void RLControllerBase::handlePolicyMode(const rclcpp::Time& time) {
  if (active_policy_idx_ < 0 || active_policy_idx_ >= static_cast<int>(policies_.size())) {
    RCLCPP_ERROR_STREAM(get_node()->get_logger(), "[RLControllerBase] Invalid active policy; returning to STAND.");
    captureInterpStartPos();
    active_policy_idx_ = -1;
    mode_ = Mode::STAND;
    handleStandMode();
    return;
  }
  auto& active = *policies_[static_cast<std::size_t>(active_policy_idx_)];
  if (!active.state || !active.state->enabled()) {
    RCLCPP_ERROR_STREAM(get_node()->get_logger(),
                        "[RLControllerBase] Policy [" << active.name << "] unavailable; returning to STAND.");
    captureInterpStartPos();
    active_policy_idx_ = -1;
    mode_ = Mode::STAND;
    handleStandMode();
    return;
  }
  enforceCommandWatchdog();
  active.state->step(time, propri_, rawCommand_, hybridJointHandles_);
}

bool RLControllerBase::checkTiltProtection() {
  if (!tiltProtectionEnabled_) {
    return false;
  }
  const bool active = (mode_ == Mode::STAND || mode_ == Mode::POLICY);
  if (!active) {
    tiltProtectionArmed_ = false;
    tiltExceedCount_ = 0;
    return false;
  }
  if (propri_.baseQuat.squaredNorm() < 0.25) {
    return false;
  }
  const double gravityZ = propri_.projectedGravity.z();
  if (!std::isfinite(gravityZ)) {
    return false;
  }

  const bool withinLimit = (gravityZ <= -maxTiltCos_);
  if (!tiltProtectionArmed_) {
    if (withinLimit) {
      tiltProtectionArmed_ = true;
      tiltExceedCount_ = 0;
    }
    return false;
  }
  if (withinLimit) {
    tiltExceedCount_ = 0;
    return false;
  }

  if (++tiltExceedCount_ >= tiltHoldCycles_) {
    const double tiltDeg = std::acos(std::clamp(-gravityZ, -1.0, 1.0)) * 180.0 / M_PI;
    RCLCPP_ERROR_STREAM(get_node()->get_logger(),
                        "[SAFETY] Tilt protection triggered (tilt=" << tiltDeg << " deg > " << maxTiltDeg_
                                                                    << " deg) -> DAMPING.");
    return true;
  }
  return false;
}

void RLControllerBase::updateStateEstimation(const rclcpp::Time& /*time*/, const rclcpp::Duration& /*period*/) {
  const size_t n = hybridJointHandles_.size();
  vector_t jointPos(n), jointVel(n);
  for (size_t i = 0; i < n; ++i) {
    jointPos(i) = hybridJointHandles_[i]->getPosCurr();
    jointVel(i) = hybridJointHandles_[i]->getVelCurr();
  }

  quaternion_t quat;
  quat.x() = imuData_.orientation.x;
  quat.y() = imuData_.orientation.y;
  quat.z() = imuData_.orientation.z;
  quat.w() = imuData_.orientation.w;

  vector3_t angularVel(imuData_.angular_velocity.x, imuData_.angular_velocity.y, imuData_.angular_velocity.z);

  propri_.jointPos = jointPos;
  propri_.jointVel = jointVel;
  propri_.baseAngVel = angularVel;
  propri_.baseQuat = quat;

  const vector3_t gravityVector(0.0, 0.0, -1.0);
  const vector3_t zyx = quatToZyx(quat);
  propri_.projectedGravity = getRotationMatrixFromZyxEulerAngles(zyx).inverse() * gravityVector;
  propri_.baseEulerXyz = quatToXyz(quat);

  if (!enableDebugTelemetry_) {
    return;
  }

  vector_t jointTor(n), posDes(n), velDes(n), outputTorque(n);
  for (size_t i = 0; i < n; ++i) {
    jointTor(i) = hybridJointHandles_[i]->getTauCurr();
    posDes(i) = hybridJointHandles_[i]->getPosDes();
    velDes(i) = hybridJointHandles_[i]->getVelDes();
    outputTorque(i) = hybridJointHandles_[i]->getFeedforward() +
                      hybridJointHandles_[i]->getKp() * (posDes(i) - jointPos(i)) +
                      hybridJointHandles_[i]->getKd() * (velDes(i) - jointVel(i));
  }
  vector3_t linearAccel(imuData_.linear_acceleration.x, imuData_.linear_acceleration.y, imuData_.linear_acceleration.z);
  vector_t imuEulerXyz(3);
  imuEulerXyz << propri_.baseEulerXyz(0), propri_.baseEulerXyz(1), propri_.baseEulerXyz(2);

  realJointPosPublisher_->publish(createFloat64MultiArrayFromVector(jointPos));
  realJointVelPublisher_->publish(createFloat64MultiArrayFromVector(jointVel));
  realJointTorquePublisher_->publish(createFloat64MultiArrayFromVector(jointTor));
  realImuAngularVelPublisher_->publish(createFloat64MultiArrayFromVector(angularVel));
  realImuLinearAccPublisher_->publish(createFloat64MultiArrayFromVector(linearAccel));
  realImuEulerXyzPublisher_->publish(createFloat64MultiArrayFromVector(imuEulerXyz));
  rlPlannedJointPosPublisher_->publish(createFloat64MultiArrayFromVector(posDes));
  rlPlannedJointVelPublisher_->publish(createFloat64MultiArrayFromVector(velDes));
  rlPlannedTorquePublisher_->publish(createFloat64MultiArrayFromVector(outputTorque));
}

void RLControllerBase::zeroVelocityCommand() {
  rawCommand_.x.store(0.0, std::memory_order_relaxed);
  rawCommand_.y.store(0.0, std::memory_order_relaxed);
  rawCommand_.yaw.store(0.0, std::memory_order_relaxed);
  last_cmd_vel_ns_.store(0, std::memory_order_release);
}

void RLControllerBase::enforceCommandWatchdog() {
  const int64_t last_ns = last_cmd_vel_ns_.load(std::memory_order_acquire);
  if (last_ns <= 0) {
    rawCommand_.x.store(0.0, std::memory_order_relaxed);
    rawCommand_.y.store(0.0, std::memory_order_relaxed);
    rawCommand_.yaw.store(0.0, std::memory_order_relaxed);
    return;
  }
  if (cmdVelTimeoutNs_ > 0) {
    const int64_t now_ns = steadyClock_.now().nanoseconds();
    if ((now_ns - last_ns) > cmdVelTimeoutNs_) {
      zeroVelocityCommand();
    }
  }
}

void RLControllerBase::cmdVelCallback(const geometry_msgs::msg::Twist::SharedPtr msg) {
  if (!msg) {
    return;
  }
  rawCommand_.x.store(static_cast<double>(msg->linear.x), std::memory_order_relaxed);
  rawCommand_.y.store(static_cast<double>(msg->linear.y), std::memory_order_relaxed);
  rawCommand_.yaw.store(static_cast<double>(msg->angular.z), std::memory_order_relaxed);
  last_cmd_vel_ns_.store(steadyClock_.now().nanoseconds(), std::memory_order_release);
}

void RLControllerBase::joyInfoCallback(const sensor_msgs::msg::Joy::SharedPtr msg) {
  if (!msg) {
    return;
  }
  if (joyDeadmanButton_ >= 0 && msg->buttons.size() > static_cast<std::size_t>(joyDeadmanButton_)) {
    const bool pressed = (msg->buttons[static_cast<std::size_t>(joyDeadmanButton_)] != 0);
    if (joy_deadman_pressed_.exchange(pressed, std::memory_order_acq_rel) && !pressed) {
      zeroVelocityCommand();
    }
  }
  if (msg->buttons.size() > 7 && msg->buttons[7] == 0) start_control_latched_.store(false);
  if (msg->buttons.size() > 0 && msg->buttons[0] == 0) switch_mode_latched_.store(false);
  if (msg->buttons.size() > 3 && msg->buttons[3] == 0) position_control_latched_.store(false);
  for (const auto& entry : policies_) {
    if (entry->joy_button >= 0 &&
        msg->buttons.size() > static_cast<std::size_t>(entry->joy_button) &&
        msg->buttons[static_cast<std::size_t>(entry->joy_button)] == 0) {
      entry->latched.store(false);
    }
  }
}

controller_interface::CallbackReturn RLControllerBase::on_deactivate(const rclcpp_lifecycle::State&) {
  release_interfaces();
  return CallbackReturn::SUCCESS;
}
controller_interface::CallbackReturn RLControllerBase::on_cleanup(const rclcpp_lifecycle::State&) {
  return CallbackReturn::SUCCESS;
}
controller_interface::CallbackReturn RLControllerBase::on_error(const rclcpp_lifecycle::State&) {
  return CallbackReturn::SUCCESS;
}
controller_interface::CallbackReturn RLControllerBase::on_shutdown(const rclcpp_lifecycle::State&) {
  return CallbackReturn::SUCCESS;
}

}  // namespace legged
