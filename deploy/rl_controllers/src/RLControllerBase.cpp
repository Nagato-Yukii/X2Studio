#include "rl_controllers/RLControllerBase.h"

#include <algorithm>
#include <cmath>
#include <map>

#include "rl_controllers/RotationTools.h"
#include "rl_controllers/Utilities.h"

namespace legged {

namespace {

constexpr int64_t kModeSwitchDebounceNs = 500000000LL;  // 0.5 s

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
  const int update_rate = std::max(50, static_cast<int>(auto_declare<int>("StandCfg.update_rate", 500)));
  interpStep_ = 1.0 / (interp_sec * static_cast<double>(update_rate));

  const size_t n = joint_names_.size();
  if (standTargetPos_.size() != n || standKp_.size() != n || standKd_.size() != n) {
    RCLCPP_ERROR_STREAM(get_node()->get_logger(),
                        "[StandCfg] Size mismatch: joints=" << n << " pos=" << standTargetPos_.size()
                                                            << " kp=" << standKp_.size() << " kd=" << standKd_.size());
    return false;
  }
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
  maxTiltCos_ = std::cos(std::clamp(maxTiltDeg_, 1.0, 89.0) * M_PI / 180.0);

  RCLCPP_INFO_STREAM(get_node()->get_logger(),
                     "[SafetyCfg] tilt_protection=" << (tiltProtectionEnabled_ ? "ON" : "OFF")
                                                    << ", max_tilt_deg=" << maxTiltDeg_
                                                    << ", hold_cycles=" << tiltHoldCycles_
                                                    << ", damping_kd=" << fallDampingKd_);

  if (static_cast<int>(joint_names_.size()) != kNumRobotJoints) {
    RCLCPP_ERROR_STREAM(get_node()->get_logger(),
                        "[RLControllerBase] Expected " << kNumRobotJoints << " joints, got " << joint_names_.size());
    return CallbackReturn::FAILURE;
  }
  if (!loadStandCfg() || !configurePolicies()) {
    return CallbackReturn::FAILURE;
  }

  switchTime_ = rclcpp::Clock(RCL_ROS_TIME).now();
  interpStartPos_.assign(joint_names_.size(), 0.0);

  // Telemetry publishers
  realJointPosPublisher_ = get_node()->create_publisher<std_msgs::msg::Float64MultiArray>("data_analysis/real_joint_pos", 1);
  realJointVelPublisher_ = get_node()->create_publisher<std_msgs::msg::Float64MultiArray>("data_analysis/real_joint_vel", 1);
  realJointTorquePublisher_ = get_node()->create_publisher<std_msgs::msg::Float64MultiArray>("data_analysis/real_joint_torque", 1);
  rlPlannedJointPosPublisher_ = get_node()->create_publisher<std_msgs::msg::Float64MultiArray>("data_analysis/rl_planned_joint_pos", 1);
  rlPlannedJointVelPublisher_ = get_node()->create_publisher<std_msgs::msg::Float64MultiArray>("data_analysis/rl_planned_joint_vel", 1);
  rlPlannedTorquePublisher_ = get_node()->create_publisher<std_msgs::msg::Float64MultiArray>("data_analysis/rl_planned_joint_torque", 1);
  realImuAngularVelPublisher_ = get_node()->create_publisher<std_msgs::msg::Float64MultiArray>("data_analysis/imu_angular_vel", 1);
  realImuLinearAccPublisher_ = get_node()->create_publisher<std_msgs::msg::Float64MultiArray>("data_analysis/imu_linear_acc", 1);
  realImuEulerXyzPublisher_ = get_node()->create_publisher<std_msgs::msg::Float64MultiArray>("data_analysis/imu_euler_xyz", 1);
  simResetPublisher_ = get_node()->create_publisher<std_msgs::msg::Empty>("/aima/sim/reset", 1);

  // Subscriptions
  cmdVelSub_ = get_node()->create_subscription<geometry_msgs::msg::Twist>(
      "/cmd_vel", 1, std::bind(&RLControllerBase::cmdVelCallback, this, std::placeholders::_1));
  joyInfoSub_ = get_node()->create_subscription<sensor_msgs::msg::Joy>(
      "/joy", 1, std::bind(&RLControllerBase::joyInfoCallback, this, std::placeholders::_1));

  emgStopSub_ = get_node()->create_subscription<std_msgs::msg::Float32>(
      "/emergency_stop", 1, [this](const std_msgs::msg::Float32::SharedPtr msg) {
        if (!msg || msg->data > 0.0F) {
          emergency_stop_ = true;
          RCLCPP_WARN_STREAM(get_node()->get_logger(), "Emergency Stop triggered -> DAMPING");
        }
      });

  // DEFAULT/DAMPING -> LIE (smooth ramp), ANY active mode -> DEFAULT
  startCtrlSub_ = get_node()->create_subscription<std_msgs::msg::Float32>(
      "/start_control", 1, [this](const std_msgs::msg::Float32::SharedPtr msg) {
        if (msg && msg->data <= 0.0F) {
          start_control_latched_ = false;
          return;
        }
        if (start_control_latched_.exchange(true)) {
          return;
        }
        const auto now = rclcpp::Clock(RCL_ROS_TIME).now();
        if (now - switchTime_ <= rclcpp::Duration(0, kModeSwitchDebounceNs)) {
          return;
        }
        if (!start_control_) {
          start_control_ = true;
          interpPercent_ = 0.0;
          for (size_t i = 0; i < hybridJointHandles_.size(); ++i) {
            interpStartPos_[i] = hybridJointHandles_[i]->getPosCurr();
          }
          mode_ = Mode::LIE;
          RCLCPP_INFO_STREAM(get_node()->get_logger(), "Start Control -> LIE");
        } else {
          start_control_ = false;
          mode_ = Mode::DEFAULT;
          RCLCPP_INFO_STREAM(get_node()->get_logger(), "Stop Control -> DEFAULT");
        }
        switchTime_ = now;
      });

  // LIE <-> STAND
  switchModeSub_ = get_node()->create_subscription<std_msgs::msg::Float32>(
      "/switch_mode", 1, [this](const std_msgs::msg::Float32::SharedPtr msg) {
        if (msg && msg->data <= 0.0F) {
          switch_mode_latched_ = false;
          return;
        }
        if (switch_mode_latched_.exchange(true)) {
          return;
        }
        const auto now = rclcpp::Clock(RCL_ROS_TIME).now();
        if (now - switchTime_ <= rclcpp::Duration(0, kModeSwitchDebounceNs) || !start_control_) {
          return;
        }
        if (mode_ == Mode::STAND) {
          interpPercent_ = 0.0;
          for (size_t i = 0; i < hybridJointHandles_.size(); ++i) {
            interpStartPos_[i] = hybridJointHandles_[i]->getPosCurr();
          }
          mode_ = Mode::LIE;
          RCLCPP_INFO_STREAM(get_node()->get_logger(), "STAND -> LIE");
        } else if (mode_ == Mode::LIE) {
          interpPercent_ = 0.0;
          for (size_t i = 0; i < hybridJointHandles_.size(); ++i) {
            interpStartPos_[i] = hybridJointHandles_[i]->getPosCurr();
          }
          tiltProtectionArmed_ = false;
          tiltExceedCount_ = 0;
          mode_ = Mode::STAND;
          RCLCPP_INFO_STREAM(get_node()->get_logger(), "LIE -> STAND");
        }
        switchTime_ = now;
      });

  // STAND -> WALK
  walkModeSub_ = get_node()->create_subscription<std_msgs::msg::Float32>(
      "/walk_mode", 1, [this](const std_msgs::msg::Float32::SharedPtr msg) {
        if (msg && msg->data <= 0.0F) {
          walk_mode_latched_ = false;
          return;
        }
        if (walk_mode_latched_.exchange(true)) {
          return;
        }
        const auto now = rclcpp::Clock(RCL_ROS_TIME).now();
        if (now - switchTime_ <= rclcpp::Duration(0, kModeSwitchDebounceNs)) {
          return;
        }
        if (mode_ == Mode::STAND) {
          simResetPublisher_->publish(std_msgs::msg::Empty{});
          loopCount_ = 0;
          tiltProtectionArmed_ = false;
          tiltExceedCount_ = 0;
          onEnterWalk(false);
          mode_ = Mode::WALK;
          RCLCPP_INFO_STREAM(get_node()->get_logger(), "STAND -> WALK (published /aima/sim/reset)");
        }
        switchTime_ = now;
      });

  // WALK -> STAND (safe policy exit) or DEFAULT -> LIE
  positionCtrlSub_ = get_node()->create_subscription<std_msgs::msg::Float32>(
      "/position_control", 1, [this](const std_msgs::msg::Float32::SharedPtr msg) {
        if (msg && msg->data <= 0.0F) {
          position_control_latched_ = false;
          return;
        }
        if (position_control_latched_.exchange(true)) {
          return;
        }
        const auto now = rclcpp::Clock(RCL_ROS_TIME).now();
        if (now - switchTime_ <= rclcpp::Duration(0, kModeSwitchDebounceNs)) {
          return;
        }
        if (mode_ == Mode::WALK) {
          interpPercent_ = 0.0;
          for (size_t i = 0; i < hybridJointHandles_.size(); ++i) {
            interpStartPos_[i] = hybridJointHandles_[i]->getPosCurr();
          }
          mode_ = Mode::STAND;
          RCLCPP_INFO_STREAM(get_node()->get_logger(), "WALK -> STAND");
        } else if (mode_ == Mode::DEFAULT) {
          start_control_ = true;
          interpPercent_ = 0.0;
          for (size_t i = 0; i < hybridJointHandles_.size(); ++i) {
            interpStartPos_[i] = hybridJointHandles_[i]->getPosCurr();
          }
          mode_ = Mode::LIE;
          RCLCPP_INFO_STREAM(get_node()->get_logger(), "DEFAULT -> LIE");
        }
        switchTime_ = now;
      });

  RCLCPP_INFO_STREAM(get_node()->get_logger(), "[RLControllerBase] Initialized cleanly.");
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

void RLControllerBase::starting() {
  updateStateEstimation(get_node()->now(), rclcpp::Duration::from_seconds(0.002));
  for (size_t i = 0; i < hybridJointHandles_.size(); ++i) {
    interpStartPos_[i] = hybridJointHandles_[i]->getPosCurr();
  }
  interpPercent_ = 0.0;
  mode_ = Mode::DEFAULT;
  start_control_ = false;
  loopCount_ = 0;
  tiltProtectionArmed_ = false;
  tiltExceedCount_ = 0;
}

controller_interface::return_type RLControllerBase::update(const rclcpp::Time& time, const rclcpp::Duration& period) {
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

  if (checkTiltProtection()) {
    start_control_ = false;
    tiltProtectionArmed_ = false;
    tiltExceedCount_ = 0;
    mode_ = Mode::DAMPING;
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
    case Mode::WALK:
      handleWalkMode();
      break;
  }

  if (emergency_stop_) {
    emergency_stop_ = false;
    start_control_ = false;
    tiltProtectionArmed_ = false;
    tiltExceedCount_ = 0;
    mode_ = Mode::DAMPING;
    handleDampingMode();
  }

  ++loopCount_;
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

bool RLControllerBase::checkTiltProtection() {
  if (!tiltProtectionEnabled_) {
    return false;
  }
  const bool active = (mode_ == Mode::STAND || mode_ == Mode::WALK);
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
  vector_t jointPos(n), jointVel(n), jointTor(n), posDes(n), velDes(n), outputTorque(n);

  for (size_t i = 0; i < n; ++i) {
    jointPos(i) = hybridJointHandles_[i]->getPosCurr();
    jointVel(i) = hybridJointHandles_[i]->getVelCurr();
    jointTor(i) = hybridJointHandles_[i]->getTauCurr();
    posDes(i) = hybridJointHandles_[i]->getPosDes();
    velDes(i) = hybridJointHandles_[i]->getVelDes();
    outputTorque(i) = hybridJointHandles_[i]->getFeedforward() +
                      hybridJointHandles_[i]->getKp() * (posDes(i) - jointPos(i)) +
                      hybridJointHandles_[i]->getKd() * (velDes(i) - jointVel(i));
  }

  quaternion_t quat;
  quat.x() = imuData_.orientation.x;
  quat.y() = imuData_.orientation.y;
  quat.z() = imuData_.orientation.z;
  quat.w() = imuData_.orientation.w;

  vector3_t angularVel(imuData_.angular_velocity.x, imuData_.angular_velocity.y, imuData_.angular_velocity.z);
  vector3_t linearAccel(imuData_.linear_acceleration.x, imuData_.linear_acceleration.y, imuData_.linear_acceleration.z);

  propri_.jointPos = jointPos;
  propri_.jointVel = jointVel;
  propri_.baseAngVel = angularVel;
  propri_.baseQuat = quat;

  const vector3_t gravityVector(0.0, 0.0, -1.0);
  const vector3_t zyx = quatToZyx(quat);
  propri_.projectedGravity = getRotationMatrixFromZyxEulerAngles(zyx).inverse() * gravityVector;
  propri_.baseEulerXyz = quatToXyz(quat);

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

void RLControllerBase::cmdVelCallback(const geometry_msgs::msg::Twist::SharedPtr msg) {
  rawCommand_.x = static_cast<double>(msg->linear.x);
  rawCommand_.y = static_cast<double>(msg->linear.y);
  rawCommand_.yaw = static_cast<double>(msg->angular.z);
}

void RLControllerBase::joyInfoCallback(const sensor_msgs::msg::Joy::SharedPtr msg) {
  if (msg->buttons.size() > 7 && msg->buttons[7] == 0) start_control_latched_ = false;
  if (msg->buttons.size() > 0 && msg->buttons[0] == 0) switch_mode_latched_ = false;
  if (msg->buttons.size() > 2 && msg->buttons[2] == 0) walk_mode_latched_ = false;
  if (msg->buttons.size() > 3 && msg->buttons[3] == 0) position_control_latched_ = false;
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
