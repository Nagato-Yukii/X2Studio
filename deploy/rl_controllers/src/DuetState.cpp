#include "rl_controllers/DuetState.h"

#include <algorithm>
#include <cmath>
#include <filesystem>

#include <ament_index_cpp/get_package_share_directory.hpp>

namespace legged {

namespace {

constexpr double kDuetColdStartUprightGravityZ = -0.85;
constexpr double kDuetColdStartPosTolerance = 0.20;
constexpr double kDuetColdStartVelTolerance = 0.50;
constexpr int kDuetColdStartMaxWaitLoops = 250;  // 0.5 s at 500 Hz fallback
constexpr float kTwoPi = 6.28318530717958647692F;

Ort::Env& sharedDuetOrtEnv() {
  static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "X2StudioDuetRLController");
  return env;
}

template <std::size_t N>
bool getFloatArray(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node,
                   const std::string& name,
                   std::array<float, N>& out) {
  std::vector<double> values;
  if (!node->get_parameter(name, values) || values.size() != N) {
    return false;
  }
  for (std::size_t i = 0; i < N; ++i) {
    if (!std::isfinite(values[i])) {
      return false;
    }
    out[i] = static_cast<float>(values[i]);
  }
  return true;
}

template <std::size_t N>
bool getIntArray(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node,
                 const std::string& name,
                 std::array<int, N>& out) {
  std::vector<int64_t> values;
  if (!node->get_parameter(name, values) || values.size() != N) {
    return false;
  }
  for (std::size_t i = 0; i < N; ++i) {
    out[i] = static_cast<int>(values[i]);
  }
  return true;
}

// Live Newton MJWarp entity-order defaults from models/duet/deploy_manifest.yaml
std::vector<int64_t> defaultObsToMj30() {
  return {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 29,
          15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28};
}

std::vector<int64_t> defaultRlToMj13() {
  return {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14};
}

std::vector<int64_t> defaultUpperToMj17() {
  return {12, 13, 29, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28};
}

std::vector<double> defaultRlPos13() {
  return {-0.25, 0.0, 0.0, 0.45, -0.20, 0.0,
          -0.25, 0.0, 0.0, 0.45, -0.20, 0.0,
          0.0};
}

std::vector<double> defaultRlKp13() {
  return {133.241870, 133.241870, 133.241870, 133.241870, 33.615754, 12.804825,
          133.241870, 133.241870, 133.241870, 133.241870, 33.615754, 12.804825,
          12.804825};
}

std::vector<double> defaultRlKd13() {
  return {8.482441, 8.482441, 8.482441, 8.482441, 2.140045, 0.815180,
          8.482441, 8.482441, 8.482441, 8.482441, 2.140045, 0.815180,
          0.815180};
}

std::vector<double> defaultRlActionScale13() {
  return {0.202639, 0.202639, 0.202639, 0.202639, 0.240958, 0.421716,
          0.202639, 0.202639, 0.202639, 0.202639, 0.240958, 0.421716,
          0.843432};
}

// Order matches defaultUpperToMj17:
// [waist_yaw, waist_pitch, head_yaw, L_sh_p, L_sh_r, L_sh_y, L_elb, L_w_y, L_w_p, L_w_r,
//  R_sh_p, R_sh_r, R_sh_y, R_elb, R_w_y, R_w_p, R_w_r]
std::vector<double> defaultUpperPos17() {
  return {0.0, 0.0, 0.0,
          0.40, 0.20, 0.0, -1.20, 0.0, 0.0, 0.0,
          0.40, -0.20, 0.0, -1.20, 0.0, 0.0, 0.0};
}

// Outstretched horizontal forward arms ("把手伸平"), safely within X2 DUET workspace
std::vector<double> defaultArmExtendPos17() {
  return {0.0, 0.0, 0.0,
          -1.50, 0.15, 0.0, -0.25, 0.0, 0.0, 0.0,
          -1.50, -0.15, 0.0, -0.25, 0.0, 0.0, 0.0};
}

std::vector<double> defaultUpperKp17() {
  return {133.241870, 40.0, 8.0,
          33.615754, 33.615754, 12.804825, 12.804825, 12.804825, 10.0, 10.0,
          33.615754, 33.615754, 12.804825, 12.804825, 12.804825, 10.0, 10.0};
}

std::vector<double> defaultUpperKd17() {
  return {8.482441, 2.5, 0.5,
          2.140045, 2.140045, 0.815180, 0.815180, 0.815180, 0.5, 0.5,
          2.140045, 2.140045, 0.815180, 0.815180, 0.815180, 0.5, 0.5};
}

}  // namespace

DuetState::DuetState()
    : duet_memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
  resetPolicyState();
}

bool DuetState::configure(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node) {
  duet_logger_ = node->get_logger();
  if (!loadDuetCfg(node)) {
    return false;
  }
  if (!duet_enabled_) {
    RCLCPP_INFO_STREAM(duet_logger_, "[" << policyName() << "] Disabled; skipping model load.");
    return true;
  }
  duet_obs_flat_.assign(static_cast<std::size_t>(kInputSize), 0.0F);
  if (!loadDuetModel()) {
    return false;
  }

  height_sub_ = node->create_subscription<std_msgs::msg::Float32>(
      "/duet_body_height", 10, [this](const std_msgs::msg::Float32::SharedPtr msg) {
        if (msg && std::isfinite(msg->data)) {
          const float h = std::clamp(msg->data, stand_height_min_, stand_height_max_);
          requested_height_.store(h, std::memory_order_relaxed);
        }
      });

  arm_extend_sub_ = node->create_subscription<std_msgs::msg::Float32>(
      "/duet_arm_extend", 10, [this](const std_msgs::msg::Float32::SharedPtr msg) {
        if (msg && std::isfinite(msg->data)) {
          const bool extend = (msg->data > 0.5F);
          arm_extend_requested_.store(extend, std::memory_order_relaxed);
          RCLCPP_INFO_STREAM(duet_logger_,
                             "[DUET] Arm extend target -> " << (extend ? "EXTENDED (flat)" : "DEFAULT"));
        }
      });

  return true;
}

bool DuetState::loadDuetCfg(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node) {
  const std::string p = cfgPrefix() + ".";
  declareIfMissing<bool>(node, p + "enabled", true);
  node->get_parameter(p + "enabled", duet_enabled_);
  if (!duet_enabled_) {
    return true;
  }

  declareIfMissing<std::string>(node, p + "policy_file", "");
  declareIfMissing<int>(node, p + "decimation", duet_decimation_);
  declareIfMissing<double>(node, p + "control_dt_s", static_cast<double>(control_dt_s_));
  declareIfMissing<int>(node, p + "gait_period_steps", gait_period_steps_);
  declareIfMissing<double>(node, p + "ang_vel_scale", static_cast<double>(duet_ang_vel_scale_));
  declareIfMissing<double>(node, p + "dof_vel_scale", static_cast<double>(duet_dof_vel_scale_));
  declareIfMissing<double>(node, p + "cmd_vx_min", static_cast<double>(duet_cmd_vx_min_));
  declareIfMissing<double>(node, p + "cmd_vx_max", static_cast<double>(duet_cmd_vx_max_));
  declareIfMissing<double>(node, p + "cmd_vy_max", static_cast<double>(duet_cmd_vy_max_));
  declareIfMissing<double>(node, p + "cmd_wz_max", static_cast<double>(duet_cmd_wz_max_));
  declareIfMissing<double>(node, p + "cmd_deadzone", static_cast<double>(duet_cmd_deadzone_));
  declareIfMissing<double>(node, p + "moving_norm_threshold", static_cast<double>(moving_norm_threshold_));
  declareIfMissing<double>(node, p + "stand_height_min", static_cast<double>(stand_height_min_));
  declareIfMissing<double>(node, p + "stand_height_max", static_cast<double>(stand_height_max_));
  declareIfMissing<double>(node, p + "walk_height_min", static_cast<double>(walk_height_min_));
  declareIfMissing<double>(node, p + "walk_height_max", static_cast<double>(walk_height_max_));
  declareIfMissing<double>(node, p + "default_stand_height", static_cast<double>(default_stand_height_));
  declareIfMissing<double>(node, p + "height_slew_rate", static_cast<double>(height_slew_rate_));
  declareIfMissing<double>(node, p + "upper_slew_rate", static_cast<double>(upper_slew_rate_));
  declareIfMissing<int>(node, p + "dummy_mujoco_idx", dummy_mujoco_idx_);
  declareIfMissing<double>(node, p + "dummy_kp", static_cast<double>(dummy_kp_));
  declareIfMissing<double>(node, p + "dummy_kd", static_cast<double>(dummy_kd_));

  declareIfMissing<std::vector<int64_t>>(node, p + "obs_to_mujoco_idx", defaultObsToMj30());
  declareIfMissing<std::vector<int64_t>>(node, p + "rl_to_mujoco_idx", defaultRlToMj13());
  declareIfMissing<std::vector<int64_t>>(node, p + "upper_to_mujoco_idx", defaultUpperToMj17());
  declareIfMissing<std::vector<double>>(node, p + "rl_default_pos", defaultRlPos13());
  declareIfMissing<std::vector<double>>(node, p + "rl_kp", defaultRlKp13());
  declareIfMissing<std::vector<double>>(node, p + "rl_kd", defaultRlKd13());
  declareIfMissing<std::vector<double>>(node, p + "rl_action_scale", defaultRlActionScale13());
  declareIfMissing<std::vector<double>>(node, p + "upper_default_pos", defaultUpperPos17());
  declareIfMissing<std::vector<double>>(node, p + "arm_extend_pos", defaultArmExtendPos17());
  declareIfMissing<std::vector<double>>(node, p + "upper_kp", defaultUpperKp17());
  declareIfMissing<std::vector<double>>(node, p + "upper_kd", defaultUpperKd17());

  // Upper-body disturbance / gravity compensator (outputs kp, kd, target_angle)
  declareIfMissing<bool>(node, p + "upper_comp_enabled", true);
  declareIfMissing<bool>(node, p + "upper_comp_world_level_enabled", true);
  declareIfMissing<double>(node, p + "upper_comp_world_level_max_rad", 0.26);
  declareIfMissing<double>(node, p + "upper_comp_world_level_lpf_hz", 3.0);
  declareIfMissing<double>(node, p + "upper_comp_deadband_rad", 0.003);
  declareIfMissing<double>(node, p + "upper_comp_lpf_cutoff_hz", 8.0);
  declareIfMissing<double>(node, p + "upper_comp_vel_gate_rad_s", 0.35);
  declareIfMissing<std::vector<double>>(
      node, p + "upper_comp_kp_scale",
      std::vector<double>{1.0, 1.8, 1.0, 1.5, 1.5, 1.5, 2.0, 1.0, 1.0, 1.0, 1.5, 1.5, 1.5, 2.0, 1.0, 1.0, 1.0});
  declareIfMissing<std::vector<double>>(
      node, p + "upper_comp_kd_scale",
      std::vector<double>{1.2, 2.5, 1.2, 2.0, 2.0, 2.0, 2.5, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.5, 1.0, 1.0, 1.0});
  declareIfMissing<std::vector<double>>(
      node, p + "upper_comp_ki",
      std::vector<double>{0.8, 0.4, 0.5, 1.5, 1.5, 1.2, 1.5, 0.0, 0.0, 0.0, 1.5, 1.5, 1.2, 1.5, 0.0, 0.0, 0.0});
  declareIfMissing<std::vector<double>>(
      node, p + "upper_comp_max_rad",
      std::vector<double>{0.25, 0.45, 0.15, 0.48, 0.48, 0.65, 0.63, 0.60, 0.20, 0.20, 0.48, 0.48, 0.65, 0.63, 0.60, 0.20, 0.20});

  if (!node->get_parameter(p + "policy_file", duet_policy_file_) || duet_policy_file_.empty()) {
    RCLCPP_ERROR_STREAM(duet_logger_, "[DUET] Missing " << p << "policy_file.");
    return false;
  }

  node->get_parameter(p + "decimation", duet_decimation_);
  node->get_parameter(p + "gait_period_steps", gait_period_steps_);
  node->get_parameter(p + "dummy_mujoco_idx", dummy_mujoco_idx_);
  double tmp = 0.0;
  if (node->get_parameter(p + "control_dt_s", tmp)) control_dt_s_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "ang_vel_scale", tmp)) duet_ang_vel_scale_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "dof_vel_scale", tmp)) duet_dof_vel_scale_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "cmd_vx_min", tmp)) duet_cmd_vx_min_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "cmd_vx_max", tmp)) duet_cmd_vx_max_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "cmd_vy_max", tmp)) duet_cmd_vy_max_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "cmd_wz_max", tmp)) duet_cmd_wz_max_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "cmd_deadzone", tmp)) duet_cmd_deadzone_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "moving_norm_threshold", tmp)) moving_norm_threshold_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "stand_height_min", tmp)) stand_height_min_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "stand_height_max", tmp)) stand_height_max_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "walk_height_min", tmp)) walk_height_min_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "walk_height_max", tmp)) walk_height_max_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "default_stand_height", tmp)) default_stand_height_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "height_slew_rate", tmp)) height_slew_rate_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "upper_slew_rate", tmp)) upper_slew_rate_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "dummy_kp", tmp)) dummy_kp_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "dummy_kd", tmp)) dummy_kd_ = static_cast<float>(tmp);

  if (duet_decimation_ <= 0 || gait_period_steps_ <= 0 || control_dt_s_ <= 0.0F ||
      duet_cmd_vx_min_ > duet_cmd_vx_max_ || stand_height_min_ > stand_height_max_ ||
      walk_height_min_ > walk_height_max_) {
    RCLCPP_ERROR_STREAM(duet_logger_, "[DUET] Invalid scalar/range parameters.");
    return false;
  }

  if (!getIntArray(node, p + "obs_to_mujoco_idx", obs_to_mujoco_idx_) ||
      !getIntArray(node, p + "rl_to_mujoco_idx", rl_to_mujoco_idx_) ||
      !getIntArray(node, p + "upper_to_mujoco_idx", upper_to_mujoco_idx_) ||
      !getFloatArray(node, p + "rl_default_pos", rl_default_pos_) ||
      !getFloatArray(node, p + "rl_kp", rl_kp_) ||
      !getFloatArray(node, p + "rl_kd", rl_kd_) ||
      !getFloatArray(node, p + "rl_action_scale", rl_action_scale_) ||
      !getFloatArray(node, p + "upper_default_pos", upper_default_pos_) ||
      !getFloatArray(node, p + "arm_extend_pos", arm_extend_pos_) ||
      !getFloatArray(node, p + "upper_kp", upper_kp_) ||
      !getFloatArray(node, p + "upper_kd", upper_kd_)) {
    RCLCPP_ERROR_STREAM(duet_logger_, "[DUET] Failed to load 30-obs / 13-RL / 17-upper array parameters.");
    return false;
  }

  // Build 30-joint obs_default_pos_ in exact entity order from 13 RL + 17 upper defaults
  std::array<float, kNumRobotJoints> default_by_mj{};
  std::array<bool, kNumRobotJoints> seen{};
  for (int i = 0; i < kRlActionSize; ++i) {
    const int mj = rl_to_mujoco_idx_[i];
    if (mj < 0 || mj >= kNumRobotJoints || seen[static_cast<std::size_t>(mj)]) {
      RCLCPP_ERROR_STREAM(duet_logger_, "[DUET] Invalid rl_to_mujoco_idx entry: " << mj);
      return false;
    }
    seen[static_cast<std::size_t>(mj)] = true;
    default_by_mj[static_cast<std::size_t>(mj)] = rl_default_pos_[i];
  }
  waist_pitch_upper_idx_ = -1;
  for (int i = 0; i < kUpperJointSize; ++i) {
    const int mj = upper_to_mujoco_idx_[i];
    if (mj < 0 || mj >= kNumRobotJoints || seen[static_cast<std::size_t>(mj)]) {
      RCLCPP_ERROR_STREAM(duet_logger_, "[DUET] Invalid or overlapping upper_to_mujoco_idx entry: " << mj);
      return false;
    }
    seen[static_cast<std::size_t>(mj)] = true;
    default_by_mj[static_cast<std::size_t>(mj)] = upper_default_pos_[i];
    if (mj == 13) {  // waist_pitch_joint in MuJoCo order
      waist_pitch_upper_idx_ = i;
    }
  }
  for (int i = 0; i < kObsJointSize; ++i) {
    const int mj = obs_to_mujoco_idx_[i];
    if (mj < 0 || mj >= kNumRobotJoints || !seen[static_cast<std::size_t>(mj)]) {
      RCLCPP_ERROR_STREAM(duet_logger_, "[DUET] Invalid obs_to_mujoco_idx entry: " << mj);
      return false;
    }
    obs_default_pos_[i] = default_by_mj[static_cast<std::size_t>(mj)];
  }

  default_stand_height_ = std::clamp(default_stand_height_, stand_height_min_, stand_height_max_);
  requested_height_.store(default_stand_height_, std::memory_order_relaxed);
  current_height_cmd_ = default_stand_height_;

  UpperBodyCompensator<kUpperJointSize>::Config comp_cfg;
  comp_cfg.base_kp = upper_kp_;
  comp_cfg.base_kd = upper_kd_;
  (void)node->get_parameter(p + "upper_comp_enabled", comp_cfg.enabled);
  (void)node->get_parameter(p + "upper_comp_world_level_enabled", world_level_enabled_);
  double comp_tmp = 0.0;
  if (node->get_parameter(p + "upper_comp_world_level_max_rad", comp_tmp)) {
    world_level_max_rad_ = std::max(0.0F, static_cast<float>(comp_tmp));
  }
  if (node->get_parameter(p + "upper_comp_world_level_lpf_hz", comp_tmp)) {
    world_level_lpf_hz_ = std::max(0.2F, static_cast<float>(comp_tmp));
  }
  if (node->get_parameter(p + "upper_comp_deadband_rad", comp_tmp)) comp_cfg.deadband_rad = static_cast<float>(comp_tmp);
  if (node->get_parameter(p + "upper_comp_lpf_cutoff_hz", comp_tmp)) comp_cfg.lpf_cutoff_hz = static_cast<float>(comp_tmp);
  if (node->get_parameter(p + "upper_comp_vel_gate_rad_s", comp_tmp)) comp_cfg.vel_gate_rad_s = static_cast<float>(comp_tmp);
  if (!getFloatArray(node, p + "upper_comp_kp_scale", comp_cfg.kp_scale) ||
      !getFloatArray(node, p + "upper_comp_kd_scale", comp_cfg.kd_scale) ||
      !getFloatArray(node, p + "upper_comp_ki", comp_cfg.ki) ||
      !getFloatArray(node, p + "upper_comp_max_rad", comp_cfg.max_comp_rad)) {
    RCLCPP_ERROR_STREAM(duet_logger_, "[DUET] Failed to load 17-element upper_comp_* array parameters.");
    return false;
  }
  upper_comp_dt_s_ = (duet_decimation_ > 0) ? (control_dt_s_ / static_cast<float>(duet_decimation_)) : 0.002F;
  upper_comp_.configure(comp_cfg);
  RCLCPP_INFO_STREAM(duet_logger_, "[DUET] UpperBodyCompensator=" << (comp_cfg.enabled ? "ON" : "OFF")
                                   << " (dt=" << upper_comp_dt_s_ << "s, lpf=" << comp_cfg.lpf_cutoff_hz << "Hz)");
  return true;
}

bool DuetState::loadDuetModel() {
  std::filesystem::path resolved_path(duet_policy_file_);
  if (resolved_path.is_relative()) {
    const std::string pkg_share = ament_index_cpp::get_package_share_directory("rl_controllers");
    resolved_path = std::filesystem::path(pkg_share) / resolved_path;
  }
  if (!std::filesystem::exists(resolved_path)) {
    RCLCPP_ERROR_STREAM(duet_logger_, "[DUET] ONNX policy file not found: " << resolved_path);
    return false;
  }

  try {
    duet_session_.reset();
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(1);
    opts.SetInterOpNumThreads(1);
    opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    duet_session_ = std::make_unique<Ort::Session>(sharedDuetOrtEnv(), resolved_path.c_str(), opts);

    Ort::AllocatorWithDefaultOptions allocator;
    duet_input_names_.clear();
    duet_output_names_.clear();
    duet_input_name_storage_.clear();
    duet_output_name_storage_.clear();

    if (duet_session_->GetInputCount() != 1 || duet_session_->GetOutputCount() != 1) {
      RCLCPP_ERROR_STREAM(duet_logger_, "[DUET] ONNX model must have 1 input and 1 output.");
      return false;
    }

    const Ort::TypeInfo in_type_info = duet_session_->GetInputTypeInfo(0);
    const Ort::TypeInfo out_type_info = duet_session_->GetOutputTypeInfo(0);
    const auto in_info = in_type_info.GetTensorTypeAndShapeInfo();
    const auto out_info = out_type_info.GetTensorTypeAndShapeInfo();
    const auto in_shape = in_info.GetShape();
    const auto out_shape = out_info.GetShape();

    const bool dtype_ok = (in_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) &&
                          (out_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    const bool in_ok = (in_shape.size() == 2) && (in_shape[0] == 1 || in_shape[0] == -1) && (in_shape[1] == kInputSize);
    const bool out_ok =
        (out_shape.size() == 2) && (out_shape[0] == 1 || out_shape[0] == -1) && (out_shape[1] == kRlActionSize);
    if (!dtype_ok || !in_ok || !out_ok) {
      RCLCPP_ERROR_STREAM(duet_logger_, "[DUET] ONNX ABI mismatch: expected float32 [1," << kInputSize
                                        << "] -> float32 [1," << kRlActionSize << "].");
      return false;
    }

    duet_input_name_storage_.push_back(duet_session_->GetInputNameAllocated(0, allocator));
    duet_input_names_.push_back(duet_input_name_storage_.back().get());
    duet_output_name_storage_.push_back(duet_session_->GetOutputNameAllocated(0, allocator));
    duet_output_names_.push_back(duet_output_name_storage_.back().get());

    // Warm up ORT arena & ARM NEON kernels at load time to avoid first-step latency spike.
    {
      std::vector<float> dummy_in(static_cast<std::size_t>(kInputSize), 0.0F);
      const std::array<int64_t, 2> shape{1, static_cast<int64_t>(kInputSize)};
      Ort::Value dummy_tensor = Ort::Value::CreateTensor<float>(
          duet_memory_info_, dummy_in.data(), dummy_in.size(), shape.data(), shape.size());
      Ort::RunOptions run_opts;
      (void)duet_session_->Run(run_opts, duet_input_names_.data(), &dummy_tensor, 1, duet_output_names_.data(), 1);
    }

    duet_model_loaded_ = true;
    RCLCPP_INFO_STREAM(duet_logger_, "[DUET] Loaded ONNX policy: " << resolved_path
                                     << " (in=" << duet_input_names_[0] << "[1," << kInputSize << "], out="
                                     << duet_output_names_[0] << "[1," << kRlActionSize << "], vx=["
                                     << duet_cmd_vx_min_ << "," << duet_cmd_vx_max_ << "], vy=+/-" << duet_cmd_vy_max_
                                     << ", wz=+/-" << duet_cmd_wz_max_ << ", stand_h=[" << stand_height_min_ << ","
                                     << stand_height_max_ << "], walk_h=[" << walk_height_min_ << ","
                                     << walk_height_max_ << "])");
    return true;
  } catch (const Ort::Exception& e) {
    RCLCPP_ERROR_STREAM(duet_logger_, "[DUET] ONNX Runtime error: " << e.what());
    return false;
  }
}

void DuetState::resetPolicyState() {
  for (auto& f : hist_ang_vel_) f.fill(0.0F);
  for (auto& f : hist_gravity_) f = {0.0F, 0.0F, -1.0F};
  for (auto& f : hist_cmd_) f.fill(0.0F);
  hist_height_.fill(default_stand_height_);
  for (auto& f : hist_phase_) f.fill(0.0F);
  for (auto& f : hist_q_rel_) f.fill(0.0F);
  for (auto& f : hist_qd_rel_) f.fill(0.0F);
  for (auto& f : hist_last_act_) f.fill(0.0F);
  duet_policy_step_ = 0;
  world_level_pitch_lp_ = 0.0F;
  upper_comp_.reset();
}

void DuetState::onEnter(const rclcpp::Time& /*now*/, bool hot_switch) {
  duet_first_obs_ = true;
  duet_pending_cold_start_ = !hot_switch;
  duet_cold_start_wait_loops_ = 0;
  duet_inference_error_logged_ = false;
  duet_invalid_value_logged_ = false;
  duet_loop_count_ = 0;
  rl_action_.fill(0.0F);
  rl_last_action_.fill(0.0F);
  rl_target_q_ = rl_default_pos_;
  upper_target_q_ = upper_default_pos_;
  arm_extend_requested_.store(false, std::memory_order_relaxed);
  requested_height_.store(default_stand_height_, std::memory_order_relaxed);
  current_height_cmd_ = default_stand_height_;
  std::fill(duet_obs_flat_.begin(), duet_obs_flat_.end(), 0.0F);
  resetPolicyState();
}

std::array<float, 3> DuetState::computeDuetCommand(const Command& raw_command) const {
  float vx = std::clamp(sanitizeFinite(static_cast<float>(raw_command.x.load()), 0.0F),
                        duet_cmd_vx_min_, duet_cmd_vx_max_);
  float vy = std::clamp(sanitizeFinite(static_cast<float>(raw_command.y.load()), 0.0F),
                        -duet_cmd_vy_max_, duet_cmd_vy_max_);
  float wz = std::clamp(sanitizeFinite(static_cast<float>(raw_command.yaw.load()), 0.0F),
                        -duet_cmd_wz_max_, duet_cmd_wz_max_);
  const float norm3 = std::sqrt(vx * vx + vy * vy + wz * wz);
  if ((std::hypot(vx, vy) < duet_cmd_deadzone_ && std::fabs(wz) < duet_cmd_deadzone_) ||
      norm3 <= moving_norm_threshold_) {
    vx = 0.0F;
    vy = 0.0F;
    wz = 0.0F;
  }
  return {vx, vy, wz};
}

void DuetState::buildAndFlattenObservation(
    const Proprioception& propri,
    const Command& raw_command,
    const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles,
    std::vector<float>& obs_flat) {
  updateTargetsAndObservation(propri, raw_command, joint_handles);
  obs_flat = duet_obs_flat_;
}

void DuetState::updateTargetsAndObservation(
    const Proprioception& propri,
    const Command& raw_command,
    const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles) {
  std::array<float, 3> cur_cmd = computeDuetCommand(raw_command);
  const float cmd_norm = std::sqrt(cur_cmd[0] * cur_cmd[0] + cur_cmd[1] * cur_cmd[1] + cur_cmd[2] * cur_cmd[2]);
  const bool raw_moving = (cmd_norm > moving_norm_threshold_);

  // 1. Update body height target with mode-dependent clamps & smooth slew rate.
  //    While transitioning from standing into walking, hold velocity at zero until
  //    current_height_cmd_ enters [walk_height_min_, walk_height_max_] so the policy
  //    never receives an out-of-range walking height observation.
  const float raw_h = requested_height_.load(std::memory_order_relaxed);
  const float target_h = raw_moving ? std::clamp(raw_h, walk_height_min_, walk_height_max_)
                                    : std::clamp(raw_h, stand_height_min_, stand_height_max_);
  const float max_dh = height_slew_rate_ * control_dt_s_;
  if (std::fabs(target_h - current_height_cmd_) <= max_dh) {
    current_height_cmd_ = target_h;
  } else {
    current_height_cmd_ += (target_h > current_height_cmd_) ? max_dh : -max_dh;
  }
  current_height_cmd_ = std::clamp(current_height_cmd_, stand_height_min_, stand_height_max_);

  const bool height_ready_for_walk =
      (current_height_cmd_ >= walk_height_min_) && (current_height_cmd_ <= walk_height_max_);
  const bool moving = raw_moving && height_ready_for_walk;
  if (!moving) {
    cur_cmd = {0.0F, 0.0F, 0.0F};
  }
  const float obs_height_cmd =
      moving ? std::clamp(current_height_cmd_, walk_height_min_, walk_height_max_)
             : std::clamp(current_height_cmd_, stand_height_min_, stand_height_max_);

  // 2. Update 17-DoF upper-body targets smoothly (default vs arm-extend, optional IMU world-level torso pitch)
  const float gx_grav = sanitizeFinite(static_cast<float>(propri.projectedGravity(0)), 0.0F);
  const float gz_grav = sanitizeFinite(static_cast<float>(propri.projectedGravity(2)), -1.0F);
  // projectedGravity = R_y(pitch)^T * [0, 0, -1]^T = [sin(pitch), 0, -cos(pitch)]^T
  // pitch > 0 means pelvis tilted forward, pitch < 0 means pelvis leaning backward.
  const float pelvis_pitch_raw = std::atan2(gx_grav, -gz_grav);
  const float omega_lvl = kTwoPi * world_level_lpf_hz_;
  const float alpha_lvl = (omega_lvl * control_dt_s_) / (1.0F + omega_lvl * control_dt_s_);
  world_level_pitch_lp_ += alpha_lvl * (pelvis_pitch_raw - world_level_pitch_lp_);

  const bool extend = arm_extend_requested_.load(std::memory_order_relaxed);
  const auto& desired_upper = extend ? arm_extend_pos_ : upper_default_pos_;
  const float max_dq = upper_slew_rate_ * control_dt_s_;
  for (int i = 0; i < kUpperJointSize; ++i) {
    float goal = desired_upper[i];
    if (world_level_enabled_ && i == waist_pitch_upper_idx_) {
      // Counteract pelvis lean so torso stays world-vertical (and outstretched arms stay parallel to ground)
      const float pitch_comp = std::clamp(world_level_pitch_lp_, -world_level_max_rad_, world_level_max_rad_);
      goal -= pitch_comp;
    }
    upper_target_q_[i] += std::clamp(goal - upper_target_q_[i], -max_dq, max_dq);
  }

  // 3. Gait phase (period_steps = 32 -> 0.64 s, zeroed when standing)
  std::array<float, 2> cur_phase{0.0F, 0.0F};
  if (moving) {
    const float angle = kTwoPi * static_cast<float>(duet_policy_step_ % gait_period_steps_) /
                        static_cast<float>(gait_period_steps_);
    cur_phase[0] = std::sin(angle);
    cur_phase[1] = std::cos(angle);
  }

  const std::array<float, 3> cur_ang_vel{
      sanitizeFinite(static_cast<float>(propri.baseAngVel(0)) * duet_ang_vel_scale_, 0.0F),
      sanitizeFinite(static_cast<float>(propri.baseAngVel(1)) * duet_ang_vel_scale_, 0.0F),
      sanitizeFinite(static_cast<float>(propri.baseAngVel(2)) * duet_ang_vel_scale_, 0.0F)};
  const std::array<float, 3> cur_gravity{
      sanitizeFinite(static_cast<float>(propri.projectedGravity(0)), 0.0F),
      sanitizeFinite(static_cast<float>(propri.projectedGravity(1)), 0.0F),
      sanitizeFinite(static_cast<float>(propri.projectedGravity(2)), -1.0F)};

  std::array<float, kObsJointSize> cur_q_rel{};
  std::array<float, kObsJointSize> cur_qd_rel{};
  for (int i = 0; i < kObsJointSize; ++i) {
    const int mj_idx = obs_to_mujoco_idx_[i];
    const float q = joint_handles[mj_idx]
                        ? sanitizeFinite(static_cast<float>(joint_handles[mj_idx]->getPosCurr()), obs_default_pos_[i])
                        : obs_default_pos_[i];
    const float qd = joint_handles[mj_idx]
                         ? sanitizeFinite(static_cast<float>(joint_handles[mj_idx]->getVelCurr()), 0.0F)
                         : 0.0F;
    cur_q_rel[i] = q - obs_default_pos_[i];
    cur_qd_rel[i] = qd * duet_dof_vel_scale_;
  }

  std::array<float, kRlActionSize> cur_last_act{};
  for (int i = 0; i < kRlActionSize; ++i) {
    cur_last_act[i] = duet_first_obs_ ? 0.0F : sanitizeFinite(rl_last_action_[i], 0.0F);
  }

  if (duet_first_obs_) {
    for (int h = 0; h < kHistorySize; ++h) {
      hist_ang_vel_[h] = cur_ang_vel;
      hist_gravity_[h] = cur_gravity;
      hist_cmd_[h] = cur_cmd;
      hist_height_[h] = obs_height_cmd;
      hist_phase_[h] = cur_phase;
      hist_q_rel_[h] = cur_q_rel;
      hist_qd_rel_[h] = cur_qd_rel;
      hist_last_act_[h] = cur_last_act;
    }
    duet_first_obs_ = false;
  } else {
    for (int h = 0; h < kHistorySize - 1; ++h) {
      hist_ang_vel_[h] = hist_ang_vel_[h + 1];
      hist_gravity_[h] = hist_gravity_[h + 1];
      hist_cmd_[h] = hist_cmd_[h + 1];
      hist_height_[h] = hist_height_[h + 1];
      hist_phase_[h] = hist_phase_[h + 1];
      hist_q_rel_[h] = hist_q_rel_[h + 1];
      hist_qd_rel_[h] = hist_qd_rel_[h + 1];
      hist_last_act_[h] = hist_last_act_[h + 1];
    }
    hist_ang_vel_[kHistorySize - 1] = cur_ang_vel;
    hist_gravity_[kHistorySize - 1] = cur_gravity;
    hist_cmd_[kHistorySize - 1] = cur_cmd;
    hist_height_[kHistorySize - 1] = obs_height_cmd;
    hist_phase_[kHistorySize - 1] = cur_phase;
    hist_q_rel_[kHistorySize - 1] = cur_q_rel;
    hist_qd_rel_[kHistorySize - 1] = cur_qd_rel;
    hist_last_act_[kHistorySize - 1] = cur_last_act;
  }

  // Flatten term-major [0:15, 15:30, 30:45, 45:50, 50:60, 60:210, 210:360, 360:425]
  std::size_t offset = 0;
  for (int h = 0; h < kHistorySize; ++h)
    for (int j = 0; j < 3; ++j) duet_obs_flat_[offset++] = hist_ang_vel_[h][j];
  for (int h = 0; h < kHistorySize; ++h)
    for (int j = 0; j < 3; ++j) duet_obs_flat_[offset++] = hist_gravity_[h][j];
  for (int h = 0; h < kHistorySize; ++h)
    for (int j = 0; j < 3; ++j) duet_obs_flat_[offset++] = hist_cmd_[h][j];
  for (int h = 0; h < kHistorySize; ++h)
    duet_obs_flat_[offset++] = hist_height_[h];
  for (int h = 0; h < kHistorySize; ++h)
    for (int j = 0; j < 2; ++j) duet_obs_flat_[offset++] = hist_phase_[h][j];
  for (int h = 0; h < kHistorySize; ++h)
    for (int j = 0; j < kObsJointSize; ++j) duet_obs_flat_[offset++] = hist_q_rel_[h][j];
  for (int h = 0; h < kHistorySize; ++h)
    for (int j = 0; j < kObsJointSize; ++j) duet_obs_flat_[offset++] = hist_qd_rel_[h][j];
  for (int h = 0; h < kHistorySize; ++h)
    for (int j = 0; j < kRlActionSize; ++j) duet_obs_flat_[offset++] = hist_last_act_[h][j];

  ++duet_policy_step_;
}

void DuetState::runDuetInference() {
  try {
    const std::array<int64_t, 2> input_shape{1, static_cast<int64_t>(kInputSize)};
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        duet_memory_info_, duet_obs_flat_.data(), duet_obs_flat_.size(), input_shape.data(), input_shape.size());
    Ort::RunOptions run_options;
    auto outputs = duet_session_->Run(
        run_options, duet_input_names_.data(), &input_tensor, 1, duet_output_names_.data(), 1);
    const float* raw_out = outputs[0].GetTensorData<float>();
    for (int i = 0; i < kRlActionSize; ++i) {
      rl_action_[i] = sanitizeFinite(raw_out[i], 0.0F);
      rl_last_action_[i] = rl_action_[i];
      rl_target_q_[i] = rl_default_pos_[i] + rl_action_scale_[i] * rl_action_[i];
    }
  } catch (const Ort::Exception& e) {
    if (!duet_inference_error_logged_) {
      RCLCPP_ERROR_STREAM(duet_logger_, "[DUET] ONNX inference failed: " << e.what());
      duet_inference_error_logged_ = true;
    }
    rl_action_.fill(0.0F);
    rl_last_action_.fill(0.0F);
    rl_target_q_ = rl_default_pos_;
  }
}

void DuetState::applyDuetCommands(const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles) {
  for (int i = 0; i < kRlActionSize; ++i) {
    const int mj_idx = rl_to_mujoco_idx_[i];
    if (joint_handles[mj_idx]) {
      joint_handles[mj_idx]->setCommand(rl_target_q_[i], 0.0, rl_kp_[i], rl_kd_[i], 0.0);
    }
  }
  for (int i = 0; i < kUpperJointSize; ++i) {
    const int mj_idx = upper_to_mujoco_idx_[i];
    if (joint_handles[mj_idx]) {
      const float q_meas = static_cast<float>(joint_handles[mj_idx]->getPosCurr());
      const float qd_meas = static_cast<float>(joint_handles[mj_idx]->getVelCurr());
      const auto cmd = upper_comp_.updateJoint(static_cast<std::size_t>(i), upper_target_q_[i], q_meas, qd_meas, upper_comp_dt_s_);
      joint_handles[mj_idx]->setCommand(cmd.target_angle, 0.0, cmd.kp, cmd.kd, 0.0);
    }
  }
  if (dummy_mujoco_idx_ >= 0 && dummy_mujoco_idx_ < static_cast<int>(joint_handles.size()) &&
      joint_handles[dummy_mujoco_idx_]) {
    joint_handles[dummy_mujoco_idx_]->setCommand(0.0, 0.0, dummy_kp_, dummy_kd_, 0.0);
  }
}

void DuetState::step(const rclcpp::Time& /*now*/,
                     const Proprioception& propri,
                     const Command& raw_command,
                     const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles) {
  if (!duet_enabled_ || !duet_model_loaded_) {
    return;
  }
  if (static_cast<int>(joint_handles.size()) < kNumRobotJoints) {
    if (!duet_invalid_value_logged_) {
      RCLCPP_ERROR_STREAM(duet_logger_, "[DUET] Need " << kNumRobotJoints << " joint handles, got "
                                        << joint_handles.size());
      duet_invalid_value_logged_ = true;
    }
    return;
  }

  if (duet_pending_cold_start_) {
    const double gravity_z = propri.projectedGravity(2);
    const bool base_upright = std::isfinite(gravity_z) && (gravity_z < kDuetColdStartUprightGravityZ);
    bool joints_finite = true;
    double max_pos_err = 0.0;
    double max_vel = 0.0;
    for (int i = 0; i < kRlActionSize; ++i) {
      const int mj_idx = rl_to_mujoco_idx_[i];
      if (joint_handles[mj_idx]) {
        const double q = joint_handles[mj_idx]->getPosCurr();
        const double qd = joint_handles[mj_idx]->getVelCurr();
        if (!std::isfinite(q) || !std::isfinite(qd)) {
          joints_finite = false;
          break;
        }
        max_pos_err = std::max(max_pos_err, std::fabs(q - rl_default_pos_[i]));
        max_vel = std::max(max_vel, std::fabs(qd));
      }
    }
    const bool pose_reached =
        base_upright && joints_finite && (max_pos_err < kDuetColdStartPosTolerance) &&
        (max_vel < kDuetColdStartVelTolerance);
    const bool timed_out = base_upright && joints_finite && (++duet_cold_start_wait_loops_ >= kDuetColdStartMaxWaitLoops);

    if (!pose_reached && !timed_out) {
      rl_target_q_ = rl_default_pos_;
      upper_target_q_ = upper_default_pos_;
      applyDuetCommands(joint_handles);
      return;
    }

    duet_pending_cold_start_ = false;
    duet_first_obs_ = true;
    duet_loop_count_ = 0;
    duet_cold_start_wait_loops_ = 0;
    rl_action_.fill(0.0F);
    rl_last_action_.fill(0.0F);
    std::fill(duet_obs_flat_.begin(), duet_obs_flat_.end(), 0.0F);
    resetPolicyState();
    RCLCPP_INFO_STREAM(duet_logger_, "[DUET] Cold start armed ("
                                     << (pose_reached ? "stand pose reached" : "timeout")
                                     << ", gravityZ=" << gravity_z << ", maxPosErr=" << max_pos_err << ")");
  }

  if (duet_loop_count_ % duet_decimation_ == 0) {
    updateTargetsAndObservation(propri, raw_command, joint_handles);
    runDuetInference();
  }

  applyDuetCommands(joint_handles);
  ++duet_loop_count_;
}

}  // namespace legged
