#include "rl_controllers/WalkState.h"

#include <algorithm>
#include <cmath>
#include <filesystem>

#include <ament_index_cpp/get_package_share_directory.hpp>

namespace legged {

namespace {

constexpr double kColdStartUprightGravityZ = -0.85;
constexpr double kColdStartPosTolerance = 0.15;
constexpr double kColdStartVelTolerance = 0.50;
constexpr int kColdStartMaxWaitLoops = 250;  // 0.5 s at 500 Hz fallback

template <typename T>
void declareIfMissing(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node,
                      const std::string& name,
                      const T& default_value) {
  if (!node->has_parameter(name)) {
    node->declare_parameter<T>(name, default_value);
  }
}

template <std::size_t N>
bool getFloatArrayParam(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node,
                        const std::string& name,
                        std::array<float, N>& out) {
  std::vector<double> values;
  if (!node->get_parameter(name, values) || values.size() != N) {
    return false;
  }
  for (std::size_t i = 0; i < N; ++i) {
    out[i] = static_cast<float>(values[i]);
  }
  return true;
}

template <std::size_t N>
bool getIntArrayParam(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node,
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

float sanitizeFinite(float v, float fallback) {
  return std::isfinite(v) ? v : fallback;
}

// Defaults aligned with robot_specs/x2_ultra_spec.yaml (v1.3.0)
std::vector<double> defaultPolicyPos23() {
  return {-0.25, 0.0, 0.0, 0.45, -0.20, 0.0,
          -0.25, 0.0, 0.0, 0.45, -0.20, 0.0,
          0.0,   0.0, 0.0,
          0.40,  0.20, 0.0, -1.20,
          0.40, -0.20, 0.0, -1.20};
}

std::vector<double> defaultPolicyKp23() {
  return {133.241870, 133.241870, 133.241870, 133.241870, 33.615754, 12.804825,
          133.241870, 133.241870, 133.241870, 133.241870, 33.615754, 12.804825,
          133.241870, 12.804825,  12.804825,
          33.615754,  33.615754,  12.804825,  12.804825,
          33.615754,  33.615754,  12.804825,  12.804825};
}

std::vector<double> defaultPolicyKd23() {
  return {8.482441, 8.482441, 8.482441, 8.482441, 2.140045, 0.815180,
          8.482441, 8.482441, 8.482441, 8.482441, 2.140045, 0.815180,
          8.482441, 0.815180, 0.815180,
          2.140045, 2.140045, 0.815180, 0.815180,
          2.140045, 2.140045, 0.815180, 0.815180};
}

std::vector<double> defaultPolicyActionScale23() {
  return {0.202639, 0.202639, 0.202639, 0.202639, 0.240958, 0.421716,
          0.202639, 0.202639, 0.202639, 0.202639, 0.240958, 0.421716,
          0.202639, 0.843432, 0.843432,
          0.240958, 0.240958, 0.421716, 0.421716,
          0.240958, 0.240958, 0.421716, 0.421716};
}

std::vector<int64_t> defaultPolicyToMujocoIdx() {
  return {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 22, 23, 24, 25};
}

std::vector<int64_t> defaultPassiveMujocoIdx() {
  return {19, 20, 21, 26, 27, 28, 29, 30};
}

}  // namespace

WalkState::WalkState()
    : memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {}

bool WalkState::configure(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node) {
  if (!loadCfg(node)) {
    return false;
  }
  if (!enabled_) {
    RCLCPP_INFO_STREAM(node->get_logger(), "[WalkState] Disabled; skipping model load.");
    return true;
  }
  return loadModel(node);
}

bool WalkState::loadCfg(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node) {
  declareIfMissing<bool>(node, "WalkCfg.enabled", true);
  node->get_parameter("WalkCfg.enabled", enabled_);
  if (!enabled_) {
    return true;
  }

  declareIfMissing<std::string>(node, "WalkCfg.policy_file", "");
  declareIfMissing<int>(node, "WalkCfg.decimation", decimation_);
  declareIfMissing<double>(node, "WalkCfg.passive_kd", static_cast<double>(passive_kd_));
  declareIfMissing<double>(node, "WalkCfg.ang_vel_scale", static_cast<double>(ang_vel_scale_));
  declareIfMissing<double>(node, "WalkCfg.dof_vel_scale", static_cast<double>(dof_vel_scale_));
  declareIfMissing<double>(node, "WalkCfg.cmd_vx_min", static_cast<double>(cmd_vx_min_));
  declareIfMissing<double>(node, "WalkCfg.cmd_vx_max", static_cast<double>(cmd_vx_max_));
  declareIfMissing<double>(node, "WalkCfg.cmd_vy_max", static_cast<double>(cmd_vy_max_));
  declareIfMissing<double>(node, "WalkCfg.cmd_wz_max", static_cast<double>(cmd_wz_max_));
  declareIfMissing<double>(node, "WalkCfg.cmd_deadzone", static_cast<double>(cmd_deadzone_));
  declareIfMissing<std::vector<int64_t>>(node, "WalkCfg.policy_to_mujoco_idx", defaultPolicyToMujocoIdx());
  declareIfMissing<std::vector<int64_t>>(node, "WalkCfg.passive_mujoco_idx", defaultPassiveMujocoIdx());
  declareIfMissing<std::vector<double>>(node, "WalkCfg.default_pos", defaultPolicyPos23());
  declareIfMissing<std::vector<double>>(node, "WalkCfg.kp", defaultPolicyKp23());
  declareIfMissing<std::vector<double>>(node, "WalkCfg.kd", defaultPolicyKd23());
  declareIfMissing<std::vector<double>>(node, "WalkCfg.action_scale", defaultPolicyActionScale23());

  if (!node->get_parameter("WalkCfg.policy_file", policy_file_path_) || policy_file_path_.empty()) {
    RCLCPP_ERROR_STREAM(node->get_logger(), "[WalkState] Missing WalkCfg.policy_file.");
    return false;
  }

  node->get_parameter("WalkCfg.decimation", decimation_);
  if (decimation_ <= 0) {
    decimation_ = 10;
  }
  double tmp = 0.0;
  if (node->get_parameter("WalkCfg.passive_kd", tmp)) passive_kd_ = static_cast<float>(tmp);
  if (node->get_parameter("WalkCfg.ang_vel_scale", tmp)) ang_vel_scale_ = static_cast<float>(tmp);
  if (node->get_parameter("WalkCfg.dof_vel_scale", tmp)) dof_vel_scale_ = static_cast<float>(tmp);
  if (node->get_parameter("WalkCfg.cmd_vx_min", tmp)) cmd_vx_min_ = static_cast<float>(tmp);
  if (node->get_parameter("WalkCfg.cmd_vx_max", tmp)) cmd_vx_max_ = static_cast<float>(tmp);
  if (node->get_parameter("WalkCfg.cmd_vy_max", tmp)) cmd_vy_max_ = static_cast<float>(tmp);
  if (node->get_parameter("WalkCfg.cmd_wz_max", tmp)) cmd_wz_max_ = static_cast<float>(tmp);
  if (node->get_parameter("WalkCfg.cmd_deadzone", tmp)) cmd_deadzone_ = static_cast<float>(tmp);

  if (!getIntArrayParam(node, "WalkCfg.policy_to_mujoco_idx", policy_to_mujoco_idx_) ||
      !getIntArrayParam(node, "WalkCfg.passive_mujoco_idx", passive_mujoco_idx_) ||
      !getFloatArrayParam(node, "WalkCfg.default_pos", default_pos_) ||
      !getFloatArrayParam(node, "WalkCfg.kp", kp_) ||
      !getFloatArrayParam(node, "WalkCfg.kd", kd_) ||
      !getFloatArrayParam(node, "WalkCfg.action_scale", action_scale_)) {
    RCLCPP_ERROR_STREAM(node->get_logger(), "[WalkState] Failed to load 23-DoF / 8-passive array parameters.");
    return false;
  }

  for (int idx : policy_to_mujoco_idx_) {
    if (idx < 0 || idx >= kNumRobotJoints) {
      RCLCPP_ERROR_STREAM(node->get_logger(), "[WalkState] Invalid policy_to_mujoco_idx entry: " << idx);
      return false;
    }
  }
  for (int idx : passive_mujoco_idx_) {
    if (idx < 0 || idx >= kNumRobotJoints) {
      RCLCPP_ERROR_STREAM(node->get_logger(), "[WalkState] Invalid passive_mujoco_idx entry: " << idx);
      return false;
    }
  }
  return true;
}

bool WalkState::loadModel(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node) {
  std::filesystem::path resolved_path(policy_file_path_);
  if (resolved_path.is_relative()) {
    const std::string pkg_share = ament_index_cpp::get_package_share_directory("rl_controllers");
    resolved_path = std::filesystem::path(pkg_share) / resolved_path;
  }

  if (!std::filesystem::exists(resolved_path)) {
    RCLCPP_ERROR_STREAM(node->get_logger(), "[WalkState] ONNX policy file not found: " << resolved_path);
    return false;
  }

  try {
    onnx_env_ = std::make_shared<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "X2WalkController");
    Ort::SessionOptions session_opts;
    session_opts.SetIntraOpNumThreads(1);
    session_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = std::make_unique<Ort::Session>(*onnx_env_, resolved_path.c_str(), session_opts);

    Ort::AllocatorWithDefaultOptions allocator;
    input_names_.clear();
    output_names_.clear();
    input_name_storage_.clear();
    output_name_storage_.clear();

    if (session_->GetInputCount() < 1 || session_->GetOutputCount() < 1) {
      RCLCPP_ERROR_STREAM(node->get_logger(), "[WalkState] ONNX model has invalid I/O counts.");
      return false;
    }

    input_name_storage_.push_back(session_->GetInputNameAllocated(0, allocator));
    input_names_.push_back(input_name_storage_.back().get());
    output_name_storage_.push_back(session_->GetOutputNameAllocated(0, allocator));
    output_names_.push_back(output_name_storage_.back().get());

    model_loaded_ = true;
    RCLCPP_INFO_STREAM(node->get_logger(), "[WalkState] Loaded ONNX policy: " << resolved_path
                                                                              << " (in=" << input_names_[0]
                                                                              << ", out=" << output_names_[0] << ")");
    return true;
  } catch (const Ort::Exception& e) {
    RCLCPP_ERROR_STREAM(node->get_logger(), "[WalkState] ONNX Runtime error: " << e.what());
    return false;
  }
}

void WalkState::onEnter(const rclcpp::Time& /*now*/, bool hot_switch) {
  first_obs_ = true;
  pending_cold_start_ = !hot_switch;
  cold_start_wait_loops_ = 0;
  inference_error_logged_ = false;
  invalid_value_logged_ = false;
  loop_count_ = 0;
  action_.fill(0.0F);
  last_action_.fill(0.0F);
  target_q_ = default_pos_;
  for (auto& f : hist_ang_vel_) f.fill(0.0F);
  for (auto& f : hist_gravity_) f = {0.0F, 0.0F, -1.0F};
  for (auto& f : hist_cmd_) f.fill(0.0F);
  for (auto& f : hist_q_rel_) f.fill(0.0F);
  for (auto& f : hist_qd_rel_) f.fill(0.0F);
  for (auto& f : hist_last_act_) f.fill(0.0F);
  obs_flat_.fill(0.0F);
}

void WalkState::buildAndFlattenObservation(
    const Proprioception& propri,
    const Command& raw_command,
    const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles) {
  float vx = std::clamp(static_cast<float>(raw_command.x.load()), cmd_vx_min_, cmd_vx_max_);
  float vy = std::clamp(static_cast<float>(raw_command.y.load()), -cmd_vy_max_, cmd_vy_max_);
  float wz = std::clamp(static_cast<float>(raw_command.yaw.load()), -cmd_wz_max_, cmd_wz_max_);
  if (std::hypot(vx, vy) < cmd_deadzone_ && std::fabs(wz) < cmd_deadzone_) {
    vx = 0.0F;
    vy = 0.0F;
    wz = 0.0F;
  }

  std::array<float, 3> cur_ang_vel{
      sanitizeFinite(static_cast<float>(propri.baseAngVel(0)) * ang_vel_scale_, 0.0F),
      sanitizeFinite(static_cast<float>(propri.baseAngVel(1)) * ang_vel_scale_, 0.0F),
      sanitizeFinite(static_cast<float>(propri.baseAngVel(2)) * ang_vel_scale_, 0.0F)};
  std::array<float, 3> cur_gravity{
      sanitizeFinite(static_cast<float>(propri.projectedGravity(0)), 0.0F),
      sanitizeFinite(static_cast<float>(propri.projectedGravity(1)), 0.0F),
      sanitizeFinite(static_cast<float>(propri.projectedGravity(2)), -1.0F)};
  std::array<float, 3> cur_cmd{vx, vy, wz};

  std::array<float, kActionSize> cur_q_rel{};
  std::array<float, kActionSize> cur_qd_rel{};
  std::array<float, kActionSize> cur_last_act{};
  for (int i = 0; i < kActionSize; ++i) {
    const int mj_idx = policy_to_mujoco_idx_[i];
    const float q = joint_handles[mj_idx]
                        ? sanitizeFinite(static_cast<float>(joint_handles[mj_idx]->getPosCurr()), default_pos_[i])
                        : default_pos_[i];
    const float qd = joint_handles[mj_idx]
                         ? sanitizeFinite(static_cast<float>(joint_handles[mj_idx]->getVelCurr()), 0.0F)
                         : 0.0F;
    cur_q_rel[i] = q - default_pos_[i];
    cur_qd_rel[i] = qd * dof_vel_scale_;
    cur_last_act[i] = first_obs_ ? 0.0F : sanitizeFinite(last_action_[i], 0.0F);
  }

  if (first_obs_) {
    for (int h = 0; h < kHistorySize; ++h) {
      hist_ang_vel_[h] = cur_ang_vel;
      hist_gravity_[h] = cur_gravity;
      hist_cmd_[h] = cur_cmd;
      hist_q_rel_[h] = cur_q_rel;
      hist_qd_rel_[h] = cur_qd_rel;
      hist_last_act_[h] = cur_last_act;
    }
    first_obs_ = false;
  } else {
    for (int h = 0; h < kHistorySize - 1; ++h) {
      hist_ang_vel_[h] = hist_ang_vel_[h + 1];
      hist_gravity_[h] = hist_gravity_[h + 1];
      hist_cmd_[h] = hist_cmd_[h + 1];
      hist_q_rel_[h] = hist_q_rel_[h + 1];
      hist_qd_rel_[h] = hist_qd_rel_[h + 1];
      hist_last_act_[h] = hist_last_act_[h + 1];
    }
    hist_ang_vel_[kHistorySize - 1] = cur_ang_vel;
    hist_gravity_[kHistorySize - 1] = cur_gravity;
    hist_cmd_[kHistorySize - 1] = cur_cmd;
    hist_q_rel_[kHistorySize - 1] = cur_q_rel;
    hist_qd_rel_[kHistorySize - 1] = cur_qd_rel;
    hist_last_act_[kHistorySize - 1] = cur_last_act;
  }

  // Flatten term-major [0:15, 15:30, 30:45, 45:160, 160:275, 275:390]
  int offset = 0;
  for (int h = 0; h < kHistorySize; ++h)
    for (int j = 0; j < 3; ++j) obs_flat_[offset++] = hist_ang_vel_[h][j];
  for (int h = 0; h < kHistorySize; ++h)
    for (int j = 0; j < 3; ++j) obs_flat_[offset++] = hist_gravity_[h][j];
  for (int h = 0; h < kHistorySize; ++h)
    for (int j = 0; j < 3; ++j) obs_flat_[offset++] = hist_cmd_[h][j];
  for (int h = 0; h < kHistorySize; ++h)
    for (int j = 0; j < kActionSize; ++j) obs_flat_[offset++] = hist_q_rel_[h][j];
  for (int h = 0; h < kHistorySize; ++h)
    for (int j = 0; j < kActionSize; ++j) obs_flat_[offset++] = hist_qd_rel_[h][j];
  for (int h = 0; h < kHistorySize; ++h)
    for (int j = 0; j < kActionSize; ++j) obs_flat_[offset++] = hist_last_act_[h][j];
}

void WalkState::runInference() {
  try {
    const std::array<int64_t, 2> input_shape{1, kInputSize};
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info_, obs_flat_.data(), obs_flat_.size(), input_shape.data(), input_shape.size());
    Ort::RunOptions run_options;
    auto outputs = session_->Run(run_options, input_names_.data(), &input_tensor, 1, output_names_.data(), 1);
    const float* raw_out = outputs[0].GetTensorData<float>();
    for (int i = 0; i < kActionSize; ++i) {
      action_[i] = sanitizeFinite(raw_out[i], 0.0F);
      last_action_[i] = action_[i];
      target_q_[i] = default_pos_[i] + action_scale_[i] * action_[i];
    }
  } catch (const Ort::Exception& e) {
    if (!inference_error_logged_) {
      RCLCPP_ERROR_STREAM(rclcpp::get_logger("rclcpp"), "[WalkState] ONNX inference failed: " << e.what());
      inference_error_logged_ = true;
    }
    action_.fill(0.0F);
    target_q_ = default_pos_;
  }
}

void WalkState::applyCommands(const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles) {
  for (int i = 0; i < kActionSize; ++i) {
    const int mj_idx = policy_to_mujoco_idx_[i];
    if (joint_handles[mj_idx]) {
      joint_handles[mj_idx]->setCommand(target_q_[i], 0.0, kp_[i], kd_[i], 0.0);
    }
  }
  for (int i = 0; i < kPassiveSize; ++i) {
    const int mj_idx = passive_mujoco_idx_[i];
    if (joint_handles[mj_idx]) {
      joint_handles[mj_idx]->setCommand(0.0, 0.0, 0.0, passive_kd_, 0.0);
    }
  }
}

void WalkState::step(const rclcpp::Time& /*now*/,
                     const Proprioception& propri,
                     const Command& raw_command,
                     const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles) {
  if (!enabled_ || !model_loaded_) {
    return;
  }
  if (static_cast<int>(joint_handles.size()) < kNumRobotJoints) {
    if (!invalid_value_logged_) {
      RCLCPP_ERROR_STREAM(rclcpp::get_logger("rclcpp"),
                          "[WalkState] Need 31 joint handles, got " << joint_handles.size());
      invalid_value_logged_ = true;
    }
    return;
  }

  if (pending_cold_start_) {
    const double gravity_z = propri.projectedGravity(2);
    const bool base_upright = std::isfinite(gravity_z) && (gravity_z < kColdStartUprightGravityZ);
    double max_pos_err = 0.0;
    double max_vel = 0.0;
    for (int i = 0; i < kActionSize; ++i) {
      const int mj_idx = policy_to_mujoco_idx_[i];
      if (joint_handles[mj_idx]) {
        max_pos_err = std::max(max_pos_err, std::fabs(joint_handles[mj_idx]->getPosCurr() - default_pos_[i]));
        max_vel = std::max(max_vel, std::fabs(joint_handles[mj_idx]->getVelCurr()));
      }
    }
    const bool pose_reached =
        base_upright && (max_pos_err < kColdStartPosTolerance) && (max_vel < kColdStartVelTolerance);
    const bool timed_out = base_upright && (++cold_start_wait_loops_ >= kColdStartMaxWaitLoops);

    if (!pose_reached && !timed_out) {
      target_q_ = default_pos_;
      applyCommands(joint_handles);
      return;
    }

    pending_cold_start_ = false;
    first_obs_ = true;
    loop_count_ = 0;
    cold_start_wait_loops_ = 0;
    RCLCPP_INFO_STREAM(rclcpp::get_logger("rclcpp"),
                       "[WalkState] Cold start armed (" << (pose_reached ? "stand pose reached" : "timeout")
                                                        << ", gravityZ=" << gravity_z
                                                        << ", maxPosErr=" << max_pos_err << ")");
  }

  if (loop_count_ % decimation_ == 0) {
    buildAndFlattenObservation(propri, raw_command, joint_handles);
    runInference();
  }

  applyCommands(joint_handles);
  ++loop_count_;
}

}  // namespace legged
