#include "rl_controllers/PolicyStateBase.h"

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

Ort::Env& sharedOrtEnv() {
  static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "X2StudioRLControllers");
  return env;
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
    if (!std::isfinite(values[i])) {
      return false;
    }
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

PolicyStateBase::PolicyStateBase()
    : memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {}

float PolicyStateBase::sanitizeFinite(float v, float fallback) {
  return std::isfinite(v) ? v : fallback;
}

std::array<float, 3> PolicyStateBase::computeClampedCommand(const Command& raw_command) const {
  float vx = std::clamp(sanitizeFinite(static_cast<float>(raw_command.x.load()), 0.0F), cmd_vx_min_, cmd_vx_max_);
  float vy = std::clamp(sanitizeFinite(static_cast<float>(raw_command.y.load()), 0.0F), -cmd_vy_max_, cmd_vy_max_);
  float wz = std::clamp(sanitizeFinite(static_cast<float>(raw_command.yaw.load()), 0.0F), -cmd_wz_max_, cmd_wz_max_);
  if (std::hypot(vx, vy) < cmd_deadzone_ && std::fabs(wz) < cmd_deadzone_) {
    vx = 0.0F;
    vy = 0.0F;
    wz = 0.0F;
  }
  return {vx, vy, wz};
}

bool PolicyStateBase::configure(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node) {
  logger_ = node->get_logger();
  if (!loadCommonCfg(node)) {
    return false;
  }
  if (!enabled_) {
    RCLCPP_INFO_STREAM(logger_, "[" << policyName() << "] Disabled; skipping model load.");
    return true;
  }
  if (!loadPolicySpecificCfg(node)) {
    return false;
  }
  obs_flat_.assign(static_cast<std::size_t>(inputSize()), 0.0F);
  return loadModel(node);
}

bool PolicyStateBase::loadCommonCfg(const rclcpp_lifecycle::LifecycleNode::SharedPtr& node) {
  const std::string p = cfgPrefix() + ".";
  declareIfMissing<bool>(node, p + "enabled", true);
  node->get_parameter(p + "enabled", enabled_);
  if (!enabled_) {
    return true;
  }

  declareIfMissing<std::string>(node, p + "policy_file", "");
  declareIfMissing<int>(node, p + "decimation", decimation_);
  declareIfMissing<double>(node, p + "passive_kd", static_cast<double>(passive_kd_));
  declareIfMissing<double>(node, p + "ang_vel_scale", static_cast<double>(ang_vel_scale_));
  declareIfMissing<double>(node, p + "dof_vel_scale", static_cast<double>(dof_vel_scale_));
  declareIfMissing<double>(node, p + "cmd_vx_min", static_cast<double>(cmd_vx_min_));
  declareIfMissing<double>(node, p + "cmd_vx_max", static_cast<double>(cmd_vx_max_));
  declareIfMissing<double>(node, p + "cmd_vy_max", static_cast<double>(cmd_vy_max_));
  declareIfMissing<double>(node, p + "cmd_wz_max", static_cast<double>(cmd_wz_max_));
  declareIfMissing<double>(node, p + "cmd_deadzone", static_cast<double>(cmd_deadzone_));
  declareIfMissing<std::vector<int64_t>>(node, p + "policy_to_mujoco_idx", defaultPolicyToMujocoIdx());
  declareIfMissing<std::vector<int64_t>>(node, p + "passive_mujoco_idx", defaultPassiveMujocoIdx());
  declareIfMissing<std::vector<double>>(node, p + "default_pos", defaultPolicyPos23());
  declareIfMissing<std::vector<double>>(node, p + "kp", defaultPolicyKp23());
  declareIfMissing<std::vector<double>>(node, p + "kd", defaultPolicyKd23());
  declareIfMissing<std::vector<double>>(node, p + "action_scale", defaultPolicyActionScale23());

  if (!node->get_parameter(p + "policy_file", policy_file_path_) || policy_file_path_.empty()) {
    RCLCPP_ERROR_STREAM(logger_, "[" << policyName() << "] Missing " << p << "policy_file.");
    return false;
  }

  node->get_parameter(p + "decimation", decimation_);
  if (decimation_ <= 0) {
    RCLCPP_ERROR_STREAM(logger_, "[" << policyName() << "] Invalid decimation (" << decimation_ << " <= 0).");
    return false;
  }
  double tmp = 0.0;
  if (node->get_parameter(p + "passive_kd", tmp)) passive_kd_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "ang_vel_scale", tmp)) ang_vel_scale_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "dof_vel_scale", tmp)) dof_vel_scale_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "cmd_vx_min", tmp)) cmd_vx_min_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "cmd_vx_max", tmp)) cmd_vx_max_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "cmd_vy_max", tmp)) cmd_vy_max_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "cmd_wz_max", tmp)) cmd_wz_max_ = static_cast<float>(tmp);
  if (node->get_parameter(p + "cmd_deadzone", tmp)) cmd_deadzone_ = static_cast<float>(tmp);

  const bool scalars_finite = std::isfinite(passive_kd_) && std::isfinite(ang_vel_scale_) &&
                              std::isfinite(dof_vel_scale_) && std::isfinite(cmd_vx_min_) &&
                              std::isfinite(cmd_vx_max_) && std::isfinite(cmd_vy_max_) &&
                              std::isfinite(cmd_wz_max_) && std::isfinite(cmd_deadzone_);
  if (!scalars_finite || passive_kd_ < 0.0F || cmd_vx_min_ > cmd_vx_max_ || cmd_vy_max_ < 0.0F ||
      cmd_wz_max_ < 0.0F || cmd_deadzone_ < 0.0F) {
    RCLCPP_ERROR_STREAM(logger_, "[" << policyName() << "] Invalid scalar/command limit parameters.");
    return false;
  }

  if (!getIntArrayParam(node, p + "policy_to_mujoco_idx", policy_to_mujoco_idx_) ||
      !getIntArrayParam(node, p + "passive_mujoco_idx", passive_mujoco_idx_) ||
      !getFloatArrayParam(node, p + "default_pos", default_pos_) ||
      !getFloatArrayParam(node, p + "kp", kp_) ||
      !getFloatArrayParam(node, p + "kd", kd_) ||
      !getFloatArrayParam(node, p + "action_scale", action_scale_)) {
    RCLCPP_ERROR_STREAM(logger_, "[" << policyName() << "] Failed to load 23-DoF / 8-passive array parameters.");
    return false;
  }

  std::array<bool, kNumRobotJoints> seen{};
  for (int idx : policy_to_mujoco_idx_) {
    if (idx < 0 || idx >= kNumRobotJoints || seen[static_cast<std::size_t>(idx)]) {
      RCLCPP_ERROR_STREAM(logger_,
                          "[" << policyName() << "] Invalid or duplicate policy_to_mujoco_idx entry: " << idx);
      return false;
    }
    seen[static_cast<std::size_t>(idx)] = true;
  }
  for (int idx : passive_mujoco_idx_) {
    if (idx < 0 || idx >= kNumRobotJoints || seen[static_cast<std::size_t>(idx)]) {
      RCLCPP_ERROR_STREAM(logger_,
                          "[" << policyName() << "] Invalid or overlapping passive_mujoco_idx entry: " << idx);
      return false;
    }
    seen[static_cast<std::size_t>(idx)] = true;
  }
  return true;
}

bool PolicyStateBase::loadModel(const rclcpp_lifecycle::LifecycleNode::SharedPtr& /*node*/) {
  std::filesystem::path resolved_path(policy_file_path_);
  if (resolved_path.is_relative()) {
    const std::string pkg_share = ament_index_cpp::get_package_share_directory("rl_controllers");
    resolved_path = std::filesystem::path(pkg_share) / resolved_path;
  }

  if (!std::filesystem::exists(resolved_path)) {
    RCLCPP_ERROR_STREAM(logger_, "[" << policyName() << "] ONNX policy file not found: " << resolved_path);
    return false;
  }

  try {
    session_.reset();
    Ort::SessionOptions session_opts;
    session_opts.SetIntraOpNumThreads(1);
    session_opts.SetInterOpNumThreads(1);
    session_opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    session_opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
    session_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = std::make_unique<Ort::Session>(sharedOrtEnv(), resolved_path.c_str(), session_opts);

    Ort::AllocatorWithDefaultOptions allocator;
    input_names_.clear();
    output_names_.clear();
    input_name_storage_.clear();
    output_name_storage_.clear();

    if (session_->GetInputCount() != 1 || session_->GetOutputCount() != 1) {
      RCLCPP_ERROR_STREAM(logger_,
                          "[" << policyName() << "] ONNX model must have exactly 1 input and 1 output (got in="
                              << session_->GetInputCount() << ", out=" << session_->GetOutputCount() << ").");
      return false;
    }

    const Ort::TypeInfo in_type_info = session_->GetInputTypeInfo(0);
    const Ort::TypeInfo out_type_info = session_->GetOutputTypeInfo(0);
    const auto in_tensor_info = in_type_info.GetTensorTypeAndShapeInfo();
    const auto out_tensor_info = out_type_info.GetTensorTypeAndShapeInfo();
    const std::vector<int64_t> in_shape = in_tensor_info.GetShape();
    const std::vector<int64_t> out_shape = out_tensor_info.GetShape();

    const bool dtype_ok = (in_tensor_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) &&
                          (out_tensor_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    const bool in_ok =
        (in_shape.size() == 2) && (in_shape[0] == 1 || in_shape[0] == -1) && (in_shape[1] == inputSize());
    const bool out_ok =
        (out_shape.size() == 2) && (out_shape[0] == 1 || out_shape[0] == -1) && (out_shape[1] == kActionSize);
    if (!dtype_ok || !in_ok || !out_ok) {
      RCLCPP_ERROR_STREAM(logger_,
                          "[" << policyName() << "] ONNX tensor ABI mismatch: expected float32 [1," << inputSize()
                              << "] -> float32 [1," << kActionSize << "] (got dtype_ok=" << (dtype_ok ? "true" : "false")
                              << ", in_rank=" << in_shape.size()
                              << ", in_dim=" << (in_shape.size() >= 2 ? in_shape[1] : -1)
                              << ", out_rank=" << out_shape.size()
                              << ", out_dim=" << (out_shape.size() >= 2 ? out_shape[1] : -1) << ").");
      return false;
    }

    input_name_storage_.push_back(session_->GetInputNameAllocated(0, allocator));
    input_names_.push_back(input_name_storage_.back().get());
    output_name_storage_.push_back(session_->GetOutputNameAllocated(0, allocator));
    output_names_.push_back(output_name_storage_.back().get());

    // Warm up ORT arena & ARM NEON kernels at load time to avoid first-step latency spike.
    {
      std::vector<float> dummy_in(static_cast<std::size_t>(inputSize()), 0.0F);
      const std::array<int64_t, 2> shape{1, static_cast<int64_t>(inputSize())};
      Ort::Value dummy_tensor = Ort::Value::CreateTensor<float>(
          memory_info_, dummy_in.data(), dummy_in.size(), shape.data(), shape.size());
      Ort::RunOptions run_opts;
      (void)session_->Run(run_opts, input_names_.data(), &dummy_tensor, 1, output_names_.data(), 1);
    }

    model_loaded_ = true;
    RCLCPP_INFO_STREAM(logger_,
                       "[" << policyName() << "] Loaded ONNX policy: " << resolved_path
                           << " (in=" << input_names_[0] << "[1," << inputSize() << "], out=" << output_names_[0]
                           << "[1," << kActionSize << "], vx=[" << cmd_vx_min_ << "," << cmd_vx_max_
                           << "], vy=+/-" << cmd_vy_max_ << ", wz=+/-" << cmd_wz_max_ << ")");
    return true;
  } catch (const Ort::Exception& e) {
    RCLCPP_ERROR_STREAM(logger_, "[" << policyName() << "] ONNX Runtime error: " << e.what());
    return false;
  }
}

void PolicyStateBase::onEnter(const rclcpp::Time& /*now*/, bool hot_switch) {
  first_obs_ = true;
  pending_cold_start_ = !hot_switch;
  cold_start_wait_loops_ = 0;
  inference_error_logged_ = false;
  invalid_value_logged_ = false;
  loop_count_ = 0;
  action_.fill(0.0F);
  last_action_.fill(0.0F);
  target_q_ = default_pos_;
  std::fill(obs_flat_.begin(), obs_flat_.end(), 0.0F);
  resetPolicyState();
}

void PolicyStateBase::runInference() {
  try {
    const std::array<int64_t, 2> input_shape{1, static_cast<int64_t>(inputSize())};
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
      RCLCPP_ERROR_STREAM(logger_, "[" << policyName() << "] ONNX inference failed: " << e.what());
      inference_error_logged_ = true;
    }
    action_.fill(0.0F);
    last_action_.fill(0.0F);
    target_q_ = default_pos_;
  }
}

void PolicyStateBase::applyCommands(const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles) {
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

void PolicyStateBase::step(const rclcpp::Time& /*now*/,
                           const Proprioception& propri,
                           const Command& raw_command,
                           const std::vector<std::unique_ptr<HybridJointHandle>>& joint_handles) {
  if (!enabled_ || !model_loaded_) {
    return;
  }
  if (static_cast<int>(joint_handles.size()) < kNumRobotJoints) {
    if (!invalid_value_logged_) {
      RCLCPP_ERROR_STREAM(logger_,
                          "[" << policyName() << "] Need " << kNumRobotJoints << " joint handles, got "
                              << joint_handles.size());
      invalid_value_logged_ = true;
    }
    return;
  }

  if (pending_cold_start_) {
    const double gravity_z = propri.projectedGravity(2);
    const bool base_upright = std::isfinite(gravity_z) && (gravity_z < kColdStartUprightGravityZ);
    bool joints_finite = true;
    double max_pos_err = 0.0;
    double max_vel = 0.0;
    for (int i = 0; i < kActionSize; ++i) {
      const int mj_idx = policy_to_mujoco_idx_[i];
      if (joint_handles[mj_idx]) {
        const double q = joint_handles[mj_idx]->getPosCurr();
        const double qd = joint_handles[mj_idx]->getVelCurr();
        if (!std::isfinite(q) || !std::isfinite(qd)) {
          joints_finite = false;
          break;
        }
        max_pos_err = std::max(max_pos_err, std::fabs(q - default_pos_[i]));
        max_vel = std::max(max_vel, std::fabs(qd));
      }
    }
    const bool pose_reached =
        base_upright && joints_finite && (max_pos_err < kColdStartPosTolerance) && (max_vel < kColdStartVelTolerance);
    const bool timed_out = base_upright && joints_finite && (++cold_start_wait_loops_ >= kColdStartMaxWaitLoops);

    if (!pose_reached && !timed_out) {
      target_q_ = default_pos_;
      applyCommands(joint_handles);
      return;
    }

    pending_cold_start_ = false;
    first_obs_ = true;
    loop_count_ = 0;
    cold_start_wait_loops_ = 0;
    action_.fill(0.0F);
    last_action_.fill(0.0F);
    std::fill(obs_flat_.begin(), obs_flat_.end(), 0.0F);
    resetPolicyState();
    RCLCPP_INFO_STREAM(logger_,
                       "[" << policyName() << "] Cold start armed ("
                           << (pose_reached ? "stand pose reached" : "timeout") << ", gravityZ=" << gravity_z
                           << ", maxPosErr=" << max_pos_err << ")");
  }

  if (loop_count_ % decimation_ == 0) {
    buildAndFlattenObservation(propri, raw_command, joint_handles, obs_flat_);
    runInference();
  }

  applyCommands(joint_handles);
  ++loop_count_;
}

}  // namespace legged
