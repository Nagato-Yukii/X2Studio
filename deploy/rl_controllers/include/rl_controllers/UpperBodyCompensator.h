#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace legged {

/** Lightweight classical upper-body gravity & unknown-payload disturbance compensator.
 *
 *  Given desired joint angles q_des and measured (q, qd), outputs actuator PD commands
 *  (kp, kd, target_angle) for a lower-level motor driver running:
 *      tau = kp * (target_angle - q) - kd * qd
 *
 *  Control law (outer velocity-gated conditional-integration PI + 1st-order LPF on top of inner PD):
 *      e      = deadband(q_des - q)
 *      gate   = 1 / (1 + (qd / vel_gate_rad_s)^2)   (attenuates integration while oscillating/moving)
 *      I_dot  = ki * gate * e                       (paused on anti-windup saturation)
 *      dq_lp += alpha * (I - dq_lp)                 (1st-order LPF at cutoff_hz)
 *      q_cmd  = q_des + dq_lp
 *
 *  Rejects both self-weight gravity torque and unknown static/slowly-varying end-effector
 *  payloads (e.g., holding a box) with zero steady-state error up to the per-joint torque cap.
 */
template <std::size_t N>
class UpperBodyCompensator {
 public:
  struct JointCmd {
    float kp{0.0F};
    float kd{0.0F};
    float target_angle{0.0F};
  };

  struct Config {
    bool enabled{true};
    float deadband_rad{0.003F};
    float lpf_cutoff_hz{8.0F};
    float vel_gate_rad_s{0.35F};          // velocity-gated integration scale [rad/s] (<=0 disables gating)
    std::array<float, N> base_kp{};
    std::array<float, N> base_kd{};
    std::array<float, N> kp_scale{};
    std::array<float, N> kd_scale{};
    std::array<float, N> ki{};            // outer integral gain [1/s] (position-bias rate per rad error)
    std::array<float, N> max_comp_rad{};  // anti-windup clamp on bias |I_i| [rad]

    Config() {
      kp_scale.fill(1.0F);
      kd_scale.fill(1.0F);
      ki.fill(0.0F);
      max_comp_rad.fill(0.0F);
    }
  };

  UpperBodyCompensator() { reset(); }

  void configure(const Config& cfg) {
    cfg_ = cfg;
    reset();
  }

  void reset() {
    integrator_.fill(0.0F);
    filtered_comp_.fill(0.0F);
  }

  /** Compute (kp, kd, target_angle) for joint i at control period dt_s [s]. */
  JointCmd updateJoint(std::size_t i, float q_des, float q_meas, float qd_meas, float dt_s) {
    JointCmd out;
    if (!cfg_.enabled) {
      out.kp = std::max(0.0F, cfg_.base_kp[i]);
      out.kd = std::max(0.0F, cfg_.base_kd[i]);
      out.target_angle = std::isfinite(q_des) ? q_des : 0.0F;
      return out;
    }

    out.kp = std::max(0.0F, cfg_.base_kp[i] * cfg_.kp_scale[i]);
    out.kd = std::max(0.0F, cfg_.base_kd[i] * cfg_.kd_scale[i]);

    if (!std::isfinite(q_des) || !std::isfinite(q_meas) || dt_s <= 0.0F ||
        cfg_.ki[i] <= 0.0F || cfg_.max_comp_rad[i] <= 0.0F) {
      out.target_angle = std::isfinite(q_des) ? q_des : 0.0F;
      return out;
    }

    const float raw_err = q_des - q_meas;
    float err = 0.0F;
    if (raw_err > cfg_.deadband_rad) {
      err = raw_err - cfg_.deadband_rad;
    } else if (raw_err < -cfg_.deadband_rad) {
      err = raw_err + cfg_.deadband_rad;
    }

    float vel_gate = 1.0F;
    if (cfg_.vel_gate_rad_s > 0.0F && std::isfinite(qd_meas)) {
      const float r = qd_meas / cfg_.vel_gate_rad_s;
      vel_gate = 1.0F / (1.0F + r * r);
    }

    const float lim = cfg_.max_comp_rad[i];
    const bool sat_hi = (integrator_[i] >= lim) && (err > 0.0F);
    const bool sat_lo = (integrator_[i] <= -lim) && (err < 0.0F);
    if (!sat_hi && !sat_lo) {
      integrator_[i] = std::clamp(integrator_[i] + cfg_.ki[i] * vel_gate * err * dt_s, -lim, lim);
    }

    const float omega = 6.28318530717958647692F * std::max(0.5F, cfg_.lpf_cutoff_hz);
    const float alpha = (omega * dt_s) / (1.0F + omega * dt_s);
    filtered_comp_[i] += alpha * (integrator_[i] - filtered_comp_[i]);

    out.target_angle = q_des + filtered_comp_[i];
    return out;
  }

  float compensationBias(std::size_t i) const { return filtered_comp_[i]; }

 private:
  Config cfg_{};
  std::array<float, N> integrator_{};
  std::array<float, N> filtered_comp_{};
};

}  // namespace legged
