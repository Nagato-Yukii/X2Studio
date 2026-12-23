#pragma once

#include <controller_interface/controller_interface.hpp>

namespace legged {

class HybridJointHandle {
 public:
  HybridJointHandle(
      const hardware_interface::LoanedStateInterface& pos_feedback,
      const hardware_interface::LoanedStateInterface& vel_feedback,
      const hardware_interface::LoanedStateInterface& tau_feedback,
      hardware_interface::LoanedCommandInterface& pos_des,
      hardware_interface::LoanedCommandInterface& vel_des,
      hardware_interface::LoanedCommandInterface& tau_des,
      hardware_interface::LoanedCommandInterface& kp_des,
      hardware_interface::LoanedCommandInterface& kd_des)
      : pos_feedback_(pos_feedback),
        vel_feedback_(vel_feedback),
        tau_feedback_(tau_feedback),
        pos_des_(pos_des),
        vel_des_(vel_des),
        tau_des_(tau_des),
        kp_des_(kp_des),
        kd_des_(kd_des) {}

  void setCommand(double posdes, double veldes, double kp, double kd, double taudes) {
    my_pos_des_ = posdes;
    my_vel_des_ = veldes;
    kp_ = kp;
    kd_ = kd;
    tau_des_feedforward_ = taudes;

    pos_des_.set_value(posdes);
    vel_des_.set_value(veldes);
    tau_des_.set_value(taudes);
    kp_des_.set_value(kp);
    kd_des_.set_value(kd);
  }

  double getPosDes() const { return my_pos_des_; }
  double getVelDes() const { return my_vel_des_; }
  double getKp() const { return kp_; }
  double getKd() const { return kd_; }
  double getFeedforward() const { return tau_des_feedforward_; }

  double getPosCurr() const { return pos_feedback_.get_value(); }
  double getVelCurr() const { return vel_feedback_.get_value(); }
  double getTauCurr() const { return tau_feedback_.get_value(); }

 private:
  const hardware_interface::LoanedStateInterface& pos_feedback_;
  const hardware_interface::LoanedStateInterface& vel_feedback_;
  const hardware_interface::LoanedStateInterface& tau_feedback_;
  hardware_interface::LoanedCommandInterface& pos_des_;
  hardware_interface::LoanedCommandInterface& vel_des_;
  hardware_interface::LoanedCommandInterface& tau_des_;
  hardware_interface::LoanedCommandInterface& kp_des_;
  hardware_interface::LoanedCommandInterface& kd_des_;

  double my_pos_des_{0.0};
  double my_vel_des_{0.0};
  double kp_{0.0};
  double kd_{0.0};
  double tau_des_feedforward_{0.0};
};

}  // namespace legged
