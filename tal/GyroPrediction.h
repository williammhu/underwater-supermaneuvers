// Rotation-only temporal KLT prior. GPL-3.0-or-later, like OpenVINS.
// No translation, inertial state update, calibrated covariance or refractive claim.
#ifndef OV_CORE_GYRO_PREDICTION_H
#define OV_CORE_GYRO_PREDICTION_H
#include "utils/sensor_data.h"
#include <deque>
#include <mutex>
#include <cmath>
namespace ov_core {
class GyroPrediction {
public:
  void feed(const ImuData &m) {
    std::lock_guard<std::mutex> lock(mutex);
    if (!std::isfinite(m.timestamp) || !m.wm.allFinite()) { samples.clear(); return; }
    if (!samples.empty() && m.timestamp <= samples.back().timestamp) {
      samples.clear(); // Never integrate across reset/out-of-order delivery.
    }
    samples.push_back(m);
    while (samples.size()>2 && samples.front().timestamp < m.timestamp-2.0) samples.pop_front();
    while (samples.size()>2000) samples.pop_front();
  }
  bool rotation(double start, double end, const Eigen::Vector3d &bias,
                Eigen::Matrix3d &result, double max_gap=0.020) {
    std::lock_guard<std::mutex> lock(mutex);
    result.setIdentity();
    if (!std::isfinite(start)||!std::isfinite(end)||!bias.allFinite()||
        !std::isfinite(max_gap)||max_gap<=0||end<=start||end-start>0.25||samples.size()<2||
        start<samples.front().timestamp||end>samples.back().timestamp) return false;
    Eigen::Matrix3d r=Eigen::Matrix3d::Identity();
    double covered=start;
    for(size_t i=1;i<samples.size();++i) {
      const auto &a=samples[i-1]; const auto &b=samples[i];
      if(b.timestamp<=start||a.timestamp>=end) continue;
      double dt=b.timestamp-a.timestamp;
      if(dt<=0||dt>max_gap) return false;
      double lo=std::max(start,a.timestamp), hi=std::min(end,b.timestamp);
      Eigen::Vector3d wl=a.wm+(b.wm-a.wm)*((lo-a.timestamp)/dt);
      Eigen::Vector3d wh=a.wm+(b.wm-a.wm)*((hi-a.timestamp)/dt);
      Eigen::Vector3d rv=-(0.5*(wl+wh)-bias)*(hi-lo);
      double angle=rv.norm();
      if(angle>1e-14) r=Eigen::AngleAxisd(angle,rv/angle).toRotationMatrix()*r;
      covered=hi;
    }
    if(covered!=end) return false;
    result=r;return true;
  }
private:
  std::mutex mutex;
  std::deque<ImuData> samples;
};
}
#endif
