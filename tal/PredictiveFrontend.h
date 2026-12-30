// GPL-3.0-or-later. Research policy; gates/costs are not calibrated probabilities.
#ifndef OV_CORE_PREDICTIVE_FRONTEND_H
#define OV_CORE_PREDICTIVE_FRONTEND_H
#include "cam/CamBase.h"
#include <chrono>
#include <functional>
#include <fstream>
#include <map>
#include <set>
#include <memory>
namespace ov_core {
struct FrontendOptions {
  int mode=0; // 0 existing, 1 VINS-flow adaptation, 2 predictive scheduling
  double budget_ms=25, residual_threshold_px=6, horizon=1.0, cache_age_s=.35;
  bool forecast=true, trust=true, recovery=true, budget=true;
  std::string diagnostics;
  void validate() const;
};
struct FlowStats {
  int input=0, forward=0, accepted=0, seeded=0;
  bool fallback=false, trusted=true;
  double residual_px=-1;
};
// VINS-Fusion be55a937... control flow: initial flow level1, <10 retry,
// reverse seeded level1, 0.5px FB gate. Caller caps support to its valid mask.
FlowStats vins_flow(const std::vector<cv::Mat>& a,const std::vector<cv::Mat>& b,
                    const std::vector<cv::Point2f>& source,std::vector<cv::Point2f>& dest,
                    bool predicted,int max_level,cv::Size window,std::vector<uchar>& status);
// Deterministic bounded validation work, independent of wall-clock jitter.
inline std::vector<size_t> stereo_validation_subset(size_t count,size_t frame) {
 std::vector<size_t> selected;if(count==0)return selected;
 const size_t take=std::min(size_t(24),count),start=(frame%count)*take%count;
 for(size_t k=0;k<take;++k)selected.push_back((start+k)%count);
 return selected;
}
// Validate that independently tracked stereo endpoints still name one image patch.
void stereo_cycle_consistency(const std::vector<cv::Mat>& left_image,const std::vector<cv::Mat>& right_image,
                    const std::vector<cv::Point2f>& left,const std::vector<cv::Point2f>& right,
                    int max_level,cv::Size window,std::vector<uchar>& status);
struct PolicyStats {
  double stamp=0,elapsed_ms=0,residual_px=-1;
  int camera=0,current=0,future=0,cells=0,retired=0,added=0,recovered=0;
  FlowStats flow;
  bool forecast_used=false,trigger=false,skipped=false,overrun=false,trusted=true;
  std::vector<std::pair<size_t,size_t>> associations; // new estimator ID, recovered visual lineage
};
class PredictiveFrontend {
public:
  using Clock=std::chrono::steady_clock;
  explicit PredictiveFrontend(const FrontendOptions &options);
  void begin(size_t camera,double stamp,const Eigen::Matrix3d *step);
  bool trusted(size_t camera) const;
  void record_flow(size_t camera,const FlowStats &flow) { states.at(camera).flow=flow; }
  void observe(size_t camera,const std::vector<cv::Point2f>& predicted,
               const std::vector<cv::Point2f>& measured,const std::vector<uchar>& accepted);
  PolicyStats finish(size_t camera,const cv::Mat &image,const cv::Mat &mask,
                     const std::shared_ptr<CamBase>& model,std::vector<cv::KeyPoint>& points,
                     std::vector<size_t>& ids,int target,int distance,
                     const std::function<size_t()>& new_id,Clock::time_point frame_start);
  const FrontendOptions options;
  static bool within_budget(double elapsed,double cost,double budget) {
    return std::isfinite(elapsed)&&std::isfinite(cost)&&elapsed>=0&&cost>=0&&elapsed+cost<=budget;
  }
private:
  struct Memory {
    size_t id=0,lineage=0; double stamp=0;
    cv::Point2f pixel; cv::Mat descriptor; Eigen::Matrix3d orientation;
  };
  struct State {
    FlowStats flow;
    bool initialized=false,step_valid=false; double stamp=0,error=-1,optional_cost_ms=3;
    Eigen::Matrix3d orientation=Eigen::Matrix3d::Identity(),step=Eigen::Matrix3d::Identity();
    std::map<size_t,Memory> memory;
    std::map<size_t,size_t> lineage;
  };
  std::map<size_t,State> states;
  std::ofstream log;
};
}
#endif
