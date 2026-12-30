// GPL-3.0-or-later.
// VINS-flow attribution: HKUST-Aerial-Robotics/VINS-Fusion, GPLv3,
// commit be55a937a57436548ddfb1bd324bc1e9a9e828e0, feature_tracker.cpp.
// The predictive scheduler below is experimental and not an accuracy claim.
#include "PredictiveFrontend.h"
#include "PredictiveImageOps.h"
#include <opencv2/video/tracking.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/features2d.hpp>
#include <algorithm>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <fcntl.h>
#include <unistd.h>
using namespace ov_core;
namespace {
bool allowed(cv::Point2f p,const cv::Mat&m) {
 if(!std::isfinite(p.x)||!std::isfinite(p.y)||p.x<0||p.y<0||p.x>=m.cols-1||p.y>=m.rows-1)return false;
 int x=std::floor(p.x),y=std::floor(p.y);
 return m.at<uchar>(y,x)<=127&&m.at<uchar>(y+1,x)<=127&&m.at<uchar>(y,x+1)<=127&&m.at<uchar>(y+1,x+1)<=127;
}
cv::Point2f project(cv::Point2f p,const Eigen::Matrix3d&r,const std::shared_ptr<CamBase>&c) {
 auto q=c->undistort_cv(p);Eigen::Vector3d v=r*Eigen::Vector3d(q.x,q.y,1);
 if(!v.allFinite()||v.z()<=1e-6)return {-1,-1};
 return c->distort_cv(cv::Point2f(v.x()/v.z(),v.y()/v.z()));
}
double elapsed(PredictiveFrontend::Clock::time_point start) {
 return std::chrono::duration<double,std::milli>(PredictiveFrontend::Clock::now()-start).count();
}

}
void FrontendOptions::validate() const {
 if(mode<0||mode>2||!std::isfinite(budget_ms)||budget_ms<=0||
 !std::isfinite(residual_threshold_px)||residual_threshold_px<=0||
 !std::isfinite(horizon)||horizon<=0||horizon>3||
 !std::isfinite(cache_age_s)||cache_age_s<=0||cache_age_s>1)
  throw std::invalid_argument("Invalid predictive frontend options");
}
FlowStats ov_core::vins_flow(const std::vector<cv::Mat>&a,const std::vector<cv::Mat>&b,
 const std::vector<cv::Point2f>&src,std::vector<cv::Point2f>&dst,bool predicted,
 int levels,cv::Size win,std::vector<uchar>&status) {
 FlowStats s;s.input=src.size();
 if(src.empty()){status.clear();return s;}
 if(src.size()!=dst.size()||levels<0)throw std::invalid_argument("Invalid flow inputs");
 std::vector<float> err;cv::TermCriteria tc(cv::TermCriteria::COUNT|cv::TermCriteria::EPS,30,.01);
 cv::calcOpticalFlowPyrLK(a,b,src,dst,status,err,win,predicted?std::min(1,levels):std::min(3,levels),tc,
                         predicted?cv::OPTFLOW_USE_INITIAL_FLOW:0);
 s.forward=std::count(status.begin(),status.end(),uchar(1));
 if(predicted&&s.forward<10) {
  s.fallback=true;
  cv::calcOpticalFlowPyrLK(a,b,src,dst,status,err,win,std::min(3,levels),tc,0);
 }
 std::vector<cv::Point2f> back=src,safe_dst=dst;std::vector<uchar> reverse;
 for(size_t i=0;i<dst.size();i++)
  if(!std::isfinite(dst[i].x)||!std::isfinite(dst[i].y)){status[i]=0;safe_dst[i]=src[i];}
 cv::calcOpticalFlowPyrLK(b,a,safe_dst,back,reverse,err,win,std::min(1,levels),tc,cv::OPTFLOW_USE_INITIAL_FLOW);
 for(size_t i=0;i<src.size();i++)
  status[i]=status[i]&&reverse[i]&&std::isfinite(back[i].x)&&std::isfinite(back[i].y)&&cv::norm(back[i]-src[i])<=.5;
 s.accepted=std::count(status.begin(),status.end(),uchar(1));return s;
}
PredictiveFrontend::PredictiveFrontend(const FrontendOptions&o):options(o) {
 options.validate();
 if(!o.diagnostics.empty()){
  int fd=::open(o.diagnostics.c_str(),O_CREAT|O_EXCL|O_WRONLY,0600);
  if(fd<0)throw std::runtime_error("Diagnostics must name a new writable file");
  ::close(fd);log.open(o.diagnostics);
  if(!log)throw std::runtime_error("Cannot open diagnostics");
  log<<"stamp,camera,mode,current,future,cells,forecast,trust,residual_px,trigger,retired,added,recovered,skipped,elapsed_ms,budget_ms,overrun,flow_input,flow_forward,flow_fb,flow_fallback,associations\n";
 }
}
void PredictiveFrontend::begin(size_t cam,double t,const Eigen::Matrix3d*r) {
 auto &s=states[cam];
 bool good=r&&r->allFinite()&&((r->transpose()*(*r))-Eigen::Matrix3d::Identity()).norm()<1e-6&&r->determinant()>0;
 if(!std::isfinite(t))throw std::invalid_argument("Nonfinite camera stamp");
 if(!s.initialized||t<=s.stamp||t-s.stamp>.25||!good) {
  s.memory.clear();s.lineage.clear();s.error=-1;s.orientation.setIdentity();
 }
 s.step_valid=good&&s.initialized&&t>s.stamp&&t-s.stamp<=.25;
 s.step=good?*r:Eigen::Matrix3d::Identity();
 if(s.step_valid)s.orientation=s.step*s.orientation;
 s.stamp=t;s.initialized=true;s.flow=FlowStats();
}
bool PredictiveFrontend::trusted(size_t cam) const {
 const auto &s=states.at(cam);
 return !options.trust||s.error<0||s.error<=options.residual_threshold_px;
}
void PredictiveFrontend::observe(size_t cam,const std::vector<cv::Point2f>&p,
 const std::vector<cv::Point2f>&m,const std::vector<uchar>&ok) {
 if(p.size()!=m.size()||p.size()!=ok.size())throw std::invalid_argument("Residual input size mismatch");
 auto &s=states.at(cam);if(!s.step_valid)return;
 std::vector<double> e;
 for(size_t i=0;i<p.size();i++)if(ok[i]&&p[i].x>=0&&p[i].y>=0) {
  double v=cv::norm(p[i]-m[i]);if(std::isfinite(v))e.push_back(v);
 }
 if(e.size()<10)return; // No fabricated good residual on visual failure.
 std::nth_element(e.begin(),e.begin()+e.size()/2,e.end());double med=e[e.size()/2];
 s.error=s.error<0?med:.5*s.error+.5*med;
}
PolicyStats PredictiveFrontend::finish(size_t cam,const cv::Mat&im,const cv::Mat&mask,
 const std::shared_ptr<CamBase>&model,std::vector<cv::KeyPoint>&pts,std::vector<size_t>&ids,
 int target,int distance,const std::function<size_t()>&allocate,Clock::time_point start) {
 auto &s=states.at(cam);
 if(pts.size()!=ids.size()||target<=0||mask.type()!=CV_8UC1||im.type()!=CV_8UC1||im.size()!=mask.size())
  throw std::invalid_argument("Invalid policy inputs");
 PolicyStats st;st.flow=s.flow;st.camera=cam;st.stamp=s.stamp;st.current=pts.size();st.residual_px=s.error;st.trusted=trusted(cam);
 std::set<size_t> active(ids.begin(),ids.end());
 for(auto it=s.memory.begin();it!=s.memory.end();) {
  if(s.stamp-it->second.stamp>options.cache_age_s)it=s.memory.erase(it);else ++it;
 }
 // Current-to-future rotation assumes the last measured increment persists.
 // Residual margin is an empirical heuristic, not a covariance confidence bound.
 Eigen::AngleAxisd aa(s.step);
 Eigen::Matrix3d future=Eigen::AngleAxisd(aa.angle()*options.horizon,aa.axis()).toRotationMatrix();
 st.forecast_used=options.forecast&&s.step_valid&&st.trusted;
 int margin=std::min(20,2+int(std::ceil(std::max(0.,s.error)*2)));
 // This worker-local cache keys actual mask bytes, never buffer identity.
 // It is pure image work; no feature, temporal or estimator state is cached.
 thread_local MaskMorphologyCache morphology;
 auto &mask_ops=morphology.for_mask(mask);
 const cv::Mat &guarded=mask_ops.guard(margin);
 std::set<int> cells;
 auto bin=[&](cv::Point2f p){return std::min(3,int(p.y*4/im.rows))*6+std::min(5,int(p.x*6/im.cols));};
 for(auto &p:pts) {
  auto q=st.forecast_used?project(p.pt,future,model):p.pt;
  if(allowed(q,guarded)){st.future++;cells.insert(bin(q));}
 }
 st.cells=cells.size();
 st.trigger=pts.size()<size_t(std::ceil(.65*target))||
            (st.forecast_used&&(st.future<.65*target||st.cells<6));
 if(options.mode!=2)st.trigger=false;
 double optional_start=elapsed(start);
 bool can=!options.budget||within_budget(optional_start,s.optional_cost_ms,options.budget_ms);
 st.skipped=options.mode==2&&!can;
 // ORB cache snapshots and recovery use the same optional budget admission.
 // OpenCV calls cannot be preempted; actual overruns are recorded, never hidden.
 if(options.mode==2&&can) {
  const cv::Mat &usable=mask_ops.usable();
  auto orb=cv::ORB::create(std::max(100,target*2),1.2f,1,31,0,2,cv::ORB::HARRIS_SCORE,31,12);
  if(st.trigger) {
   // Keep this frame's already-inserted observations, but retire predicted exits
   // from the NEXT-frame tracker to make room at the same feature-count cap.
   if(st.forecast_used) {
    std::vector<cv::KeyPoint>kept;std::vector<size_t>kept_ids;
    for(size_t i=0;i<pts.size();i++) {
     if(allowed(project(pts[i].pt,future,model),guarded)){kept.push_back(pts[i]);kept_ids.push_back(ids[i]);}
     else st.retired++;
    }
    pts.swap(kept);ids.swap(kept_ids);
   }
   cv::Mat detection_mask=usable.clone();
   for(auto &p:pts)cv::circle(detection_mask,p.pt,distance,cv::Scalar(0),-1);
   std::vector<cv::KeyPoint> candidates;cv::Mat desc;
   orb->detectAndCompute(im,detection_mask,candidates,desc);
   std::vector<size_t> lineage(candidates.size(),0);
   std::vector<Memory> old;
   if(options.recovery&&s.step_valid)for(const auto &v:s.memory)
    if(!active.count(v.first))old.push_back(v.second);
   if(old.size()>=8&&candidates.size()>=8) {
    cv::Mat old_desc;for(const auto &v:old)old_desc.push_back(v.descriptor);
    cv::BFMatcher matcher(cv::NORM_HAMMING);std::vector<std::vector<cv::DMatch>> matches;
    std::vector<cv::DMatch> reverse;
    matcher.knnMatch(old_desc,desc,matches,2);matcher.match(desc,old_desc,reverse);
    std::map<double,std::vector<std::pair<int,int>>> groups;
    for(size_t i=0;i<matches.size();i++) {
     if(matches[i].size()<2)continue;
     auto m=matches[i][0];
     if(m.distance>64||m.distance>=.75*matches[i][1].distance||reverse[m.trainIdx].trainIdx!=int(i))continue;
     auto pred=project(old[i].pixel,s.orientation*old[i].orientation.transpose(),model);
     double gate=std::min(80.,12.+30.*(s.stamp-old[i].stamp)+2*std::max(0.,s.error));
     if(!allowed(pred,mask)||cv::norm(pred-candidates[m.trainIdx].pt)>gate)continue;
     groups[old[i].stamp].emplace_back(i,m.trainIdx);
    }
    for(const auto &g:groups) {
     if(g.second.size()<8)continue;
     std::vector<cv::Point2f>a,b;
     for(auto ij:g.second){a.push_back(model->undistort_cv(old[ij.first].pixel));b.push_back(model->undistort_cv(candidates[ij.second].pt));}
     std::vector<uchar> inliers;
     double f=std::max(model->get_K()(0,0),model->get_K()(1,1));
     cv::findFundamentalMat(a,b,cv::FM_RANSAC,2./f,.999,inliers);
     for(size_t j=0;j<g.second.size()&&j<inliers.size();j++)if(inliers[j]){
      auto ij=g.second[j];lineage[ij.second]=old[ij.first].lineage;
     }
    }
   }
   // Prefer recovered identities, then under-covered image cells. Reject predicted exits.
   std::vector<int> order;for(size_t i=0;i<candidates.size();i++)order.push_back(i);
   std::stable_sort(order.begin(),order.end(),[&](int a,int b){
    return (lineage[a]!=0)>(lineage[b]!=0);
   });
   for(int pass=0;pass<2;pass++)for(int j:order) {
    if(pts.size()>=size_t(target))break;
    auto p=candidates[j].pt;auto q=st.forecast_used?project(p,future,model):p;
    if(!allowed(p,mask)||!allowed(q,guarded)||(pass==0&&cells.count(bin(q))))continue;
    bool close=false;for(const auto &v:pts)if(cv::norm(v.pt-p)<distance){close=true;break;}
    if(close)continue;
    size_t id=allocate();pts.push_back(candidates[j]);ids.push_back(id);cells.insert(bin(q));st.added++;
    if(lineage[j]) {
     s.lineage[id]=lineage[j];st.recovered++;st.associations.emplace_back(id,lineage[j]);
     for(auto it=s.memory.begin();it!=s.memory.end();) {
      if(it->second.lineage==lineage[j])it=s.memory.erase(it);else ++it;
     }
    } else s.lineage[id]=id;
   }
  }
  // Descriptors at actual tracked pixels, with intensity-centroid orientation.
  std::vector<cv::KeyPoint> keys;
  for(size_t i=0;i<pts.size();i++) {
   auto p=pts[i].pt;
   if(!allowed(p,mask)||p.x<32||p.y<32||p.x>=im.cols-32||p.y>=im.rows-32||
      usable.at<uchar>(cvRound(p.y),cvRound(p.x))==0)continue;
   cv::KeyPoint key(p,31,intensity_patch_angle(im,p));key.class_id=i;keys.push_back(key);
  }
  cv::Mat desc;orb->compute(im,keys,desc);
  for(int i=0;i<desc.rows;i++) {
   size_t id=ids.at(keys[i].class_id);
   Memory m;m.id=id;m.lineage=s.lineage.count(id)?s.lineage.at(id):id;
   m.stamp=s.stamp;m.pixel=keys[i].pt;m.descriptor=desc.row(i).clone();m.orientation=s.orientation;s.memory[id]=m;
  }
  while(s.memory.size()>size_t(target*3)) {
   auto oldest=std::min_element(s.memory.begin(),s.memory.end(),[](const auto&a,const auto&b){return a.second.stamp<b.second.stamp;});
   s.memory.erase(oldest);
  }
  // Keep lineage bookkeeping bounded independently of lifetime ID counter.
  std::set<size_t> keep(ids.begin(),ids.end());for(const auto &m:s.memory)keep.insert(m.first);
  for(auto it=s.lineage.begin();it!=s.lineage.end();)if(!keep.count(it->first))it=s.lineage.erase(it);else ++it;
  double spent=elapsed(start)-optional_start;
  s.optional_cost_ms=std::max(1.,.8*s.optional_cost_ms+.2*spent);
 }
 st.elapsed_ms=elapsed(start);st.overrun=st.elapsed_ms>options.budget_ms;
 if(log) {
  log<<std::setprecision(17)<<st.stamp<<","<<cam<<","<<options.mode<<","<<st.current<<","<<st.future<<","<<st.cells<<","
    <<st.forecast_used<<","<<st.trusted<<","<<st.residual_px<<","<<st.trigger<<","<<st.retired<<","<<st.added<<","<<st.recovered<<","
    <<st.skipped<<","<<st.elapsed_ms<<","<<options.budget_ms<<","<<st.overrun<<","
    <<st.flow.input<<","<<st.flow.forward<<","<<st.flow.accepted<<","<<st.flow.fallback<<",";
  for(auto a:st.associations)log<<a.first<<":"<<a.second<<";";
  log<<"\n";log.flush();
 }
 return st;
}

void ov_core::stereo_cycle_consistency(const std::vector<cv::Mat>& left_image,const std::vector<cv::Mat>& right_image,
                    const std::vector<cv::Point2f>& left,const std::vector<cv::Point2f>& right,
                    int max_level,cv::Size window,std::vector<uchar>& status) {
 if(left.size()!=right.size())throw std::invalid_argument("Stereo endpoint size mismatch");
 status.assign(left.size(),0);if(left.empty())return;
 auto matched=right;
 vins_flow(left_image,right_image,left,matched,true,max_level,window,status);
 for(size_t i=0;i<status.size();++i)
  status[i]=status[i] && std::isfinite(matched[i].x) && std::isfinite(matched[i].y) && cv::norm(matched[i]-right[i])<=1.0;
}
