// GPL-3.0-or-later. Exact image operations shared by the predictive frontend.
#ifndef OV_CORE_PREDICTIVE_IMAGE_OPS_H
#define OV_CORE_PREDICTIVE_IMAGE_OPS_H
#include <opencv2/imgproc.hpp>
#include <array>
#include <cstring>
#include <cstdint>
#include <stdexcept>
namespace ov_core {
// The original circular 31-pixel intensity moments are integer sums well
// within int32. Grouping by row preserves the exact moments and atan2 inputs.
inline float intensity_patch_angle(const cv::Mat &im, cv::Point2f p) {
  static constexpr int half_width[16]={15,14,14,14,14,14,13,13,12,12,11,10,9,7,5,0};
  const int cx=cvRound(p.x),cy=cvRound(p.y);int mx=0,my=0;
  for(int y=-15;y<=15;++y) {
    const auto *row=im.ptr<uchar>(cy+y)+cx;int sum=0;
    const int w=half_width[std::abs(y)];
    for(int x=-w;x<=w;++x) {const int v=row[x];mx+=x*v;sum+=v;}
    my+=y*sum;
  }
  return cv::fastAtan2(static_cast<float>(my),static_cast<float>(mx));
}
// Two mask contents and four margins per mask: bounded memory, no assumptions
// about immutable pointers. Every lookup compares actual pixels, including strides. ROI masks use an uncached path to preserve OpenCV
// morphology semantics that read neighboring pixels from the parent image.
class MaskMorphologyCache {
public:
  struct Entry {
    cv::Mat source, usable_image;
    struct Guard {int margin=-1;uint64_t used=0;cv::Mat image;};
    std::array<Guard,4> guards;
    uint64_t used=0,tick=0;
    const cv::Mat &guard(int margin) {
      if(margin<0 || margin>20)throw std::invalid_argument("Invalid mask guard margin");
      Guard *slot=&guards[0];
      for(auto &g:guards) {
        if(g.margin==margin) {g.used=++tick;return g.image;}
        if(g.used<slot->used)slot=&g;
      }
      cv::dilate(source,slot->image,cv::getStructuringElement(cv::MORPH_RECT,cv::Size(2*margin+1,2*margin+1)));
      slot->margin=margin;slot->used=++tick;return slot->image;
    }
    const cv::Mat &usable() {
      if(usable_image.empty()) {
        cv::compare(source,127,usable_image,cv::CMP_LE);
        cv::erode(usable_image,usable_image,cv::getStructuringElement(cv::MORPH_RECT,cv::Size(31,31)));
      }
      return usable_image;
    }
  };
  Entry &for_mask(const cv::Mat &mask) {
    if(mask.empty() || mask.type()!=CV_8UC1)throw std::invalid_argument("Invalid mask cache input");
    if(mask.isSubmatrix()) {roi_entry=Entry{};roi_entry.source=mask;return roi_entry;}
    Entry *slot=&entries[0];
    for(auto &e:entries) {
      bool same=e.source.size()==mask.size() && !e.source.empty();
      for(int y=0;same && y<mask.rows;++y)
        same=std::memcmp(e.source.ptr(y),mask.ptr(y),static_cast<size_t>(mask.cols))==0;
      if(same) {e.used=++tick;return e;}
      if(e.used<slot->used)slot=&e;
    }
    *slot=Entry{};slot->source=mask.clone();slot->used=++tick;return *slot;
  }
private:
  Entry roi_entry;
  std::array<Entry,2> entries;
  uint64_t tick=0;
};
}
#endif
