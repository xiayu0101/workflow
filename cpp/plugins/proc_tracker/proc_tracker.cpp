// 目标跟踪插件：SORT（预测 + IoU 贪心关联 + 轨迹生命周期管理）
// 节点类型：ObjectTracker（参数与 Python 版一致；非 sort 算法按 sort 处理并提示）
#ifndef WF_BUILD_PLUGIN
#define WF_BUILD_PLUGIN
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "wf/plugin.h"

using namespace wf;

namespace {

const ParamDesc kParams[] = {
    {"algorithm", ParamType::STRING, "sort", nullptr, nullptr, nullptr, "跟踪算法（C++ 版实现 sort）"},
    {"max_age", ParamType::INT, "30", "1", "1000", nullptr, "轨迹丢失多少次更新后删除"},
    {"min_hits", ParamType::INT, "1", "1", "100", nullptr, "确认输出 ID 所需的最少命中次数"},
    {"iou_threshold", ParamType::FLOAT, "0.3", "0.0", "1.0", nullptr, "匹配所需的最小 IoU"},
    {"same_label", ParamType::BOOL, "true", nullptr, nullptr, nullptr, "只关联同类别的检测框"},
    {"track_thresh", ParamType::FLOAT, "0.5", "0.0", "1.0", nullptr, "参与跟踪的最低检测置信度"},
    {"low_thresh", ParamType::FLOAT, "0.1", "0.0", "1.0", nullptr, "低分框二次关联阈值（ByteTrack 用，C++ sort 未用）"},
    {"appearance_weight", ParamType::FLOAT, "0.5", "0.0", "1.0", nullptr, "外观权重（DeepSORT/BoT-SORT 用，C++ sort 未用）"},
    {"reid_model", ParamType::STRING, "", nullptr, nullptr, nullptr, "ReID 模型（DeepSORT/BoT-SORT 用，C++ sort 未用）"},
    {"cmc", ParamType::BOOL, "true", nullptr, nullptr, nullptr, "相机运动补偿（BoT-SORT 用，C++ sort 未用）"},
};

const PortDesc kInputs[] = {{"frame", "BGR24|RGB24|GRAY8|RGBA32", "带检测框的帧"}};
const PortDesc kOutputs[] = {{"frame", "同输入", "检测框追加 track_id 的帧"}};

const NodeDesc kDesc = {
    "ObjectTracker", "algorithm", "2.0.0",
    "目标跟踪：SORT（速度预测 + IoU 匹配，分配 track_id）",
    1, 1, kInputs, kOutputs, (int)(sizeof(kParams) / sizeof(kParams[0])), kParams,
};

inline float box_iou(float ax1, float ay1, float ax2, float ay2,
                     float bx1, float by1, float bx2, float by2) {
  const float x1 = std::max(ax1, bx1), y1 = std::max(ay1, by1);
  const float x2 = std::min(ax2, bx2), y2 = std::min(ay2, by2);
  const float w = x2 - x1, h = y2 - y1;
  if (w <= 0 || h <= 0) return 0.f;
  const float inter = w * h;
  const float ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter;
  return ua > 0 ? inter / ua : 0.f;
}

struct Track {
  int id = 0;
  float x1 = 0, y1 = 0, x2 = 0, y2 = 0;   // 当前位置（预测/更新后的框）
  float vx = 0, vy = 0;                   // 速度（像素/帧）
  float score = 0;
  std::string label;
  int hits = 0;
  int time_since_update = 0;
};

class TrackerNode : public Node {
 public:
  Status on_start() override {
    alg_ = p_string("algorithm", "sort");
    if (alg_ != "sort") log_warn("C++ 后端仅实现 sort 跟踪，algorithm=" + alg_ + " 已按 sort 处理");
    max_age_ = p_int("max_age", 30);
    min_hits_ = p_int("min_hits", 1);
    iou_thr_ = (float)p_double("iou_threshold", 0.3);
    same_label_ = p_bool("same_label", true);
    track_thresh_ = (float)p_double("track_thresh", 0.5);
    log_info("SORT 跟踪已启动 (max_age=" + std::to_string(max_age_) + " min_hits=" +
             std::to_string(min_hits_) + " iou=" + std::to_string(iou_thr_) + ")");
    return Status::ST_OK;
  }

  Status on_process(const Frame* const* inputs, Frame* outputs, int nin, int nout) override {
    (void)nin; (void)nout;
    if (!inputs || !inputs[0]) return Status::ST_AGAIN;
    const Frame& f = *inputs[0];
    if (!f) return Status::ST_AGAIN;

    // 1) 预测：按上一帧速度外推
    for (auto& t : tracks_) {
      t.x1 += t.vx;
      t.x2 += t.vx;
      t.y1 += t.vy;
      t.y2 += t.vy;
    }

    // 2) 关联：按 IoU 从高到低贪心匹配（等价于 SORT 的 IoU 代价最小匹配，实现更简单且确定）
    const auto& dets = f->boxes;
    const size_t nt = tracks_.size(), nd = dets.size();
    struct Pair { float iou; size_t ti, di; };
    std::vector<Pair> pairs;
    for (size_t ti = 0; ti < nt; ++ti) {
      for (size_t di = 0; di < nd; ++di) {
        if (dets[di].score < track_thresh_) continue;
        if (same_label_ && !dets[di].label.empty() && dets[di].label != tracks_[ti].label) continue;
        const float v = box_iou(tracks_[ti].x1, tracks_[ti].y1, tracks_[ti].x2, tracks_[ti].y2,
                                dets[di].x1, dets[di].y1, dets[di].x2, dets[di].y2);
        if (v >= iou_thr_) pairs.push_back({v, ti, di});
      }
    }
    std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) { return a.iou > b.iou; });
    std::vector<int> det_track(nd, -1);
    std::vector<bool> t_used(nt, false), d_used(nd, false);
    for (const auto& p : pairs) {
      if (t_used[p.ti] || d_used[p.di]) continue;
      t_used[p.ti] = true;
      d_used[p.di] = true;
      Track& t = tracks_[p.ti];
      const Box& b = dets[p.di];
      const float ocx = (t.x1 + t.x2) * 0.5f, ocy = (t.y1 + t.y2) * 0.5f;
      const float ncx = (b.x1 + b.x2) * 0.5f, ncy = (b.y1 + b.y2) * 0.5f;
      // 速度做指数平滑，避免单帧抖动导致预测漂移
      t.vx = 0.6f * t.vx + 0.4f * (ncx - ocx);
      t.vy = 0.6f * t.vy + 0.4f * (ncy - ocy);
      t.x1 = b.x1; t.y1 = b.y1; t.x2 = b.x2; t.y2 = b.y2;
      t.score = b.score;
      t.hits++;
      t.time_since_update = 0;
      det_track[p.di] = t.id;
    }

    // 3) 未匹配的轨迹老化 / 未匹配的检测新建轨迹
    for (size_t ti = 0; ti < nt; ++ti) {
      if (!t_used[ti]) {
        tracks_[ti].time_since_update++;
        tracks_[ti].vx *= 0.9f;
        tracks_[ti].vy *= 0.9f;
      }
    }
    for (size_t di = 0; di < nd; ++di) {
      if (d_used[di] || dets[di].score < track_thresh_) continue;
      Track t;
      t.id = next_id_++;
      t.x1 = dets[di].x1; t.y1 = dets[di].y1; t.x2 = dets[di].x2; t.y2 = dets[di].y2;
      t.score = dets[di].score;
      t.label = dets[di].label;
      t.hits = 1;
      tracks_.push_back(t);
      det_track[di] = t.id;
    }
    // 4) 删除长时间未更新的轨迹
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                                 [&](const Track& t) { return t.time_since_update > max_age_; }),
                  tracks_.end());

    // 5) 输出：复制帧，把 track_id 写回检测框（未确认的轨迹 -1）
    std::vector<Box> boxes = dets;
    for (size_t di = 0; di < nd; ++di) {
      boxes[di].track_id = -1;
      if (det_track[di] < 0) continue;
      for (const auto& t : tracks_) {
        if (t.id == det_track[di] && t.hits >= min_hits_ && t.time_since_update == 0) {
          boxes[di].track_id = t.id;
          break;
        }
      }
    }
    auto d = std::make_shared<FrameData>();
    d->meta = f->meta;
    d->bytes = f->bytes;
    d->boxes = std::move(boxes);
    d->meta.stage = name();
    outputs[0] = d;
    return Status::ST_OK;
  }

  void on_stop() override {
    log_info("SORT 跟踪结束：共分配 " + std::to_string(next_id_ - 1) + " 个轨迹 ID");
  }

 private:
  std::string alg_ = "sort";
  int max_age_ = 30, min_hits_ = 1;
  float iou_thr_ = 0.3f, track_thresh_ = 0.5f;
  bool same_label_ = true;
  int next_id_ = 1;
  std::vector<Track> tracks_;
};

}  // namespace

extern "C" WF_EXPORT uint32_t wf_plugin_abi() { return wf::WF_ABI_VERSION; }
extern "C" WF_EXPORT const wf::NodeDesc* wf_plugin_nodes(int* count) {
  if (count) *count = 1;
  return &kDesc;
}
extern "C" WF_EXPORT wf::Node* wf_plugin_create(const char* type, const wf::HostApi* host) {
  if (!host || host->abi_version != wf::WF_ABI_VERSION) return nullptr;
  wf::bind_host(host);
  if (!type || std::strcmp(type, kDesc.type) != 0) return nullptr;
  return new TrackerNode();
}
extern "C" WF_EXPORT void wf_plugin_destroy(wf::Node* node) { delete node; }
extern "C" WF_EXPORT void wf_plugin_shutdown() {}
