// 目标检测插件：YOLO 系列 ONNX 模型（运行时动态加载 onnxruntime.dll，不产生链接期依赖）
// 节点类型：ObjectDetector（参数与 Python 版一致）
//   async_mode=true：检测在独立线程里追最新帧，主链路每帧立即带「最近一次检测结果」下发
//                    （帧率保持视频帧率，框有 det_age_ms 的滞后，与 Python 版一致）
//   async_mode=false：同步检测，每帧现算（帧率受检测耗时限制）
#define WIN32_LEAN_AND_MEAN
#ifndef WF_BUILD_PLUGIN
#define WF_BUILD_PLUGIN
#endif

#include "wf/platform.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "onnxruntime_c_api.h"
#include "wf/path_util.h"
#include "wf/plugin.h"

using namespace wf;

namespace {

const char* const kCoco[] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
};
const int kCocoCount = (int)(sizeof(kCoco) / sizeof(kCoco[0]));

const ParamDesc kParams[] = {
    {"model", ParamType::STRING, "models/yolo26n.onnx", nullptr, nullptr, nullptr, "ONNX 模型路径（相对路径按 exe 目录解析）"},
    {"labels", ParamType::STRING, "", nullptr, nullptr, nullptr, "类别名（逗号分隔，空=COCO 80 类）"},
    {"conf", ParamType::FLOAT, "0.25", "0.01", "1.0", nullptr, "置信度阈值"},
    {"iou", ParamType::FLOAT, "0.45", "0.0", "1.0", nullptr, "NMS 的 IoU 阈值"},
    {"imgsz", ParamType::INT, "640", "160", "1280", nullptr, "网络输入尺寸（正方形，长边缩放到该值）"},
    {"async_mode", ParamType::BOOL, "true", nullptr, nullptr, nullptr, "异步检测：检测在后台线程追最新帧，主链路不停顿"},
    {"backend", ParamType::STRING, "onnx", nullptr, nullptr, nullptr, "推理后端（C++ 版仅支持 onnx）"},
};

const PortDesc kInputs[] = {{"frame", "BGR24|RGB24", "输入图像帧"}};
const PortDesc kOutputs[] = {{"frame", "同输入", "带上检测框与检测耗时/帧率/框龄元数据的帧"}};

const NodeDesc kDesc = {
    "ObjectDetector", "algorithm", "2.0.0",
    "目标检测：YOLO 系列 ONNX 模型（ONNX Runtime 动态加载）",
    1, 1, kInputs, kOutputs, (int)(sizeof(kParams) / sizeof(kParams[0])), kParams,
};

inline float iou(const Box& a, const Box& b) {
  const float x1 = std::max(a.x1, b.x1), y1 = std::max(a.y1, b.y1);
  const float x2 = std::min(a.x2, b.x2), y2 = std::min(a.y2, b.y2);
  const float w = x2 - x1, h = y2 - y1;
  if (w <= 0 || h <= 0) return 0.f;
  const float inter = w * h;
  const float ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return ua > 0 ? inter / ua : 0.f;
}

class DetectorNode : public Node {
 public:
  Status on_start() override {
    conf_ = (float)p_double("conf", 0.25);
    iou_ = (float)p_double("iou", 0.45);
    imgsz_ = std::max(160, p_int("imgsz", 640));
    async_ = p_bool("async_mode", true);
    backend_ = p_string("backend", "onnx");
    if (backend_ != "onnx") log_warn("C++ 后端仅实现 onnx 推理，backend=" + backend_ + " 已按 onnx 处理");

    // 类别表
    {
      std::string raw = p_string("labels", "");
      size_t pos = 0;
      while (pos <= raw.size()) {
        size_t comma = raw.find(',', pos);
        std::string item = raw.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        // trim
        size_t a = item.find_first_not_of(" \t");
        size_t b = item.find_last_not_of(" \t");
        if (a != std::string::npos) labels_.push_back(item.substr(a, b - a + 1));
        if (comma == std::string::npos) break;
        pos = comma + 1;
      }
      if (labels_.empty()) {
        for (int i = 0; i < kCocoCount; ++i) labels_.push_back(kCoco[i]);
      }
    }

    if (!load_ort()) return Status::ST_ERROR;
    if (!create_session()) return Status::ST_ERROR;

    if (async_) {
      worker_ = std::thread(&DetectorNode::async_loop, this);
    }
    char buf[512];
    std::snprintf(buf, sizeof(buf), "已加载模型 %s (输入 %dx%d, %d 类, 异步=%s, 线程=%d)",
                  model_path_.c_str(), in_w_, in_h_, (int)labels_.size(), async_ ? "是" : "否",
                  (int)std::thread::hardware_concurrency());
    log_info(buf);
    return Status::ST_OK;
  }

  Status on_process(const Frame* const* inputs, Frame* outputs, int nin, int nout) override {
    (void)nin; (void)nout;
    if (!inputs || !inputs[0]) return Status::ST_AGAIN;
    const Frame& f = *inputs[0];
    if (!f) return Status::ST_AGAIN;

    if (async_) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        pending_ = f;
        has_pending_ = true;
      }
      cv_.notify_one();

      std::vector<Box> boxes;
      double det_ms = 0, det_fps = 0, age = 0;
      {
        std::lock_guard<std::mutex> lk(mu_);
        boxes = last_boxes_;
        det_ms = det_ms_ema_;
        det_fps = det_fps_;
        age = has_result_ ? std::max(0.0, now() - last_end_ms_) : 0.0;
      }
      outputs[0] = repack(f, std::move(boxes), det_ms, det_fps, age);
      return Status::ST_OK;
    }

    // 同步模式
    auto t0 = std::chrono::steady_clock::now();
    std::vector<Box> boxes = detect(*f);
    double t1 = now();
    double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    det_ms_ema_ = det_ms_ema_ <= 0 ? dt : det_ms_ema_ * 0.8 + dt * 0.2;
    push_det_time(t1);
    outputs[0] = repack(f, std::move(boxes), det_ms_ema_, det_fps_, 0.0);
    return Status::ST_OK;
  }

  void on_stop() override {
    if (async_) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = true;
      }
      cv_.notify_all();
      if (worker_.joinable()) worker_.join();
    }
    if (api_) {
      if (out_name_) { alloc_->Free(alloc_, out_name_); out_name_ = nullptr; }
      if (in_name_) { alloc_->Free(alloc_, in_name_); in_name_ = nullptr; }
      if (sess_) { api_->ReleaseSession(sess_); sess_ = nullptr; }
      if (mem_info_) { api_->ReleaseMemoryInfo(mem_info_); mem_info_ = nullptr; }
      if (env_) { api_->ReleaseEnv(env_); env_ = nullptr; }
      api_ = nullptr;
    }
    if (ort_dll_) {
      unload_library(ort_dll_);
      ort_dll_ = nullptr;
    }
  }

 private:
  // ---- ONNX Runtime 动态加载 ----
  bool load_ort() {
    std::string exe = host_exe_dir();
#ifdef _WIN32
    const char* cands[] = {"/libs/onnxruntime.dll", "/third_party/onnxruntime/onnxruntime.dll"};
#else
    const char* cands[] = {"/libs/libonnxruntime.so", "/third_party/onnxruntime/libonnxruntime.so"};
#endif
    void* h = nullptr;
    for (const char* rel : cands) {
      std::string p = exe + rel;
      if (file_exists(p)) {
        h = load_library_utf8(p);
        if (h) break;
      }
    }
    if (!h) h = load_library_utf8(ort_lib_name());   // 退回系统库搜索路径（PATH / LD_LIBRARY_PATH）
    if (!h) {
#ifdef _WIN32
      log_error("找不到 onnxruntime.dll（应放在 <exe>/libs/onnxruntime.dll）");
#else
      log_error("找不到 libonnxruntime.so（应放在 <exe>/libs/libonnxruntime.so 或 LD_LIBRARY_PATH）");
#endif
      return false;
    }
    ort_dll_ = h;
    auto get_base = reinterpret_cast<const OrtApiBase* (*)()>(lib_symbol(h, "OrtGetApiBase"));
    if (!get_base) {
      log_error("onnxruntime 动态库缺少 OrtGetApiBase 导出");
      return false;
    }
    const OrtApiBase* base = get_base();
    api_ = base->GetApi(ORT_API_VERSION);
    if (!api_) {
      log_error("onnxruntime 版本与头文件 ABI 不匹配（需要 API 版本 " + std::to_string(ORT_API_VERSION) + "）");
      return false;
    }
    return true;
  }

  void ort_err(const char* what, OrtStatus* st) {
    if (!st) return;
    log_error(std::string(what) + " 失败: " + api_->GetErrorMessage(st));
    api_->ReleaseStatus(st);
  }

  bool create_session() {
    std::string model = p_string("model", "");
    if (model.empty()) {
      log_error("未配置模型路径 (model)");
      return false;
    }
    std::string exe = host_exe_dir();
    std::string path;
    if (file_exists(model)) path = model;
    else if (file_exists(join_path(exe, model))) path = join_path(exe, model);
    else if (file_exists(join_path(join_path(exe, "models"), path_basename(model))))
      path = join_path(join_path(exe, "models"), path_basename(model));
    if (path.empty()) {
      log_error("模型文件不存在: " + model);
      return false;
    }
    model_path_ = path;

    if (api_->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "wf_detect", &env_) != nullptr) {
      log_error("CreateEnv 失败");
      return false;
    }
    OrtSessionOptions* opts = nullptr;
    api_->CreateSessionOptions(&opts);
    api_->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);
    // 推理线程数：默认交给 ORT；显式设为物理核一半左右，避免与采集/显示线程抢核
    unsigned hw = std::thread::hardware_concurrency();
    if (hw >= 4) api_->SetIntraOpNumThreads(opts, (int)(hw / 2));

    OrtStatus* st = api_->CreateSession(env_, ort_path(path).c_str(), opts, &sess_);
    api_->ReleaseSessionOptions(opts);
    if (st) {
      ort_err("CreateSession", st);
      return false;
    }

    api_->GetAllocatorWithDefaultOptions(&alloc_);
    if (api_->SessionGetInputName(sess_, 0, alloc_, &in_name_) != nullptr ||
        api_->SessionGetOutputName(sess_, 0, alloc_, &out_name_) != nullptr) {
      log_error("读取模型输入/输出名失败");
      return false;
    }

    // 输入尺寸：模型固定维度优先，否则用参数 imgsz
    in_w_ = in_h_ = imgsz_;
    OrtTypeInfo* ti = nullptr;
    if (api_->SessionGetInputTypeInfo(sess_, 0, &ti) == nullptr && ti) {
      const OrtTensorTypeAndShapeInfo* tsi = nullptr;
      if (api_->CastTypeInfoToTensorInfo(ti, &tsi) == nullptr && tsi) {
        int64_t dims[8] = {0};
        size_t nd = 0;
        if (api_->GetDimensionsCount(tsi, &nd) == nullptr && nd == 4) {
          api_->GetDimensions(tsi, dims, nd);
          if (dims[2] > 0 && dims[3] > 0) {
            in_h_ = (int)dims[2];
            in_w_ = (int)dims[3];
          }
        }
      }
      api_->ReleaseTypeInfo(ti);
    }
    if (api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info_) != nullptr) {
      log_error("CreateCpuMemoryInfo 失败");
      return false;
    }
    input_.assign((size_t)3 * in_w_ * in_h_, 0.f);
    return true;
  }

  // ---- 预处理：letterbox（灰边 114）+ BGR→RGB + NCHW float/255 ----
  void preprocess(const FrameData& f) {
    const int w = (int)f.meta.width, h = (int)f.meta.height;
    const int sz_w = in_w_, sz_h = in_h_;
    const float gray = 114.f / 255.f;
    std::fill(input_.begin(), input_.end(), gray);
    if (w <= 0 || h <= 0 || f.bytes.size() < (size_t)w * h * 3) return;
    const bool rgb_in = f.meta.format == PixelFormat::FMT_RGB24;

    const float r = std::min((float)sz_w / (float)w, (float)sz_h / (float)h);
    const int nw = std::max(1, (int)std::lround(w * r));
    const int nh = std::max(1, (int)std::lround(h * r));
    const int left = (sz_w - nw) / 2, top = (sz_h - nh) / 2;
    scale_ = r;
    pad_l_ = left;
    pad_t_ = top;

    const size_t plane = (size_t)sz_w * sz_h;
    if (nw == w && nh == h) {
      // 常见情形（640x480 → 640x640）：1:1 直拷
      for (int y = 0; y < h; ++y) {
        const uint8_t* src = f.bytes.data() + (size_t)y * w * 3;
        float* dr = input_.data() + (size_t)(top + y) * sz_w + left;
        float* dg = input_.data() + plane + (size_t)(top + y) * sz_w + left;
        float* db = input_.data() + 2 * plane + (size_t)(top + y) * sz_w + left;
        for (int x = 0; x < w; ++x) {
          const float b = src[x * 3 + 0] / 255.f, g = src[x * 3 + 1] / 255.f, rr = src[x * 3 + 2] / 255.f;
          if (rgb_in) { dr[x] = b; dg[x] = g; db[x] = rr; }
          else { dr[x] = rr; dg[x] = g; db[x] = b; }
        }
      }
      return;
    }
    // 双线性缩放
    for (int y = 0; y < nh; ++y) {
      const float sy = std::min(std::max((y + 0.5f) / r - 0.5f, 0.f), (float)(h - 1));
      const int y0 = (int)sy, y1 = std::min(y0 + 1, h - 1);
      const float fy = sy - y0;
      const uint8_t* r0 = f.bytes.data() + (size_t)y0 * w * 3;
      const uint8_t* r1 = f.bytes.data() + (size_t)y1 * w * 3;
      float* dr = input_.data() + (size_t)(top + y) * sz_w + left;
      float* dg = input_.data() + plane + (size_t)(top + y) * sz_w + left;
      float* db = input_.data() + 2 * plane + (size_t)(top + y) * sz_w + left;
      for (int x = 0; x < nw; ++x) {
        const float sx = std::min(std::max((x + 0.5f) / r - 0.5f, 0.f), (float)(w - 1));
        const int x0 = (int)sx, x1 = std::min(x0 + 1, w - 1);
        const float fx = sx - x0;
        auto sample = [&](int c) {
          const float v00 = r0[x0 * 3 + c], v01 = r0[x1 * 3 + c];
          const float v10 = r1[x0 * 3 + c], v11 = r1[x1 * 3 + c];
          const float a = v00 + (v01 - v00) * fx;
          const float b = v10 + (v11 - v10) * fx;
          return (a + (b - a) * fy) / 255.f;
        };
        const float b = sample(0), g = sample(1), rr = sample(2);
        if (rgb_in) { dr[x] = b; dg[x] = g; db[x] = rr; }
        else { dr[x] = rr; dg[x] = g; db[x] = b; }
      }
    }
  }

  // ---- 推理 + 后处理（NMS）----
  std::vector<Box> detect(const FrameData& f) {
    std::vector<Box> out;
    preprocess(f);
    const int64_t ishape[4] = {1, 3, in_h_, in_w_};
    OrtValue* in_val = nullptr;
    if (api_->CreateTensorWithDataAsOrtValue(mem_info_, input_.data(), input_.size() * sizeof(float),
                                             ishape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_val) != nullptr) {
      log_warn("CreateTensor 失败");
      return out;
    }
    const char* in_names[1] = {in_name_};
    const char* out_names[1] = {out_name_};
    const OrtValue* ins[1] = {in_val};
    OrtValue* outs[1] = {nullptr};
    OrtStatus* st = api_->Run(sess_, nullptr, in_names, ins, 1, out_names, 1, outs);
    api_->ReleaseValue(in_val);
    if (st) {
      ort_err("Run", st);
      return out;
    }
    if (!outs[0]) return out;

    float* data = nullptr;
    api_->GetTensorMutableData(outs[0], (void**)&data);
    OrtTensorTypeAndShapeInfo* tsi = nullptr;
    api_->GetTensorTypeAndShape(outs[0], &tsi);
    int64_t dims[8] = {0};
    size_t nd = 0;
    api_->GetDimensionsCount(tsi, &nd);
    if (nd > 8) nd = 8;
    api_->GetDimensions(tsi, dims, nd);
    api_->ReleaseTensorTypeAndShapeInfo(tsi);

    if (!data || nd != 3) {
      api_->ReleaseValue(outs[0]);
      return out;
    }
    // 支持 [1, 4+nc, N] 与 [1, N, 4+nc] 两种排布
    const int64_t d1 = dims[1], d2 = dims[2];
    const int64_t C = std::min(d1, d2), N = std::max(d1, d2);
    const bool chan_first = (d1 == C);
    if (C < 5) { api_->ReleaseValue(outs[0]); return out; }
    const int nc = (int)C - 4;
    const int src_w = (int)f.meta.width, src_h = (int)f.meta.height;

    std::vector<Box> cand;
    cand.reserve(64);
    for (int64_t i = 0; i < N; ++i) {
      const float* base = chan_first ? (data + i) : (data + i * C);
      const int64_t stride = chan_first ? N : 1;
      float best = -1.f;
      int best_c = 0;
      for (int c = 0; c < nc; ++c) {
        const float v = base[(4 + c) * stride];
        if (v > best) { best = v; best_c = c; }
      }
      if (best < conf_) continue;
      const float cx = base[0], cy = base[1 * stride], bw = base[2 * stride], bh = base[3 * stride];
      Box b;
      b.x1 = std::max(0.f, std::min((float)src_w, (cx - bw * 0.5f - (float)pad_l_) / scale_));
      b.y1 = std::max(0.f, std::min((float)src_h, (cy - bh * 0.5f - (float)pad_t_) / scale_));
      b.x2 = std::max(0.f, std::min((float)src_w, (cx + bw * 0.5f - (float)pad_l_) / scale_));
      b.y2 = std::max(0.f, std::min((float)src_h, (cy + bh * 0.5f - (float)pad_t_) / scale_));
      if (b.x2 <= b.x1 || b.y2 <= b.y1) continue;
      b.score = best;
      b.cls = best_c;
      b.label = best_c < (int)labels_.size() ? labels_[best_c] : std::to_string(best_c);
      cand.push_back(std::move(b));
    }
    api_->ReleaseValue(outs[0]);

    // NMS：按分数降序贪心抑制（与 OpenCV dnn.NMSBoxes 行为一致：跨类别统一抑制）
    std::sort(cand.begin(), cand.end(), [](const Box& a, const Box& b) { return a.score > b.score; });
    for (const auto& b : cand) {
      bool keep = true;
      for (const auto& k : out) {
        if (iou(b, k) > iou_) { keep = false; break; }
      }
      if (keep) out.push_back(b);
    }
    return out;
  }

  void push_det_time(double t_ms) {
    det_times_.push_back(t_ms);
    while (det_times_.size() > 2 && t_ms - det_times_.front() > 2000.0) det_times_.pop_front();
    if (det_times_.size() >= 2) {
      double span = (det_times_.back() - det_times_.front()) / 1000.0;
      det_fps_ = span > 0 ? (double)(det_times_.size() - 1) / span : 0.0;
    }
  }

  void async_loop() {
    for (;;) {
      Frame f;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return has_pending_ || quit_; });
        if (quit_) break;
        f = pending_;
        has_pending_ = false;
        pending_.reset();
      }
      if (!f) continue;
      auto t0 = std::chrono::steady_clock::now();
      std::vector<Box> boxes = detect(*f);
      double t1 = now();
      double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      {
        std::lock_guard<std::mutex> lk(mu_);
        last_boxes_ = std::move(boxes);
        last_end_ms_ = t1;
        has_result_ = true;
        det_ms_ema_ = det_ms_ema_ <= 0 ? dt : det_ms_ema_ * 0.8 + dt * 0.2;
        push_det_time(t1);
      }
    }
  }

  Frame repack(const Frame& f, std::vector<Box> boxes, double det_ms, double det_fps, double age) {
    auto d = std::make_shared<FrameData>();
    d->meta = f->meta;
    d->bytes = f->bytes;
    d->boxes = std::move(boxes);
    d->meta.det_ms = det_ms;
    d->meta.det_fps = det_fps;
    d->meta.det_age_ms = age;
    d->meta.stage = name();
    return d;
  }

  const OrtApi* api_ = nullptr;
  void* ort_dll_ = nullptr;
  OrtEnv* env_ = nullptr;
  OrtSession* sess_ = nullptr;
  OrtMemoryInfo* mem_info_ = nullptr;
  OrtAllocator* alloc_ = nullptr;
  char* in_name_ = nullptr;
  char* out_name_ = nullptr;
  std::string model_path_;
  std::vector<std::string> labels_;
  std::vector<float> input_;
  int in_w_ = 640, in_h_ = 640, imgsz_ = 640;
  float conf_ = 0.25f, iou_ = 0.45f;
  bool async_ = true;
  std::string backend_;
  float scale_ = 1.f;
  int pad_l_ = 0, pad_t_ = 0;
  double det_ms_ema_ = 0, det_fps_ = 0;
  std::deque<double> det_times_;

  // 异步共享状态
  std::mutex mu_;
  std::condition_variable cv_;
  Frame pending_;
  bool has_pending_ = false, quit_ = false, has_result_ = false;
  std::vector<Box> last_boxes_;
  double last_end_ms_ = 0;
  std::thread worker_;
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
  return new DetectorNode();
}
extern "C" WF_EXPORT void wf_plugin_destroy(wf::Node* node) { delete node; }
extern "C" WF_EXPORT void wf_plugin_shutdown() {}
