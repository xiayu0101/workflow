// YOLOE 开放词表实例分割插件（文本提示，运行期可切换类别）
// 模型（与 Python 版共用 models/yoloe 目录）：
//   mobileclip/text_model.onnx   MobileCLIP BLT 文本编码器：input_ids int64[N,77] -> text_embeds float[N,512]
//   yoloe-11s-seg.onnx           输入 images float[1,3,640,640] + text_feats float[1,16,512]
//                                输出 output0[1, 4+16+32, 8400]（框+16类得分+32掩码系数）、output1[1,32,160,160]（原型掩码）
//   clip_tokenizer.json          CLIP BPE 词表（与 SAM3 同一套，直接复用 ClipTok）
// 运行时把当前 labels 的文本特征写入前 k 个槽位、其余补零，推理只解析前 k 类；
// 提示由 Web API /api/yoloe/prompt 写入 HostApi 节点提示，无需重启流水线。
// 依赖：ONNX Runtime 动态加载（libs/onnxruntime.dll），插件本身不链接 ORT。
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
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "onnxruntime_c_api.h"
#include "core/json.h"
#include "wf/path_util.h"
#include "wf/plugin.h"

using namespace wf;

namespace {

const ParamDesc kParams[] = {
    {"model_dir", ParamType::STRING, "models/yoloe", nullptr, nullptr, nullptr, "YOLOE 模型目录（yoloe-11s-seg.onnx / mobileclip / clip_tokenizer.json）"},
    {"text_prompt", ParamType::STRING, "person", nullptr, nullptr, nullptr, "默认类别（逗号分隔，运行期前端可改）"},
    {"conf", ParamType::FLOAT, "0.25", "0.0", "1.0", nullptr, "置信度阈值"},
    {"nms_iou", ParamType::FLOAT, "0.7", "0.0", "1.0", nullptr, "NMS IoU"},
    {"mask_threshold", ParamType::FLOAT, "0.5", "0.0", "1.0", nullptr, "掩码阈值"},
    {"max_instances", ParamType::INT, "20", "1", "100", nullptr, "最大实例数"},
    {"mask_alpha", ParamType::FLOAT, "0.4", "0.0", "1.0", nullptr, "掩码叠加透明度"},
    {"async_mode", ParamType::BOOL, "true", nullptr, nullptr, nullptr, "异步推理：后台追最新帧，画面不阻塞"},
};

const PortDesc kInputs[] = {{"frame", "BGR24|RGB24", "输入图像帧"}};
const PortDesc kOutputs[] = {{"frame", "同输入", "带上 YOLOE 实例掩码与类别框的帧"}};

const NodeDesc kDesc = {
    "YoloESegmenter", "algorithm", "1.0.0",
    "YOLOE 开放词表实例分割（文本提示，运行期可换类别，ONNX Runtime 动态加载）",
    1, 1, kInputs, kOutputs, (int)(sizeof(kParams) / sizeof(kParams[0])), kParams,
};

const int MAX_CLASSES = 16;
const int IMG_SIZE = 640;
const int CTX_LEN = 77;
const int PROTO_N = 32;

inline float sigmoidf(float x) {
  x = std::max(-60.f, std::min(60.f, x));
  return 1.f / (1.f + std::exp(-x));
}

std::vector<std::string> utf8_split(const std::string& s) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i < s.size()) {
    unsigned char c = (unsigned char)s[i];
    size_t n = (c < 0x80) ? 1 : (c < 0xE0) ? 2 : (c < 0xF0) ? 3 : 4;
    if (i + n > s.size()) n = 1;
    out.push_back(s.substr(i, n));
    i += n;
  }
  return out;
}

// ---------------- CLIP BPE 分词器（同 sam3_segment） ----------------
class ClipTok {
 public:
  bool load(const std::string& path) {
    std::string text, err;
    if (!read_text(path, text)) return false;
    Json j;
    if (!Json::parse(text, j, err) || !j.is_object()) return false;
    const Json* enc = j.get("encoder");
    const Json* byte_enc = j.get("byte_encoder");
    const Json* merges = j.get("merges");
    if (!enc || !byte_enc || !merges) return false;
    for (const auto& kv : enc->obj) {
      if (kv.second.is_number()) encoder_[kv.first] = (int)kv.second.num;
    }
    for (const auto& kv : byte_enc->obj) {
      int b = std::atoi(kv.first.c_str());
      if (b >= 0 && b < 256 && kv.second.is_string()) bytes_[b] = kv.second.str;
    }
    for (const auto& m : merges->arr) {
      std::string s = m.is_string() ? m.str : (m.is_array() && m.arr.size() == 2
                                                  ? m.arr[0].as_string() + " " + m.arr[1].as_string()
                                                  : "");
      size_t sp = s.find(' ');
      if (sp != std::string::npos) ranks_[s.substr(0, sp) + "\x1f" + s.substr(sp + 1)] = (int)ranks_.size();
    }
    return !encoder_.empty() && !ranks_.empty();
  }

  std::vector<int64_t> encode(const std::string& text, int ctx = CTX_LEN) const {
    std::vector<std::string> pieces;
    std::string cur;
    auto flush = [&]() {
      if (cur.empty()) return;
      std::string mapped;
      for (unsigned char b : cur) mapped += bytes_[b];
      auto cps = utf8_split(mapped);
      if (!cps.empty()) cps.back() += "</w>";
      while (cps.size() > 1) {
        int best = 1 << 30;
        size_t bi = 0;
        for (size_t i = 0; i + 1 < cps.size(); ++i) {
          auto it = ranks_.find(cps[i] + "\x1f" + cps[i + 1]);
          int r = (it == ranks_.end()) ? (1 << 30) : it->second;
          if (r < best) { best = r; bi = i; }
        }
        if (best == (1 << 30)) break;
        std::vector<std::string> next;
        for (size_t i = 0; i < cps.size();) {
          if (i + 1 < cps.size() && cps[i] + "\x1f" + cps[i + 1] == cps[bi] + "\x1f" + cps[bi + 1]) {
            next.push_back(cps[i] + cps[i + 1]);
            i += 2;
          } else {
            next.push_back(cps[i]);
            ++i;
          }
        }
        cps.swap(next);
      }
      for (const auto& cp : cps) {
        auto it = encoder_.find(cp);
        pieces.push_back(std::to_string(it == encoder_.end() ? 49407 : it->second));
      }
      cur.clear();
    };
    for (size_t i = 0; i < text.size();) {
      unsigned char c = (unsigned char)text[i];
      if (c >= 'A' && c <= 'Z') { cur += (char)(c + 32); ++i; }
      else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) { cur += (char)c; ++i; }
      else if (c == ' ' || c == '\t' || c == '\r' || c == '\n') { flush(); ++i; }
      else if (c < 0x80) { flush(); cur += (char)c; flush(); ++i; }
      else {
        size_t n = (c < 0xE0) ? 2 : (c < 0xF0) ? 3 : 4;
        if (i + n > text.size()) n = 1;
        flush();
        cur = text.substr(i, n);
        flush();
        i += n;
      }
    }
    flush();
    std::vector<int64_t> ids;
    ids.push_back(49406);
    for (size_t i = 0; i < pieces.size() && (int)ids.size() < ctx - 1; ++i) {
      ids.push_back(std::atoi(pieces[i].c_str()));
    }
    ids.push_back(49407);
    while ((int)ids.size() < ctx) ids.push_back(0);
    ids.resize(ctx);
    return ids;
  }

 private:
  static bool read_text(const std::string& path, std::string& out) {
    FILE* f = open_file_utf8(path, "rb");
    if (!f) return false;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return false; }
    long n = ftell(f);
    if (n < 0) { fclose(f); return false; }
    rewind(f);
    out.resize((size_t)n);
    size_t got = fread(&out[0], 1, (size_t)n, f);
    fclose(f);
    out.resize(got);
    return true;
  }
  std::map<std::string, int> encoder_;
  std::string bytes_[256];
  std::map<std::string, int> ranks_;
};

struct Detection {
  float x1 = 0, y1 = 0, x2 = 0, y2 = 0, score = 0;
  std::string label;
  std::vector<uint8_t> mask;  // 原图分辨率二值掩码
};

struct Prompt {
  std::vector<std::string> labels;
  int rev = 0;
};

struct Result {
  std::vector<Detection> dets;
  double lat_ms = 0;
  std::vector<std::string> labels;
  int w = 0, h = 0;
  int rev = 0;
};

// 双线性缩放到 letterbox 画布上的 (left,top,nw,nh) 区域；其余区域填 114
void letterbox_rgb(const uint8_t* src, int sw, int sh, int bpp, bool src_rgb,
                   uint8_t* dst, int dw, int dh, int& left, int& top, int& nw, int& nh, float& scale) {
  std::memset(dst, 114, (size_t)dw * dh * 3);
  scale = (float)dw / (float)std::max(sw, sh);
  nw = std::max(1, (int)std::lround(sw * scale));
  nh = std::max(1, (int)std::lround(sh * scale));
  left = (dw - nw) / 2;
  top = (dh - nh) / 2;
  for (int y = 0; y < nh; ++y) {
    float fy = (float)(y + 0.5f) * sh / nh - 0.5f;
    int y0 = std::max(0, (int)std::floor(fy)), y1 = std::min(sh - 1, y0 + 1);
    float wy = std::max(0.f, std::min(1.f, fy - y0));
    for (int x = 0; x < nw; ++x) {
      float fx = (float)(x + 0.5f) * sw / nw - 0.5f;
      int x0 = std::max(0, (int)std::floor(fx)), x1 = std::min(sw - 1, x0 + 1);
      float wx = std::max(0.f, std::min(1.f, fx - x0));
      uint8_t* dp = dst + ((size_t)(y + top) * dw + (x + left)) * 3;
      for (int c = 0; c < 3; ++c) {
        int sc = src_rgb ? c : (2 - c);
        float v00 = src[(size_t)(y0 * sw + x0) * bpp + sc];
        float v01 = src[(size_t)(y0 * sw + x1) * bpp + sc];
        float v10 = src[(size_t)(y1 * sw + x0) * bpp + sc];
        float v11 = src[(size_t)(y1 * sw + x1) * bpp + sc];
        float v = (v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy;
        dp[c] = (uint8_t)std::max(0.f, std::min(255.f, v + 0.5f));
      }
    }
  }
}

std::vector<std::string> parse_labels(const std::string& raw) {
  // 逗号 / 中文逗号 / 顿号分隔
  std::vector<std::string> parts;
  std::string cur;
  auto flush = [&]() {
    size_t a = cur.find_first_not_of(" \t\r\n");
    if (a != std::string::npos) {
      size_t b = cur.find_last_not_of(" \t\r\n");
      std::string s = cur.substr(a, b - a + 1);
      if (!s.empty() && std::find(parts.begin(), parts.end(), s) == parts.end()) parts.push_back(s);
    }
    cur.clear();
  };
  for (size_t i = 0; i < raw.size();) {
    unsigned char c = (unsigned char)raw[i];
    if (c == ',') { flush(); ++i; }
    else if (c == 0xEF && i + 2 < raw.size() && (unsigned char)raw[i + 1] == 0xBC && (unsigned char)raw[i + 2] == 0x8C) {
      flush(); i += 3;  // ，
    } else if (c == 0xE3 && i + 2 < raw.size() && (unsigned char)raw[i + 1] == 0x80 && (unsigned char)raw[i + 2] == 0x81) {
      flush(); i += 3;  // 、
    } else { cur += raw[i]; ++i; }
  }
  flush();
  if ((int)parts.size() > MAX_CLASSES) parts.resize(MAX_CLASSES);
  return parts;
}

class YoloeNode : public Node {
 public:
  static const NodeDesc& desc() { return kDesc; }

  Status on_start() override {
    conf_ = (float)p_double("conf", 0.25);
    nms_iou_ = (float)p_double("nms_iou", 0.7);
    mask_thr_ = (float)p_double("mask_threshold", 0.5);
    max_inst_ = std::max(1, p_int("max_instances", 20));
    alpha_ = (float)p_double("mask_alpha", 0.4);
    async_ = p_bool("async_mode", true);
    default_labels_ = parse_labels(p_string("text_prompt", "person"));
    if (default_labels_.empty()) default_labels_.push_back("person");
    model_dir_ = p_string("model_dir", "models/yoloe");
    if (!file_exists(model_dir_)) model_dir_ = join_path(host_exe_dir(), model_dir_);
    if (!file_exists(model_dir_)) model_dir_ = join_path(join_path(host_exe_dir(), "models"), "yoloe");

    if (!load_ort()) return Status::ST_ERROR;
    if (!create_sessions()) return Status::ST_ERROR;
    if (async_) worker_ = std::thread(&YoloeNode::async_loop, this);
    char buf[640];
    const std::string labs = join_labels(default_labels_);
    std::snprintf(buf, sizeof(buf), "YOLOE 已加载（%s，类别槽 %d，输入 %dx%d，默认类别 [%s]，异步=%s）",
                  model_dir_.c_str(), nc_, in_w_, in_h_, labs.c_str(), async_ ? "是" : "否");
    log_info(buf);
    return Status::ST_OK;
  }

  Status on_process(const Frame* const* inputs, Frame* outputs, int nin, int nout) override {
    (void)nin; (void)nout;
    if (!inputs || !inputs[0] || !*inputs[0]) return Status::ST_AGAIN;
    Frame f = *inputs[0];
    Prompt pm = read_prompt();
    if (async_) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        pending_ = f;
        pending_prompt_ = pm;
        has_pending_ = true;
      }
      cv_.notify_one();
      Result res;
      {
        std::lock_guard<std::mutex> lk(mu_);
        res = last_;
        if (has_result_) age_ms_ = std::max(0.0, now_ms() - last_end_ms_);
      }
      outputs[0] = apply(f, res, age_ms_);
      return Status::ST_OK;
    }
    auto t0 = std::chrono::steady_clock::now();
    Result res = infer(f, pm);
    double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    det_ms_ema_ = det_ms_ema_ <= 0 ? dt : det_ms_ema_ * 0.8 + dt * 0.2;
    res.lat_ms = dt;
    outputs[0] = apply(f, res, 0.0);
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
    release_sessions();
    if (ort_dll_) { unload_library(ort_dll_); ort_dll_ = nullptr; }
  }

 private:
  static std::string join_labels(const std::vector<std::string>& labels) {
    std::string s;
    for (size_t i = 0; i < labels.size(); ++i) {
      if (i) s += ", ";
      s += labels[i];
    }
    return s;
  }

  // ---------------- ORT 动态加载 ----------------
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
      if (file_exists(p)) { h = load_library_utf8(p); if (h) break; }
    }
    if (!h) h = load_library_utf8(ort_lib_name());
    if (!h) {
#ifdef _WIN32
      log_error("找不到 onnxruntime.dll");
#else
      log_error("找不到 libonnxruntime.so（<exe>/libs 或 LD_LIBRARY_PATH）");
#endif
      return false;
    }
    ort_dll_ = h;
    auto get_base = reinterpret_cast<const OrtApiBase* (*)()>(lib_symbol(h, "OrtGetApiBase"));
    if (!get_base) { log_error("onnxruntime 动态库缺少 OrtGetApiBase"); return false; }
    api_ = get_base()->GetApi(ORT_API_VERSION);
    return api_ != nullptr;
  }

  void ort_err(const char* what, OrtStatus* st) {
    if (!st) return;
    log_error(std::string(what) + ": " + api_->GetErrorMessage(st));
    api_->ReleaseStatus(st);
  }

  bool make_session(const std::string& rel, OrtSession** out) {
    std::string path = join_path(model_dir_, rel);
    if (!file_exists(path)) { log_error("YOLOE 模型文件缺失: " + path); return false; }
    OrtSessionOptions* opts = nullptr;
    api_->CreateSessionOptions(&opts);
    api_->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);
    unsigned hw = std::thread::hardware_concurrency();
    if (hw >= 4) api_->SetIntraOpNumThreads(opts, (int)(hw / 2 > 8 ? 8 : hw / 2));
    // 仅当 onnxruntime.dll 导出 CUDA EP 注册符号时才启用（CPU 版 DLL 直接调用会崩溃）
    if (ort_dll_ && lib_symbol(ort_dll_, "OrtSessionOptionsAppendExecutionProvider_CUDA")) {
      OrtStatus* cuda_st = api_->SessionOptionsAppendExecutionProvider_CUDA(opts, 0);
      if (cuda_st) api_->ReleaseStatus(cuda_st);
      else log_info("YOLOE 已启用 CUDAExecutionProvider");
    }
    OrtStatus* st = api_->CreateSession(env_, ort_path(path).c_str(), opts, out);
    api_->ReleaseSessionOptions(opts);
    if (st) { ort_err(("CreateSession " + rel).c_str(), st); return false; }
    return true;
  }

  bool create_sessions() {
    if (api_->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "wf_yoloe", &env_)) { log_error("CreateEnv 失败"); return false; }
    if (!make_session("mobileclip/text_model.onnx", &sess_text_)) return false;
    if (!make_session("yoloe-11s-seg.onnx", &sess_det_)) return false;
    if (api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info_)) { log_error("CreateCpuMemoryInfo 失败"); return false; }
    if (api_->GetAllocatorWithDefaultOptions(&alloc_)) { log_error("GetAllocator 失败"); return false; }
    if (!tok_.load(join_path(model_dir_, "clip_tokenizer.json"))) { log_error("加载 clip_tokenizer.json 失败"); return false; }

    in_w_ = IMG_SIZE; in_h_ = IMG_SIZE; nc_ = MAX_CLASSES;
    // 从检测模型输入读尺寸与类别槽位数
    size_t nin = 0;
    api_->SessionGetInputCount(sess_det_, &nin);
    for (size_t i = 0; i < nin; ++i) {
      char* nm = nullptr;
      if (api_->SessionGetInputName(sess_det_, i, alloc_, &nm) != nullptr) continue;
      std::string name(nm);
      api_->AllocatorFree(alloc_, nm);
      OrtTypeInfo* t = nullptr;
      if (api_->SessionGetInputTypeInfo(sess_det_, i, &t) == nullptr && t) {
        const OrtTensorTypeAndShapeInfo* tsi = nullptr;
        if (api_->CastTypeInfoToTensorInfo(t, &tsi) == nullptr && tsi) {
          int64_t d[8] = {0}; size_t nd = 0;
          api_->GetDimensionsCount(tsi, &nd);
          api_->GetDimensions(tsi, d, nd);
          if (name == "images" && nd == 4 && d[2] > 0 && d[3] > 0) { in_h_ = (int)d[2]; in_w_ = (int)d[3]; }
          if (name == "text_feats" && nd == 3 && d[1] > 0) nc_ = (int)d[1];
        }
        api_->ReleaseTypeInfo(t);
      }
    }
    // 输出通道 = 4 + nc + 32 → 反推 nc（更可靠）
    OrtTypeInfo* ot = nullptr;
    if (api_->SessionGetOutputTypeInfo(sess_det_, 0, &ot) == nullptr && ot) {
      const OrtTensorTypeAndShapeInfo* tsi = nullptr;
      if (api_->CastTypeInfoToTensorInfo(ot, &tsi) == nullptr && tsi) {
        int64_t d[8] = {0}; size_t nd = 0;
        api_->GetDimensionsCount(tsi, &nd);
        api_->GetDimensions(tsi, d, nd);
        if (nd == 3 && d[1] > 4 + PROTO_N) nc_ = (int)d[1] - 4 - PROTO_N;
      }
      api_->ReleaseTypeInfo(ot);
    }
    if (nc_ < 1 || nc_ > 64) nc_ = MAX_CLASSES;
    feat_buf_.assign((size_t)nc_ * 512, 0.f);
    return true;
  }

  void release_sessions() {
    if (api_) {
      if (sess_det_) api_->ReleaseSession(sess_det_);
      if (sess_text_) api_->ReleaseSession(sess_text_);
      if (mem_info_) api_->ReleaseMemoryInfo(mem_info_);
      if (env_) api_->ReleaseEnv(env_);
    }
    sess_det_ = sess_text_ = nullptr;
    mem_info_ = nullptr;
    env_ = nullptr;
    api_ = nullptr;
  }

  // ---------------- 运行期提示 ----------------
  Prompt read_prompt() {
    Prompt pm;
    std::string js = host_get_node_prompt(name());
    if (!js.empty()) {
      Json j;
      std::string perr;
      if (Json::parse(js, j, perr) && j.is_object()) {
        if (const Json* rv = j.get("prompt_rev")) {
          if (rv->is_number()) pm.rev = (int)rv->num;
        }
        const Json* lb = j.get("labels");
        if (lb && lb->is_array()) {
          for (const auto& v : lb->arr) {
            if (v.is_string()) {
              auto p = parse_labels(v.str);
              for (auto& s : p) {
                if (std::find(pm.labels.begin(), pm.labels.end(), s) == pm.labels.end()) pm.labels.push_back(s);
              }
            }
          }
          if ((int)pm.labels.size() > MAX_CLASSES) pm.labels.resize(MAX_CLASSES);
        } else if (lb && lb->is_string()) {
          pm.labels = parse_labels(lb->str);
        } else if (const Json* tx = j.get("text")) {
          if (tx->is_string()) pm.labels = parse_labels(tx->str);
        }
      }
    }
    if (pm.labels.empty()) pm.labels = default_labels_;
    return pm;
  }

  // ---------------- 文本编码（带按类别缓存） ----------------
  bool ensure_text_feats(const std::vector<std::string>& labels) {
    std::string key;
    for (const auto& s : labels) key += s + "\x1f";
    {
      std::lock_guard<std::mutex> lk(feat_mu_);
      if (key == cached_key_) return true;
    }
    int n = (int)std::min((size_t)labels.size(), (size_t)nc_);
    if (n <= 0) return false;
    std::vector<int64_t> ids((size_t)n * CTX_LEN, 0);
    for (int i = 0; i < n; ++i) {
      auto t = tok_.encode(labels[i], CTX_LEN);
      for (int j = 0; j < CTX_LEN; ++j) ids[(size_t)i * CTX_LEN + j] = t[j];
    }
    int64_t in_dims[2] = {n, CTX_LEN};
    OrtValue* in_val = nullptr;
    OrtStatus* st = api_->CreateTensorWithDataAsOrtValue(mem_info_, ids.data(), ids.size() * sizeof(int64_t),
                                                        in_dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &in_val);
    if (st) { ort_err("CreateTensor(input_ids)", st); return false; }
    const char* in_names[1] = {"input_ids"};
    const char* out_names[1] = {"text_embeds"};
    OrtValue* out_val = nullptr;
    st = api_->Run(sess_text_, nullptr, in_names, (const OrtValue* const*)&in_val, 1, out_names, 1, &out_val);
    api_->ReleaseValue(in_val);
    if (st) { ort_err("Run(text_model)", st); return false; }
    float* emb = nullptr;
    if (api_->GetTensorMutableData(out_val, (void**)&emb) != nullptr || !emb) {
      api_->ReleaseValue(out_val);
      log_error("text_model 输出为空");
      return false;
    }
    std::vector<float> feats((size_t)nc_ * 512, 0.f);
    for (int i = 0; i < n; ++i) {
      std::memcpy(&feats[(size_t)i * 512], emb + (size_t)i * 512, 512 * sizeof(float));
    }
    api_->ReleaseValue(out_val);
    {
      std::lock_guard<std::mutex> lk(feat_mu_);
      feat_buf_.swap(feats);
      cached_key_ = key;
    }
    return true;
  }

  std::vector<float> current_feats() {
    std::lock_guard<std::mutex> lk(feat_mu_);
    return feat_buf_;
  }

  // ---------------- 推理 ----------------
  Result infer(const Frame& f, const Prompt& pm) {
    Result res;
    res.w = (int)f->meta.width;
    res.h = (int)f->meta.height;
    res.labels = pm.labels;
    res.rev = pm.rev;
    if (res.w <= 0 || res.h <= 0 || pm.labels.empty()) {
      // 无提示：返回空结果（保留标签信息以便前端展示）
      return res;
    }
    if (!ensure_text_feats(pm.labels)) return res;
    std::vector<float> feats = current_feats();
    bool src_rgb = f->meta.format == PixelFormat::FMT_RGB24;

    // 1) letterbox + 归一化 float CHW
    std::vector<uint8_t> canvas((size_t)in_w_ * in_h_ * 3);
    int left = 0, top = 0, nw = 0, nh = 0;
    float scale = 1.f;
    letterbox_rgb(f->bytes.data(), res.w, res.h, 3, src_rgb, canvas.data(), in_w_, in_h_, left, top, nw, nh, scale);
    std::vector<float> chw(3 * (size_t)in_w_ * in_h_);
    for (int y = 0; y < in_h_; ++y) {
      for (int x = 0; x < in_w_; ++x) {
        const uint8_t* p = &canvas[((size_t)y * in_w_ + x) * 3];
        for (int c = 0; c < 3; ++c) chw[(size_t)c * in_w_ * in_h_ + (size_t)y * in_w_ + x] = p[c] / 255.f;
      }
    }

    // 2) 运行检测/分割模型
    int64_t img_dims[4] = {1, 3, in_h_, in_w_};
    int64_t txt_dims[3] = {1, nc_, 512};
    OrtValue* img_val = nullptr;
    OrtValue* txt_val = nullptr;
    OrtStatus* st = api_->CreateTensorWithDataAsOrtValue(mem_info_, chw.data(), chw.size() * sizeof(float),
                                                        img_dims, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &img_val);
    if (st) { ort_err("CreateTensor(images)", st); return res; }
    st = api_->CreateTensorWithDataAsOrtValue(mem_info_, feats.data(), feats.size() * sizeof(float),
                                              txt_dims, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &txt_val);
    if (st) { ort_err("CreateTensor(text_feats)", st); api_->ReleaseValue(img_val); return res; }
    const char* in_names[2] = {"images", "text_feats"};
    const OrtValue* in_vals[2] = {img_val, txt_val};
    const char* out_names[2] = {"output0", "output1"};
    OrtValue* out_vals[2] = {nullptr, nullptr};
    st = api_->Run(sess_det_, nullptr, in_names, in_vals, 2, out_names, 2, out_vals);
    api_->ReleaseValue(img_val);
    api_->ReleaseValue(txt_val);
    if (st) { ort_err("Run(yoloe-11s-seg)", st); return res; }

    auto tensor_shape = [&](OrtValue* v, std::vector<int64_t>& d) {
      OrtTensorTypeAndShapeInfo* info = nullptr;
      if (api_->GetTensorTypeAndShape(v, &info) != nullptr || !info) return;
      size_t nd = 0;
      api_->GetDimensionsCount(info, &nd);
      d.resize(nd);
      api_->GetDimensions(info, d.data(), nd);
      api_->ReleaseTensorTypeAndShapeInfo(info);
    };
    float* o0 = nullptr;
    float* o1 = nullptr;
    std::vector<int64_t> s0, s1;
    api_->GetTensorMutableData(out_vals[0], (void**)&o0);
    api_->GetTensorMutableData(out_vals[1], (void**)&o1);
    tensor_shape(out_vals[0], s0);
    tensor_shape(out_vals[1], s1);
    if (!o0 || !o1 || s0.size() < 3 || s1.size() < 4) {
      api_->ReleaseValue(out_vals[0]);
      api_->ReleaseValue(out_vals[1]);
      log_error("YOLOE 输出形状异常");
      return res;
    }
    const int nch = (int)s0[1];
    const int anchors = (int)s0[2];
    const int proto_h = (int)s1[2], proto_w = (int)s1[3];
    const int proto_sz = proto_h * proto_w;
    const int k = (int)std::min((size_t)pm.labels.size(), (size_t)nc_);
    if (nch < 4 + k + PROTO_N) {
      api_->ReleaseValue(out_vals[0]);
      api_->ReleaseValue(out_vals[1]);
      return res;
    }

    // 3) 逐 anchor 取前 k 类最高分
    struct Cand {
      float x1, y1, x2, y2, score;
      int cls;
      std::vector<float> coeff;
    };
    std::vector<Cand> cands;
    for (int a = 0; a < anchors; ++a) {
      float best = -1.f;
      int bc = -1;
      for (int c = 0; c < k; ++c) {
        float sc = o0[(size_t)(4 + c) * anchors + a];
        if (sc > best) { best = sc; bc = c; }
      }
      if (bc < 0 || best < conf_) continue;
      float cx = o0[0 * (size_t)anchors + a];
      float cy = o0[1 * (size_t)anchors + a];
      float bw = o0[2 * (size_t)anchors + a];
      float bh = o0[3 * (size_t)anchors + a];
      Cand cd;
      cd.x1 = std::max(0.f, std::min((float)res.w, (cx - bw / 2 - left) / scale));
      cd.y1 = std::max(0.f, std::min((float)res.h, (cy - bh / 2 - top) / scale));
      cd.x2 = std::max(0.f, std::min((float)res.w, (cx + bw / 2 - left) / scale));
      cd.y2 = std::max(0.f, std::min((float)res.h, (cy + bh / 2 - top) / scale));
      cd.score = best;
      cd.cls = bc;
      cd.coeff.resize(PROTO_N);
      for (int j = 0; j < PROTO_N; ++j) cd.coeff[j] = o0[(size_t)(4 + nc_ + j) * anchors + a];
      cands.push_back(std::move(cd));
    }

    // 4) 按类别 NMS
    auto iou = [](const Cand& a, const Cand& b) {
      float ix1 = std::max(a.x1, b.x1), iy1 = std::max(a.y1, b.y1);
      float ix2 = std::min(a.x2, b.x2), iy2 = std::min(a.y2, b.y2);
      float iw = std::max(0.f, ix2 - ix1), ih = std::max(0.f, iy2 - iy1);
      float inter = iw * ih;
      float ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
      return ua > 0 ? inter / ua : 0.f;
    };
    std::vector<Cand> kept;
    for (int c = 0; c < k; ++c) {
      std::vector<Cand*> cls_cands;
      for (auto& cd : cands) if (cd.cls == c) cls_cands.push_back(&cd);
      std::sort(cls_cands.begin(), cls_cands.end(), [](const Cand* a, const Cand* b) { return a->score > b->score; });
      std::vector<const Cand*> cls_kept;
      for (auto* cd : cls_cands) {
        bool ok = true;
        for (auto* kc : cls_kept) {
          if (iou(*cd, *kc) > nms_iou_) { ok = false; break; }
        }
        if (ok) cls_kept.push_back(cd);
        if ((int)cls_kept.size() >= max_inst_) break;
      }
      for (auto* kc : cls_kept) kept.push_back(*kc);
    }
    std::sort(kept.begin(), kept.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
    if ((int)kept.size() > max_inst_) kept.resize(max_inst_);

    // 5) 掩码解码：coeff @ proto -> 160x160 logits -> 双线性采样回原图 -> sigmoid 阈值
    std::vector<float> proto_logits((size_t)proto_sz);
    for (const auto& cd : kept) {
      std::fill(proto_logits.begin(), proto_logits.end(), 0.f);
      for (int j = 0; j < PROTO_N; ++j) {
        const float cf = cd.coeff[j];
        const float* row = o1 + (size_t)j * proto_sz;
        for (int i = 0; i < proto_sz; ++i) proto_logits[i] += cf * row[i];
      }
      Detection det;
      det.x1 = cd.x1; det.y1 = cd.y1; det.x2 = cd.x2; det.y2 = cd.y2; det.score = cd.score;
      det.label = pm.labels[cd.cls];
      det.mask.assign((size_t)res.w * res.h, 0);
      const float inv_pw = (float)proto_w / (float)in_w_;
      const float inv_ph = (float)proto_h / (float)in_h_;
      for (int y = 0; y < res.h; ++y) {
        float ly = y * scale + top;
        float py = (ly + 0.5f) * inv_ph - 0.5f;
        int py0 = std::max(0, std::min(proto_h - 1, (int)std::floor(py)));
        int py1 = std::max(0, std::min(proto_h - 1, py0 + 1));
        float wy = std::max(0.f, std::min(1.f, py - py0));
        for (int x = 0; x < res.w; ++x) {
          float lx = x * scale + left;
          float px = (lx + 0.5f) * inv_pw - 0.5f;
          int px0 = std::max(0, std::min(proto_w - 1, (int)std::floor(px)));
          int px1 = std::max(0, std::min(proto_w - 1, px0 + 1));
          float wx = std::max(0.f, std::min(1.f, px - px0));
          float v = (proto_logits[(size_t)py0 * proto_w + px0] * (1 - wx) + proto_logits[(size_t)py0 * proto_w + px1] * wx) * (1 - wy)
                  + (proto_logits[(size_t)py1 * proto_w + px0] * (1 - wx) + proto_logits[(size_t)py1 * proto_w + px1] * wx) * wy;
          det.mask[(size_t)y * res.w + x] = sigmoidf(v) > mask_thr_ ? 1 : 0;
        }
      }
      res.dets.push_back(std::move(det));
    }
    api_->ReleaseValue(out_vals[0]);
    api_->ReleaseValue(out_vals[1]);
    return res;
  }

  // ---------------- 叠加与元数据 ----------------
  Frame apply(const Frame& f, const Result& r, double age_ms) {
    auto jesc = [](const std::string& s) {
      std::string o;
      for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else if ((unsigned char)c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", (unsigned char)c); o += b; }
        else o += c;
      }
      return o;
    };
    auto d = std::make_shared<FrameData>();
    d->meta = f->meta;
    d->bytes = f->bytes;
    d->meta.det_ms = r.lat_ms;
    d->meta.det_age_ms = age_ms;

    // 标签 JSON 数组
    std::string labels_json = "[";
    for (size_t i = 0; i < r.labels.size(); ++i) {
      if (i) labels_json += ",";
      labels_json += "\"" + jesc(r.labels[i]) + "\"";
    }
    labels_json += "]";
    {
      char buf[512];
      std::snprintf(buf, sizeof(buf), "{\"instances\":%d,\"labels\":%s,\"lat_ms\":%.1f,\"prompt_rev\":%d}",
                    (int)r.dets.size(), labels_json.c_str(), r.lat_ms, r.rev);
      d->meta.yoloe_info = buf;
    }

    if (r.dets.empty() || r.w <= 0 || r.h <= 0 || r.w != (int)f->meta.width || r.h != (int)f->meta.height) {
      return d;
    }
    const bool src_rgb = f->meta.format == PixelFormat::FMT_RGB24;
    const int w = r.w, h = r.h;
    const uint8_t palette[8][3] = {
        {255, 200, 0}, {0, 128, 255}, {128, 255, 0}, {255, 0, 255},
        {0, 255, 128}, {255, 128, 0}, {0, 255, 255}, {180, 180, 255},
    };
    for (size_t i = 0; i < r.dets.size(); ++i) {
      const auto& det = r.dets[i];
      Box b;
      b.x1 = det.x1; b.y1 = det.y1; b.x2 = det.x2; b.y2 = det.y2;
      b.score = det.score; b.cls = (int)i;
      b.label = det.label;
      d->boxes.push_back(b);
      const uint8_t* col = palette[i % 8];
      const float a = alpha_;
      if (det.mask.size() != (size_t)w * h) continue;
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          size_t mi = (size_t)y * w + x;
          if (!det.mask[mi]) continue;
          bool edge = (x == 0 || y == 0 || x == w - 1 || y == h - 1 ||
                       !det.mask[mi - 1] || !det.mask[mi + 1] ||
                       !det.mask[mi - w] || !det.mask[mi + w]);
          size_t pi = mi * 3;
          for (int c = 0; c < 3; ++c) {
            int sc = src_rgb ? c : (2 - c);  // palette 是 RGB，BGR 帧按通道反序取色
            float v = edge ? (float)col[sc] : d->bytes[pi + c] * (1.f - a) + col[sc] * a;
            d->bytes[pi + c] = (uint8_t)std::max(0.f, std::min(255.f, v));
          }
        }
      }
    }
    return d;
  }

  void async_loop() {
    while (true) {
      Frame f; Prompt pm;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return quit_ || has_pending_; });
        if (quit_) break;
        f = pending_;
        pm = pending_prompt_;
        has_pending_ = false;
      }
      auto t0 = std::chrono::steady_clock::now();
      Result r = infer(f, pm);
      double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      r.lat_ms = dt;
      double tend = now_ms();
      {
        std::lock_guard<std::mutex> lk(mu_);
        last_ = std::move(r);
        has_result_ = true;
        last_end_ms_ = tend;
        det_ms_ema_ = det_ms_ema_ <= 0 ? dt : det_ms_ema_ * 0.8 + dt * 0.2;
        times_.push_back(tend);
        while (times_.size() > 60) times_.pop_front();
        if (times_.size() > 1) det_fps_ = (double)(times_.size() - 1) * 1000.0 / std::max(1.0, times_.back() - times_.front());
      }
    }
  }

  const OrtApi* api_ = nullptr;
  void* ort_dll_ = nullptr;
  OrtEnv* env_ = nullptr;
  OrtMemoryInfo* mem_info_ = nullptr;
  OrtAllocator* alloc_ = nullptr;
  OrtSession* sess_text_ = nullptr;
  OrtSession* sess_det_ = nullptr;
  ClipTok tok_;
  std::string model_dir_;
  std::vector<std::string> default_labels_;
  int in_w_ = IMG_SIZE, in_h_ = IMG_SIZE, nc_ = MAX_CLASSES;
  float conf_ = 0.25f, nms_iou_ = 0.7f, mask_thr_ = 0.5f, alpha_ = 0.4f;
  int max_inst_ = 20;
  bool async_ = true;

  std::mutex feat_mu_;
  std::vector<float> feat_buf_;
  std::string cached_key_;

  std::mutex mu_;
  std::condition_variable cv_;
  bool has_pending_ = false, has_result_ = false, quit_ = false;
  Frame pending_;
  Prompt pending_prompt_;
  Result last_;
  std::deque<double> times_;
  double det_ms_ema_ = 0, det_fps_ = 0, age_ms_ = 0, last_end_ms_ = 0;
  std::thread worker_;
};

}  // namespace

WF_DEFINE_SINGLE_NODE_PLUGIN(YoloeNode)
