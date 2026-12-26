// SAM3 概念分割插件：文本 / 正点 / 负点 / 矩形框 / 掩码涂抹提示
// 模型为拆分 INT8 量化 ONNX（与 Python 版共用同一份 models/sam3 目录）：
//   sam3_image_encoder.onnx     image(uint8[3,1008,1008]) -> 6 个视觉特征
//   sam3_language_encoder.onnx  tokens(int64[1,32])       -> 3 个文本特征
//   sam3_decoder.onnx           视觉 + 语言 + box_coords  -> boxes/scores/masks
// 运行期提示由宿主 HostApi::get_node_prompt(name) 提供（Web API /api/sam3/prompt 写入）。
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
    {"model_dir", ParamType::STRING, "models/sam3", nullptr, nullptr, nullptr, "SAM3 模型目录（含 3 个 onnx 与 clip_tokenizer.json）"},
    {"text_prompt", ParamType::STRING, "person", nullptr, nullptr, nullptr, "默认文本提示（运行期前端可改）"},
    {"conf", ParamType::FLOAT, "0.5", "0.0", "1.0", nullptr, "置信度阈值"},
    {"mask_threshold", ParamType::FLOAT, "0.5", "0.0", "1.0", nullptr, "掩码阈值"},
    {"nms_iou", ParamType::FLOAT, "0.7", "0.0", "1.0", nullptr, "NMS IoU"},
    {"max_instances", ParamType::INT, "20", "1", "100", nullptr, "最大实例数"},
    {"mask_alpha", ParamType::FLOAT, "0.4", "0.0", "1.0", nullptr, "掩码叠加透明度"},
    {"async_mode", ParamType::BOOL, "true", nullptr, nullptr, nullptr, "异步推理：后台追最新帧，画面不阻塞"},
};

const PortDesc kInputs[] = {{"frame", "BGR24|RGB24", "输入图像帧"}};
const PortDesc kOutputs[] = {{"frame", "同输入", "带上 SAM3 实例掩码与框的帧"}};

const NodeDesc kDesc = {
    "Sam3Segmenter", "algorithm", "3.0.0",
    "SAM3 概念分割（文本/点/框/掩码提示，ONNX Runtime 动态加载）",
    1, 1, kInputs, kOutputs, (int)(sizeof(kParams) / sizeof(kParams[0])), kParams,
};

inline float sigmoidf(float x) {
  x = std::max(-80.f, std::min(80.f, x));
  return 1.f / (1.f + std::exp(-x));
}

// ---------------- UTF-8 码点工具 ----------------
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

// ---------------- CLIP BPE 分词器 ----------------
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
      // key 是十进制字节值字符串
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

  std::vector<int64_t> encode(const std::string& text, int ctx = 32) const {
    std::vector<std::string> pieces;
    // 简化 CLIP 正则：英文词/数字连续串 + 标点单字符，UTF-8 非 ASCII 按连续字节串
    std::string cur;
    auto flush = [&]() {
      if (cur.empty()) return;
      std::string mapped;
      for (unsigned char b : cur) mapped += bytes_[b];
      // CLIP BPE：词尾标记附在最后一个字符上（对应 merges 中的 "per son</w>" 形式）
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
        // UTF-8 多字节字符整体作为一个 token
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

// ---------------- 结果与提示结构 ----------------
struct Detection {
  float x1 = 0, y1 = 0, x2 = 0, y2 = 0, score = 0;
  std::vector<uint8_t> mask;  // 原图分辨率二值掩码
};

struct Prompt {
  std::string text;
  std::vector<std::vector<float>> boxes;  // [cx,cy,w,h] 归一化（概念分支）
  std::vector<int> labels;
  std::vector<std::vector<float>> raw_boxes;   // 原图像素 xyxy（交互分支）
  std::vector<std::vector<float>> raw_points;  // 原图像素 x,y（交互分支）
  std::vector<int> raw_point_labels;           // 1=正点, -1=负点
  std::string mode;
  std::string json;
  int rev = -1;
};

struct Result {
  std::vector<Detection> dets;
  double lat_ms = 0;
  std::string text;
  std::string size_key;
  int w = 0, h = 0;
  int rev = 0;
  bool interactive = false;
};

// ---------------- 双线性缩放（BGR/RGB -> RGB CHW uint8，或单通道 mask 缩放） ----------------
void resize_rgb_chw(const uint8_t* src, int sw, int sh, int src_bpp, bool src_rgb,
                    uint8_t* dst, int dw, int dh) {
  for (int y = 0; y < dh; ++y) {
    float fy = (float)(y + 0.5) * sh / dh - 0.5f;
    int y0 = std::max(0, (int)std::floor(fy)), y1 = std::min(sh - 1, y0 + 1);
    float wy = std::max(0.f, std::min(1.f, fy - y0));
    for (int x = 0; x < dw; ++x) {
      float fx = (float)(x + 0.5) * sw / dw - 0.5f;
      int x0 = std::max(0, (int)std::floor(fx)), x1 = std::min(sw - 1, x0 + 1);
      float wx = std::max(0.f, std::min(1.f, fx - x0));
      for (int c = 0; c < 3; ++c) {
        int sc = src_rgb ? c : (2 - c);
        float v00 = src[(size_t)(y0 * sw + x0) * src_bpp + sc];
        float v01 = src[(size_t)(y0 * sw + x1) * src_bpp + sc];
        float v10 = src[(size_t)(y1 * sw + x0) * src_bpp + sc];
        float v11 = src[(size_t)(y1 * sw + x1) * src_bpp + sc];
        float v = (v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy;
        dst[(size_t)c * dw * dh + (size_t)y * dw + x] = (uint8_t)std::max(0.f, std::min(255.f, v + 0.5f));
      }
    }
  }
}

void resize_rgb_float_chw(const uint8_t* src, int sw, int sh, int bpp, bool src_rgb,
                          float* dst, int dw, int dh) {
  for (int y = 0; y < dh; ++y) {
    float fy = (float)(y + 0.5) * sh / dh - 0.5f;
    int y0 = std::max(0, (int)std::floor(fy)), y1 = std::min(sh - 1, y0 + 1);
    float wy = std::max(0.f, std::min(1.f, fy - y0));
    for (int x = 0; x < dw; ++x) {
      float fx = (float)(x + 0.5) * sw / dw - 0.5f;
      int x0 = std::max(0, (int)std::floor(fx)), x1 = std::min(sw - 1, x0 + 1);
      float wx = std::max(0.f, std::min(1.f, fx - x0));
      for (int c = 0; c < 3; ++c) {
        int sc = src_rgb ? c : (2 - c);
        float v00 = src[(size_t)(y0 * sw + x0) * bpp + sc];
        float v01 = src[(size_t)(y0 * sw + x1) * bpp + sc];
        float v10 = src[(size_t)(y1 * sw + x0) * bpp + sc];
        float v11 = src[(size_t)(y1 * sw + x1) * bpp + sc];
        float v = (v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy;
        dst[(size_t)c * dw * dh + (size_t)y * dw + x] = (v / 255.f - 0.5f) / 0.5f;
      }
    }
  }
}

std::vector<uint8_t> resize_mask(const float* src, int sw, int sh, int dw, int dh, float thr) {
  std::vector<uint8_t> out((size_t)dw * dh, 0);
  for (int y = 0; y < dh; ++y) {
    int sy = std::min(sh - 1, (int)((float)(y + 0.5) * sh / dh));
    for (int x = 0; x < dw; ++x) {
      int sx = std::min(sw - 1, (int)((float)(x + 0.5) * sw / dw));
      out[(size_t)y * dw + x] = sigmoidf(src[(size_t)sy * sw + sx]) > thr ? 1 : 0;
    }
  }
  return out;
}

class Sam3Node : public Node {
 public:
  static const NodeDesc& desc() { return kDesc; }

  Status on_start() override {
    conf_ = (float)p_double("conf", 0.5);
    mask_thr_ = (float)p_double("mask_threshold", 0.5);
    nms_iou_ = (float)p_double("nms_iou", 0.7);
    max_inst_ = std::max(1, p_int("max_instances", 20));
    alpha_ = (float)p_double("mask_alpha", 0.4);
    async_ = p_bool("async_mode", true);
    default_text_ = p_string("text_prompt", "person");
    model_dir_ = p_string("model_dir", "models/sam3");
    if (!file_exists(model_dir_)) model_dir_ = join_path(host_exe_dir(), model_dir_);
    if (!file_exists(model_dir_)) model_dir_ = join_path(join_path(host_exe_dir(), "models"), "sam3");

    if (!load_ort()) return Status::ST_ERROR;
    if (!create_sessions()) return Status::ST_ERROR;
    if (async_) worker_ = std::thread(&Sam3Node::async_loop, this);
    char buf[512];
    std::snprintf(buf, sizeof(buf), "SAM3 已加载（%s，输入 %dx%d，几何槽 %d，异步=%s）",
                  model_dir_.c_str(), enc_w_, enc_h_, geom_cap_, async_ ? "是" : "否");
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
        if (has_result_) {
          age_ms_ = std::max(0.0, now_ms() - last_end_ms_);
        }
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

  bool make_session(const std::string& file, OrtSession** out) {
    std::string path = join_path(model_dir_, file);
    if (!file_exists(path)) { log_error("SAM3 模型文件缺失: " + path); return false; }
    OrtSessionOptions* opts = nullptr;
    api_->CreateSessionOptions(&opts);
    api_->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);
    unsigned hw = std::thread::hardware_concurrency();
    if (hw >= 4) api_->SetIntraOpNumThreads(opts, (int)(hw / 2));
    // 仅当 onnxruntime.dll 导出 CUDA EP 注册符号时才启用（CPU 版 DLL 直接调用会崩溃）
    if (ort_dll_ && lib_symbol(ort_dll_, "OrtSessionOptionsAppendExecutionProvider_CUDA")) {
      OrtStatus* cuda_st = api_->SessionOptionsAppendExecutionProvider_CUDA(opts, 0);
      if (cuda_st) api_->ReleaseStatus(cuda_st);
      else log_info("SAM3 已启用 CUDAExecutionProvider");
    }
    OrtStatus* st = api_->CreateSession(env_, ort_path(path).c_str(), opts, out);
    api_->ReleaseSessionOptions(opts);
    if (st) { ort_err(("CreateSession " + file).c_str(), st); return false; }
    return true;
  }

  bool create_sessions() {
    if (api_->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "wf_sam3", &env_)) { log_error("CreateEnv 失败"); return false; }
    if (!make_session("sam3_image_encoder.onnx", &sess_enc_)) return false;
    if (!make_session("sam3_language_encoder.onnx", &sess_lang_)) return false;
    if (!make_session("sam3_decoder.onnx", &sess_dec_)) return false;
    if (api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info_)) { log_error("CreateCpuMemoryInfo 失败"); return false; }
    if (api_->GetAllocatorWithDefaultOptions(&alloc_)) { log_error("GetAllocator 失败"); return false; }

    // 读取 encoder 输入尺寸
    OrtTypeInfo* ti = nullptr;
    if (api_->SessionGetInputTypeInfo(sess_enc_, 0, &ti) == nullptr && ti) {
      const OrtTensorTypeAndShapeInfo* tsi = nullptr;
      if (api_->CastTypeInfoToTensorInfo(ti, &tsi) == nullptr && tsi) {
        int64_t d[8] = {0}; size_t nd = 0;
        api_->GetDimensionsCount(tsi, &nd);
        api_->GetDimensions(tsi, d, nd);
        if (nd == 3 && d[1] > 0 && d[2] > 0) { enc_h_ = (int)d[1]; enc_w_ = (int)d[2]; }
        else if (nd == 4 && d[2] > 0 && d[3] > 0) { enc_h_ = (int)d[2]; enc_w_ = (int)d[3]; }
      }
      api_->ReleaseTypeInfo(ti);
    }
    if (enc_w_ <= 0 || enc_h_ <= 0) enc_w_ = enc_h_ = 1008;
    enc_in_.assign((size_t)3 * enc_w_ * enc_h_, 0);

    // 分词器
    if (!tok_.load(join_path(model_dir_, "clip_tokenizer.json"))) {
      log_error("加载 clip_tokenizer.json 失败");
      return false;
    }
    // 几何提示槽容量
    size_t nin = 0;
    api_->SessionGetInputCount(sess_dec_, &nin);
    for (size_t i = 0; i < nin; ++i) {
      char* nm = nullptr;
      if (api_->SessionGetInputName(sess_dec_, i, alloc_, &nm) != nullptr) continue;
      std::string name(nm);
      api_->AllocatorFree(alloc_, nm);
      if (name == "box_coords") {
        OrtTypeInfo* t = nullptr;
        if (api_->SessionGetInputTypeInfo(sess_dec_, i, &t) == nullptr && t) {
          const OrtTensorTypeAndShapeInfo* tsi = nullptr;
          if (api_->CastTypeInfoToTensorInfo(t, &tsi) == nullptr && tsi) {
            int64_t d[8] = {0}; size_t nd = 0;
            api_->GetDimensionsCount(tsi, &nd);
            api_->GetDimensions(tsi, d, nd);
            if (nd > 0 && d[0] > 0) geom_cap_ = (int)d[0];
          }
          api_->ReleaseTypeInfo(t);
        }
      }
    }
    if (geom_cap_ <= 0) geom_cap_ = 8;
    // 交互分支（多点/多框/掩码涂抹）按需懒加载
    tracker_enc_path_ = join_path(model_dir_, "tracker/vision_encoder_q4f16.onnx");
    tracker_dec_path_ = join_path(model_dir_, "tracker/prompt_encoder_mask_decoder_int8.onnx");
    has_tracker_ = file_exists(tracker_enc_path_) && file_exists(tracker_dec_path_);
    return true;
  }

  void release_sessions() {
    if (api_) {
      if (sess_trk_dec_) api_->ReleaseSession(sess_trk_dec_);
      if (sess_trk_enc_) api_->ReleaseSession(sess_trk_enc_);
      if (sess_dec_) api_->ReleaseSession(sess_dec_);
      if (sess_lang_) api_->ReleaseSession(sess_lang_);
      if (sess_enc_) api_->ReleaseSession(sess_enc_);
      if (mem_info_) api_->ReleaseMemoryInfo(mem_info_);
      if (env_) api_->ReleaseEnv(env_);
    }
    sess_dec_ = sess_lang_ = sess_enc_ = nullptr;
    sess_trk_enc_ = sess_trk_dec_ = nullptr;
    mem_info_ = nullptr;
    env_ = nullptr;
    api_ = nullptr;
  }

  // ---------------- 运行期提示 ----------------
  Prompt read_prompt() {
    Prompt pm;
    pm.json = host_get_node_prompt(name());
    if (pm.json.empty()) { pm.text = default_text_; return pm; }
    Json j;
    std::string perr;
    if (!Json::parse(pm.json, j, perr) || !j.is_object()) { pm.text = default_text_; return pm; }
    pm.text = j.get("text") ? j.get("text")->as_string() : "";
    if (pm.text.empty()) pm.text = default_text_;
    pm.mode = j.get("mode") ? j.get("mode")->as_string() : "text";
    pm.rev = j.get("rev") ? (int)j.get("rev")->as_number(0) : 0;
    const Json* pts = j.get("points");
    const Json* boxes = j.get("boxes");
    const Json* mpts = j.get("mask_points");
    const Json* iw = j.get("image_w");
    const Json* ih = j.get("image_h");
    prompt_w_ = iw ? std::max(1, (int)iw->as_number(1)) : 0;
    prompt_h_ = ih ? std::max(1, (int)ih->as_number(1)) : 0;
    float sx = prompt_w_ ? 1.f / prompt_w_ : 1.f, sy = prompt_h_ ? 1.f / prompt_h_ : 1.f;
    auto push_pt = [&](const Json& p) {
      const Json* x = p.get("x"); const Json* y = p.get("y");
      const Json* lb = p.get("label");
      if (!x || !y) return;
      float px = (float)x->as_number(0), py = (float)y->as_number(0);
      int lbv = (lb && lb->as_number(1) == 0) ? -1 : 1;
      pm.raw_points.push_back({px, py});
      pm.raw_point_labels.push_back(lbv);
      if ((int)pm.boxes.size() < geom_cap_) {
        pm.boxes.push_back({px * sx, py * sy, 0.01f, 0.01f});
        pm.labels.push_back(lbv == 1 ? 1 : 0);
      }
    };
    if (boxes && boxes->is_array()) {
      for (const auto& b : boxes->arr) {
        if (!b.is_array() || b.arr.size() != 4) continue;
        float x1 = (float)b.arr[0].as_number(0), y1 = (float)b.arr[1].as_number(0);
        float x2 = (float)b.arr[2].as_number(0), y2 = (float)b.arr[3].as_number(0);
        float ax1 = std::min(x1, x2), ax2 = std::max(x1, x2);
        float ay1 = std::min(y1, y2), ay2 = std::max(y1, y2);
        pm.raw_boxes.push_back({ax1, ay1, ax2, ay2});
        if ((int)pm.boxes.size() < geom_cap_) {
          pm.boxes.push_back({(ax1 + ax2) * 0.5f * sx, (ay1 + ay2) * 0.5f * sy,
                              std::max(1e-4f, (ax2 - ax1) * sx), std::max(1e-4f, (ay2 - ay1) * sy)});
          pm.labels.push_back(1);
        }
      }
    }
    if (pts && pts->is_array()) for (const auto& p : pts->arr) if (p.is_object()) push_pt(p);
    if (mpts && mpts->is_array()) for (const auto& p : mpts->arr) if (p.is_object()) push_pt(p);
    return pm;
  }

  // ---------------- 推理 ----------------
  bool use_interactive(const Prompt& pm) const {
    if (!has_tracker_) return false;
    size_t geo = pm.raw_points.size() + pm.raw_boxes.size();
    return geo > 1 && (pm.mode == "pos" || pm.mode == "neg" || pm.mode == "box"
                       || pm.mode == "mask" || pm.mode == "auto");
  }

  bool ensure_tracker() {
    if (sess_trk_enc_) return true;
    if (!make_session("tracker/vision_encoder_q4f16.onnx", &sess_trk_enc_)) return false;
    if (!make_session("tracker/prompt_encoder_mask_decoder_int8.onnx", &sess_trk_dec_)) return false;
    log_info("SAM3 交互分支已加载（多点/多框/掩码涂抹）");
    return true;
  }

  Result infer_interactive(const Frame& f, const Prompt& pm) {
    Result res;
    const int w = (int)f->meta.width, h = (int)f->meta.height;
    res.w = w; res.h = h; res.text = "interactive"; res.interactive = true; res.rev = pm.rev;
    if (w <= 0 || h <= 0 || !ensure_tracker()) return res;
    const int bpp = (int)format_bpp(f->meta.format);
    if (bpp != 3 || f->bytes.size() < (size_t)w * h * 3) return res;
    std::vector<float> trk_in((size_t)3 * enc_w_ * enc_h_);
    resize_rgb_float_chw(f->bytes.data(), w, h, 3, f->meta.format == PixelFormat::FMT_RGB24,
                         trk_in.data(), enc_w_, enc_h_);

    auto make = [&](void* data, size_t nbytes, const std::vector<int64_t>& shape, ONNXTensorElementDataType dt) {
      OrtValue* v = nullptr;
      api_->CreateTensorWithDataAsOrtValue(mem_info_, data, nbytes, shape.data(), shape.size(), dt, &v);
      return v;
    };
    // 视觉编码
    OrtValue* ev = make(trk_in.data(), trk_in.size() * sizeof(float), {1, 3, enc_h_, enc_w_},
                        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    const char* ein = "pixel_values";
    const char* eout[3] = {"image_embeddings.0", "image_embeddings.1", "image_embeddings.2"};
    std::vector<OrtValue*> emb(3, nullptr);
    OrtStatus* st = api_->Run(sess_trk_enc_, nullptr, &ein, (const OrtValue* const*)&ev, 1,
                              eout, 3, emb.data());
    api_->ReleaseValue(ev);
    if (st) { ort_err("tracker vision Run", st); return res; }

    // 提示坐标换算到 1008 编码器空间
    float sx = prompt_w_ ? (float)enc_w_ / prompt_w_ : 1.f;
    float sy = prompt_h_ ? (float)enc_h_ / prompt_h_ : 1.f;
    std::vector<float> pdata;
    for (const auto& p : pm.raw_points) { pdata.push_back(p[0] * sx); pdata.push_back(p[1] * sy); }
    std::vector<int64_t> ldata;
    for (int lb : pm.raw_point_labels) ldata.push_back(lb);
    std::vector<float> bdata;
    for (const auto& b : pm.raw_boxes) {
      bdata.push_back(b[0] * sx); bdata.push_back(b[1] * sy);
      bdata.push_back(b[2] * sx); bdata.push_back(b[3] * sy);
    }
    int64_t np = (int64_t)pm.raw_points.size(), nb = (int64_t)pm.raw_boxes.size();
    OrtValue* vp = make(pdata.data(), pdata.size() * sizeof(float), {1, 1, np, 2}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    OrtValue* vl = make(ldata.data(), ldata.size() * sizeof(int64_t), {1, 1, np}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
    OrtValue* vb = make(bdata.data(), bdata.size() * sizeof(float), {1, nb, 4}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    const char* names[6] = {"input_points", "input_labels", "input_boxes",
                            "image_embeddings.0", "image_embeddings.1", "image_embeddings.2"};
    const char* dout[3] = {"iou_scores", "pred_masks", "object_score_logits"};
    const OrtValue* vals[6] = {vp, vl, vb, emb[0], emb[1], emb[2]};
    std::vector<OrtValue*> out(3, nullptr);
    st = api_->Run(sess_trk_dec_, nullptr, names, vals, 6, dout, 3, out.data());
    api_->ReleaseValue(vp); api_->ReleaseValue(vl); api_->ReleaseValue(vb);
    for (auto* v : emb) if (v) api_->ReleaseValue(v);
    if (st) { ort_err("tracker decoder Run", st); for (auto* v : out) if (v) api_->ReleaseValue(v); return res; }

    float* iou = nullptr; float* pred = nullptr; float* obj = nullptr;
    api_->GetTensorMutableData(out[0], (void**)&iou);
    api_->GetTensorMutableData(out[1], (void**)&pred);
    api_->GetTensorMutableData(out[2], (void**)&obj);
    float oscore = sigmoidf(obj[0]);
    int best = 0; float best_sc = -1.f;
    for (int i = 0; i < 3; ++i) {
      float sc = iou[i] * oscore;
      if (sc > best_sc) { best_sc = sc; best = i; }
    }
    if (best_sc >= conf_) {
      const float* logits = pred + (size_t)best * 288 * 288;
      std::vector<uint8_t> mask((size_t)w * h, 0);
      for (int y = 0; y < h; ++y) {
        int sy2 = std::min(287, (int)((float)(y + 0.5) * 288 / h));
        for (int x = 0; x < w; ++x) {
          int sx2 = std::min(287, (int)((float)(x + 0.5) * 288 / w));
          mask[(size_t)y * w + x] = sigmoidf(logits[(size_t)sy2 * 288 + sx2]) > mask_thr_ ? 1 : 0;
        }
      }
      Detection d;
      d.score = best_sc;
      int x1 = w, y1 = h, x2 = -1, y2 = -1;
      for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
        if (mask[(size_t)y * w + x]) {
          x1 = std::min(x1, x); y1 = std::min(y1, y);
          x2 = std::max(x2, x); y2 = std::max(y2, y);
        }
      }
      d.x1 = (float)x1; d.y1 = (float)y1; d.x2 = (float)(x2 + 1); d.y2 = (float)(y2 + 1);
      d.mask = std::move(mask);
      res.dets.push_back(std::move(d));
    }
    for (auto* v : out) if (v) api_->ReleaseValue(v);
    return res;
  }

  Result infer(const Frame& f, const Prompt& pm) {
    if (use_interactive(pm)) return infer_interactive(f, pm);
    Result res;
    const int w = (int)f->meta.width, h = (int)f->meta.height;
    res.w = w; res.h = h; res.text = pm.text; res.rev = pm.rev;
    if (w <= 0 || h <= 0) return res;
    const int bpp = (int)format_bpp(f->meta.format);
    if (bpp != 3 || f->bytes.size() < (size_t)w * h * 3) return res;
    resize_rgb_chw(f->bytes.data(), w, h, 3, f->meta.format == PixelFormat::FMT_RGB24,
                   enc_in_.data(), enc_w_, enc_h_);

    // 图像编码
    char* enc_in_name = nullptr;
    api_->SessionGetInputName(sess_enc_, 0, alloc_, &enc_in_name);
    OrtValue* enc_in_val = nullptr;
    int64_t enc_shape[3] = {3, enc_h_, enc_w_};
    api_->CreateTensorWithDataAsOrtValue(mem_info_, enc_in_.data(), enc_in_.size(),
                                         enc_shape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, &enc_in_val);
    size_t nout = 0;
    api_->SessionGetOutputCount(sess_enc_, &nout);
    std::vector<OrtValue*> vis(nout, nullptr);
    std::vector<char*> enc_out_c(nout, nullptr);
    std::vector<const char*> enc_out_p(nout, nullptr);
    for (size_t i = 0; i < nout; ++i) {
      api_->SessionGetOutputName(sess_enc_, i, alloc_, &enc_out_c[i]);
      enc_out_p[i] = enc_out_c[i];
    }
    const char* enc_names[1] = {enc_in_name};
    const OrtValue* enc_vals[1] = {enc_in_val};
    OrtStatus* est = api_->Run(sess_enc_, nullptr, enc_names, enc_vals, 1,
                               enc_out_p.data(), nout, vis.data());
    if (est) { ort_err("encoder Run", est); }
    api_->ReleaseValue(enc_in_val);
    api_->AllocatorFree(alloc_, enc_in_name);
    for (size_t i = 0; i < nout; ++i) if (enc_out_c[i]) api_->AllocatorFree(alloc_, enc_out_c[i]);
    if (nout < 6) { for (auto* v : vis) if (v) api_->ReleaseValue(v); return res; }

    // 语言编码（文本变化时才重算）
    if (pm.text != lang_text_ || lang_out_.empty()) {
      for (auto* v : lang_out_) if (v) api_->ReleaseValue(v);
      lang_out_.clear();
      auto ids64 = tok_.encode(pm.text, 32);
      std::vector<int32_t> ids(ids64.begin(), ids64.end());
      if (!logged_tokens_) {
        char tbuf[256];
        std::snprintf(tbuf, sizeof(tbuf), "tokens(%s): %d %d %d %d %d %d %d %d",
                      pm.text.c_str(), (int)ids[0], (int)ids[1], (int)ids[2], (int)ids[3],
                      (int)ids[4], (int)ids[5], (int)ids[6], (int)ids[7]);
        log_info(tbuf);
        logged_tokens_ = true;
      }
      int64_t lshape[2] = {1, 32};
      OrtValue* lv = nullptr;
      api_->CreateTensorWithDataAsOrtValue(mem_info_, ids.data(), ids.size() * sizeof(int32_t),
                                           lshape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, &lv);
      char* lname = nullptr;
      api_->SessionGetInputName(sess_lang_, 0, alloc_, &lname);
      size_t ln = 0; api_->SessionGetOutputCount(sess_lang_, &ln);
      lang_out_.assign(ln, nullptr);
      std::vector<char*> lout_c(ln, nullptr);
      std::vector<const char*> lout_p(ln, nullptr);
      for (size_t i = 0; i < ln; ++i) {
        api_->SessionGetOutputName(sess_lang_, i, alloc_, &lout_c[i]);
        lout_p[i] = lout_c[i];
      }
      const char* lnames[1] = {lname};
      const OrtValue* lvals[1] = {lv};
      OrtStatus* lst = api_->Run(sess_lang_, nullptr, lnames, lvals, 1, lout_p.data(), ln, lang_out_.data());
      if (lst) ort_err("language Run", lst);
      api_->ReleaseValue(lv);
      api_->AllocatorFree(alloc_, lname);
      for (size_t i = 0; i < ln; ++i) if (lout_c[i]) api_->AllocatorFree(alloc_, lout_c[i]);
      lang_text_ = pm.text;
    }
    if (lang_out_.size() < 3) { for (auto* v : vis) if (v) api_->ReleaseValue(v); return res; }

    // 组装 decoder 输入（按模型实际输入名匹配）
    std::vector<float> bc_f((size_t)geom_cap_ * 4, 0.f);
    std::vector<int32_t> bl((size_t)geom_cap_, 1);
    std::vector<uint8_t> bm((size_t)geom_cap_, 1);
    float sx = prompt_w_ ? (float)w / prompt_w_ : 1.f;
    float sy = prompt_h_ ? (float)h / prompt_h_ : 1.f;
    for (size_t i = 0; i < pm.boxes.size() && i < (size_t)geom_cap_; ++i) {
      bc_f[i * 4 + 0] = pm.boxes[i][0] * sx;
      bc_f[i * 4 + 1] = pm.boxes[i][1] * sy;
      bc_f[i * 4 + 2] = pm.boxes[i][2] * sx;
      bc_f[i * 4 + 3] = pm.boxes[i][3] * sy;
      bl[i] = pm.labels[i];
      bm[i] = 0;
    }

    int32_t orig_h = h, orig_w = w;
    std::map<std::string, std::pair<OrtValue*, std::vector<int64_t>>> owned;
    auto make_val = [&](const std::string& name, void* data, size_t nbytes,
                        const std::vector<int64_t>& shape, ONNXTensorElementDataType dt) {
      OrtValue* v = nullptr;
      api_->CreateTensorWithDataAsOrtValue(mem_info_, data, nbytes, shape.data(), shape.size(), dt, &v);
      owned[name] = {v, shape};
      return v;
    };
    std::vector<const char*> in_names;
    std::vector<const OrtValue*> in_vals;
    auto bind = [&](const char* name, OrtValue* v) {
      if (!v) return;
      in_names.push_back(name);
      in_vals.push_back(v);
    };

    size_t dn = 0;
    api_->SessionGetInputCount(sess_dec_, &dn);
    std::vector<std::string> dec_names(dn);
    std::vector<char*> dec_cnames(dn, nullptr);
    for (size_t i = 0; i < dn; ++i) {
      api_->SessionGetInputName(sess_dec_, i, alloc_, &dec_cnames[i]);
      dec_names[i] = dec_cnames[i];
    }
    auto has = [&](const char* n) {
      return std::find(dec_names.begin(), dec_names.end(), n) != dec_names.end();
    };
    // 注意：vis / lang_out_ 的 OrtValue 生命周期到 Run 结束；owned 中的向量需存活到 Run 结束
    OrtValue* vb = make_val("box_coords", bc_f.data(), bc_f.size() * sizeof(float), {geom_cap_, 1, 4}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    OrtValue* vl = make_val("box_labels", bl.data(), bl.size() * sizeof(int32_t), {geom_cap_, 1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
    OrtValue* vm = make_val("box_masks", bm.data(), bm.size(), {1, geom_cap_}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
    if (has("original_height")) bind("original_height", make_val("original_height", &orig_h, sizeof(int32_t), {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32));
    if (has("original_width")) bind("original_width", make_val("original_width", &orig_w, sizeof(int32_t), {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32));
    const char* vp[] = {"vision_pos_enc_0", "vision_pos_enc_1", "vision_pos_enc_2",
                        "backbone_fpn_0", "backbone_fpn_1", "backbone_fpn_2"};
    for (int i = 0; i < 6; ++i) if (has(vp[i])) bind(vp[i], vis[i]);
    if (has("language_mask")) bind("language_mask", lang_out_[0]);
    if (has("language_features")) bind("language_features", lang_out_[1]);
    if (has("language_embeds")) bind("language_embeds", lang_out_[2]);
    if (has("box_coords")) bind("box_coords", vb);
    if (has("box_labels")) bind("box_labels", vl);
    if (has("box_masks")) bind("box_masks", vm);

    size_t don = 0;
    api_->SessionGetOutputCount(sess_dec_, &don);
    std::vector<OrtValue*> dout(don, nullptr);
    std::vector<std::string> out_names(don);
    std::vector<char*> out_cnames(don, nullptr);
    for (size_t i = 0; i < don; ++i) {
      api_->SessionGetOutputName(sess_dec_, i, alloc_, &out_cnames[i]);
      out_names[i] = out_cnames[i] ? out_cnames[i] : "";
    }
    std::vector<const char*> out_ptrs(don);
    for (size_t i = 0; i < don; ++i) out_ptrs[i] = out_cnames[i];
    if (!logged_inputs_) {
      std::string names;
      for (const char* n : in_names) { names += n; names += ","; }
      log_info("decoder 输入: " + names);
      logged_inputs_ = true;
    }
    OrtStatus* dst = api_->Run(sess_dec_, nullptr, in_names.data(), in_vals.data(), in_names.size(),
                               out_ptrs.data(), don, dout.data());
    if (dst) {
      ort_err("decoder Run", dst);
      for (size_t i = 0; i < don; ++i) if (dout[i]) api_->ReleaseValue(dout[i]);
      for (auto& kv : owned) if (kv.second.first) api_->ReleaseValue(kv.second.first);
      for (auto* v : vis) if (v) api_->ReleaseValue(v);
      for (size_t i = 0; i < dec_cnames.size(); ++i) if (dec_cnames[i]) api_->AllocatorFree(alloc_, dec_cnames[i]);
      for (size_t i = 0; i < out_cnames.size(); ++i) if (out_cnames[i]) api_->AllocatorFree(alloc_, out_cnames[i]);
      return res;
    }

    auto dims_of = [&](OrtValue* v, std::vector<int64_t>& d) {
      OrtTypeInfo* t = nullptr;
      d.clear();
      if (v && api_->GetTypeInfo(v, &t) == nullptr && t) {
        const OrtTensorTypeAndShapeInfo* tsi = nullptr;
        if (api_->CastTypeInfoToTensorInfo(t, &tsi) == nullptr && tsi) {
          size_t nd = 0; api_->GetDimensionsCount(tsi, &nd);
          d.resize(nd); api_->GetDimensions(tsi, d.data(), nd);
        }
        api_->ReleaseTypeInfo(t);
      }
    };
    auto output_index = [&](const char* n) {
      for (size_t i = 0; i < out_names.size(); ++i) if (out_names[i] == n) return (int)i;
      return -1;
    };
    int ilog = output_index("pred_logits"), ipres = output_index("presence_logit_dec");
    int imask = output_index("pred_masks"), ibox = output_index("pred_boxes");
    if (ilog >= 0 && imask >= 0 && ibox >= 0) {
      float* logits = nullptr; float* presence = nullptr; float* masks = nullptr; float* boxes = nullptr;
      std::vector<int64_t> dl, dm, db;
      api_->GetTensorMutableData(dout[ilog], (void**)&logits);
      if (ipres >= 0) api_->GetTensorMutableData(dout[ipres], (void**)&presence);
      api_->GetTensorMutableData(dout[imask], (void**)&masks);
      api_->GetTensorMutableData(dout[ibox], (void**)&boxes);
      dims_of(dout[imask], dm); dims_of(dout[ibox], db);
      int N = (dm.size() >= 4 && dm[0] > 0) ? (int)dm[1] : (db.size() >= 3 ? (int)db[1] : 0);
      int mh = (dm.size() >= 4) ? (int)dm[2] : 0, mw = (dm.size() >= 4) ? (int)dm[3] : 0;
      float pscore = presence ? sigmoidf(presence[0]) : 1.f;
      if (N > 0 && mh > 0 && mw > 0) {
        std::vector<std::pair<float, int>> order;
        for (int i = 0; i < N; ++i) {
          float sc = sigmoidf(logits[i]) * pscore;
          if (std::isfinite(sc) && sc > conf_) order.push_back({sc, i});
        }
        std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<Detection> cand;
        for (const auto& kv : order) {
          int i = kv.second;
          const float* cxcywh = boxes + (size_t)i * 4;
          Detection d;
          d.score = kv.first;
          d.x1 = (cxcywh[0] - cxcywh[2] * 0.5f) * w;
          d.y1 = (cxcywh[1] - cxcywh[3] * 0.5f) * h;
          d.x2 = (cxcywh[0] + cxcywh[2] * 0.5f) * w;
          d.y2 = (cxcywh[1] + cxcywh[3] * 0.5f) * h;
          d.mask = resize_mask(masks + (size_t)i * mh * mw, mw, mh, w, h, mask_thr_);
          cand.push_back(std::move(d));
        }
        // 框 IoU NMS
        std::vector<int> keep;
        for (size_t i = 0; i < cand.size(); ++i) {
          bool ok = true;
          for (int k : keep) {
            float x1 = std::max(cand[i].x1, cand[k].x1), y1 = std::max(cand[i].y1, cand[k].y1);
            float x2 = std::min(cand[i].x2, cand[k].x2), y2 = std::min(cand[i].y2, cand[k].y2);
            float iw = std::max(0.f, x2 - x1), ih = std::max(0.f, y2 - y1);
            float inter = iw * ih;
            float ua = (cand[i].x2 - cand[i].x1) * (cand[i].y2 - cand[i].y1)
                     + (cand[k].x2 - cand[k].x1) * (cand[k].y2 - cand[k].y1) - inter;
            if (ua > 0 && inter / ua > nms_iou_) { ok = false; break; }
          }
          if (ok) { keep.push_back((int)i); if ((int)keep.size() >= max_inst_) break; }
        }
        for (int k : keep) res.dets.push_back(std::move(cand[k]));
      }
    } else if (don >= 3) {
      // 兼容已过滤的输出：boxes / scores / masks
      float* b = nullptr; float* s = nullptr; uint8_t* m = nullptr;
      std::vector<int64_t> dm;
      api_->GetTensorMutableData(dout[0], (void**)&b);
      api_->GetTensorMutableData(dout[1], (void**)&s);
      api_->GetTensorMutableData(dout[2], (void**)&m);
      dims_of(dout[2], dm);
      int N = dm.size() >= 4 ? (int)dm[0] : 0;
      int mh = dm.size() >= 4 ? (int)dm[2] : 0, mw = dm.size() >= 4 ? (int)dm[3] : 0;
      for (int i = 0; i < N && (int)res.dets.size() < max_inst_; ++i) {
        if (s[i] <= conf_) continue;
        Detection d;
        d.x1 = b[i * 4 + 0]; d.y1 = b[i * 4 + 1]; d.x2 = b[i * 4 + 2]; d.y2 = b[i * 4 + 3];
        d.score = s[i];
        d.mask.assign(m + (size_t)i * mh * mw, m + (size_t)(i + 1) * mh * mw);
        res.dets.push_back(std::move(d));
      }
    }

    for (size_t i = 0; i < don; ++i) if (dout[i]) api_->ReleaseValue(dout[i]);
    for (auto& kv : owned) if (kv.second.first) api_->ReleaseValue(kv.second.first);
    for (auto* v : vis) if (v) api_->ReleaseValue(v);
    for (size_t i = 0; i < dec_cnames.size(); ++i) if (dec_cnames[i]) api_->AllocatorFree(alloc_, dec_cnames[i]);
    for (size_t i = 0; i < out_cnames.size(); ++i) if (out_cnames[i]) api_->AllocatorFree(alloc_, out_cnames[i]);
    return res;
  }

  Frame apply(const Frame& f, const Result& r, double age_ms) {
    const char* branch = r.interactive ? "interactive" : "concept+geometry";
    const char* label = r.interactive ? "sam3" : (r.text.empty() ? "sam3" : r.text.c_str());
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
    if (r.dets.empty() || r.w <= 0 || r.h <= 0 || r.w != (int)f->meta.width || r.h != (int)f->meta.height) {
      auto d = std::make_shared<FrameData>();
      d->meta = f->meta;
      d->bytes = f->bytes;
      d->meta.det_ms = r.lat_ms;
      d->meta.det_age_ms = age_ms;
      if (!r.text.empty()) {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "{\"instances\":0,\"branch\":\"%s\",\"lat_ms\":%.1f,\"text\":\"%s\",\"prompt_rev\":%d}",
                      branch, r.lat_ms, jesc(label).c_str(), r.rev);
        d->meta.sam3_info = buf;
      }
      return d;
    }
    auto d = std::make_shared<FrameData>();
    d->meta = f->meta;
    d->bytes = f->bytes;
    d->meta.det_ms = r.lat_ms;
    d->meta.det_age_ms = age_ms;
    bool src_rgb = f->meta.format == PixelFormat::FMT_RGB24;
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
      b.label = label;
      d->boxes.push_back(b);
      const uint8_t* col = palette[i % 8];
      const float a = alpha_;
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          size_t mi = (size_t)y * w + x;
          if (!det.mask[mi]) continue;
          // 边缘像素描边
          bool edge = (x == 0 || y == 0 || x == w - 1 || y == h - 1 ||
                       !det.mask[mi - 1] || !det.mask[mi + 1] ||
                       !det.mask[mi - w] || !det.mask[mi + w]);
          size_t pi = mi * 3;
          for (int c = 0; c < 3; ++c) {
            int sc = src_rgb ? c : (2 - c);
            float v = edge ? (float)col[sc] : d->bytes[pi + c] * (1.f - a) + col[sc] * a;
            d->bytes[pi + c] = (uint8_t)std::max(0.f, std::min(255.f, v));
          }
        }
      }
    }
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "{\"instances\":%d,\"branch\":\"%s\",\"lat_ms\":%.1f,\"text\":\"%s\",\"prompt_rev\":%d}",
                  (int)r.dets.size(), branch, r.lat_ms, jesc(label).c_str(), r.rev);
    d->meta.sam3_info = buf;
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
      r.size_key = std::to_string(r.w) + "x" + std::to_string(r.h);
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
  OrtSession* sess_enc_ = nullptr;
  OrtSession* sess_lang_ = nullptr;
  OrtSession* sess_dec_ = nullptr;
  OrtSession* sess_trk_enc_ = nullptr;
  OrtSession* sess_trk_dec_ = nullptr;
  std::string tracker_enc_path_, tracker_dec_path_;
  bool has_tracker_ = false;
  ClipTok tok_;
  std::string model_dir_, default_text_, lang_text_;
  int enc_w_ = 1008, enc_h_ = 1008, geom_cap_ = 8;
  float conf_ = 0.5f, mask_thr_ = 0.5f, nms_iou_ = 0.7f, alpha_ = 0.4f;
  int max_inst_ = 20;
  bool async_ = true;
  bool logged_inputs_ = false;
  bool logged_tokens_ = false;
  int prompt_w_ = 0, prompt_h_ = 0;
  std::vector<uint8_t> enc_in_;
  std::vector<OrtValue*> lang_out_;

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

WF_DEFINE_SINGLE_NODE_PLUGIN(Sam3Node)
