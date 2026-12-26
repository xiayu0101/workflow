// 插件：像素反相 / 二值阈值（proc.invert）
// 对 GRAY8 / RGB24 / BGR24 / RGBA32 逐字节变换：反相(255-v) 或 阈值(v>=T?255:0)。
#ifndef WF_BUILD_PLUGIN
#define WF_BUILD_PLUGIN
#endif
#include "wf/plugin.h"

#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

using namespace wf;

namespace {

class InvertNode final : public Node {
 public:
  static const NodeDesc& desc() {
    static const PortDesc kIn[] = {
        {"frame", "GRAY8|RGB24|BGR24|RGBA32", "输入帧"},
    };
    static const PortDesc kOut[] = {
        {"frame", "同输入", "变换后的帧（格式与输入一致）"},
    };
    static const ParamDesc kParams[] = {
        {"mode", ParamType::ENUM, "invert", nullptr, nullptr, "invert|threshold",
         "变换方式：invert=反相(255-v)；threshold=二值阈值"},
        {"threshold", ParamType::INT, "128", "0", "255", nullptr,
         "threshold 模式的阈值（仅 mode=threshold 时生效）"},
    };
    static const NodeDesc kDesc = {"proc.invert", "processor", "1.0.0",
                                   "像素反相 / 二值阈值变换", 1, 1,
                                   kIn, kOut, 2, kParams};
    return kDesc;
  }

  Status on_start() override {
    threshold_mode_ = (p_string("mode", "invert") == "threshold");
    thr_ = (uint8_t)std::min(255, std::max(0, p_int("threshold", 128)));
    log_info(std::string("启动: mode=") + (threshold_mode_ ? "threshold" : "invert") +
             (threshold_mode_ ? (", threshold=" + std::to_string((int)thr_)) : std::string()));
    return Status::ST_OK;
  }

  Status on_process(const Frame* const* inputs, Frame* outputs, int, int) override {
    if (!inputs[0]) return Status::ST_OK;
    const Frame& in = *inputs[0];
    const FrameMeta& im = in->meta;
    uint32_t bpp = format_bpp(im.format);
    size_t need = (size_t)im.width * (size_t)im.height * bpp;
    if (bpp == 0 || in->bytes.size() < need) {
      if (!warned_) {
        warned_ = true;
        log_warn(std::string("不支持的输入格式或数据长度不足，原样透传: format=") + format_name(im.format));
      }
      outputs[0] = in;
      return Status::ST_OK;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> dst(in->bytes.begin(), in->bytes.begin() + (long)need);
    if (threshold_mode_) {
      const uint8_t thr = thr_;
      for (auto& v : dst) v = (v >= thr) ? (uint8_t)255 : (uint8_t)0;
      // RGBA 的 alpha 通道不参与变换，保持原值
      if (im.format == PixelFormat::FMT_RGBA32) {
        for (size_t i = 3; i < dst.size(); i += 4) dst[i] = in->bytes[i];
      }
    } else {
      for (auto& v : dst) v = (uint8_t)(255 - v);
      if (im.format == PixelFormat::FMT_RGBA32) {
        for (size_t i = 3; i < dst.size(); i += 4) dst[i] = in->bytes[i];
      }
    }

    FrameMeta om = im;
    om.stage = name();
    om.proc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    outputs[0] = make_frame(std::move(om), std::move(dst));
    ++done_;
    return Status::ST_OK;
  }

  void on_stop() override {
    log_info("结束: 处理 " + std::to_string(done_) + " 帧");
  }

 private:
  bool threshold_mode_ = false;
  uint8_t thr_ = 128;
  bool warned_ = false;
  uint64_t done_ = 0;
};

}  // namespace

WF_DEFINE_SINGLE_NODE_PLUGIN(InvertNode)
