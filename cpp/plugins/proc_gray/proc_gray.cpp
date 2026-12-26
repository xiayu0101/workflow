// 插件：灰度化（proc.gray）
// 把彩色帧转换为 GRAY8；已是灰度则透传，不支持的格式记录告警并透传。
#ifndef WF_BUILD_PLUGIN
#define WF_BUILD_PLUGIN
#endif
#include "wf/plugin.h"

#include <chrono>
#include <string>
#include <vector>

using namespace wf;

namespace {

class GrayscaleNode final : public Node {
 public:
  static const NodeDesc& desc() {
    static const PortDesc kIn[] = {
        {"frame", "RGB24|BGR24|RGBA32|GRAY8", "输入帧（彩色或已经是灰度）"},
    };
    static const PortDesc kOut[] = {
        {"frame", "GRAY8", "灰度帧"},
    };
    static const ParamDesc kParams[] = {
        {"luma", ParamType::ENUM, "bt601", nullptr, nullptr, "bt601|bt709",
         "亮度系数：bt601=(0.299,0.587,0.114)，bt709=(0.2126,0.7152,0.0722)"},
    };
    static const NodeDesc kDesc = {"proc.gray", "processor", "1.0.0",
                                   "灰度化：RGB24/BGR24/RGBA32 → GRAY8", 1, 1,
                                   kIn, kOut, 1, kParams};
    return kDesc;
  }

  Status on_start() override {
    use_709_ = (p_string("luma", "bt601") == "bt709");
    log_info(std::string("启动: 亮度系数=") + (use_709_ ? "bt709" : "bt601"));
    return Status::ST_OK;
  }

  Status on_process(const Frame* const* inputs, Frame* outputs, int, int) override {
    if (!inputs[0]) return Status::ST_OK;
    const Frame& in = *inputs[0];

    const FrameMeta& im = in->meta;
    const size_t pixels = (size_t)im.width * (size_t)im.height;

    if (im.format == PixelFormat::FMT_GRAY8 || !(im.width && im.height)) {
      outputs[0] = in;  // 已是灰度：透传（零拷贝）
      return Status::ST_OK;
    }
    uint32_t bpp = format_bpp(im.format);
    if (bpp == 0 || im.format == PixelFormat::FMT_UNKNOWN || in->bytes.size() < pixels * bpp) {
      if (!warned_) {
        warned_ = true;
        log_warn(std::string("不支持的输入格式或数据长度不足，原样透传: format=") + format_name(im.format) +
                 ", bytes=" + std::to_string(in->bytes.size()) + ", expect>=" +
                 std::to_string(pixels * std::max<uint32_t>(1, bpp)));
      }
      outputs[0] = in;
      return Status::ST_OK;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> gray(pixels);
    const uint8_t* src = in->bytes.data();
    uint8_t* dst = gray.data();

    // 定点系数（x256）：bt601: 77/150/29；bt709: 54/183/19（183+54+19=256），y = (r*wr + g*wg + b*wb) >> 8
    const uint32_t wr = use_709_ ? 54u : 77u;
    const uint32_t wg = use_709_ ? 183u : 150u;
    const uint32_t wb = use_709_ ? 19u : 29u;

    if (im.format == PixelFormat::FMT_GRAY8) {
      // 不会到这里（前面已透传）
    } else if (im.format == PixelFormat::FMT_RGBA32) {
      for (size_t i = 0; i < pixels; ++i) {
        const uint8_t* p = src + i * 4;
        dst[i] = (uint8_t)((p[0] * wr + p[1] * wg + p[2] * wb) >> 8);
      }
    } else if (im.format == PixelFormat::FMT_BGR24) {
      for (size_t i = 0; i < pixels; ++i) {
        const uint8_t* p = src + i * 3;
        dst[i] = (uint8_t)((p[2] * wr + p[1] * wg + p[0] * wb) >> 8);
      }
    } else {  // RGB24
      for (size_t i = 0; i < pixels; ++i) {
        const uint8_t* p = src + i * 3;
        dst[i] = (uint8_t)((p[0] * wr + p[1] * wg + p[2] * wb) >> 8);
      }
    }

    FrameMeta om = im;
    om.format = PixelFormat::FMT_GRAY8;
    om.stage = name();
    om.proc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    outputs[0] = make_frame(std::move(om), std::move(gray));
    ++done_;
    return Status::ST_OK;
  }

  void on_stop() override {
    log_info("结束: 处理 " + std::to_string(done_) + " 帧");
  }

 private:
  bool use_709_ = false;
  bool warned_ = false;
  uint64_t done_ = 0;
};

}  // namespace

WF_DEFINE_SINGLE_NODE_PLUGIN(GrayscaleNode)
