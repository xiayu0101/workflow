// 插件：合成测试图像源（source.synthetic）
// 不依赖任何外部库，按设定帧率产出 RGB24 测试图案帧，用于验证框架与下游插件。
#ifndef WF_BUILD_PLUGIN
#define WF_BUILD_PLUGIN
#endif
#include "wf/plugin.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

using namespace wf;

namespace {

enum class Pattern { GRADIENT, BARS, CHECKER, MOVING_BLOCK };

Pattern parse_pattern(const std::string& s) {
  if (s == "bars") return Pattern::BARS;
  if (s == "checker") return Pattern::CHECKER;
  if (s == "moving_block") return Pattern::MOVING_BLOCK;
  return Pattern::GRADIENT;
}

const char* pattern_name(Pattern p) {
  switch (p) {
    case Pattern::BARS:         return "bars";
    case Pattern::CHECKER:      return "checker";
    case Pattern::MOVING_BLOCK: return "moving_block";
    default:                    return "gradient";
  }
}

// 7 条彩条（白 黄 青 绿 品红 红 蓝）
void bar_colors(int bar, uint8_t& r, uint8_t& g, uint8_t& b) {
  static const uint8_t kBar[7][3] = {{255, 255, 255}, {255, 255, 0}, {0, 255, 255}, {0, 255, 0},
                                     {255, 0, 255},   {255, 0, 0},   {0, 0, 255}};
  if (bar < 0) bar = 0;
  if (bar > 6) bar = 6;
  r = kBar[bar][0];
  g = kBar[bar][1];
  b = kBar[bar][2];
}

void fill_pattern(std::vector<uint8_t>& px, int w, int h, Pattern pat, uint64_t seq) {
  uint8_t* p = px.data();
  switch (pat) {
    case Pattern::GRADIENT: {
      // 横向 R 渐变 + 纵向 G 渐变 + 由帧序号驱动的 B 偏移（画面逐帧变化，便于观测延迟/丢帧）
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          uint8_t r = (uint8_t)(w > 1 ? (x * 255 / (w - 1)) : 0);
          uint8_t g = (uint8_t)(h > 1 ? (y * 255 / (h - 1)) : 0);
          uint8_t b = (uint8_t)((x + y + (int)(seq * 2)) & 0xFF);
          *p++ = r;
          *p++ = g;
          *p++ = b;
        }
      }
      break;
    }
    case Pattern::BARS: {
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          int bar = x * 7 / (w > 0 ? w : 1);
          uint8_t r, g, b;
          bar_colors(bar, r, g, b);
          if ((y / 16 + (int)(seq / 10)) % 2 == 0) {  // 每 16 行、每 10 帧整体反色，形成动态变化
            r = (uint8_t)(255 - r);
            g = (uint8_t)(255 - g);
            b = (uint8_t)(255 - b);
          }
          *p++ = r;
          *p++ = g;
          *p++ = b;
        }
      }
      break;
    }
    case Pattern::CHECKER: {
      const int cell = 32;
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          bool on = ((x / cell) + (y / cell) + (int)(seq / 25)) % 2 == 0;  // 每秒翻转一次
          uint8_t v = on ? 220 : 30;
          *p++ = v;
          *p++ = v;
          *p++ = v;
        }
      }
      break;
    }
    case Pattern::MOVING_BLOCK: {
      std::fill(px.begin(), px.end(), (uint8_t)24);
      int bw = std::min(48, w);
      int bh = std::min(48, h);
      int span = std::max(1, w - bw);
      int bx = (int)((seq * 8) % (uint64_t)span);
      int by = (h - bh) / 2;
      for (int y = by; y < by + bh && y < h; ++y) {
        uint8_t* row = px.data() + (size_t)y * (size_t)w * 3;
        for (int x = bx; x < bx + bw && x < w; ++x) {
          row[x * 3 + 0] = 235;
          row[x * 3 + 1] = 235;
          row[x * 3 + 2] = 235;
        }
      }
      break;
    }
  }
}

class SyntheticSource final : public Node {
 public:
  static const NodeDesc& desc() {
    static const PortDesc kOut[] = {
        {"frame", "RGB24", "合成图像帧（RGB24）"},
    };
    static const ParamDesc kParams[] = {
        {"width", ParamType::INT, "320", "16", "4096", nullptr, "输出图像宽度（像素）"},
        {"height", ParamType::INT, "240", "16", "4096", nullptr, "输出图像高度（像素）"},
        {"fps", ParamType::FLOAT, "25.0", "0.1", "240.0", nullptr, "目标输出帧率"},
        {"frames", ParamType::INT, "0", "0", nullptr, nullptr, "总帧数；0 表示持续产出直到手动停止或超时"},
        {"pattern", ParamType::ENUM, "gradient", nullptr, nullptr, "gradient|bars|checker|moving_block",
         "测试图案类型"},
    };
    static const NodeDesc kDesc = {"source.synthetic", "source", "1.0.0",
                                   "合成图像源：按帧率产出 RGB24 测试图案帧", 0, 1,
                                   nullptr, kOut, 5, kParams};
    return kDesc;
  }

  Status on_start() override {
    width_ = p_int("width", 320);
    height_ = p_int("height", 240);
    fps_ = p_double("fps", 25.0);
    if (fps_ < 0.1) fps_ = 0.1;
    frames_ = p_int("frames", 0);
    pattern_ = parse_pattern(p_string("pattern", "gradient"));
    t0_ = std::chrono::steady_clock::now();
    char fpsbuf[32];
    std::snprintf(fpsbuf, sizeof(fpsbuf), "%.1f", fps_);
    log_info("启动: " + std::to_string(width_) + "x" + std::to_string(height_) + " @" + fpsbuf +
             " fps, pattern=" + pattern_name(pattern_) +
             ", frames=" + (frames_ > 0 ? std::to_string(frames_) : std::string("不限")));
    return Status::ST_OK;
  }

  Status on_process(const Frame* const*, Frame* outputs, int, int) override {
    if (frames_ > 0 && seq_ >= (uint64_t)frames_) return Status::ST_EOS;

    // 节流：以首帧为基准按 seq/fps 计算绝对到期时刻，避免累计误差
    double due_ms = (double)seq_ * 1000.0 / fps_;
    double elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_).count();
    if (due_ms > elapsed) {
      std::this_thread::sleep_for(std::chrono::microseconds((long long)((due_ms - elapsed) * 1000.0)));
    }

    std::vector<uint8_t> pixels((size_t)width_ * (size_t)height_ * 3);
    fill_pattern(pixels, width_, height_, pattern_, seq_);

    FrameMeta meta;
    meta.seq = seq_;
    meta.ts_ms = now();   // 采集/产出时刻（与框架同一单调时钟，下游据此算端到端延迟）
    meta.width = (uint32_t)width_;
    meta.height = (uint32_t)height_;
    meta.format = PixelFormat::FMT_RGB24;
    meta.proc_ms = 0.0;
    meta.stage = name();
    outputs[0] = make_frame(std::move(meta), std::move(pixels));

    ++seq_;
    ++stat_frames_;
    return Status::ST_OK;
  }

  void on_stop() override {
    log_info("结束: 共产出 " + std::to_string(stat_frames_) + " 帧");
  }

 private:
  int width_ = 320;
  int height_ = 240;
  double fps_ = 25.0;
  int frames_ = 0;
  Pattern pattern_ = Pattern::GRADIENT;
  uint64_t seq_ = 0;
  uint64_t stat_frames_ = 0;
  std::chrono::steady_clock::time_point t0_;
};

}  // namespace

WF_DEFINE_SINGLE_NODE_PLUGIN(SyntheticSource)
