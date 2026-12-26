// 插件：统计汇总（sink.stats）—— 汇节点，周期性输出帧率 / 端到端延迟 / 处理耗时统计
#ifndef WF_BUILD_PLUGIN
#define WF_BUILD_PLUGIN
#endif
#include "wf/plugin.h"

#include <algorithm>
#include <cstdio>
#include <string>

using namespace wf;

namespace {

std::string num(const char* fmt, double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), fmt, v);
  return buf;
}

class StatsSink final : public Node {
 public:
  static const NodeDesc& desc() {
    static const PortDesc kIn[] = {
        {"frame", "any", "任意帧（只读统计，不修改帧）"},
    };
    static const ParamDesc kParams[] = {
        {"interval_s", ParamType::FLOAT, "1.0", "0", "3600", nullptr,
         "周期汇报间隔（秒）；0 表示只在结束时汇报"},
        {"tag", ParamType::STRING, "", nullptr, nullptr, nullptr, "报告前缀标签（多路统计时用于区分）"},
        {"show_latency", ParamType::BOOL, "true", nullptr, nullptr, nullptr,
         "是否统计端到端延迟（当前时刻 − 帧 ts_ms）"},
        {"show_proc", ParamType::BOOL, "true", nullptr, nullptr, nullptr,
         "是否统计末级处理耗时（帧 proc_ms）"},
    };
    static const NodeDesc kDesc = {"sink.stats", "sink", "1.0.0",
                                   "统计汇：周期输出帧率、端到端延迟、处理耗时", 1, 0,
                                   kIn, nullptr, 4, kParams};
    return kDesc;
  }

  Status on_start() override {
    interval_ms_ = p_double("interval_s", 1.0) * 1000.0;
    tag_ = p_string("tag", "");
    show_latency_ = p_bool("show_latency", true);
    show_proc_ = p_bool("show_proc", true);
    run_start_ = now();
    window_start_ = run_start_;
    log_info("启动: interval_s=" + num("%.2f", interval_ms_ / 1000.0) +
             (tag_.empty() ? std::string() : (", tag=" + tag_)));
    return Status::ST_OK;
  }

  Status on_process(const Frame* const* inputs, Frame* outputs, int, int) override {
    (void)outputs;
    if (!inputs[0]) return Status::ST_OK;
    const Frame& f = *inputs[0];

    double t = now();
    ++total_frames_;
    ++window_frames_;
    total_bytes_ += f->bytes.size();
    window_bytes_ += f->bytes.size();

    if (show_latency_) {
      double lat = t - f->meta.ts_ms;
      sum_lat_ += lat;
      if (total_frames_ == 1 || lat > max_lat_) max_lat_ = lat;
    }
    if (show_proc_) {
      sum_proc_ += f->meta.proc_ms;
      if (total_frames_ == 1 || f->meta.proc_ms > max_proc_) max_proc_ = f->meta.proc_ms;
    }
    last_w_ = f->meta.width;
    last_h_ = f->meta.height;
    last_fmt_ = format_name(f->meta.format);
    last_stage_ = f->meta.stage;

    if (interval_ms_ > 0 && t - window_start_ >= interval_ms_) {
      report_window(t);
      window_start_ = t;
      window_frames_ = 0;
      window_bytes_ = 0;
    }
    return Status::ST_OK;
  }

  void on_stop() override {
    if (total_frames_ == 0) {
      log_warn("未收到任何帧");
      return;
    }
    report_final(now());
  }

 private:
  void report_window(double t) {
    double span_ms = std::max(1.0, t - window_start_);
    std::string line = "统计";
    if (!tag_.empty()) line += "[" + tag_ + "]";
    line += " 帧率=" + num("%.1f", window_frames_ * 1000.0 / span_ms) + "fps";
    line += " 本轮帧=" + std::to_string(window_frames_) + " 累计=" + std::to_string(total_frames_);
    line += " 画面=" + std::to_string(last_w_) + "x" + std::to_string(last_h_) +
            " " + last_fmt_;
    if (show_latency_) {
      line += " 延迟=" + num("%.1f", sum_lat_ / (double)total_frames_) +
              "ms(最大" + num("%.1f", max_lat_) + "ms)";
    }
    if (show_proc_) {
      line += " 末级耗时=" + num("%.2f", sum_proc_ / (double)total_frames_) +
              "ms(最大" + num("%.2f", max_proc_) + "ms)";
    }
    line += " 速率=" + num("%.2f", window_bytes_ / (span_ms / 1000.0) / 1024.0 / 1024.0) + "MB/s";
    log_info(line);
  }

  void report_final(double t) {
    double span_ms = std::max(1.0, t - run_start_);
    std::string line = "统计";
    if (!tag_.empty()) line += "[" + tag_ + "]";
    line += "(最终) 总帧=" + std::to_string(total_frames_);
    line += " 时长=" + num("%.2f", span_ms / 1000.0) + "s";
    line += " 平均帧率=" + num("%.1f", total_frames_ * 1000.0 / span_ms) + "fps";
    line += " 画面=" + std::to_string(last_w_) + "x" + std::to_string(last_h_) + " " + last_fmt_;
    if (show_latency_) {
      line += " 延迟 平均=" + num("%.1f", sum_lat_ / (double)total_frames_) +
              "ms 最大=" + num("%.1f", max_lat_) + "ms";
    }
    if (show_proc_) {
      line += " 末级耗时 平均=" + num("%.2f", sum_proc_ / (double)total_frames_) +
              "ms 最大=" + num("%.2f", max_proc_) + "ms";
    }
    line += " 累计=" + num("%.2f", (double)total_bytes_ / 1024.0 / 1024.0) + "MB";
    log_info(line);
  }

  double interval_ms_ = 1000.0;
  std::string tag_;
  bool show_latency_ = true;
  bool show_proc_ = true;

  double run_start_ = 0.0;
  double window_start_ = 0.0;
  double sum_lat_ = 0.0, max_lat_ = 0.0;
  double sum_proc_ = 0.0, max_proc_ = 0.0;
  uint64_t total_frames_ = 0, window_frames_ = 0;
  uint64_t total_bytes_ = 0, window_bytes_ = 0;
  uint32_t last_w_ = 0, last_h_ = 0;
  const char* last_fmt_ = "UNKNOWN";
  std::string last_stage_;
};

}  // namespace

WF_DEFINE_SINGLE_NODE_PLUGIN(StatsSink)
