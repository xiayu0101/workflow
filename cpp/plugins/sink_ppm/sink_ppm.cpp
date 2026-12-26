// 插件：帧落盘（sink.ppm）—— 把帧保存为 PPM(P6)/PGM(P5) 图像文件，用于离线检查画面
#ifndef WF_BUILD_PLUGIN
#define WF_BUILD_PLUGIN
#endif
#include "wf/plugin.h"

#include <algorithm>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "wf/path_util.h"

using namespace wf;

namespace {

class PpmSink final : public Node {
 public:
  static const NodeDesc& desc() {
    static const PortDesc kIn[] = {
        {"frame", "RGB24|BGR24|GRAY8|RGBA32", "要保存的图像帧"},
    };
    static const ParamDesc kParams[] = {
        {"dir", ParamType::STRING, "output", nullptr, nullptr, nullptr, "输出目录（相对路径按当前工作目录解析）"},
        {"prefix", ParamType::STRING, "frame", nullptr, nullptr, nullptr, "文件名前缀"},
        {"every", ParamType::INT, "1", "1", "100000", nullptr, "每 N 帧保存一帧（抽帧）"},
        {"max_files", ParamType::INT, "0", "0", nullptr, nullptr, "最多保存的文件数；0 表示不限"},
    };
    static const NodeDesc kDesc = {"sink.ppm", "sink", "1.0.0",
                                   "帧落盘：把帧保存为 PPM/PGM 图像文件", 1, 0,
                                   kIn, nullptr, 4, kParams};
    return kDesc;
  }

  Status on_start() override {
    dir_ = p_string("dir", "output");
    prefix_ = p_string("prefix", "frame");
    every_ = std::max(1, p_int("every", 1));
    max_files_ = std::max(0, p_int("max_files", 0));

    if (!make_dirs(dir_)) {
      log_error("创建输出目录失败: " + dir_);
      return Status::ST_ERROR;
    }
    log_info("启动: dir=" + dir_ + ", prefix=" + prefix_ + ", every=" + std::to_string(every_) +
             ", max_files=" + (max_files_ == 0 ? std::string("不限") : std::to_string(max_files_)));
    return Status::ST_OK;
  }

  Status on_process(const Frame* const* inputs, Frame* outputs, int, int) override {
    (void)outputs;
    if (!inputs[0]) return Status::ST_OK;
    const Frame& f = *inputs[0];
    ++seen_;
    if ((seen_ - 1) % (uint64_t)every_ != 0) return Status::ST_OK;
    if (max_files_ > 0 && saved_ >= (uint64_t)max_files_) {
      if (!limit_logged_) {
        limit_logged_ = true;
        log_info("已达到 max_files 上限，后续帧不再保存");
      }
      return Status::ST_OK;
    }

    const FrameMeta& m = f->meta;
    uint32_t bpp = format_bpp(m.format);
    size_t pixels = (size_t)m.width * (size_t)m.height;
    if (bpp == 0 || pixels == 0) {
      if (!warned_) {
        warned_ = true;
        log_warn(std::string("不支持的帧格式，跳过保存: ") + format_name(m.format));
      }
      return Status::ST_OK;
    }
    if (f->bytes.size() < pixels * bpp) {
      if (!warned_) {
        warned_ = true;
        log_warn("帧数据长度不足，跳过保存");
      }
      return Status::ST_OK;
    }

    bool gray = (m.format == PixelFormat::FMT_GRAY8);
    std::string ext = gray ? ".pgm" : ".ppm";

    std::ostringstream name;
    name << prefix_ << "_" << std::setw(5) << std::setfill('0') << (saved_ + 1) << ext;
    std::string path = join_path(dir_, name.str());

    std::FILE* fp = open_file_utf8(path, "wb");
    if (!fp) {
      log_error("无法写入文件: " + path);
      return Status::ST_ERROR;
    }
    std::fprintf(fp, "%s\n%u %u\n255\n", gray ? "P5" : "P6", m.width, m.height);

    bool write_ok = true;
    if (gray) {
      write_ok = std::fwrite(f->bytes.data(), 1, pixels, fp) == pixels;
    } else {
      std::vector<uint8_t> rgb(pixels * 3);
      const uint8_t* src = f->bytes.data();
      if (m.format == PixelFormat::FMT_RGB24) {
        std::copy(src, src + pixels * 3, rgb.begin());
      } else if (m.format == PixelFormat::FMT_BGR24) {
        for (size_t i = 0; i < pixels; ++i) {  // BGR → RGB
          rgb[i * 3 + 0] = src[i * 3 + 2];
          rgb[i * 3 + 1] = src[i * 3 + 1];
          rgb[i * 3 + 2] = src[i * 3 + 0];
        }
      } else {  // RGBA32：丢弃 alpha
        for (size_t i = 0; i < pixels; ++i) {
          rgb[i * 3 + 0] = src[i * 4 + 0];
          rgb[i * 3 + 1] = src[i * 4 + 1];
          rgb[i * 3 + 2] = src[i * 4 + 2];
        }
      }
      write_ok = std::fwrite(rgb.data(), 1, rgb.size(), fp) == rgb.size();
    }
    std::fclose(fp);
    if (!write_ok) {
      log_error("写文件失败: " + path);
      return Status::ST_ERROR;
    }
    ++saved_;
    log_debug("已保存第 " + std::to_string(seen_) + " 帧 → " + path);
    return Status::ST_OK;
  }

  void on_stop() override {
    log_info("结束: 共输入 " + std::to_string(seen_) + " 帧，保存 " + std::to_string(saved_) +
             " 个文件到 " + dir_);
  }

 private:
  std::string dir_ = "output";
  std::string prefix_ = "frame";
  int every_ = 1;
  int max_files_ = 0;
  uint64_t seen_ = 0;
  uint64_t saved_ = 0;
  bool warned_ = false;
  bool limit_logged_ = false;
};

}  // namespace

WF_DEFINE_SINGLE_NODE_PLUGIN(PpmSink)
