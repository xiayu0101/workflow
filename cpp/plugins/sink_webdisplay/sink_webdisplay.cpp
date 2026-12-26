// 网页实时显示插件（JPEG 模式）：画框 → JPEG 编码 → base64 → 发布到帧总线
// 节点类型：WebDisplay（参数与 Python 版一致；mode=h264 在 C++ 后端暂按 jpeg 输出，启动时提示）
//   Windows：GDI+ 绘制 + 编码（系统自带）
//   Linux  ：纯软件矩形/点阵字绘制 + stb_image_write JPEG 编码（零系统依赖）
#ifndef WF_BUILD_PLUGIN
#define WF_BUILD_PLUGIN
#endif
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <objidl.h>
#include <gdiplus.h>
#else
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBI_WRITE_NO_STDIO
#include "stb_image_write.h"
#include "stb_easy_font.h"
#endif

#include "wf/path_util.h"
#include "wf/plugin.h"

using namespace wf;

namespace {

const ParamDesc kParams[] = {
    {"mode", ParamType::STRING, "jpeg", nullptr, nullptr, nullptr, "显示方式（jpeg / h264；C++ 后端当前输出 jpeg）"},
    {"max_width", ParamType::INT, "960", "160", "4096", nullptr, "输出最大宽度（超出则等比缩小）"},
    {"interval", ParamType::FLOAT, "0.0", "0.0", "60.0", nullptr, "推流间隔(秒)，0=每帧都推"},
    {"jpeg_quality", ParamType::INT, "80", "10", "100", nullptr, "JPEG 质量"},
    {"show_fps", ParamType::BOOL, "false", nullptr, nullptr, nullptr, "画面左上角叠加帧率"},
    {"fps", ParamType::INT, "0", "0", "120", nullptr, "编码帧率（h264 用，C++ 后端未用）"},
    {"crf", ParamType::INT, "26", "18", "40", nullptr, "画质（h264 用，C++ 后端未用）"},
    {"gop", ParamType::INT, "25", "1", "250", nullptr, "关键帧间隔（h264 用，C++ 后端未用）"},
    {"hw", ParamType::BOOL, "false", nullptr, nullptr, nullptr, "GPU 编码（h264 用，C++ 后端未用）"},
    {"channel", ParamType::STRING, "", nullptr, nullptr, nullptr, "通道名（留空=节点名）"},
    {"quality", ParamType::INT, "0", "0", "100", nullptr, "兼容旧配置的 quality（0=未设置）"},
};

const PortDesc kInputs[] = {{"frame", "BGR24|RGB24", "要显示的图像帧（带检测框）"}};

const NodeDesc kDesc = {
    "WebDisplay", "sink", "2.0.0",
    "网页实时显示：叠加检测框并编码 JPEG，经帧总线推送到浏览器",
    1, 0, kInputs, nullptr, (int)(sizeof(kParams) / sizeof(kParams[0])), kParams,
};

// 与 Python Frame.draw() 一致的调色板（BGR）
const uint8_t kPalette[][3] = {
    {0, 200, 255}, {255, 128, 0}, {0, 255, 128}, {255, 0, 255},
    {128, 255, 0}, {0, 128, 255}, {255, 255, 0}, {180, 180, 255},
};
const int kPaletteN = (int)(sizeof(kPalette) / sizeof(kPalette[0]));

std::string b64_encode(const uint8_t* data, size_t len) {
  static const char* T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  size_t i = 0;
  for (; i + 2 < len; i += 3) {
    const uint32_t v = ((uint32_t)data[i] << 16) | ((uint32_t)data[i + 1] << 8) | data[i + 2];
    out.push_back(T[(v >> 18) & 63]);
    out.push_back(T[(v >> 12) & 63]);
    out.push_back(T[(v >> 6) & 63]);
    out.push_back(T[v & 63]);
  }
  if (i + 1 == len) {
    const uint32_t v = (uint32_t)data[i] << 16;
    out.push_back(T[(v >> 18) & 63]);
    out.push_back(T[(v >> 12) & 63]);
    out += "==";
  } else if (i + 2 == len) {
    const uint32_t v = ((uint32_t)data[i] << 16) | ((uint32_t)data[i + 1] << 8);
    out.push_back(T[(v >> 18) & 63]);
    out.push_back(T[(v >> 12) & 63]);
    out.push_back(T[(v >> 6) & 63]);
    out += '=';
  }
  return out;
}

std::string json_escape(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          o += buf;
        } else {
          o.push_back((char)c);
        }
    }
  }
  return o;
}

// 双线性缩放（BGR24）
void resize_bgr(const uint8_t* src, int sw, int sh, std::vector<uint8_t>& dst, int dw, int dh) {
  dst.assign((size_t)dw * dh * 3, 0);
  const double rx = (double)sw / dw, ry = (double)sh / dh;
  for (int y = 0; y < dh; ++y) {
    double sy = (y + 0.5) * ry - 0.5;
    if (sy < 0) sy = 0;
    if (sy > sh - 1) sy = sh - 1;
    const int y0 = (int)sy, y1 = std::min(y0 + 1, sh - 1);
    const double fy = sy - y0;
    for (int x = 0; x < dw; ++x) {
      double sx = (x + 0.5) * rx - 0.5;
      if (sx < 0) sx = 0;
      if (sx > sw - 1) sx = sw - 1;
      const int x0 = (int)sx, x1 = std::min(x0 + 1, sw - 1);
      const double fx = sx - x0;
      for (int c = 0; c < 3; ++c) {
        const double v00 = src[((size_t)y0 * sw + x0) * 3 + c];
        const double v01 = src[((size_t)y0 * sw + x1) * 3 + c];
        const double v10 = src[((size_t)y1 * sw + x0) * 3 + c];
        const double v11 = src[((size_t)y1 * sw + x1) * 3 + c];
        const double a = v00 + (v01 - v00) * fx, b = v10 + (v11 - v10) * fx;
        dst[((size_t)y * dw + x) * 3 + c] = (uint8_t)std::lround(a + (b - a) * fy);
      }
    }
  }
}

#ifndef _WIN32
// ---------------- Linux 软件绘制 / JPEG 编码 ----------------
void fill_rect_bgr(std::vector<uint8_t>& bgr, int w, int h, int x0, int y0, int x1, int y1, const uint8_t col[3]) {
  x0 = std::max(0, x0); y0 = std::max(0, y0);
  x1 = std::min(w - 1, x1); y1 = std::min(h - 1, y1);
  for (int y = y0; y <= y1; ++y) {
    uint8_t* row = bgr.data() + (size_t)y * w * 3;
    for (int x = x0; x <= x1; ++x) {
      row[x * 3 + 0] = col[0];
      row[x * 3 + 1] = col[1];
      row[x * 3 + 2] = col[2];
    }
  }
}

void draw_rect_outline(std::vector<uint8_t>& bgr, int w, int h, int x1, int y1, int x2, int y2,
                       const uint8_t col[3], int thick) {
  if (x2 < x1) std::swap(x1, x2);
  if (y2 < y1) std::swap(y1, y2);
  if (x2 - x1 < 1) x2 = x1 + 1;
  if (y2 - y1 < 1) y2 = y1 + 1;
  fill_rect_bgr(bgr, w, h, x1, y1, x2, y1 + thick - 1, col);
  fill_rect_bgr(bgr, w, h, x1, y2 - thick + 1, x2, y2, col);
  fill_rect_bgr(bgr, w, h, x1, y1, x1 + thick - 1, y2, col);
  fill_rect_bgr(bgr, w, h, x2 - thick + 1, y1, x2, y2, col);
}

// 用 stb_easy_font 的矢量四边形渲染 ASCII 文本（每个四边形按包围盒填充，够标签用）
void draw_text_bgr(std::vector<uint8_t>& bgr, int w, int h, float x, float y, const char* text,
                   const uint8_t col[3], float scale) {
  if (!text || !*text) return;
  const size_t tlen = std::strlen(text);
  std::vector<unsigned char> vbuf(tlen * 512 + 512, 0);
  const int nq = stb_easy_font_print(0, 0, (char*)text, nullptr, vbuf.data(), (int)vbuf.size());
  const unsigned char* base = vbuf.data();
  for (int q = 0; q < nq; ++q) {
    float minx = 1e9f, miny = 1e9f, maxx = -1e9f, maxy = -1e9f;
    for (int v = 0; v < 4; ++v) {
      const unsigned char* vp = base + (size_t)(q * 4 + v) * 16;
      float vx = 0, vy = 0;
      std::memcpy(&vx, vp, 4);
      std::memcpy(&vy, vp + 4, 4);
      minx = std::min(minx, vx); maxx = std::max(maxx, vx);
      miny = std::min(miny, vy); maxy = std::max(maxy, vy);
    }
    const int px0 = (int)std::floor(x + minx * scale);
    const int py0 = (int)std::floor(y + miny * scale);
    const int px1 = (int)std::ceil(x + maxx * scale);
    const int py1 = (int)std::ceil(y + maxy * scale);
    fill_rect_bgr(bgr, w, h, px0, py0, std::max(px0, px1 - 1), std::max(py0, py1 - 1), col);
  }
}

void jpg_write_cb(void* ctx, void* data, int size) {
  if (ctx && data && size > 0) static_cast<std::string*>(ctx)->append((const char*)data, (size_t)size);
}

bool encode_jpeg_soft(const std::vector<uint8_t>& bgr, int w, int h, int quality, std::string& out) {
  std::vector<uint8_t> rgb((size_t)w * h * 3);
  const size_t n = (size_t)w * h;
  for (size_t i = 0; i < n; ++i) {
    rgb[i * 3 + 0] = bgr[i * 3 + 2];
    rgb[i * 3 + 1] = bgr[i * 3 + 1];
    rgb[i * 3 + 2] = bgr[i * 3 + 0];
  }
  out.clear();
  const int q = std::min(100, std::max(10, quality));
  const int ok = stbi_write_jpg_to_func(jpg_write_cb, &out, w, h, 3, rgb.data(), q);
  return ok != 0 && !out.empty();
}
#endif

class WebDisplayNode : public Node {
 public:
  Status on_start() override {
    mode_ = p_string("mode", "jpeg");
    max_width_ = p_int("max_width", 960);
    interval_ = p_double("interval", 0.0);
    quality_ = p_int("jpeg_quality", 80);
    int legacy_q = p_int("quality", 0);
    if (quality_ <= 0 && legacy_q > 0) quality_ = std::min(100, legacy_q);
    show_fps_ = p_bool("show_fps", false);
    channel_ = p_string("channel", "");
    if (channel_.empty()) channel_ = name();
    if (mode_ != "jpeg") {
      log_warn("C++ 后端当前仅实现 jpeg 推流，mode=" + mode_ + " 按 jpeg 输出（浏览器端仍正常显示）");
      mode_ = "jpeg";
    }

#ifdef _WIN32
    // 初始化 GDI+
    Gdiplus::GdiplusStartupInput in;
    if (Gdiplus::GdiplusStartup(&gdi_tok_, &in, nullptr) != Gdiplus::Ok) {
      log_error("GDI+ 初始化失败（无法编码 JPEG）");
      return Status::ST_ERROR;
    }
    gdi_ok_ = true;
    if (!find_jpeg_clsid()) {
      log_error("未找到 JPEG 编码器 CLSID");
      return Status::ST_ERROR;
    }
#endif
    log_info("网页推流已启动：通道 " + channel_ + "（JPEG 质量 " + std::to_string(quality_) +
             "，最大宽度 " + std::to_string(max_width_) + "）");
    return Status::ST_OK;
  }

  Status on_process(const Frame* const* inputs, Frame* outputs, int nin, int nout) override {
    (void)outputs; (void)nin; (void)nout;
    if (!inputs || !inputs[0]) return Status::ST_AGAIN;
    const Frame& f = *inputs[0];
    if (!f) return Status::ST_AGAIN;
    const double t_recv = now();
    if (interval_ > 0 && last_push_ > 0 && (t_recv - last_push_) < interval_ * 1000.0) {
      return Status::ST_OK;   // 间隔节流：本帧跳过推流
    }
    last_push_ = t_recv;

    const int sw = (int)f->meta.width, sh = (int)f->meta.height;
    if (sw <= 0 || sh <= 0 || f->bytes.size() < (size_t)sw * sh * 3) return Status::ST_AGAIN;

    // 1) 需要时缩放
    const uint8_t* pix = f->bytes.data();
    std::vector<uint8_t> scaled;
    int w = sw, h = sh;
    if (max_width_ > 0 && sw > max_width_) {
      w = max_width_;
      h = std::max(1, (int)std::lround((double)sh * max_width_ / sw));
      resize_bgr(pix, sw, sh, scaled, w, h);
      pix = scaled.data();
    }

    // 2) 画框 + 3) JPEG 编码
    std::string jpeg;
    const double t_enc0 = now();
#ifdef _WIN32
    // 画到 GDI+ 位图（24bppRGB 内存布局为 BGR + 4 字节对齐步长）
    const int stride = ((w * 3 + 3) / 4) * 4;
    std::vector<uint8_t> canvas((size_t)stride * h, 0);
    for (int y = 0; y < h; ++y) {
      std::memcpy(canvas.data() + (size_t)y * stride, pix + (size_t)y * w * 3, (size_t)w * 3);
    }
    Gdiplus::Bitmap bmp(w, h, stride, PixelFormat24bppRGB, canvas.data());
    {
      Gdiplus::Graphics g(&bmp);
      g.SetSmoothingMode(Gdiplus::SmoothingModeNone);
      const float sx = (float)w / (float)sw, sy = (float)h / (float)sh;
      for (const auto& b : f->boxes) {
        const int idx = b.track_id >= 0 ? b.track_id : 0;
        const uint8_t* col = kPalette[idx % kPaletteN];
        Gdiplus::Pen pen(Gdiplus::Color(255, col[2], col[1], col[0]), 2.f);
        const float x1 = b.x1 * sx, y1 = b.y1 * sy, x2 = b.x2 * sx, y2 = b.y2 * sy;
        g.DrawRectangle(&pen, x1, y1, std::max(1.f, x2 - x1), std::max(1.f, y2 - y1));
        char text[96];
        if (b.track_id >= 0) {
          std::snprintf(text, sizeof(text), "#%d %s %.2f", b.track_id, b.label.c_str(), b.score);
        } else {
          std::snprintf(text, sizeof(text), "%s %.2f", b.label.c_str(), b.score);
        }
        wchar_t wtext[96];
        ::MultiByteToWideChar(CP_UTF8, 0, text, -1, wtext, 96);
        Gdiplus::Font font(L"Consolas", 14.f, Gdiplus::FontStyleRegular, Gdiplus::UnitPixel);
        Gdiplus::SolidBrush brush(Gdiplus::Color(255, col[2], col[1], col[0]));
        g.DrawString(wtext, -1, &font, Gdiplus::PointF(x1, std::max(0.f, y1 - 16.f)), &brush);
      }
      if (show_fps_) {
        char text[48];
        std::snprintf(text, sizeof(text), "FPS: %.1f", fps_now_);
        wchar_t wtext[48];
        ::MultiByteToWideChar(CP_UTF8, 0, text, -1, wtext, 48);
        Gdiplus::SolidBrush bg(Gdiplus::Color(255, 0, 0, 0));
        g.FillRectangle(&bg, 6.f, 6.f, 110.f, 22.f);
        Gdiplus::Font font(L"Consolas", 14.f, Gdiplus::FontStyleRegular, Gdiplus::UnitPixel);
        Gdiplus::SolidBrush fg(Gdiplus::Color(255, 80, 255, 80));
        g.DrawString(wtext, -1, &font, Gdiplus::PointF(10.f, 8.f), &fg);
      }
    }
    if (!encode_jpeg(bmp, quality_, jpeg) || jpeg.empty()) {
      log_warn("JPEG 编码失败");
      return Status::ST_OK;
    }
#else
    std::vector<uint8_t> canvas(pix, pix + (size_t)w * h * 3);   // BGR24
    const float sx = (float)w / (float)sw, sy = (float)h / (float)sh;
    for (const auto& b : f->boxes) {
      const int idx = b.track_id >= 0 ? b.track_id : 0;
      const uint8_t* col = kPalette[idx % kPaletteN];
      const int x1 = (int)std::lround(b.x1 * sx), y1 = (int)std::lround(b.y1 * sy);
      const int x2 = (int)std::lround(b.x2 * sx), y2 = (int)std::lround(b.y2 * sy);
      draw_rect_outline(canvas, w, h, x1, y1, x2, y2, col, 2);
      char text[96];
      if (b.track_id >= 0) {
        std::snprintf(text, sizeof(text), "#%d %s %.2f", b.track_id, b.label.c_str(), b.score);
      } else {
        std::snprintf(text, sizeof(text), "%s %.2f", b.label.c_str(), b.score);
      }
      draw_text_bgr(canvas, w, h, (float)x1, (float)std::max(0, y1 - 16), text, col, 2.0f);
    }
    if (show_fps_) {
      char text[48];
      std::snprintf(text, sizeof(text), "FPS: %.1f", fps_now_);
      const uint8_t black[3] = {0, 0, 0};
      const uint8_t green[3] = {80, 255, 80};
      fill_rect_bgr(canvas, w, h, 6, 6, 116, 28, black);
      draw_text_bgr(canvas, w, h, 10, 8, text, green, 2.0f);
    }
    if (!encode_jpeg_soft(canvas, w, h, quality_, jpeg) || jpeg.empty()) {
      log_warn("JPEG 编码失败");
      return Status::ST_OK;
    }
    ++pushed_;
#endif
    const double enc_ms = now() - t_enc0;

    // 4) 统计：推流帧率 / 最近 2 秒码流
    const double t_after = now();
    fps_now_ = calc_rate(times_, t_after);
    const std::string b64 = b64_encode((const uint8_t*)jpeg.data(), jpeg.size());
    const double kbps = track_bitrate(b64.size(), t_after);

    // 5) 组装 JSON 负载（字段与 Python 版 WebDisplay.process 完全一致）
    const double ts_epoch = (host_epoch_ms() - (now() - f->meta.ts_ms)) / 1000.0;
    const double proc_ms = std::max(0.0, now() - f->meta.ts_ms);
    std::string j;
    j.reserve(b64.size() + 1024);
    j += "{\"type\":\"frame\",\"codec\":\"jpeg\",\"channel\":\"";
    j += json_escape(channel_);
    j += "\",\"image\":\"";
    j += b64;
    j += "\",\"stream\":\"";
    j += json_escape(f->meta.stream);
    j += "\",\"boxes\":[";
    bool first = true;
    for (const auto& b : f->boxes) {
      if (!first) j += ',';
      first = false;
      char buf[128];
      std::snprintf(buf, sizeof(buf), "{\"label\":\"%s\",\"conf\":%.3f,\"x1\":%d,\"y1\":%d,\"x2\":%d,\"y2\":%d,\"extra\":{",
                    json_escape(b.label).c_str(), (double)b.score, (int)b.x1, (int)b.y1, (int)b.x2, (int)b.y2);
      j += buf;
      if (b.track_id >= 0) {
        std::snprintf(buf, sizeof(buf), "\"track_id\":%d", b.track_id);
        j += buf;
      }
      j += "}}";
    }
    j += "]";
    {
      char buf[512];
      std::snprintf(buf, sizeof(buf),
                    ",\"ts\":%.3f,\"fps\":%.1f,\"width\":%d,\"height\":%d,\"kbps\":%.1f,"
                    "\"proc_ms\":%.1f,\"enc_ms\":%.1f",
                    ts_epoch, fps_now_, w, h, kbps, proc_ms, enc_ms);
      j += buf;
    }
    if (f->meta.src_w && f->meta.src_h) {
      char buf[128];
      std::snprintf(buf, sizeof(buf), ",\"src_width\":%u,\"src_height\":%u", f->meta.src_w, f->meta.src_h);
      j += buf;
    }
    if (f->meta.src_fps > 0) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), ",\"src_fps\":%.1f", f->meta.src_fps);
      j += buf;
    }
    if (f->meta.det_ms > 0) {
      char buf[192];
      std::snprintf(buf, sizeof(buf), ",\"det_ms\":%.1f,\"det_fps\":%.1f,\"det_age_ms\":%.1f",
                    f->meta.det_ms, f->meta.det_fps, f->meta.det_age_ms);
      j += buf;
    }
    if (!f->meta.sam3_info.empty()) j += ",\"sam3\":" + f->meta.sam3_info;
    if (!f->meta.yoloe_info.empty()) j += ",\"yoloe\":" + f->meta.yoloe_info;
    j += "}";
    publish_text(channel_, j);
    return Status::ST_OK;
  }

  void on_stop() override {
#ifdef _WIN32
    if (gdi_ok_) {
      Gdiplus::GdiplusShutdown(gdi_tok_);
      gdi_ok_ = false;
    }
#endif
    log_info("网页推流结束：共推送 " + std::to_string(pushed_) + " 帧到通道 " + channel_);
  }

 private:
  // 最近约 1 秒的推送帧率（时间单位为毫秒，与 HostApi::now_ms 一致）
  double calc_rate(std::deque<double>& times, double t) {
    times.push_back(t);
    while (times.size() > 2 && t - times.front() > 1000.0) times.pop_front();
    if (times.size() < 2) return 0.0;
    const double span_ms = times.back() - times.front();
    return span_ms > 0 ? (double)(times.size() - 1) * 1000.0 / span_ms : 0.0;
  }

  // 最近约 2 秒的平均码率（kbps，按 base64 后的实际上线字节计，与 Python 版一致）
  double track_bitrate(size_t bytes, double t) {
    bit_samples_.push_back({t, bytes});
    while (bit_samples_.size() > 2 && t - bit_samples_.front().first > 2000.0) bit_samples_.pop_front();
    if (bit_samples_.size() < 2) return 0.0;
    const double span_ms = bit_samples_.back().first - bit_samples_.front().first;
    if (span_ms <= 0) return 0.0;
    double total = 0;
    for (const auto& s : bit_samples_) total += (double)s.second;
    return total * 8.0 / span_ms;   // bytes*8 / ms = kbit/s
  }

#ifdef _WIN32
  bool find_jpeg_clsid() {
    UINT num = 0, size = 0;
    Gdiplus::GetImageEncodersSize(&num, &size);
    if (size == 0) return false;
    std::vector<uint8_t> buf(size);
    auto* encs = (Gdiplus::ImageCodecInfo*)buf.data();
    Gdiplus::GetImageEncoders(num, size, encs);
    for (UINT i = 0; i < num; ++i) {
      if (encs[i].MimeType && std::wcscmp(encs[i].MimeType, L"image/jpeg") == 0) {
        jpeg_clsid_ = encs[i].Clsid;
        return true;
      }
    }
    return false;
  }

  bool encode_jpeg(Gdiplus::Bitmap& bmp, int quality, std::string& out) {
    IStream* stream = nullptr;
    if (FAILED(::CreateStreamOnHGlobal(nullptr, TRUE, &stream)) || !stream) return false;
    Gdiplus::EncoderParameters params;
    params.Count = 1;
    params.Parameter[0].Guid = Gdiplus::EncoderQuality;
    params.Parameter[0].Type = Gdiplus::EncoderParameterValueTypeLong;
    params.Parameter[0].NumberOfValues = 1;
    ULONG q = (ULONG)std::min(100, std::max(10, quality));
    params.Parameter[0].Value = &q;
    const Gdiplus::Status st = bmp.Save(stream, &jpeg_clsid_, &params);
    if (st != Gdiplus::Ok) {
      stream->Release();
      return false;
    }
    STATSTG stat{};
    stream->Stat(&stat, STATFLAG_NONAME);
    const size_t len = (size_t)stat.cbSize.QuadPart;
    HGLOBAL hg = nullptr;
    if (FAILED(::GetHGlobalFromStream(stream, &hg)) || !hg) {
      stream->Release();
      return false;
    }
    const void* data = ::GlobalLock(hg);
    if (data && len) out.assign((const char*)data, len);
    ::GlobalUnlock(hg);
    stream->Release();
    ++pushed_;
    return !out.empty();
  }

#endif  // _WIN32
  std::string mode_ = "jpeg";
  int max_width_ = 960;
  double interval_ = 0.0;
  int quality_ = 80;
  bool show_fps_ = false;
  std::string channel_;
#ifdef _WIN32
  bool gdi_ok_ = false;
  ULONG_PTR gdi_tok_ = 0;
  CLSID jpeg_clsid_{};
#endif
  double last_push_ = 0.0;
  double fps_now_ = 0.0;
  std::deque<double> times_;
  std::deque<std::pair<double, size_t>> bit_samples_;
  uint64_t pushed_ = 0;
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
  return new WebDisplayNode();
}
extern "C" WF_EXPORT void wf_plugin_destroy(wf::Node* node) { delete node; }
extern "C" WF_EXPORT void wf_plugin_shutdown() {}
