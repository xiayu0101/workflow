// 摄像头采集插件（Windows Media Foundation / Linux V4L2）
// 节点类型：VideoStreamer（与 Python 版同参数，前端导出的配置可直接复用）
//
// 采集链路：
//   Windows：MFEnumDeviceSources 选设备 → IMFSourceReader 请求 RGB32 → 转 BGR24
//   Linux  ：/dev/videoN 打开 V4L2 → YUYV 采集（mmap 缓冲）→ 转 BGR24
#ifndef WF_BUILD_PLUGIN
#define WF_BUILD_PLUGIN
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef WINVER
#define WINVER 0x0601            // 需要 MFEnumDeviceSources（Win7+ 声明）
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <mferror.h>
#else
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "wf/path_util.h"
#include "wf/plugin.h"

using namespace wf;

namespace {

#ifdef _WIN32
// MinGW 的 mfidl.h 未导出这三个设备源属性 GUID，这里按 Windows SDK 定义补齐
// （值来自 mfidl.h：MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE / _VIDCAP_GUID / FRIENDLY_NAME）
static const GUID kDevSourceType = {0xc60ac5fe, 0x252a, 0x478f, {0xa0, 0xef, 0xbc, 0x8f, 0xa5, 0xf7, 0xca, 0xd3}};
static const GUID kDevSourceTypeVidcap = {0x8ac3587a, 0x4ae7, 0x42d8, {0x99, 0xe0, 0x0a, 0x60, 0x13, 0xee, 0xf9, 0x0f}};
static const GUID kDevFriendlyName = {0x60d0e559, 0x52f8, 0x4fa2, {0xbb, 0xce, 0xac, 0xdb, 0x34, 0xa8, 0xec, 0x01}};
#endif

const ParamDesc kParams[] = {
    {"stream", ParamType::STRING, "0", nullptr, nullptr, nullptr, "设备序号(0=第一个摄像头)、设备名片段，或视频文件路径"},
    {"fps", ParamType::INT, "0", "0", "120", nullptr, "采集帧率上限（0=设备默认）"},
    {"process_frame_interval", ParamType::INT, "1", "1", "30", nullptr, "每 N 帧取 1 帧（1=每帧）"},
    {"loop", ParamType::BOOL, "true", nullptr, nullptr, nullptr, "文件循环播放（摄像头忽略）"},
    {"width", ParamType::INT, "0", "0", "4096", nullptr, "采集宽度（0=640，与 Python 版一致）"},
};

const PortDesc kOutputs[] = {
    {"frame", "BGR24", "采集到的图像帧（带采集时刻、源分辨率、源帧率元数据）"},
};

#ifdef _WIN32
template <typename T>
void safe_release(T*& p) {
  if (p) {
    p->Release();
    p = nullptr;
  }
}

std::string wide_to_utf8_local(const wchar_t* w) {
  if (!w) return std::string();
  int n = ::WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
  if (n <= 0) return std::string();
  std::string s((size_t)n - 1, '\0');
  ::WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], n, nullptr, nullptr);
  return s;
}
#endif  // _WIN32

const NodeDesc kDesc = {
    "VideoStreamer", "source", "2.0.0",
#ifdef _WIN32
    "视频拉流：摄像头（Media Foundation）或视频文件，产出 BGR24 帧",
#else
    "视频拉流：摄像头（V4L2 /dev/videoN），产出 BGR24 帧",
#endif
    0, 1, nullptr, kOutputs, (int)(sizeof(kParams) / sizeof(kParams[0])), kParams,
};

// 标准节点描述数组供 wf_plugin_nodes 返回
const NodeDesc* node_desc() { return &kDesc; }

#ifdef _WIN32
class CameraSource : public Node {
 public:
  Status on_start() override {
    // 参数
    stream_ = p_string("stream", "0");
    fps_limit_ = p_int("fps", 0);
    width_req_ = p_int("width", 0);
    interval_ = std::max(1, p_int("process_frame_interval", 1));
    if (width_req_ <= 0) width_req_ = 640;

    HRESULT hr = ::CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (FAILED(hr) && hr != RPC_E_CHANGED_MODE) {
      log_error("CoInitializeEx 失败");
      return Status::ST_ERROR;
    }
    com_inited_ = SUCCEEDED(hr);
    if (FAILED(::MFStartup(MF_VERSION, MFSTARTUP_FULL))) {
      log_error("MFStartup 失败");
      return Status::ST_ERROR;
    }
    mf_started_ = true;

    if (!open_reader()) return Status::ST_ERROR;

    // 标称源帧率（取设备当前媒体类型；取不到则用 25）
    src_fps_ = 25.0;
    {
      IMFMediaType* mt = nullptr;
      if (SUCCEEDED(reader_->GetCurrentMediaType((DWORD)MF_SOURCE_READER_FIRST_VIDEO_STREAM, &mt)) && mt) {
        UINT32 num = 0, den = 0;
        if (SUCCEEDED(::MFGetAttributeRatio(mt, MF_MT_FRAME_RATE, &num, &den)) && den > 0 && num > 0) {
          src_fps_ = (double)num / (double)den;
        }
        safe_release(mt);
      }
    }
    {
      char buf[256];
      std::snprintf(buf, sizeof(buf), "已打开 %s: %ux%u @%.1f fps (请求宽 %d)", stream_.c_str(),
                    width_, height_, src_fps_, width_req_);
      log_info(buf);
    }
    t_start_ = std::chrono::steady_clock::now();
    return Status::ST_OK;
  }

  Status on_process(const Frame* const* inputs, Frame* outputs, int nin, int nout) override {
    (void)inputs; (void)nin; (void)nout;
    if (!reader_) return Status::ST_ERROR;

    IMFSample* sample = nullptr;
    DWORD sflags = 0;
    LONGLONG ts = 0;
    HRESULT hr = reader_->ReadSample((DWORD)MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, nullptr, &sflags, &ts, &sample);
    if (FAILED(hr)) {
      log_error("ReadSample 失败");
      return Status::ST_ERROR;
    }
    if (sflags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) {
      refresh_format();
    }
    if (!sample) return Status::ST_AGAIN;

    // 采集时刻：ReadSample 返回即拿到相机帧
    double t_cap = now();
    ++seq_in_;
    if ((seq_in_ - 1) % (uint64_t)interval_ != 0) {  // 抽帧
      sample->Release();
      return Status::ST_AGAIN;
    }

    IMFMediaBuffer* buf = nullptr;
    if (FAILED(sample->ConvertToContiguousBuffer(&buf)) || !buf) {
      sample->Release();
      return Status::ST_AGAIN;
    }
    BYTE* data = nullptr;
    DWORD len = 0;
    if (FAILED(buf->Lock(&data, nullptr, &len)) || !data) {
      safe_release(buf);
      sample->Release();
      return Status::ST_AGAIN;
    }

    const int w = (int)width_, h = (int)height_;
    const int stride = stride_;   // 可为负（自底向上）
    const size_t need = (size_t)w * (size_t)h * 3;
    std::vector<uint8_t> out(need);
    const long long src_base = (long long)(uintptr_t)data;
    for (int y = 0; y < h; ++y) {
      long long row_off = (long long)y * (long long)stride;
      if (stride < 0) row_off = (long long)(h - 1 - y) * (long long)(-stride);
      const uint8_t* src = (const uint8_t*)(uintptr_t)(src_base + row_off);
      uint8_t* dst = out.data() + (size_t)y * (size_t)w * 3;
      for (int x = 0; x < w; ++x) {
        // RGB32 内存布局 B,G,R,X → BGR24
        dst[x * 3 + 0] = src[x * 4 + 0];
        dst[x * 3 + 1] = src[x * 4 + 1];
        dst[x * 3 + 2] = src[x * 4 + 2];
      }
    }
    buf->Unlock();
    safe_release(buf);
    sample->Release();

    // 帧率上限节流（fps > 0 且低于设备帧率时）
    if (fps_limit_ > 0) {
      double target = 1000.0 / (double)fps_limit_;
      double tnow = now();
      if (last_emit_ms_ > 0 && tnow - last_emit_ms_ < target) {
        std::this_thread::sleep_for(std::chrono::milliseconds((int)(target - (tnow - last_emit_ms_))));
      }
      last_emit_ms_ = now();
    }

    FrameMeta m;
    m.seq = seq_out_++;
    m.ts_ms = t_cap;
    m.width = (uint32_t)w;
    m.height = (uint32_t)h;
    m.format = PixelFormat::FMT_BGR24;
    m.stream = stream_;
    m.src_w = (uint32_t)w;
    m.src_h = (uint32_t)h;
    m.src_fps = src_fps_;
    outputs[0] = make_frame(std::move(m), std::move(out));
    return Status::ST_OK;
  }

  void on_stop() override {
    close_reader();
    if (mf_started_) {
      ::MFShutdown();
      mf_started_ = false;
    }
    if (com_inited_) {
      ::CoUninitialize();
      com_inited_ = false;
    }
  }

 private:
  bool open_reader() {
    // 1) 设备枚举（stream 为数字时按序号选；否则按设备名子串匹配）
    IMFActivate** devs = nullptr;
    UINT32 count = 0;
    IMFAttributes* attrs = nullptr;
    if (FAILED(::MFCreateAttributes(&attrs, 1)) || !attrs) return false;
    attrs->SetGUID(kDevSourceType, kDevSourceTypeVidcap);
    HRESULT hr = ::MFEnumDeviceSources(attrs, &devs, &count);
    safe_release(attrs);
    if (FAILED(hr) || count == 0) {
      log_error("未找到摄像头设备（MFEnumDeviceSources 返回 " + std::to_string(count) + " 个）");
      return false;
    }

    int want = -1;
    if (!stream_.empty() && stream_.find_first_not_of("0123456789") == std::string::npos) {
      want = std::atoi(stream_.c_str());
    }
    IMFActivate* chosen = nullptr;
    for (UINT32 i = 0; i < count; ++i) {
      LPWSTR wname = nullptr;
      UINT32 wlen = 0;
      std::string friendly;
      if (SUCCEEDED(devs[i]->GetAllocatedString(kDevFriendlyName, &wname, &wlen)) && wname) {
        friendly = wide_to_utf8_local(wname);
        ::CoTaskMemFree(wname);
      }
      if (want >= 0) {
        if ((int)i == want) { chosen = devs[i]; chosen->AddRef(); }
      } else if (!friendly.empty() && friendly.find(stream_) != std::string::npos) {
        chosen = devs[i];
        chosen->AddRef();
      }
    }
    for (UINT32 i = 0; i < count; ++i) devs[i]->Release();
    ::CoTaskMemFree(devs);
    if (!chosen) {
      log_error("找不到匹配的摄像头: " + stream_);
      return false;
    }

    // 2) 激活设备 → 源读取器（开启视频处理以便 MF 完成 NV12 → RGB32）
    IMFMediaSource* msrc = nullptr;
    hr = chosen->ActivateObject(__uuidof(IMFMediaSource), (void**)&msrc);
    chosen->Release();
    if (FAILED(hr) || !msrc) {
      log_error("激活摄像头设备失败");
      return false;
    }
    IMFAttributes* rattr = nullptr;
    ::MFCreateAttributes(&rattr, 1);
    rattr->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE);
    hr = ::MFCreateSourceReaderFromMediaSource(msrc, rattr, &reader_);
    safe_release(rattr);
    safe_release(msrc);
    if (FAILED(hr) || !reader_) {
      log_error("创建 SourceReader 失败");
      return false;
    }

    // 3) 请求 RGB32 输出（尺寸优先按请求宽度等比/指定 640x480）
    if (!set_rgb32_format((UINT32)width_req_, width_req_ > 0 ? 480u : 0u)) {
      // 回退：不指定尺寸，让设备给原生尺寸再转 RGB32
      if (!set_rgb32_format(0, 0)) {
        log_error("无法把摄像头输出类型设置为 RGB32");
        return false;
      }
    }
    refresh_format();
    return true;
  }

  bool set_rgb32_format(UINT32 w, UINT32 h) {
    IMFMediaType* mt = nullptr;
    if (FAILED(::MFCreateMediaType(&mt)) || !mt) return false;
    mt->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    mt->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
    if (w > 0 && h > 0) ::MFSetAttributeSize(mt, MF_MT_FRAME_SIZE, w, h);
    HRESULT hr = reader_->SetCurrentMediaType((DWORD)MF_SOURCE_READER_FIRST_VIDEO_STREAM, nullptr, mt);
    safe_release(mt);
    return SUCCEEDED(hr);
  }

  void refresh_format() {
    IMFMediaType* mt = nullptr;
    if (SUCCEEDED(reader_->GetCurrentMediaType((DWORD)MF_SOURCE_READER_FIRST_VIDEO_STREAM, &mt)) && mt) {
      UINT32 w = 0, h = 0;
      ::MFGetAttributeSize(mt, MF_MT_FRAME_SIZE, &w, &h);
      if (w && h) {
        width_ = w;
        height_ = h;
      }
      // 默认步长按 int32 解释（负值表示自底向上）
      UINT32 st = 0;
      if (SUCCEEDED(mt->GetUINT32(MF_MT_DEFAULT_STRIDE, &st))) {
        stride_ = (int32_t)st;
      } else {
        stride_ = (int32_t)(width_ * 4);
      }
      if (stride_ == 0) stride_ = (int32_t)(width_ * 4);
      safe_release(mt);
    }
  }

  void close_reader() {
    if (reader_) {
      reader_->Release();
      reader_ = nullptr;
    }
  }

  IMFSourceReader* reader_ = nullptr;
  std::string stream_;
  int fps_limit_ = 0;
  int width_req_ = 640;
  int interval_ = 1;
  uint32_t width_ = 0, height_ = 0;
  int32_t stride_ = 0;
  double src_fps_ = 25.0;
  double last_emit_ms_ = 0.0;
  double t_cap_ = 0.0;
  std::chrono::steady_clock::time_point t_start_;
  uint64_t seq_in_ = 0, seq_out_ = 0;
  bool com_inited_ = false;
  bool mf_started_ = false;
};

#else
// ---------------- Linux V4L2 实现 ----------------
class CameraSource : public Node {
 public:
  Status on_start() override {
    stream_ = p_string("stream", "0");
    fps_limit_ = p_int("fps", 0);
    width_req_ = p_int("width", 0);
    interval_ = std::max(1, p_int("process_frame_interval", 1));
    if (width_req_ <= 0) width_req_ = 640;

    if (!stream_.empty() && stream_.find_first_not_of("0123456789") == std::string::npos) {
      device_ = "/dev/video" + stream_;
    } else if (!stream_.empty() && stream_[0] == '/') {
      device_ = stream_;
    } else {
      device_ = "/dev/video0";
      log_warn("Linux 版 VideoStreamer 仅按序号(/dev/videoN)或设备路径打开摄像头，忽略: " + stream_);
    }
    fd_ = ::open(device_.c_str(), O_RDWR | O_NONBLOCK, 0);
    if (fd_ < 0) {
      log_error("打开摄像头失败: " + device_ + " (" + std::strerror(errno) + ")");
      return Status::ST_ERROR;
    }

    v4l2_capability cap{};
    if (::ioctl(fd_, VIDIOC_QUERYCAP, &cap) == 0) {
      const uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps : cap.capabilities;
      if (!(caps & V4L2_CAP_VIDEO_CAPTURE) || !(caps & V4L2_CAP_STREAMING)) {
        log_error("设备不支持 V4L2 视频采集/流式接口: " + device_);
        ::close(fd_); fd_ = -1;
        return Status::ST_ERROR;
      }
    }

    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = (uint32_t)width_req_;
    fmt.fmt.pix.height = 480;
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
    fmt.fmt.pix.field = V4L2_FIELD_ANY;
    if (::ioctl(fd_, VIDIOC_S_FMT, &fmt) < 0) {
      log_error("V4L2 设置格式失败: " + device_);
      cleanup();
      return Status::ST_ERROR;
    }
    if (fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_YUYV) {
      // 再明确要求一次 YUYV（部分设备默认给 MJPEG）
      fmt = v4l2_format{};
      fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      fmt.fmt.pix.width = (uint32_t)width_req_;
      fmt.fmt.pix.height = 480;
      fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
      fmt.fmt.pix.field = V4L2_FIELD_ANY;
      if (::ioctl(fd_, VIDIOC_S_FMT, &fmt) < 0 || fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_YUYV) {
        log_error("设备不支持 YUYV 输出格式: " + device_);
        cleanup();
        return Status::ST_ERROR;
      }
    }
    width_ = fmt.fmt.pix.width;
    height_ = fmt.fmt.pix.height;
    bytesperline_ = fmt.fmt.pix.bytesperline ? fmt.fmt.pix.bytesperline : (uint32_t)width_ * 2;

    // 源帧率：优先读取驱动当前设置，读不到按 30
    src_fps_ = 30.0;
    v4l2_streamparm parm{};
    parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (::ioctl(fd_, VIDIOC_G_PARM, &parm) == 0) {
      const auto& tp = parm.parm.capture.timeperframe;
      if (tp.numerator > 0 && tp.denominator > 0) src_fps_ = (double)tp.denominator / (double)tp.numerator;
    }

    v4l2_requestbuffers req{};
    req.count = 4;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (::ioctl(fd_, VIDIOC_REQBUFS, &req) < 0 || req.count < 2) {
      log_error("V4L2 申请缓冲区失败: " + device_);
      cleanup();
      return Status::ST_ERROR;
    }
    bufs_.resize(req.count);
    for (uint32_t i = 0; i < req.count; ++i) {
      v4l2_buffer b{};
      b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      b.memory = V4L2_MEMORY_MMAP;
      b.index = i;
      if (::ioctl(fd_, VIDIOC_QUERYBUF, &b) < 0) {
        log_error("V4L2 查询缓冲区失败");
        cleanup();
        return Status::ST_ERROR;
      }
      bufs_[i].length = b.length;
      bufs_[i].start = ::mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, b.m.offset);
      if (bufs_[i].start == MAP_FAILED) {
        bufs_[i].start = nullptr;
        log_error("V4L2 mmap 失败");
        cleanup();
        return Status::ST_ERROR;
      }
      if (::ioctl(fd_, VIDIOC_QBUF, &b) < 0) {
        log_error("V4L2 入队缓冲区失败");
        cleanup();
        return Status::ST_ERROR;
      }
    }
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (::ioctl(fd_, VIDIOC_STREAMON, &type) < 0) {
      log_error("V4L2 启动采集流失败");
      cleanup();
      return Status::ST_ERROR;
    }
    streaming_ = true;

    char buf[256];
    std::snprintf(buf, sizeof(buf), "已打开 %s: %ux%u @%.1f fps (V4L2 YUYV，请求宽 %d)", device_.c_str(),
                  width_, height_, src_fps_, width_req_);
    log_info(buf);
    t_start_ = std::chrono::steady_clock::now();
    return Status::ST_OK;
  }

  Status on_process(const Frame* const* inputs, Frame* outputs, int nin, int nout) override {
    (void)inputs; (void)nin; (void)nout;
    if (fd_ < 0) return Status::ST_ERROR;

    pollfd pfd{};
    pfd.fd = fd_;
    pfd.events = POLLIN;
    const int pr = ::poll(&pfd, 1, 200);
    if (pr <= 0) return Status::ST_AGAIN;                 // 200ms 内没有新帧
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
      log_error("V4L2 设备异常断开");
      return Status::ST_ERROR;
    }

    v4l2_buffer b{};
    b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    b.memory = V4L2_MEMORY_MMAP;
    if (::ioctl(fd_, VIDIOC_DQBUF, &b) < 0) {
      if (errno == EAGAIN) return Status::ST_AGAIN;
      log_error(std::string("V4L2 DQBUF 失败: ") + std::strerror(errno));
      return Status::ST_ERROR;
    }
    double t_cap = now();   // 采集时刻：出队拿到相机帧的瞬间
    ++seq_in_;
    if ((seq_in_ - 1) % (uint64_t)interval_ != 0) {
      ::ioctl(fd_, VIDIOC_QBUF, &b);
      return Status::ST_AGAIN;
    }

    const int w = (int)width_, h = (int)height_;
    const size_t need = (size_t)w * (size_t)h * 3;
    std::vector<uint8_t> out(need);
    const uint8_t* src = (b.index < bufs_.size()) ? (const uint8_t*)bufs_[b.index].start : nullptr;
    if (!src) {
      ::ioctl(fd_, VIDIOC_QBUF, &b);
      return Status::ST_AGAIN;
    }
    // YUYV (Y0 U Y1 V) → BGR24
    for (int y = 0; y < h; ++y) {
      const uint8_t* row = src + (size_t)y * bytesperline_;
      uint8_t* dst = out.data() + (size_t)y * (size_t)w * 3;
      for (int x = 0; x + 1 < w; x += 2) {
        const int y0 = row[x * 2 + 0], u = row[x * 2 + 1] - 128;
        const int y1 = row[x * 2 + 2], v = row[x * 2 + 3] - 128;
        for (int k = 0; k < 2; ++k) {
          const int yy = k == 0 ? y0 : y1;
          int r = (int)std::lround(yy + 1.402 * v);
          int g = (int)std::lround(yy - 0.344136 * u - 0.714136 * v);
          int bl = (int)std::lround(yy + 1.772 * u);
          r = std::max(0, std::min(255, r));
          g = std::max(0, std::min(255, g));
          bl = std::max(0, std::min(255, bl));
          uint8_t* px = dst + (x + k) * 3;
          px[0] = (uint8_t)bl;
          px[1] = (uint8_t)g;
          px[2] = (uint8_t)r;
        }
      }
      if (w & 1) {
        const int yy = row[(w - 1) * 2 + 0];
        uint8_t* px = dst + (w - 1) * 3;
        px[0] = px[1] = px[2] = (uint8_t)std::max(0, std::min(255, yy));
      }
    }
    ::ioctl(fd_, VIDIOC_QBUF, &b);

    // 帧率上限节流（fps > 0 且低于设备帧率时）
    if (fps_limit_ > 0) {
      double target = 1000.0 / (double)fps_limit_;
      double tnow = now();
      if (last_emit_ms_ > 0 && tnow - last_emit_ms_ < target) {
        std::this_thread::sleep_for(std::chrono::milliseconds((int)(target - (tnow - last_emit_ms_))));
      }
      last_emit_ms_ = now();
    }

    FrameMeta m;
    m.seq = seq_out_++;
    m.ts_ms = t_cap;
    m.width = (uint32_t)w;
    m.height = (uint32_t)h;
    m.format = PixelFormat::FMT_BGR24;
    m.stream = stream_;
    m.src_w = (uint32_t)w;
    m.src_h = (uint32_t)h;
    m.src_fps = src_fps_;
    outputs[0] = make_frame(std::move(m), std::move(out));
    return Status::ST_OK;
  }

  void on_stop() override { cleanup(); }

 private:
  struct Buf { void* start = nullptr; size_t length = 0; };

  void cleanup() {
    if (fd_ >= 0) {
      if (streaming_) {
        v4l2_buf_type t = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        ::ioctl(fd_, VIDIOC_STREAMOFF, &t);
        streaming_ = false;
      }
      for (auto& b : bufs_) {
        if (b.start) { ::munmap(b.start, b.length); b.start = nullptr; }
      }
      bufs_.clear();
      ::close(fd_);
      fd_ = -1;
    }
  }

  int fd_ = -1;
  bool streaming_ = false;
  std::vector<Buf> bufs_;
  std::string device_;
  std::string stream_;
  int fps_limit_ = 0;
  int width_req_ = 640;
  int interval_ = 1;
  uint32_t width_ = 0, height_ = 0, bytesperline_ = 0;
  double src_fps_ = 30.0;
  double last_emit_ms_ = 0.0;
  std::chrono::steady_clock::time_point t_start_;
  uint64_t seq_in_ = 0, seq_out_ = 0;
};
#endif

}  // namespace

// 自定义导出：节点描述来自 kDesc
extern "C" WF_EXPORT uint32_t wf_plugin_abi() { return wf::WF_ABI_VERSION; }
extern "C" WF_EXPORT const wf::NodeDesc* wf_plugin_nodes(int* count) {
  if (count) *count = 1;
  return node_desc();
}
extern "C" WF_EXPORT wf::Node* wf_plugin_create(const char* type, const wf::HostApi* host) {
  if (!host || host->abi_version != wf::WF_ABI_VERSION) return nullptr;
  wf::bind_host(host);
  if (!type || std::strcmp(type, kDesc.type) != 0) return nullptr;
  return new CameraSource();
}
extern "C" WF_EXPORT void wf_plugin_destroy(wf::Node* node) { delete node; }
extern "C" WF_EXPORT void wf_plugin_shutdown() {}
