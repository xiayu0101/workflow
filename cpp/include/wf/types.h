// 公共类型定义（框架与插件共用，纯头文件，不依赖框架库）
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace wf {

// 单个节点最多支持的输入/输出端口数（框架栈上数组长度）
constexpr int WF_MAX_PORTS = 8;

// 像素/数据格式：同一种帧在流水线里带格式标签，插件按格式做转换
enum class PixelFormat : uint32_t {
  FMT_UNKNOWN = 0,
  FMT_RGB24 = 1,   // 每像素 3 字节，R G B
  FMT_BGR24 = 2,   // 每像素 3 字节，B G R
  FMT_GRAY8 = 3,   // 每像素 1 字节灰度
  FMT_RGBA32 = 4   // 每像素 4 字节，R G B A
};

inline const char* format_name(PixelFormat f) {
  switch (f) {
    case PixelFormat::FMT_RGB24:  return "RGB24";
    case PixelFormat::FMT_BGR24:  return "BGR24";
    case PixelFormat::FMT_GRAY8:  return "GRAY8";
    case PixelFormat::FMT_RGBA32: return "RGBA32";
    default:                  return "UNKNOWN";
  }
}

inline uint32_t format_bpp(PixelFormat f) {
  switch (f) {
    case PixelFormat::FMT_RGB24:
    case PixelFormat::FMT_BGR24:  return 3;
    case PixelFormat::FMT_GRAY8:  return 1;
    case PixelFormat::FMT_RGBA32: return 4;
    default:                  return 0;
  }
}

// 节点处理返回值
enum class Status : int {
  ST_OK = 0,     // 处理成功，outputs 里已写入本轮产出（可为空帧，表示本轮不产出）
  ST_AGAIN = 1,  // 本轮没有产出（源节点空转 / 节点主动丢弃），下一轮继续
  ST_EOS = 2,    // 流结束：本节点不会再产出，通知下游收尾
  ST_ERROR = -1  // 致命错误：框架停止整条流水线
};

// 一个检测框（像素坐标；原图坐标系，左上角 (x1,y1) → 右下角 (x2,y2)）
struct Box {
  float x1 = 0.f, y1 = 0.f, x2 = 0.f, y2 = 0.f;
  float score = 0.f;
  int cls = -1;            // 类别序号（-1=未知）
  int track_id = -1;       // 跟踪 ID（-1=未跟踪）
  std::string label;       // 类别名（已映射为可读字符串）
};

// 帧的时间与画面元数据。约定：帧一旦发布为 const Frame 就只读，
// 需要修改元数据/像素的插件必须新建 FrameData。
struct FrameMeta {
  uint64_t seq = 0;                  // 源节点产出的递增序号（从 0 开始）
  double ts_ms = 0.0;                // 源节点打点时刻（毫秒，取自 HostApi::now_ms 的单调时钟）
  uint32_t width = 0;                // 画面宽（像素）
  uint32_t height = 0;               // 画面高（像素）
  PixelFormat format = PixelFormat::FMT_UNKNOWN;  // 像素格式
  double proc_ms = 0.0;              // 最近一个处理节点处理该帧的耗时（毫秒）
  std::string stage;                 // 最近一个处理该帧的节点 id（诊断用）
  std::string stream;                // 流名称（摄像头索引/文件路径等，显示用）
  uint32_t src_w = 0;                // 源分辨率（采集端原始宽高）
  uint32_t src_h = 0;
  double src_fps = 0.0;              // 源帧率（标称）
  double det_ms = 0.0;               // 检测耗时（毫秒，EMA）
  double det_fps = 0.0;              // 检测帧率（最近 2 秒窗口）
  double det_age_ms = 0.0;           // 当前框相对画面的滞后（距上次检测完成，毫秒）
  std::string sam3_info;             // SAM3 分割信息（JSON 片段，如实例数/分支/提示文本）
  std::string yoloe_info;            // YOLOE 分割信息（JSON 片段，如实例数/类别列表/提示版本）
};

// 帧的不可变载荷：字节缓冲 + 元数据 + 检测/跟踪结果
struct FrameData {
  FrameMeta meta;
  std::vector<uint8_t> bytes;
  std::vector<Box> boxes;

  size_t payload_size() const { return bytes.size(); }
};

// 帧句柄：共享所有权的只读帧；空帧用 nullptr / 空 shared_ptr 表示
using Frame = std::shared_ptr<const FrameData>;

// 构造一帧（把元数据与字节缓冲共同转移进共享对象）
inline Frame make_frame(FrameMeta meta, std::vector<uint8_t> bytes) {
  auto d = std::make_shared<FrameData>();
  d->meta = std::move(meta);
  d->bytes = std::move(bytes);
  return d;
}

}  // namespace wf
