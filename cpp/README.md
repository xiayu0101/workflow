# workflow_cpp —— C++ 数据流流水线框架 + 插件

零第三方依赖的 C++17 数据流框架：节点以动态库（插件）形式加载，节点间以有界队列传递不可变帧，
整包 `dist/` 可拷贝到其他同架构 Windows 机器直接运行。

## 快速开始

```bat
build.bat                       :: 编译 + 生成可移植包 dist\
cd dist
wfrun.exe list                  :: 查看插件与节点参数
wfrun.exe run config\demo.json  :: 合成图 → 灰度 → 阈值 → 统计
wfrun.exe run config\record.json:: 运动方块 → 反相 → 统计 + PPM 落盘到 output\
```

也可直接运行包内 `dist\run_demo.bat`。

## 目录

- `include/wf/`：ABI 头文件（框架与插件共用，插件只依赖这里）
- `core/`：框架核心（图调度、插件管理、有界队列、JSON、日志）
- `apps/wfrun/`：命令行运行器
- `plugins/`：5 个示例插件（`source.synthetic`、`proc.gray`、`proc.invert`、`sink.stats`、`sink.ppm`）
- `config/`：示例流水线配置
- `docs/详细设计说明.md`：**详细设计文档（架构、ABI、每个插件的输入输出与算法、配置、测试）**
- `apps/wfserve/`：C++ 网页后端（HTTP + WebSocket，对接现有前端页面）
- `plugins/{source_camera,detect_onnx,proc_tracker,sink_webdisplay}/`：网页流水线四件套（与 Python 版同名节点）
- `plugins/sam3_segment/`：SAM3 概念+交互分割节点（`Sam3Segmenter`，需 `models/sam3/` 约 1.2GB 模型）
- `plugins/yoloe_segment/`：YOLOE 开放词表文本提示分割节点（`YoloESegmenter`，需 `models/yoloe/` 约 300MB 模型）
- `web/`：前端静态资源（与 Python 版同步，含 SAM3 与 YOLOE 提示工具栏）；`config/{workflow.json,node_types.json}`：前端流水线配置与节点描述
- `dist/`：构建产物（可移植运行包）

## 文档入口

详细设计说明见 [`docs/详细设计说明.md`](docs/详细设计说明.md)。

## 作为网页前端后端运行（wfserve）

```bat
dist\wfserve.exe --port 8001 --autostart   :: 打开 http://127.0.0.1:8001/ 即可看到实时画面
```

支持前端全部常用操作：编排画布、参数面板、模型选择器、启停流水线、实时画面（JPEG + HUD）、画面管理（自动探测有画面的通道并勾选显示，偏好存浏览器 localStorage）、日志。

| 节点（插件） | 作用 | 实现要点 |
| --- | --- | --- |
| `VideoStreamer` | USB 摄像头采集 640×480 | Windows Media Foundation SourceReader → RGB32 → BGR24 |
| `ObjectDetector` | YOLO11n ONNX 检测 | 运行时 `LoadLibrary` onnxruntime.dll（`libs/`），letterbox + NMS；`async_mode` 后台线程追最新帧 |
| `ObjectTracker` | SORT 跟踪 | 恒速预测 + IoU 贪心匹配 + 轨迹生命周期（`max_age`/`min_hits`/`iou_threshold`） |
| `WebDisplay` | 网页实时画面 | GDI+ 画框 + JPEG 编码 + Base64，经 FrameHub → WebSocket 推送（`/ws/frames/<channel>`） |
| `Sam3Segmenter` | SAM3 文本/点/框/掩码分割 | 动态加载 ONNX Runtime：主三分支（图像+CLIP 文本+几何）与 tracker 交互分支；`POST /api/sam3/prompt` 运行期改提示；`async_mode` 后台线程追最新帧 |
| `YoloESegmenter` | YOLOE 开放词表文本提示检测+分割 | 动态加载 ONNX Runtime：`yoloe-11s-seg.onnx`（固定 16 类槽位）+ MobileCLIP 文本编码器（`text_embeds [N,512]`），CLIP BPE 分词；`POST /api/yoloe/prompt` 运行期改类别列表；`async_mode` 后台线程追最新帧 |

`config/workflow.json` 内置三条流水线：`pc4911170`（摄像头 → YOLO11n → SORT → 推流）、`sam3_demo`（摄像头 → SAM3 → 网页显示，支持文本/正负点/框/掩码涂抹）、`yoloe_demo`（摄像头 → YOLOE → 网页显示，可输入任意英文类别名如 `person,bed,chair` 实时分割）。当前默认激活 `yoloe_demo`，可在页面左侧切换。

与 Python 后端的差异：仅 JPEG 推流（无 H.264/MSE）、仅 SORT 算法（DeepSORT/BoT-SORT 参数忽略）、配置文件固定 `config/workflow.json`。
详细设计见 [`docs/详细设计说明.md`](docs/详细设计说明.md) 第 13 章（wfserve）、第 14 章（SAM3 双分支与双端一致性）与第 15 章（YOLOE 开放词表分割）。
