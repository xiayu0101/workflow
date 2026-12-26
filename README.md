# WF — 可视化节点式视觉工作流（Python + C++ 双后端，Windows / Linux）

一套「节点式流水线 + 网页可视化编排 + 实时画面」项目：同一个网页前端，可分别由 **Python 后端** 或 **C++ 后端** 驱动，
两者使用**同一份前端、同一份 `workflow.json` 流水线配置、同一套节点类型与参数**，可以按需切换。

```
workflow/
├── frontend/                 # 唯一一份前端静态资源（index.html / app.js / style.css），双后端共用
├── python/                   # Python 后端：FastAPI + OpenCV + ONNX Runtime + 多流水线管理
│   ├── run.py  wf/  requirements.txt
│   ├── workflow.json  configs/  logic/  data/  tools/
│   ├── Dockerfile  docker-compose.yml  deploy.sh  deploy.bat
│   └── models/               # 模型不进仓库，见 docs/MODELS.md
├── cpp/                      # C++17 零第三方依赖框架 + 插件 + wfserve 网页后端
│   ├── include/wf/  core/  apps/wfrun  apps/wfserve  plugins/
│   ├── third_party/          # onnxruntime 头文件 + stb 单头文件 + mf 导入库
│   ├── config/  docs/详细设计说明.md
│   ├── CMakeLists.txt  build.bat  build.sh  run_demo.bat  run_demo.sh
│   └── models/               # 模型不进仓库，见 docs/MODELS.md
├── docs/MODELS.md            # 模型 / ONNX Runtime 文件清单与获取方式
├── run_python.bat / .sh      # 一键启动 Python 后端
├── run_cpp.bat / .sh         # 一键启动 C++ 后端（首次自动构建可移植包）
└── .gitignore
```

## 1. 支持矩阵

| 能力 | Python 后端 | C++ 后端 |
| --- | --- | --- |
| Windows 10/11 | ✅（Python 3.11+，已实测） | ✅（MinGW-w64 + CMake，已实测 30fps 实时链路） |
| Linux x86_64 | ✅（`deploy.sh` Docker 一键部署，或源码/venv 直接运行） | ✅ 源码已移植（POSIX socket、V4L2 摄像头、dlopen、stb JPEG），CMake 构建，已交叉编译通过 ELF 验证；运行时请在 Linux 实机按第 3 节验证 |
| 前端 | 浏览器访问 `:8000` | 浏览器访问 `:8001` |
| 推流 | JPEG（MSE H.264 可选） | JPEG（`<img>` 刷新，零外部依赖） |
| 节点 | VideoStreamer / ImageStreamer、ObjectDetector、ObjectTracker（5 种算法）、Sam3Segmenter、YoloESegmenter、FilterNode、FunctionLogic、WebDisplay、ConsoleSink 等 | VideoStreamer、ObjectDetector、ObjectTracker（SORT）、Sam3Segmenter、YoloESegmenter、WebDisplay，加示例节点（synthetic / gray / invert / stats / ppm） |
| 实时画面管理 | ✅ 画面管理栏：自动探测有画面的通道 + 勾选显示（localStorage 记忆） | ✅ 同一前端，能力一致 |

网页能力（双端一致）：
- 编排画布：拖节点、连线、参数面板、多工作流标签、启停/克隆/删除
- 实时画面：多通道网格、HUD（分辨率/帧率/延迟/码流/检测耗时）、全屏放大
- **画面管理**：自动探测哪些通道真的有画面（帧在增长），默认「自动跟随有画面」，也可逐个勾选显示
- SAM3 提示工具栏（文本 / 正/负点 / 框 / 掩码涂抹）、YOLOE 文本类别栏（运行期改提示，`/api/sam3/prompt`、`/api/yoloe/prompt`）
- 模型文件选择器（`/api/models`）、日志面板（`/api/logs`）

## 2. 快速开始（Python 后端，Windows / Linux）

前置：Python 3.11+；模型按 [`docs/MODELS.md`](docs/MODELS.md) 放到 `python/models/`。

**Windows**
```bat
cd python
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run.py --port 8000
:: 浏览器打开 http://127.0.0.1:8000/  （启动后在页面选工作流点 ▶ 启动）
```
或直接双击仓库根目录 `run_python.bat`（自动建 venv / 安装依赖 / 启动）。

**Linux**
```bash
cd python
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run.py --port 8000
# 浏览器打开 http://127.0.0.1:8000/
```
或 Docker 一键部署（含前端，无需本机 Python）：
```bash
cd python
./deploy.sh           # docker compose up -d --build，映射 8000 端口
```
> 摄像头接入容器需取消 `docker-compose.yml` 里 `devices: /dev/video0` 注释；`workflow.json` 中默认激活 `yoloe_demo`。

## 3. 快速开始（C++ 后端，Windows / Linux）

C++ 框架零第三方运行时依赖；ONNX Runtime 由插件在运行时动态加载（见 `docs/MODELS.md`）。

**Windows（MinGW-w64 + CMake）**
```bat
cd cpp
build.bat                  :: CMake 编译 + 生成 dist\ 可移植包（wfrun.exe / wfserve.exe / plugins\*.dll / web\ / config\）
dist\wfserve.exe --port 8001 --autostart
:: 浏览器打开 http://127.0.0.1:8001/
```
或双击根目录 `run_cpp.bat`。

**Linux（GCC/Clang + CMake）**
```bash
cd cpp
./build.sh                 # 等价于 cmake -S . -B build && cmake --build build && cmake --install build --prefix dist
./dist/wfserve --port 8001 --autostart
# 浏览器打开 http://127.0.0.1:8001/
```
Linux 运行前准备：
- 摄像头：`VideoStreamer` 的 `stream=0` → `/dev/video0`（V4L2，要求设备支持 YUYV 输出；也可直接写 `/dev/videoN`）。
- ONNX Runtime：下载 `libonnxruntime.so` 放到 `dist/libs/`（或 `LD_LIBRARY_PATH`），版本与 `third_party/onnxruntime/include` 一致。
- 模型：`cpp/models/`（构建时安装到 `dist/models/`，或用软链接 `ln -s ../models dist/models`）。

`dist/` 目录可整体拷贝到其他同架构机器运行（Linux 上若 glibc 版本较老，可在目标机重新 `build.sh`）。

**C++ 目录结构**

| 路径 | 作用 |
| --- | --- |
| `include/wf/` | ABI 头文件（`Node` / `HostApi` / 参数 / 平台抽象 `platform.h` / 路径工具 `path_util.h`） |
| `core/` | 图调度、插件管理（`LoadLibrary`/`dlopen`）、有界队列、帧总线、JSON、日志 |
| `apps/wfrun/` | 命令行运行器：`wfrun list` / `wfrun run config/demo.json` |
| `apps/wfserve/` | 网页后端：自写 HTTP/1.1 + WebSocket（Winsock / POSIX socket），实现前端全部 API |
| `plugins/source_camera/` | `VideoStreamer`：Windows Media Foundation / Linux V4L2 |
| `plugins/detect_onnx/` | `ObjectDetector`：YOLO ONNX 检测（letterbox + NMS，异步追帧） |
| `plugins/proc_tracker/` | `ObjectTracker`：SORT |
| `plugins/sink_webdisplay/` | `WebDisplay`：画框 + JPEG（Windows GDI+ / Linux stb_image_write）+ Base64 推流 |
| `plugins/sam3_segment/` | `Sam3Segmenter`：SAM3 概念 + 交互分支（CLIP BPE + 多会话 ORT） |
| `plugins/yoloe_segment/` | `YoloESegmenter`：YOLOE 开放词表文本提示分割（MobileCLIP 文本编码 + 16 类槽位） |
| `plugins/source_synthetic` 等 | 5 个零依赖示例插件（演示/自测） |
| `web/`（dist 内） | 构建时由 `../frontend/` 拷贝，C++ 与 Python 共用同一套页面 |
| `docs/详细设计说明.md` | 架构、ABI、每个插件输入输出与算法、测试与性能（含 SAM3 / YOLOE / Linux 移植说明） |

## 4. 前后端与双后端关系

- **前端唯一源**：`frontend/`。Python 运行时直接读取该目录（`wf/web/app.py` 的 `STATIC_DIR`）；C++ 构建安装时复制到 `dist/web/`（开发时也可用 `--web ../frontend`）。
- **配置互通**：同一份 `config/workflow.json`（C++）与 `workflow.json`（Python）结构一致，节点类型/参数同名；前端导出的流水线可在两端运行（C++ 端不支持的多算法自动忽略参数）。
- **API 一致**：`/api/pipelines`、`/api/node_types`、`/api/logs`、`/api/models`、`/api/sam3/prompt`、`/api/yoloe/prompt`、`/ws/frames/{channel}`，详见 `cpp/docs/详细设计说明.md` 第 13 章。
- **不能同时占用摄像头**：同一摄像头只能被一个进程打开；切换后端前先停止另一端的流水线。
- **C++ 与 Python 差异**：C++ 仅 SORT 跟踪、仅 JPEG 推流（无 MSE H.264）、固定单配置文件 `config/workflow.json`、无 ImageStreamer/FilterNode/FunctionLogic。

## 5. 实时画面管理（前端特性）

实时画面顶部「画面管理」栏：
- 每 2 秒采样各 `WebDisplay` 节点帧计数 + 卡片实际收帧情况，自动判定通道状态：**有画面**（绿）/ **无画面**（黄，流水线在跑但不出帧）/ **已停止**（灰）。
- 默认开启「自动跟随有画面」：只显示有画面的通道，启动自动出现、停止自动隐藏。
- 可逐个勾选要显示的通道、点「全部显示」/「恢复默认」；选择保存在浏览器 `localStorage`（`wf-live-pref`）。

## 6. 运行期提示（SAM3 / YOLOE）

```bash
# YOLOE：运行中切换类别（最多 16 个英文类别）
curl -X POST http://127.0.0.1:8001/api/yoloe/prompt -H "Content-Type: application/json" \
  -d '{"pipeline_id":"yoloe_demo","node_id":"yoloe","labels":["person","bed","chair"]}'
# SAM3：文本 / 点 / 框 / 掩码（结构见详细设计说明第 14 章）
```
前端卡片底部工具栏会直接调用这两个接口，无需重启流水线。

## 7. 测试与已知环境问题

- Python 实时链路：HUD 分格防跳动、相机→显示延迟统计、H.264/MSE 追帧与花屏修复（详见 `python/README.md`）。
- C++ 实时链路（Windows + USB 摄像头 + YOLOE）：约 30fps，采集→浏览器显示延迟 ~3–6ms，YOLOE 推理 ~90–200ms 异步追帧。
- 本机 GPU 环境（CUDA 12.8 缺 cuDNN 9 / CUDA 13，DirectML q4f16 初始化失败）不满足，双端默认 CPU 推理；有可用 CUDA EP 时会自动启用（插件检测 `OrtSessionOptionsAppendExecutionProvider_CUDA` 导出符号）。
- Linux 版 C++ 已通过 `x86_64-linux-gnu` 交叉编译（核心 / 全部 11 个插件 / wfrun / wfserve 均生成 ELF），实机运行请反馈问题。

## 8. 仓库

- 远端：<https://github.com/xiayu0101/workflow>
- 模型与二进制不入库；模型获取见 [`docs/MODELS.md`](docs/MODELS.md)。
- 示例视频仅保留默认演示用的 `python/data/demo.mp4`（约 228 KB）；`vtest.avi`、`face_test.mp4` 等测试素材未入库，运行 `python/examples/quickstart.py` 前请自备视频放到 `python/data/`。
