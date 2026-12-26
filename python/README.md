# WF — 极简 Node 式视觉工作流框架

用 Python 实现的轻量 CPipe 替代框架：**节点式流水线 + 网页可视化编排 + 推理结果网页实时可视化**。
核心代码约 700 行，无前端构建步骤，无重型依赖，开箱即用。

参考了 [VideoPipe](https://github.com/sherlockchou86/VideoPipe) 的 Node/Pipeline 架构、CPipe 的 `@logic` 装饰器与 Web 控制台思路、Node-RED 的可视化编排交互。

---

## 一、快速开始

```bash
cd /home/yu/project/workflow
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run.py
```

依赖装在项目内 `.venv`，不污染全局环境。若 PyPI 下载慢，可在 `pip install` 后加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。

浏览器打开 **http://127.0.0.1:8000/**。

页面已预置一条示例工作流（`workflow.json`）：`视频拉流 → 颜色检测 → 网页显示`。
点击右上角 **▶ 启动**，页面会自动切到「实时画面」大屏显示带检测框的画面；点「停止」结束（点「编排」标签可回到画布）。

> `data/demo.mp4` 是自带的演示视频（红球 + 绿块）。换成你自己的视频：
> 点画布上的 `s1` 节点 → 右侧把 `stream` 改成视频路径或 RTSP 地址 → 应用参数 → 重启。

### Docker 一键部署（换电脑 / 新机器推荐）

把**整个项目目录**拷到新电脑，装好 Docker，然后执行一条命令：

```bash
# Linux / macOS
./deploy.sh

# Windows：双击 deploy.bat，或在项目目录执行
docker compose up -d --build
```

`deploy.sh` / `deploy.bat` 会检查 Docker 与 Compose v2、在缺少 `workflow.json` 时从
`workflow.example.json` 生成默认配置，然后构建镜像并后台启动。完成后打开
**http://localhost:8000/**，点右上角「▶ 启动」即可看到画面。

| 常用命令 | 作用 |
|---|---|
| `docker compose logs -f` | 查看实时日志 |
| `docker compose down` | 停止并移除容器 |
| `docker compose up -d --build` | 代码更新后重建并启动 |
| `WF_PORT=9000 ./deploy.sh` | 改用 9000 端口（Windows 先 `set WF_PORT=9000`） |
| `PIP_INDEX_URL=https://pypi.org/simple docker compose build` | 换 pip 源 |

部署细节：

- 镜像基于 `python:3.13-slim`，只装 `requirements.txt`；`opencv-python-headless` 的 wheel
  自带 FFmpeg/libpng/OpenBLAS，无需 apt 安装额外系统库，构建快、体积小。
- 容器内以 `--host 0.0.0.0` 启动（默认端口映射 `8000:8000`），自带健康检查与
  `restart: unless-stopped`。
- `./workflow.json` 挂载进容器：页面上保存的编排结果落在**宿主机**，容器重建或升级不丢失。
- 演示视频 `data/demo.mp4` 已打包进镜像。换成自己的视频：在项目根建 `data/` 放入视频文件，
  取消 `docker-compose.yml` 里 `- ./data:/app/data` 的注释，再 `docker compose up -d`；
  自定义 `@logic` 函数同理挂载 `logic/`。目标检测模型放 `models/`（compose 已挂载，见第五节）。
- 可调环境变量：`WF_PORT`、`WF_CONFIG`（默认 `workflow.json`）、`WF_CONFIG_DIR`（默认 `/app`）、
  `WF_CV_THREADS`（默认 1）、`WF_CAPTURE_IDLE_TTL`（默认 10 秒）、`PIP_INDEX_URL`。

### 多份配置方案（选择另外的 json）

`workflow.json` 只是**默认**配置，可以准备多份、随时切换：

- **页面切换**：顶部下拉框列出所有可选 json，选中即切换（会先停掉运行中的流水线）；
  `⊕` 新建一份空配置并自动切过去，`✎` 给**当前方案**改名（自动补 `.json`，可写 `configs/新名.json` 移动进 configs），
  `⊖` 删除当前方案（删完自动切到另一份，一份不剩时重建默认 `workflow.json`）。
  搜索范围为项目根及其一层子目录，`configs/` 下的 json 也会列出。
- **启动指定**：`.venv/bin/python run.py --config configs/方案A.json`，或
  `WF_CONFIG=configs/方案A.json .venv/bin/python run.py`；Docker 用
  `WF_CONFIG=configs/方案A.json docker compose up -d`。
- **配置目录**：`WF_CONFIG_DIR` 指定下拉框搜索目录（默认当前工作目录，容器内 `/app`）。
  Docker 已把 `./configs` 挂到 `/app/configs`，页面新建的配置会写进这里，宿主机上持久保存。
- 切换后「保存」写入的是**当前选中的那份 json**，各方案互不干扰；文件名只允许 `*.json`
  且禁止路径穿越。
- **改名的三种办法**：① 页面点 `✎` 输入新名（推荐，运行中流水线会先停下，读写目标同步切过去）；
  ② 直接在磁盘上改文件名，刷新页面后下拉框就会出现新名——若改的是当前方案，需重启时用
  `--config 新名.json` 指定，否则服务仍按旧路径写；③ 启动前用 `--config` / `WF_CONFIG` 指定任意名字。
- **删除**：页面点 `⊖` 确认即可，或直接删掉磁盘上的 json 再刷新页面。删除当前方案时服务会
  先停掉运行中的流水线，并自动切到另一份可用配置；若一份不剩则重建空的 `workflow.json`。
- Docker 注意：`workflow.json` 被 compose 单文件挂载用于持久化，**不允许**在页面里改名或删除它；
  给 `configs/` 下的方案改名/删除则没有限制。

---

## 二、网页编排怎么用

| 操作 | 说明 |
|---|---|
| 拖节点 | 从左侧「节点库」拖节点到画布 |
| 连线 | 从节点**右侧圆点**拖到另一节点**左侧圆点**（输入 → 输出方向） |
| 删除连线 | 点击两点之间的连线（悬停变红）即可删除 |
| 移动 | 拖动节点标题栏 |
| 配置 | 单击节点，右侧自动根据节点类型生成参数表单，点「应用参数」；运行中的流水线会自动重启生效 |
| 帧率 | `VideoStreamer` 的「播放帧率」控制读取本地文件的速度（0=按源文件帧率）；`WebDisplay` 勾「画面显示帧率」叠加 FPS 文字，卡片信息栏也会显示数值 |
| 目标检测 | 拖入 `ObjectDetector`，右侧选模型路径/类别/置信度，检出框串到 `WebDisplay` 显示；模型放 `models/`（详见第五节） |
| 删除 | 点节点右上角的 × |
| 保存 | 「保存」把全部工作流写入当前选中的 json，下次打开自动恢复 |
| 切换配置 | 顶部下拉框选另一份 json（先停掉运行中的流水线）；`⊕` 新建；`✎` 给当前 json 改名；`⊖` 删除当前 json |
| 实时画面 | 中间主区顶部切「**实时画面**」标签即可大屏看画面（运行中各条工作流的 `WebDisplay` 通道同时显示在同一网格，通道名 = 工作流ID::节点名；当前激活工作流的画面排在最前并带蓝框，切换标签自动重排）。**点「▶ 启动」会自动切到实时画面**，再点「编排」标签回到画布改参数；左「☰ 节点库」按钮可折叠节点库给画面腾地方。右侧参数面板与中间竖条可拖动调宽（260–900px，自动记忆） |
| 看大画面 | **单击任意一路画面**放大到全屏；点工具栏 `⛶ 全屏` 或放大视图里的 `▦` 看全部通道的大网格；`✕` / 点空白处 / `Esc` 退出。放大后帧持续实时刷新，全屏网格同样可滚动 |
| 画面管理 | 实时画面顶部「**画面管理**」栏自动探测每条通道是否真的有画面（后端 `WebDisplay` 帧计数在涨，或本页 3 秒内真的收到帧）：有画面 / 无画面 / 已停止 用不同圆点区分，并汇总「探测到 N 路有画面 · 正在显示 M 路」。默认开「**自动跟随有画面**」：只显示有画面的通道，通道起停自动出现/收起；也可逐个勾选要显示的通道、点「全部显示」或「恢复默认」（恢复自动并清除手动勾选）。勾选结果存浏览器 `localStorage`（`wf-live-pref`），刷新后保留；工具栏可点「▾ 画面管理」折叠 |
| 日志 | 主区底部常驻黑色日志条（不再挤在右侧窄栏里）：新日志自动跟随到底部；**向上滚动或按下拖动选字时自动暂停跟随**，新日志只追加在末尾，不会把你选中的文本冲掉或把视图拉回底部；滚回底部、点「跟随最新」或点一下空白处即恢复跟随。「复制」复制当前显示的全部日志，「清屏」只清本地显示、不影响服务端日志；日志条上沿可拖动调高、双击折叠 |

**多工作流并行**：画布顶部是工作流标签栏。

- `＋` 新建一条空工作流；`⧉` 复制当前工作流（配置独立，可改成不同视频源/算法并行跑）
- 点标签切换画布；双击标签名可重命名；标签上的 `▶/■` 可**独立启停该条**，绿点表示运行中
- 顶部「▶ 启动 / ■ 停止」作用于当前标签；中间「实时画面」标签同时显示所有已订阅通道
- 每条工作流拥有独立的节点、连线、参数和运行线程；`WebDisplay` 通道自动加流水线 ID 前缀（`工作流ID::节点名`），前端还会校验帧里的 `channel` 字段，互不串台
- 读同一个视频源时全程只有 **1 个解码器**（实测多路独立 `VideoCapture` 会触发 `Could not open codec mpeg4` / `get_buffer failed` 甚至拖垮进程），但**各工作流互不干扰**：解码线程按源帧率写环形帧缓冲（`WF_FRAME_BUFFER`，默认 30 帧），每个消费者有独立游标和播放帧率，启停一路不影响其他路，重启的那路会重播最近一段而不是与别的路锁成同一帧。**摄像头/RTSP 等实时源**消费者永远只取缓冲里最新一帧（消费端瞬慢不会把「采集→显示」的排队延迟越积越大，最多滞后 1 个采集周期），文件源仍按序逐帧播放；打开设备时尽力设置 `CAP_PROP_BUFFERSIZE=1` 减少驱动缓冲
- `VideoStreamer` 的 **播放帧率**：填 `0` = 按源文件帧率播放（自动读 `CAP_PROP_FPS`），填数值则覆盖（低于源帧率抽帧、高于源帧率受解码上限约束）；`WebDisplay` 勾选 **画面显示帧率** 会在画面左上角叠加 `FPS: xx.x`，帧消息同时带 `fps` 字段显示在卡片信息栏。改参数后点「应用参数」即自动重启生效

**接入 USB 摄像头**：`VideoStreamer` 的「视频源」直接填摄像头编号即可（`0` = `/dev/video0`，`1` = `/dev/video1`，也可填 `/dev/video0`），本机已实测 USB 相机 30fps 640×480 实时出画面。可先用 `ls /dev/video*` 确认设备；也可像视频文件一样串 `ObjectDetector` / `ObjectTracker` 做实时检测与跟踪。Docker 部署时需在 `docker-compose.yml` 取消 `devices: - "/dev/video0:/dev/video0"` 的注释把设备透传进容器。

**节点库**（8 种，算法类仅保留目标检测与目标跟踪）：

- 输入：`VideoStreamer`（视频/摄像头/RTSP）、`ImageStreamer`（单图）
- 算法：**`ObjectDetector`（目标检测）**、**`ObjectTracker`（目标跟踪）**、**`Sam3Segmenter`（SAM3 概念/交互分割）**、**`YoloESegmenter`（YOLOE 开放词表文本提示分割）**
- 逻辑：`FilterNode`（目标过滤）、`FunctionLogic`（自定义函数）
- 输出：`WebDisplay`（网页实时画面，显示方式可选 `jpeg` / `h264`）、`ConsoleSink`（终端打印）

`ObjectDetector` 参数（选中节点在右侧改）：**模型路径**（点右侧「选择…」从本地目录挑选，支持 `.onnx` / `.mnn` / `.pt` / `.engine` / `.pth`，格式由扩展名自动判定，无需再选格式）、
**类别**（逗号分隔，留空按 COCO 80 类）、**置信度**、**NMS IoU**、**输入尺寸**、
**异步检测(不阻塞画面)**（默认开，画面保持源帧率）。
检出的框写入 `frame.boxes`，可直接串 `FilterNode` 过滤再送 `WebDisplay` 显示。详见第五节。

---

## 三、纯代码用法（不经过网页）

```python
from wf import Pipeline
from wf.nodes import VideoStreamer, ObjectDetector, ObjectTracker, WebDisplay

p = Pipeline()
p.add(VideoStreamer("s1", stream="data/vtest.avi", loop=True))
p.add(ObjectDetector("detect", model="models/yolo26n.onnx"))
p.add(ObjectTracker("track", algorithm="bytetrack"))
p.add(WebDisplay("live"))
p.connect("s1", "detect").connect("detect", "track").connect("track", "live")
p.start()          # 非阻塞，各节点跑在独立线程
```

完整示例见 `examples/quickstart.py`（Windows 用 `.venv\Scripts\python.exe examples/quickstart.py` 运行）。

---

## 四、自定义逻辑节点（@logic）

写一个函数即可变成节点，每帧调用一次：

```python
from wf.nodes import logic

@logic
def count_person(frame):
    frame.meta["count"] = len(frame.boxes)
    frame.boxes = [b for b in frame.boxes if b.conf > 0.5]
    return frame
```

- 方式一：代码里 `p.add(count_person("node1"))`
- 方式二：把函数写进 `logic/*.py`，`run.py` 启动时自动加载；在网页上可用 `FunctionLogic` 节点引用

函数收到 `Frame`，返回 `Frame`（或 `None` 表示阻断该帧）。
`Frame` 主要字段：`image`(BGR ndarray)、`boxes`(Box 列表)、`meta`(字典)、`stream_name`。
`Box` 字段：`label`、`conf`、`x1/y1/x2/y2`、`extra`，方法 `to_dict()`、`coord`。

---

## 五、目标检测节点（ObjectDetector）

内置 `ObjectDetector`，检出的框写入 `frame.boxes`，可直接串 `FilterNode` 过滤、送 `WebDisplay` 显示。

**从本地文件夹选模型**：选中 `ObjectDetector` 后，点「模型路径」右侧的「**选择…**」（或直接点该输入框），打开本地目录选择器（后端 `GET /api/models?dir=...`，只读列目录、**不上传文件**，100MB 级模型无需拷贝）。默认定位到 `models/`，全程点击操作、无需输入路径：点文件夹进入、点顶部快捷入口（项目 `models/`、项目根目录、用户目录、桌面、下载、各盘符）、点路径面包屑逐级跳转、点「↑ 上级」；点击 `.onnx` / `.mnn` / `.pt` / `.engine` / `.pth` / `.xml` 文件即自动填入路径（相对项目根优先，其他盘符填绝对路径）。输入框为只读展示，不支持手填。

**模型格式不再是参数，也不需要选**：点选模型文件后，扩展名即唯一决定运行时（改完点「应用参数」保存，运行中的流水线会自动重启生效）。
运行时（cv2.dnn / onnxruntime / MNN / ultralytics / TensorRT / rfdetr）由扩展名自动决定，仅作为内部实现细节。

**格式判定顺序**（`wf/nodes/detectors.py` 的 `setup()`）：
1. 取「模型路径」的小写扩展名；若路径没有扩展名但正好是 `nano` / `small` / `base` / `large`（RF-DETR 型号名），按 `.pth` 处理。
2. 按扩展名映射运行时：`.onnx→cv2.dnn`（加载失败回退 `onnxruntime`）、`.mnn→MNN.Interpreter`、`.pt→ultralytics`、`.engine→TensorRT`、`.pth→rfdetr`、`.xml→Haar 级联`（仅内部兼容）。
3. 若扩展名不在上表（含模型路径留空），回退内置 Haar 人脸级联并打 `[WARN]`，确保链路不中断。
4. 若显式选择了格式且与扩展名不符，以**实际文件扩展名**为准并打 `[WARN]`；依赖缺失或加载失败时同样降级 Haar 并打 `[WARN]`。

| 格式 | 自动使用的运行时 | 依赖 | 用法 |
|---|---|---|---|
| `.onnx` | `cv2.dnn`，遇不支持算子回退 `onnxruntime` | 优先 `cv2.dnn`（零新增依赖）；遇不支持算子自动回退 `onnxruntime`（可选装） | 放到 `models/`，如 `models/yolo26n.onnx`（已自带）。统一 letterbox 预处理与坐标还原，兼容三类输出：YOLOv5/v8/11/26 原始 `(N,4+nc)` 或 `(4+nc,N)`、YOLO26/RT-DETR 无 NMS 最终检测 `(N,6)`（x1,y1,x2,y2,score,class）、DETR 双张量 `pred_logits + pred_boxes`（归一化 cxcywh，自动识别 91 槽位 COCO 原始类别 ID）；**输入尺寸需与导出尺寸一致**（如 640，填错会触发 Reshape 报错；YOLO11/26 带注意力层的模型不能随意改 imgsz） |
| `.mnn` | `MNN.Interpreter` | 可选，`pip install MNN`（5.8 MB，自带 ONNX→MNN 转换器） | 阿里 MNN 移动端/CPU 轻量推理，如 `models/yolo26n.mnn`（已自带，实测与 ONNX 输出完全一致且快约 5 倍）。走 `MNN.Interpreter` + host Tensor `copyFrom`（MNN 3.x 的 `fromNumpy` 在部分平台写入无效，已规避），与 ONNX 共用同一套输出解析 |
| `.pt` | `ultralytics` | 可选，`pip install ultralytics` | 直接加载 Ultralytics 全系列 `.pt` / `.onnx`：**YOLOv8/YOLO11/YOLO26（如 `yolo26n.pt`）、RT-DETR（如 `rtdetr-l.pt`）**、自训练 `best.pt`；用库自带类别名与后处理，参数 `conf/iou/imgsz` 透传 |
| `.engine` | `TensorRT`（经 Ultralytics 加载） | 需与 CUDA 匹配的 TensorRT 运行时（Linux：`pip install tensorrt`；Windows：NVIDIA TensorRT ZIP 的 `python/` wheel + `lib` 加 PATH） | TensorRT 序列化引擎，由 Ultralytics 加载（自带前后处理与类别名）；**`.engine` 与导出时的 GPU / CUDA / TensorRT 版本绑定，不能跨机器直接复用**，需在本机由 `.pt` 导出 |
| `.pth` / 型号名 | `rfdetr` | 可选，`pip install rfdetr` | Roboflow RF-DETR：`nano`/`small`/`base`/`large`（「模型路径」填型号名；首次自动下载 COCO 权重）或填 `.pth` 权重路径；自动把 `imgsz` 对齐到 56 的倍数，读取检测框自带类别名 |

导出 ONNX 与转换 MNN / 生成 TensorRT engine（在有 ultralytics 的机器上）：

```python
from ultralytics import YOLO
m = YOLO("models/yolo26n.pt")
m.export(format="onnx", opset=12, imgsz=640)        # opset 12 对 MNNConvert 兼容性最好
m.export(format="engine", imgsz=640, device=0)      # 需本机装好 TensorRT
```
```bash
# MNN 自带转换器（pip install MNN 后）
python -m MNN.tools.mnnconvert -f ONNX --modelFile models/yolo26n.onnx --MNNModel models/yolo26n.mnn --bizCode MNN
```
> 注意：MNNConvert 3.6.2 对 Ultralytics 默认导出的 opset 22 ONNX（Resize 空输入）转换结果数值异常，务必用 `opset=12` 导出再转；本项目的 `models/yolo26n.mnn` 即按此流程生成并已验证。

- **自定义类别**：按模型输出顺序填「类别」逗号分隔（如 VisDrone 的 `pedestrian,people,bicycle,car,van,truck,tricycle,awning-tricycle,bus,motor`），留空按 COCO 80 类。
- **自动降级**：模型文件不存在、MNN / ultralytics / rfdetr / TensorRT 未安装、模型加载失败时，节点降级为 Haar 并写 `[WARN]` 日志，链路不中断；`[INFO]` 日志会显示实际加载的模型与类别数。
- **异步检测（默认开启）**：参数「异步检测(不阻塞画面)」默认 `true`。主链路直接透传帧，按摄像头/视频源原始帧率输出（如 30fps）；YOLO 推理在后台线程只检最新一帧，检出结果缓存后叠加到后续帧，检测框更新频率约为检测本身的帧率（CPU 上 ~8fps），但**画面流畅度不再被拖慢**。CPU 上逐帧同步推理约 7~8fps，异步后实测 USB 摄像头稳定 29.7fps 且检测框正常显示。需要逐帧精确同步检测时把该开关关掉即可。
- 演示视频 `data/demo.mp4` 是红球绿块，真实检测器不会出框；换成实际视频或摄像头才能看到检测框。当前「USB 摄像头」工作流已接入 `yolo11n.onnx`（COCO 80 类；后台检测约 8fps，画面保持 30fps）。
- **YOLO26 / RT-DETR / RF-DETR 接入建议**（`models/` 已随项目放入多份实测权重，选对应文件即可，格式由扩展名自动识别，表内「格式」仅供参考）：
  | 模型 | 文件 | 格式 | imgsz |
  |---|---|---|---|
  | YOLO26n | `models/yolo26n.pt` | `pt` | 640 |
  | YOLO26n | `models/yolo26n.onnx` | `onnx` | 640 |
  | YOLO26n | `models/yolo26n.mnn` | `mnn` | 640 |
  | YOLO11n | `models/yolo11n.onnx` | `onnx` | 640 |
  | RT-DETR R18 | `models/rtdetr-r18.onnx` | `onnx`（需 onnxruntime 回退） | 640 |
  | RF-DETR nano | `models/rf-detr-nano.onnx` | `onnx`（需 onnxruntime 回退） | 384 |
  以上在 `data/vtest.avi` 上实测均检出 person / car / truck，单帧 0.025~0.17s（CPU）；其中 `yolo26n.mnn` 与 `yolo26n.onnx` 检出框完全一致，单帧 0.025s vs 0.140s。`.engine` 需本机装好 TensorRT 后按上述命令导出（引擎与 GPU 绑定，故未随项目附带）。若要加载 RF-DETR 官方 `.pth` 权重，装 `rfdetr` 后选 `.pth` 权重（或配置里直接写型号名 `nano`/`base`/`large`，无扩展名时也会按 `.pth` 识别）；首次自动从 Roboflow 下载 349MB 权重（国内较慢，建议改用上表 ONNX）。YOLO26 也可导出 ONNX：`nms=None` 原始检测头与 `nms=False` 的 `(1,1000,6)` 最终检测张量均可解析。
- **国内下载模型权重**：GitHub 与 Roboflow 直连常只有 10~20 KB/s，可用镜像 `https://hf-mirror.com`（如 `PierreMarieCurie/rf-detr-onnx`、`onnx-community/rtdetr_r18vd`），实测 1.7~2.7 MB/s。
- Docker：compose 已把 `./models` 挂到 `/app/models`，宿主机放模型即可；`.dockerignore` 排除 `models/`，镜像不会被大模型撑大。

### 5.1 网页显示的两种方式（`WebDisplay` 的「显示方式」参数）

网页显示只有 `WebDisplay` 一个节点，右侧「显示方式」`mode` 二选一，**切换后参数面板只显示该方式对应的参数**，画布节点标题也会标出 `JPEG` / `H.264`。旧配置里的独立 `WebDisplayH264` 节点会自动迁移到 `WebDisplay(mode=h264)`。

- **`jpeg`**（默认）：每帧发一张 base64 JPEG，端到端 ~40ms；640×480@25fps 实测约 8.6 Mbps。专属参数：`JPEG质量`(80)、`画面显示帧率`(关)。
- **`h264`**（低带宽）：PyAV（自带 FFmpeg，无需外部 `ffmpeg`）以 `libx264 ultrafast + zerolatency`（无 B 帧，首帧即 IDR）编码**逐帧分片 MP4（fMP4）**——首包 `ftyp+moov`（含 avcC 初始化段），之后每帧一个 `moof+mdat`，零缓冲、每帧立即可 `appendBuffer`；同通道另发一条轻量 JSON 元数据（`boxes`/`fps`/`stream`/`ts`），前端用 MSE `SourceBuffer` 喂 `<video>` 硬解。专属参数：`编码帧率`(0=按源，仅首帧锁定)、`画质 CRF`(26，越小越清晰)、`关键帧间隔`(25)、`优先GPU编码(NVENC,延迟略高)`(默认关)。
  - 实测（USB 摄像头 640×480 25fps + 检测 + 跟踪）：**0.56~0.89 Mbps、25fps、0 报错**，带宽约为 JPEG 的 1/10；端到端比 JPEG 多约 20~60ms（主要来自浏览器硬解缓冲）。`hw=true` 走 GTX 1650 的 `h264_nvenc` 可省 CPU，但有约 2 帧编码缓冲延迟，故默认关闭。
  - **注意**：Annex-B 裸 H.264 不能直接喂 `video/mp4` 的 SourceBuffer（缺初始化段与长度前缀，会黑屏），必须用 fMP4；中途加入/重连时服务端会先补发初始化段。

两种方式共用 `最大宽度`(960)、`推流间隔`(0)、`通道名`，以及 `流水线ID::节点名` 通道与前端卡片；放大视图、断线重连、通道校验均复用同一套逻辑。运行中在画布上改显示方式或参数后点「应用参数」，会自动重启该流水线使新配置生效；只拖动节点坐标不会重启。

**画面内的流参数浮层**：预览卡片右下角、单路放大视图右下角、全屏网格每格左上角显示两行流参数（由 `WebDisplay` 的 JSON 元数据 + 浏览器侧采样共同驱动），例如：

```
分辨率 640×480 · 推流 24.5 FPS（源 25.0） · 显示 24.6 FPS · 丢帧 0% · 0.6 Mbps
延迟 38 ms（编码 1.0 ms · 缓冲 35 ms） · 检测 150 ms · 检测 6.5 FPS · 框龄 45 ms
```

| 指标 | 字段 | 含义 |
|---|---|---|
| 分辨率 | `src_width×src_height` → `width×height` | 源分辨率由 `VideoStreamer` 打开流时读 `CAP_PROP_FRAME_WIDTH/HEIGHT` 写入 `Frame.meta`；输出分辨率为编码尺寸（受「缩放宽度」「最大宽度」影响）。两者相同时只显示一个 |
| 源帧率 | `src_fps` | `VideoStreamer` 读到的源帧率（`CAP_PROP_FPS`），不是实时采集速度 |
| 推流帧率 | `fps` | 实际到达 `WebDisplay` 的帧率（受解码、`播放帧率`、`推流间隔` 影响） |
| 显示帧率 | 浏览器侧采样 | H.264 取 `getVideoPlaybackQuality().totalVideoFrames` 增量（实际解码帧率）；JPEG 取 `img.onload` 频率 |
| 丢帧 | 浏览器侧 `getVideoPlaybackQuality()` 增量 | H.264 最近约 1 秒窗口内的丢帧比例（`droppedVideoFrames` 增量 / `totalVideoFrames` 增量，0% 表示全帧呈现）。用比例而非累计值：切换视图/后台标签时视频元素不可见，浏览器会把帧全记为 dropped，累计数会虚高且只增不减；不可见时段不采样、切回后重新取基线 |
| 码流 | `kbps` | 最近约 2 秒的输出平均码率，按线上实际字节计（JPEG 含 base64 约 4/3 膨胀；H.264 为 fMP4 分片大小），HUD 统一以 `Mbps` 两位小数显示（避免 kbps/Mbps 切换时宽度跳变） |
| 延迟 | 前端按 `相机输出→显示` 估算 | 起点 `Frame.timestamp` 是 `VideoStreamer` **读到相机帧的瞬间**（早于缩放、帧率节流、检测/跟踪/编码排队），终点是浏览器即将呈现该帧的时刻：JPEG 在 `img.onload` + `requestAnimationFrame` 时统计；H.264 按 `当前时间 − ts` 再加上 MSE 未播放缓冲（`buffered.end − video.currentTime`）。括号内拆分：`编码` = `enc_ms`（`WebDisplay` 编码耗时）、`缓冲` = 上述 MSE 排队时长。实测 640×480@25fps：处理器侧 采集→发出仅 ~1.6ms、编码 ~1ms，其余为浏览器侧 1 帧左右的 MSE 缓冲。同机时钟一致；不含摄像头传感器/驱动内部缓冲与显示器扫描；检测框滞后见「框龄」 |
| 检测耗时、检测帧率 | `det_ms`、`det_fps` | `ObjectDetector` 写入 `Frame.meta`：单次推理耗时（指数平滑）、最近 2 秒检测帧率（异步模式为后台检测线程频率，同步模式为逐帧推理频率） |
| 框龄 | `det_age_ms` | 当前帧所叠加检测框的生成时刻距今（异步模式即检测结果滞后；同步模式恒为 0，不显示）。元数据另带 `proc_ms`（采集→编码完成总耗时，含排队） |

H.264 播放器带**直播边缘追帧**（`catchUpLive`）：播放头落后已缓冲末尾超过 `0.12s`（约 3 帧）即跳到末尾前 1 帧处，切回「实时画面」视图或窗口重新可见时强制压到 `0.06s` 内，避免启动缓冲/后台标签/瞬时卡顿造成 200ms~1s 的固定迟滞；实测 640×480@25fps 稳态延迟 36~39ms（缓冲 34~37ms）、丢帧 0%、显示 24.7fps，JPEG 约 8~16ms（H.264 多了编码与浏览器硬解缓冲，但码流约为 JPEG 的 1/10）。

H.264 时间戳按**真实采集时刻**打点（编码器 `time_base=1/90000`，`pts = (采集时刻 − 首帧) × 90000`），而不是按固定 fps 逐帧 `+1`：USB 相机实际常为 24.5~24.8fps（≠ 标称 25），固定步进会让媒体时钟比真实时间快 1~3%，浏览器每几秒把 MSE 缓冲播空一次造成卡顿并产生 15~30% 的丢帧。按采集时间打点后媒体时长与真实时间一致，缓冲稳定在 35ms 左右。

**防花屏/长时运行健壮性**（前端 + 服务端四条）：
- **关键帧对齐**：中途连接、重连或丢分片后从 P 帧开始解码会一直花屏到下一个 IDR。`WS` 订阅时 `hub.request_keyframe(channel)`，`WebDisplay` 下一帧用 `frame.pict_type = PictureType.I` 强制编码 IDR；前端 `fragHasKeyframe()` 按 AVCC 长度前缀解析 `mdat` 内 NAL 类型（5=IDR），在收到关键帧分片前不往 `SourceBuffer` 喂数据。
- **缓冲清理**：MSE 缓冲只增不减（~70KB/s，一小时 250MB），撞上浏览器配额后 `appendBuffer` 抛错而花屏/冻结。`trimMse()` 在缓冲总长 >15s 时批量 `remove` 播放头 5s 之前的数据（约每 10s 一次）。
- **时间轴跳变重建**：采集时间间隔 >0.8s 或倒流（系统休眠唤醒、相机断流/重启、校时）时关闭并重建编码器，发新 `ftyp+moov`；前端 `isInitSeg` 收到即换新 `MediaSource`，时间轴从零开始，避免几十秒的 tfdt 间隙。
- **WS 队列**：异步订阅队列 `maxsize=64`（约 2.5s 余量），只有严重积压才丢最旧消息——队列满时逐条丢分片会破坏帧间参考导致整段花屏。`appendBuffer` 抛错时清队列并 `needKey=true` 等下一个关键帧重新接上。

框架不绑定推理库，要接别的算法照 `wf/nodes/detectors.py` 里的 `ObjectDetector` 写个 Node 子类即可：

```python
from wf.core import register, Node
from ultralytics import YOLO

@register
class YOLODetector(Node):
    node_type = "YOLODetector"
    node_label = "YOLO检测"
    category = "algorithm"
    params = [{"name": "model", "label": "模型路径", "type": "text", "default": "yolo26n.onnx"}]

    def setup(self):
        self.model = YOLO(self.kwargs["model"])

    def process(self, frame):
        for r in self.model(frame.image, verbose=False):
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                frame.add_box(r.names[int(box.cls)], float(box.conf), x1, y1, x2, y2)
        return frame
```

放进 `wf/nodes/` 并在 `wf/nodes/__init__.py` 导入，重启后节点库就会多出 `YOLO检测`。

### 目标跟踪节点（ObjectTracker）

接在 `ObjectDetector` 之后：`src → 检测 → 目标跟踪 → WebDisplay`，给每个目标分配稳定的 `track_id`，
画面上以不同颜色标注 `#ID`。内置 **5 种可切换的跟踪算法**，零新增必需依赖（仅需 numpy + OpenCV，scipy 用于匈牙利最优匹配，无则贪心兜底）。已接入「USB 摄像头」工作流（`src_cam → det_cam → trk_cam → live_cam`）。

| 算法 `algorithm` | 原理 | 适用场景 |
|---|---|---|
| `sort`（默认） | IoU + 恒速预测 + 匈牙利匹配 | 轻量、目标移动平稳；与原行为完全兼容 |
| `bytetrack` | 8 维 Kalman + 高/低置信度双阶段关联 | 遮挡、低置信度漏检多，推荐配 YOLO 使用 |
| `deepsort` | Kalman 马氏距离门控 + 外观余弦距离 + 年龄级联 | 目标交叉、外观差异明显的场景 |
| `ocsort` | 观测中心动量 + 虚拟轨迹恢复，不依赖 Kalman | 相机抖动、非线性运动、长时间遮挡 |
| `botsort` | ByteTrack 双阶段 + 相机运动补偿(CMC) + 外观/IoU 融合 + 方向一致性 | 移动拍摄/云台、需要高 ID 稳定性 |

外观特征默认用轻量 HSV 颜色直方图 + 3×3 空间颜色；在 `deepsort`/`botsort` 下点「ReID ONNX」的「选择…」从本地目录挑一个 ReID 模型 `.onnx`（加载后用 onnxruntime 提取嵌入向量；文件不存在或加载失败时自动回退颜色特征，不中断链路）。`botsort` 的 `cmc` 开关用相位相关估计全局平移，修正相机移动带来的预测偏差。

| 参数 | 默认 | 说明 / 只在哪些算法下显示 |
|---|---|---|
| 跟踪算法 `algorithm` | sort | `sort` / `bytetrack` / `deepsort` / `ocsort` / `botsort`；切换后右侧只显示该算法需要的参数 |
| 轨迹保留帧数 `max_age` | 30 | 通用。目标漏检后保留轨迹的帧数，期内重现仍沿用原 ID，超期后分配新 ID |
| 确认前命中次数 `min_hits` | 1 | 通用。新轨迹连续命中多少帧后才输出（调大可抑制瞬时误检） |
| 关联 IoU 阈值 `iou_threshold` | 0.3 | 通用。检测框与预测框的最小 IoU，越低越容易跨大位移关联 |
| 仅关联同类目标 `same_label` | true | 通用。按类别分组匹配，避免人与车等相交框互抢 ID |
| 高置信度阈值 `track_thresh` | 0.5 | 仅 `bytetrack` / `deepsort` / `ocsort` / `botsort`（`sort` 不显示）。进入主关联的门槛 |
| 低置信度下限 `low_thresh` | 0.1 | 仅 `bytetrack` / `ocsort` / `botsort`（`sort` / `deepsort` 不显示）。低置信度框二次召回的最低置信度 |
| 外观权重 `appearance_weight` | 0.5 | 仅 `deepsort` / `botsort`。外观距离占比，0=纯运动/IoU，1=纯外观 |
| ReID ONNX `reid_model` | 空 | 仅 `deepsort` / `botsort`。可选，点「选择…」从本地目录挑 `.onnx` 模型（与检测模型共用同一个目录选择器），留空用颜色特征 |
| 相机运动补偿 `cmc` | true | 仅 `botsort`。相位相关补偿画面平移 |

上述参数均带 `when` 条件（由 `node_types_info()` 原样透传给前端），切换「跟踪算法」时参数面板立即重排；被隐藏算法的参数值保留在配置里，切回时恢复。针对检测节点的异步缓存做了去重：同一批检测框被连续多帧重复携带时直接复用上次结果，不误推进轨迹年龄；空检测帧仍走正常 miss，保证目标消失后轨迹会过期。运行中改参数点「应用参数」会自动重启该流水线生效。端到端实测（USB 摄像头 640×480 + YOLO26n）：5 种算法均稳定 24.8 fps、0 报错。

### 开放词表分割节点（Sam3Segmenter / YoloESegmenter）

两个分割节点都输出 `frame.meta["sam3"]` / `frame.meta["yoloe"]`（实例数、类别名、掩码叠加后的图像、推理耗时、`prompt_rev`），`WebDisplay` 会透传并在前端 HUD 显示；两者均默认 `async_mode=true`，由后台线程只追最新帧，画面不被推理阻塞。

**`Sam3Segmenter`（SAM3）**：需 `models/sam3/`（约 1.2GB，主三分支 image/language/decoder + tracker 交互分支 `vision_encoder_q4f16.onnx`/`prompt_encoder_mask_decoder_int8.onnx` + `clip_tokenizer.json`）。参数：`model_dir`、`text_prompt`、`conf`、`mask_threshold`、`nms_iou`、`max_instances`、`mask_alpha`、`async_mode`。前端预览卡片底部工具栏支持 **文本 / +点 / −点 / 框 / 掩码涂抹 / 清空**，提交到 `POST /api/sam3/prompt`（`pipeline_id`,`node_id`,`text` 或 `points`/`box`/`mask`）运行期生效；纯文本走概念分支（约 10s/帧 CPU），带点/框/掩码走交互分支（约 15s/帧 CPU），结果滞后一个推理周期。

**`YoloESegmenter`（YOLOE）**：需 `models/yoloe/`（约 300MB：`yoloe-11s-seg.onnx`、`mobileclip/text_model.onnx`、`clip_tokenizer.json`）。参数：`model_dir`、`text_prompt`（英文类别，逗号分隔）、`conf`（0.25）、`nms_iou`（0.7）、`mask_threshold`（0.5）、`max_instances`（20）、`mask_alpha`（0.4）、`async_mode`。前端工具栏输入任意英文类别名提交到 `POST /api/yoloe/prompt`（`labels` 数组或逗号分隔，去重后最多 16 类），无需重启流水线；文本经 MobileCLIP 编码为 512 维嵌入送入固定 16 类槽位的检测分割模型，CPU 约 80~200ms/帧。
`workflow.json` 内置 `sam3_demo` 与 `yoloe_demo` 两条分割流水线（默认激活 `yoloe_demo`），可在页面左侧切换。

---

## 六、架构与目录

```
workflow/
├── run.py                    # Web 启动入口（python run.py）
├── workflow.json             # 当前编排配置（网页保存/加载）
├── requirements.txt
├── data/demo.mp4             # 演示视频
├── examples/quickstart.py    # 纯代码示例
├── logic/                    # 自定义 @logic 函数放这里（可选）
└── wf/
    ├── core.py               # Frame/Box/Node/SourceNode/Pipeline/注册表/帧广播
    ├── manager.py            # 多流水线管理：独立启停 / 复制实例 / 通道隔离 / v2 配置持久化
    ├── nodes/                # 内置节点
    │   ├── streamers.py      # 视频/图片输入
    │   ├── detectors.py      # 目标检测：onnx / mnn / pt / engine / pth 格式
    │   ├── trackers.py       # 目标跟踪：SORT / ByteTrack / DeepSORT / OC-SORT / BoT-SORT
    │   ├── logic.py          # @logic 装饰器与逻辑文件加载
    │   └── display.py        # 网页显示(JPEG / H.264 二选一) / 终端输出
    └── web/
        ├── app.py            # FastAPI: 节点注册表 / 编排启停 / WS 推流
        └── static/           # 编排前端（原生 JS，无构建）
            ├── index.html  app.js  style.css
```

**运行模型**：每个 Node 是独立线程 + `queue.Queue`（满则丢旧帧），`SourceNode` 自己产生帧；
`Pipeline.connect()` 建立下游引用；`WebDisplay` 把帧编码成 JPEG 通过 `FrameHub` 广播，
前端用 WebSocket 按「流水线ID::节点名」订阅通道。无共享内存、无多进程，追求最简单可运行。
多条流水线由 `PipelineManager` 统一管理，各自拥有独立线程与队列，可同时运行。

**API**：
- 多流水线：`GET /api/pipelines`、`POST /api/pipelines`、`PUT /api/pipelines/{id}`、
  `POST /api/pipelines/{id}/activate|rename|clone|start|stop`、`DELETE /api/pipelines/{id}`
- 旧接口（映射到当前激活流水线）：`GET/PUT /api/pipeline`、`POST /api/pipeline/start|stop`、
  `GET /api/pipeline/status`
- 公共：`GET /api/node_types`、`GET /api/logs`、`WS /ws/frames/{channel}`

---

## 七、与 CPipe 的差异（简化项）

| 能力 | CPipe | WF（本框架） |
|---|---|---|
| 节点编排 | Web 拖拽 | ✅ Web 拖拽 |
| 结果实时可视化 | Web | ✅ Web（WebSocket JPEG） |
| 算法节点 | 几十种内置 | 3 种零依赖示例 + 目标检测（ONNX/YOLO26/RT-DETR/RF-DETR/Haar）+ 自定义扩展 |
| 节点隔离 | 多进程 | 单进程多线程（更简单） |
| 模型加密 / MCP / Agent / 报警 / ROI 标注 | 有 | 未实现，可按需扩展 |
| 硬件解码 / RKNN / TensorRT 封装 | 有 | 不绑定，自行在算法节点里接 |
| 代码量 | 大 | 核心约 700 行 |
