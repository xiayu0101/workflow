# 模型与运行库说明

仓库只包含源码、脚本与配置，**模型权重和 ONNX Runtime 二进制不入库**（总量约 3 GB，GitHub 单文件上限 100 MB）。
请按下表放到对应后端目录的 `models/`（Python 与 C++ 各自一份，内容相同，可互相拷贝 / 软链接）：

```
python/models/            cpp/models/ 与 cpp/dist/models/
├── yolo11n.onnx          YOLO11n 检测（ObjectDetector 默认示例）
├── yolo26n.onnx / .pt    YOLO26n 检测（可选）
├── sam3/                 SAM3 概念 + 交互分割（约 1.2 GB）
├── yoloe/                YOLOE 开放词表文本分割（约 300 MB）
└── haarcascade_*.xml     OpenCV 人脸/人体级联（Python 端 Haar 回退用）
```

## 1. 目标检测（YOLO）

- `yolo11n.onnx`、`yolo26n.onnx`：用 Ultralytics 导出，例如 `yolo export model=yolo11n.pt format=onnx imgsz=640`。
  `yolo26n.pt` 由 `ObjectDetector` 直接调用 ultralytics 运行；`.mnn` 为 MNN 格式可选。

## 2. SAM3 分割（`models/sam3/`）

双端（Python `Sam3Segmenter` / C++ `wf_plugin_sam3_segment`）共用同一目录，文件清单见
`cpp/docs/详细设计说明.md` 第 14 章：

```
sam3/
├── sam3_image_encoder.onnx            视觉编码器
├── sam3_language_encoder.onnx         文本编码器（CLIP BPE）
├── sam3_decoder.onnx                  融合解码器
├── clip_tokenizer.json                CLIP BPE 词表
└── tracker/
    ├── vision_encoder_q4f16.onnx(.onnx_data)        交互分支图像编码
    ├── prompt_encoder_mask_decoder_int8.onnx(.onnx_data) 交互分支解码
    └── preprocessor_config.json
```

> 这些量化 ONNX 来自公开的 SAM3 量化导出（原始项目已下载并验证，文件未随仓库分发）。

## 3. YOLOE 文本提示分割（`models/yoloe/`）

| 文件 | 获取方式 |
| --- | --- |
| `yoloe-11s-seg.pt` | HF 镜像 `jameslahm/yoloe` 的官方权重（仅导出 ONNX 时需要） |
| `yoloe-11s-seg.onnx` | 在仓库根执行 `python tools/export_yoloe_onnx.py` 导出（固定 16 类槽位，脚本在 `python/tools/`） |
| `mobileclip/text_model.onnx` | HF 镜像 `Xenova/mobileclip_blt`（fp32 文本编码器） |
| `clip_tokenizer.json` | 与 SAM3 的 `clip_tokenizer.json` 相同，直接复制 |

导出脚本位置：`python/tools/export_yoloe_onnx.py`（需在 `python/` 目录、装好 `ultralytics`/`onnx`/`onnxruntime` 后运行）。

## 4. ONNX Runtime（C++ 端）

C++ 插件在运行时**动态加载** ONNX Runtime，不产生链接期依赖：

- Windows：`cpp/dist/libs/onnxruntime.dll`（另需 `onnxruntime_providers_shared.dll`、`msvcp140*.dll`、`vcruntime140*.dll`）。
  调试时也可放在 `cpp/third_party/onnxruntime/` 或构建目录（查找顺序：`<exe>/libs/` → `<exe>/third_party/onnxruntime/` → 系统 PATH）。
- Linux：`cpp/dist/libs/libonnxruntime.so`（或任意 `LD_LIBRARY_PATH` 下可 `dlopen("libonnxruntime.so")` 的路径）。
  从 [onnxruntime Releases](https://github.com/microsoft/onnxruntime/releases) 下载对应版本（与 `cpp/third_party/onnxruntime/include` 头文件版本一致，当前为 1.20+ C API v16+）。
  简单做法：下载 Linux x64 包后把 `libonnxruntime.so*` 放到 `cpp/dist/libs/`。
- Linux 运行时若提示找不到共享库，可执行：`export LD_LIBRARY_PATH=$PWD/libs:$LD_LIBRARY_PATH`。

## 5. 模型目录的安装（C++ 可移植包）

`cmake --install` 会把 `cpp/models/` 复制到 `cpp/dist/models/`。模型较大，如果不想复制两份，
Windows 可用 `mklink /J cpp\dist\models cpp\models`，Linux 可用 `ln -s ../models cpp/dist/models`。
