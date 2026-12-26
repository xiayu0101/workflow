workflow_cpp 可移植运行包（wfrun 1.0.0 / wfserve 1.0.0，ABI 3）
=====================================================

一、这个目录可以直接拷走
  整个文件夹（含 wfrun.exe、wfserve.exe、plugins\、config\、models\、libs\、本说明）复制到任意同架构 Windows 机器，
  无需安装编译器、运行库、Python 或其他依赖，直接可用。

二、快速开始
  1) 打开命令提示符，进入本目录：
       cd /d 本目录路径
  2) 查看已加载的插件与全部节点参数：
       wfrun.exe list
  3) 运行示例流水线（合成图像 → 灰度 → 阈值 → 统计，约 4 秒）：
       wfrun.exe run config\demo.json
  4) 运行落盘示例（合成移动方块 → 反相 → 统计 + 存 PPM 到 output\ 目录）：
       wfrun.exe run config\record.json
  5) 只校验配置、不运行：
       wfrun.exe validate config\demo.json
  也可直接双击 run_demo.bat（内部自动切到本目录后执行 demo）。

三、常用选项
  wfrun.exe --level debug run config\demo.json     打开调试日志
  wfrun.exe --plugins D:/my_plugins list           指定其他插件目录
  运行中按 Ctrl+C 可安全停止（会输出统计报告）。

四、目录说明
  wfrun.exe            命令行运行器（框架 + 调度器，静态链接，无运行库依赖）
  plugins\*.dll        插件（每个 DLL 导出一个或多个节点类型）
  config\*.json        流水线配置示例
  output\              按配置生成的输出图像（sink.ppm 创建）

五、首次在新机器使用
  若 Windows 提示“无法验证发布者/已保护你的电脑”，这是未签名程序的常规提示，
  点“更多信息 → 仍要运行”即可。

六、C++ 后端接管网页前端（wfserve.exe）
  本目录另带 C++ 版网页后端，可直接驱动现有前端页面（web/ 为与 Python 版同步的前端静态资源）：
       wfserve.exe --port 8001             启动后浏览器打开 http://127.0.0.1:8001/
       wfserve.exe --port 8001 --autostart 启动即运行 config\workflow.json 里的当前流水线
  当前激活流水线 yoloe_demo：USB 摄像头(Media Foundation) → YOLOE 文本提示分割(onnxruntime CPU) → 网页 JPEG 推流。
  config\workflow.json 里同时保留 pc4911170（摄像头 → YOLO11n → SORT → 推流）与 sam3_demo（SAM3 分割），
  可在页面左侧切换/启动。
  YOLOE 页面交互：预览卡片底部工具栏输入英文类别名（逗号分隔，最多 16 类，如 person,bed,chair），
  提交经 POST /api/yoloe/prompt 生效，无需重启流水线；结果版本号见帧消息 yoloe.prompt_rev。
  SAM3 页面交互：预览卡片底部工具栏支持 文本 / +点 / −点 / 框 / 掩码涂抹 / 清空，
  每次提交经 POST /api/sam3/prompt 生效，无需重启流水线；提示与结果版本号见帧消息 sam3.prompt_rev。
  首次在新机器使用需注意：
    - libs\ 必须与 wfserve.exe 同目录（onnxruntime.dll + msvcp140/vcruntime140 运行库）；
    - models\ 下需有配置里引用的模型：yolo11n.onnx（检测）、sam3\（约 1.2GB：主三分支 + tracker 分支 + CLIP 分词器）
      与 yoloe\（约 300MB：yoloe-11s-seg.onnx + mobileclip\text_model.onnx + clip_tokenizer.json）；
    - CPU 推理较慢：SAM3 概念分支约 10s/帧、交互分支约 15s/帧；YOLOE 约 80~200ms/帧（均异步追最新帧，画面 25~30fps 流畅）；
    - 画面为 JPEG 推流（约 11 Mbps@640x480q80），延迟 3~20ms；H.264 推流与 DeepSORT/BoT-SORT 尚未移植。
    - 若同时运行 Python 版后端，请先停止它的流水线以释放摄像头（同一摄像头只能被一个进程打开）。
