"""启动 Web 编排界面。

    python run.py                 # http://127.0.0.1:8000
    python run.py --port 9000
"""

import argparse
import os
from pathlib import Path

import uvicorn

from wf.nodes.logic import load_logic_dir

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser(description="WF 轻量 Node 工作流")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--config", default=os.environ.get("WF_CONFIG", "workflow.json"),
                    help="配置文件路径（相对项目根），也可用 WF_CONFIG 环境变量")
    ap.add_argument("--logic-dir", default="logic", help="自定义 @logic 函数目录")
    args = ap.parse_args()

    os.chdir(HERE)                              # 相对路径基于项目根
    os.environ["WF_CONFIG"] = args.config      # app.py 导入时读取
    n = load_logic_dir(str(HERE / args.logic_dir))
    print(f"\n  WF 已启动 → http://{args.host}:{args.port}  (加载 {n} 个逻辑文件)\n", flush=True)
    uvicorn.run("wf.web.app:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
