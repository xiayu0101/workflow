"""FastAPI 后端：节点注册表 / 多流水线编排启停 / 状态日志 / WebSocket 实时帧。

同时保留旧版单流水线接口（/api/pipeline*），兼容已有脚本：旧接口映射到当前激活的流水线。
"""

from __future__ import annotations

import asyncio
import json
import os
import string
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..core import hub, log, logs, node_types_info
from ..manager import PipelineManager

# 前端静态资源：优先用仓库根目录的共享 frontend/（C++ 与 Python 共用同一套页面），
# 兼容旧布局（wf/web/static/）。
_HERE = Path(__file__).resolve()
_CANDIDATES = [
    _HERE.parents[3] / "frontend",
    _HERE.parent / "static",
]
STATIC_DIR = next((p for p in _CANDIDATES if p.is_dir()), _CANDIDATES[0])

app = FastAPI(title="WF - 轻量 Node 工作流框架")

# 全局单例：多条流水线管理器。配置文件可由 --config / WF_CONFIG 指定。
CONFIG_PATH = Path(os.environ.get("WF_CONFIG", "workflow.json"))
if not CONFIG_PATH.is_absolute():
    CONFIG_PATH = Path.cwd() / CONFIG_PATH
# 下拉框的搜索目录，可用 WF_CONFIG_DIR 覆盖（默认项目根）
CONFIG_DIR = Path(os.environ.get("WF_CONFIG_DIR", str(Path.cwd())))
MANAGER = PipelineManager(CONFIG_PATH)

_SKIP_DIRS = {".venv", ".workbuddy", ".git", "__pycache__", "node_modules"}


def _config_files() -> dict:
    """可选配置文件：显示名 -> 绝对路径。搜索 CONFIG_DIR 根目录及一层子目录。"""
    found = {}

    def add(p: Path):
        if not p.is_file() or p.suffix.lower() != ".json" or p.name.endswith(".example.json"):
            return
        try:
            rel = p.relative_to(CONFIG_DIR).as_posix()
        except ValueError:
            rel = p.name
        found.setdefault(rel, p.resolve())

    if CONFIG_PATH.is_file():
        try:
            rel = CONFIG_PATH.resolve().relative_to(CONFIG_DIR.resolve()).as_posix()
        except ValueError:
            rel = CONFIG_PATH.name
        found[rel] = CONFIG_PATH.resolve()
    if CONFIG_DIR.is_dir():
        for p in sorted(CONFIG_DIR.glob("*.json")):
            add(p)
        for sub in sorted(CONFIG_DIR.iterdir()):
            if sub.is_dir() and sub.name not in _SKIP_DIRS:
                for p in sorted(sub.glob("*.json")):
                    add(p)
    return found


def _config_rel(p: Path) -> str:
    """配置文件相对 CONFIG_DIR 的显示名（下拉框用的名字）。"""
    try:
        return p.resolve().relative_to(CONFIG_DIR.resolve()).as_posix()
    except ValueError:
        return p.name


def _active_config_name() -> str:
    return _config_rel(CONFIG_PATH)


def _resolve_config(name: str) -> Path:
    """把名字解析为 CONFIG_DIR 内的安全路径：自动补 .json，拒绝路径穿越。"""
    name = str(name or "").strip()
    if not name or "\x00" in name:
        raise ValueError("配置文件名无效")
    if not name.lower().endswith(".json"):
        if "." in Path(name).name:          # 带了别的扩展名，拒绝
            raise ValueError("文件名只允许 *.json")
        name += ".json"
    p = Path(name)
    if (p.is_absolute() or ".." in p.parts or p.suffix.lower() != ".json"
            or p.name.endswith(".example.json")):
        raise ValueError("配置文件名无效")
    target = (CONFIG_DIR / p).resolve()
    if CONFIG_DIR.resolve() not in target.parents:
        raise ValueError("配置文件不在允许目录内")
    return target


def _fail(status: int, message: str) -> JSONResponse:
    log("ERROR", message)
    return JSONResponse({"ok": False, "error": message}, status_code=status)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html",
                        headers={"Cache-Control": "no-store"})


@app.get("/api/node_types")
def api_node_types():
    """返回可拖拽的节点类型及其参数定义。"""
    return {"types": node_types_info()}


@app.post("/api/sam3/prompt")
def api_sam3_prompt(body: dict):
    """运行期更新 SAM3 节点提示：文本 / 点 / 框 / 掩码涂抹，无需重启流水线。"""
    from ..nodes.sam3 import set_prompt
    pid = str(body.get("pipeline_id") or "")
    node_id = str(body.get("node_id") or "")
    entry = MANAGER.entries.get(pid)
    if entry is None:
        return _fail(404, f"流水线不存在: {pid}")
    nodes = (entry.config.get("nodes") or [])
    sam3_nodes = [n for n in nodes if n.get("type") == "Sam3Segmenter"]
    if not sam3_nodes:
        return _fail(400, "该流水线没有 Sam3Segmenter 节点")
    if not node_id:
        node_id = str(sam3_nodes[0].get("id") or "")
    if node_id not in [str(n.get("id")) for n in sam3_nodes]:
        return _fail(400, f"节点不是 SAM3 分割节点: {node_id}")
    payload = {k: body.get(k) for k in ("text", "points", "boxes", "mask", "mask_points",
                                        "image_w", "image_h", "mode")
               if k in body}
    st = set_prompt(node_id, payload)
    return {"ok": True, "node_id": node_id, "rev": st["rev"]}


_MODEL_EXTS = {".onnx", ".mnn", ".pt", ".engine", ".pth", ".xml"}


@app.post("/api/yoloe/prompt")
def api_yoloe_prompt(body: dict):
    """运行期更新 YOLOE 节点文本类别：labels（列表或逗号分隔字符串），无需重启流水线。"""
    from ..nodes.yoloe import set_prompt
    pid = str(body.get("pipeline_id") or "")
    node_id = str(body.get("node_id") or "")
    entry = MANAGER.entries.get(pid)
    if entry is None:
        return _fail(404, f"流水线不存在: {pid}")
    nodes = (entry.config.get("nodes") or [])
    yoe_nodes = [n for n in nodes if n.get("type") == "YoloESegmenter"]
    if not yoe_nodes:
        return _fail(400, "该流水线没有 YoloESegmenter 节点")
    if not node_id:
        node_id = str(yoe_nodes[0].get("id") or "")
    if node_id not in [str(n.get("id")) for n in yoe_nodes]:
        return _fail(400, f"节点不是 YOLOE 分割节点: {node_id}")
    payload = {k: body.get(k) for k in ("labels", "text") if k in body}
    st = set_prompt(node_id, payload)
    return {"ok": True, "node_id": node_id, "rev": st["rev"], "labels": st["labels"]}


@app.get("/api/models")
def api_models(dir: str = ""):
    """只读浏览本机目录，供目标检测节点选择本地模型文件。"""
    root = CONFIG_DIR.resolve()
    target = Path(dir).expanduser() if dir else (root / "models")
    if not target.is_absolute():
        target = root / target
    try:
        target = target.resolve()
    except Exception:
        return _fail(400, "模型目录无效")
    if not target.is_dir():
        return _fail(404, f"目录不存在: {dir}")

    def show(p: Path) -> str:
        try:
            return p.resolve().relative_to(root).as_posix()
        except ValueError:
            return str(p)

    dirs, files = [], []
    try:
        for item in sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
            name = item.name
            if name.startswith(".") or name in _SKIP_DIRS:
                continue
            try:
                if item.is_dir():
                    dirs.append({"name": name, "path": show(item)})
                elif item.is_file() and item.suffix.lower() in _MODEL_EXTS:
                    files.append({
                        "name": name,
                        "path": show(item),
                        "size": round(item.stat().st_size / 1048576, 1),
                        "ext": item.suffix.lower().lstrip("."),
                    })
            except OSError:
                continue
    except OSError as exc:
        return _fail(400, f"无法读取目录: {exc}")

    # 快捷入口：项目目录 + 用户常用位置 + 本机盘符，前端无需手输路径即可点到任意位置
    shortcuts, seen = [], set()

    def add_shortcut(name: str, p: Path):
        try:
            p = Path(p).expanduser()
            if not p.is_dir():
                return
            key = str(p.resolve()).lower()
            if key in seen:
                return
            seen.add(key)
            shortcuts.append({"name": name, "path": show(p)})
        except Exception:
            pass

    add_shortcut("项目 models/", root / "models")
    add_shortcut("项目根目录", root)
    home = Path.home()
    add_shortcut("用户目录", home)
    add_shortcut("桌面", home / "Desktop")
    add_shortcut("下载", home / "Downloads")
    if os.name == "nt":
        for letter in string.ascii_uppercase:
            drive = Path(f"{letter}:/")
            try:
                if drive.exists():
                    add_shortcut(f"{letter}: 盘", drive)
            except OSError:
                continue
    else:
        add_shortcut("根目录 /", Path("/"))

    # 面包屑：从盘符/根到当前目录，前端逐级点击跳转
    crumbs = []
    try:
        parts = target.parts
        for i in range(len(parts)):
            p = Path(*parts[: i + 1])
            crumbs.append({"name": p.name or str(p), "path": show(p)})
    except Exception:
        pass

    parent = target.parent
    return {
        "ok": True,
        "dir": show(target),
        "abs": str(target),
        "parent": show(parent) if parent != target else None,
        "crumbs": crumbs,
        "dirs": dirs[:200],
        "files": files[:300],
        "shortcuts": shortcuts,
        "exts": sorted(_MODEL_EXTS),
    }


# ---------------------------------------------------------------------------
# 配置文件（方案）切换
# ---------------------------------------------------------------------------
@app.get("/api/configs")
def api_configs():
    """列出可选配置文件，供页面下拉框选择。"""
    cur = CONFIG_PATH.resolve()
    return {
        "active": _active_config_name(),
        "files": [{"name": n, "active": p == cur} for n, p in sorted(_config_files().items())],
    }


@app.post("/api/configs/select")
def api_config_select(payload: dict):
    """切换到另一份 json：先停止所有运行中的流水线，再重载配置。"""
    global CONFIG_PATH
    try:
        target = _resolve_config(str(payload.get("name") or ""))
    except ValueError as exc:
        return _fail(400, str(exc))
    if not target.is_file():
        return _fail(404, f"配置文件不存在: {_config_rel(target)}")
    with MANAGER._lock:
        for pid in list(MANAGER.entries):
            entry = MANAGER.entries[pid]
            if entry.pipeline and entry.pipeline.running:
                MANAGER.stop(pid)
        CONFIG_PATH = target
        os.environ["WF_CONFIG"] = str(target)
        MANAGER.config_path = target
        MANAGER.load()
    log("INFO", f"切换配置: {_active_config_name()}")
    return {"ok": True, "active": _active_config_name(), "configs": api_configs()}


@app.post("/api/configs/create")
def api_config_create(payload: dict):
    """新建一份空配置。Docker 下优先放到挂载的 configs/ 目录以便持久化。"""
    name = str(payload.get("name") or "").strip()
    if not name:
        sub = CONFIG_DIR / "configs"
        dest = sub if sub.is_dir() else CONFIG_DIR
        existing = {p.name for p in dest.glob("*.json")}
        i = 1
        while f"方案{i}.json" in existing:
            i += 1
        name = f"configs/方案{i}.json" if dest == sub else f"方案{i}.json"
    try:
        target = _resolve_config(name)
    except ValueError as exc:
        return _fail(400, str(exc))
    rel = _config_rel(target)
    if target.exists():
        return _fail(409, f"配置已存在: {rel}")
    target.parent.mkdir(parents=True, exist_ok=True)
    init = {"version": 2, "active": "p1", "pipelines": [
        {"id": "p1", "name": "工作流 1", "config": {"nodes": [], "edges": []}, "clone_of": ""}]}
    target.write_text(json.dumps(init, ensure_ascii=False, indent=2), encoding="utf-8")
    log("INFO", f"新建配置: {rel}")
    return {"ok": True, "name": rel, "configs": api_configs()}


@app.post("/api/configs/rename")
def api_config_rename(payload: dict):
    """给 json 改名：只允许改名字（可带 configs/ 子目录），不允许路径穿越。

    若改的是当前激活配置，会先停掉运行中的流水线，再把读写目标切到新文件。
    """
    global CONFIG_PATH
    raw = payload.get("name")
    name = (_active_config_name() if raw is None else str(raw)).strip()
    new_name = str(payload.get("new_name") or "").strip()
    try:
        src = _resolve_config(name)
        dst = _resolve_config(new_name)
    except ValueError as exc:
        return _fail(400, str(exc))
    dst_name = _config_rel(dst)
    if not src.is_file():
        # 当前激活配置可能还没落盘（内存里已有编排内容），先补写一份再改名
        if src.resolve() == CONFIG_PATH.resolve():
            try:
                MANAGER.save()
            except OSError as exc:
                return _fail(400, f"无法生成当前配置: {exc}")
        else:
            return _fail(404, f"配置文件不存在: {_config_rel(src)}")
    if src == dst:
        return {"ok": True, "name": dst_name, "active": _active_config_name(), "configs": api_configs()}
    if dst.exists():
        return _fail(409, f"目标文件已存在: {dst_name}")
    # Docker 里 workflow.json 由 compose 单文件挂载，改名会让宿主机文件消失、下次启动挂载失败
    if (Path("/.dockerenv").exists() and os.environ.get("WF_CONFIG_DIR") == "/app"
            and src.resolve() == (CONFIG_DIR / "workflow.json").resolve()):
        return _fail(400, "Docker 下 workflow.json 被单独挂载，不能改名；请改 configs/ 下的方案")

    is_active = src.resolve() == CONFIG_PATH.resolve()
    if is_active:
        with MANAGER._lock:
            for pid in list(MANAGER.entries):
                entry = MANAGER.entries[pid]
                if entry.pipeline and entry.pipeline.running:
                    MANAGER.stop(pid)
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
    except OSError as exc:
        return _fail(400, f"重命名失败: {exc}")
    if is_active:
        with MANAGER._lock:
            CONFIG_PATH = dst
            os.environ["WF_CONFIG"] = str(dst)
            MANAGER.config_path = dst
            MANAGER.load()
    log("INFO", f"重命名配置: {name} → {dst_name}")
    return {"ok": True, "name": dst_name, "active": _active_config_name(), "configs": api_configs()}


@app.post("/api/configs/delete")
def api_config_delete(payload: dict):
    """删除一份 json 方案。删的是当前配置时自动切到另一份，没有则重建默认 workflow.json。"""
    global CONFIG_PATH
    raw = payload.get("name")
    name = (_active_config_name() if raw is None else str(raw)).strip()
    try:
        target = _resolve_config(name)
    except ValueError as exc:
        return _fail(400, str(exc))
    rel = _config_rel(target)
    if not target.is_file():
        return _fail(404, f"配置文件不存在: {rel}")
    # Docker 里 workflow.json 由 compose 单文件挂载，删掉会让宿主机文件消失、下次启动挂载失败
    if (Path("/.dockerenv").exists() and os.environ.get("WF_CONFIG_DIR") == "/app"
            and target.resolve() == (CONFIG_DIR / "workflow.json").resolve()):
        return _fail(400, "Docker 下 workflow.json 被单独挂载，不能删除；请删 configs/ 下的方案")

    is_active = target.resolve() == CONFIG_PATH.resolve()
    with MANAGER._lock:
        if is_active:
            for pid in list(MANAGER.entries):
                entry = MANAGER.entries[pid]
                if entry.pipeline and entry.pipeline.running:
                    MANAGER.stop(pid)
        try:
            target.unlink()
        except OSError as exc:
            return _fail(400, f"删除失败: {exc}")
        if is_active:
            others = [p for _, p in sorted(_config_files().items()) if p.is_file() and p != target]
            default = (CONFIG_DIR / "workflow.json").resolve()
            nxt = default if default in others else (others[0] if others else default)
            if not nxt.is_file():
                nxt.write_text(json.dumps({
                    "version": 2, "active": "p1", "pipelines": [
                        {"id": "p1", "name": "工作流 1",
                         "config": {"nodes": [], "edges": []}, "clone_of": ""}],
                }, ensure_ascii=False, indent=2), encoding="utf-8")
            CONFIG_PATH = nxt
            os.environ["WF_CONFIG"] = str(nxt)
            MANAGER.config_path = nxt
            MANAGER.load()
    log("INFO", f"删除配置: {rel}")
    return {"ok": True, "deleted": rel, "active": _active_config_name(), "configs": api_configs()}


# ---------------------------------------------------------------------------
# 多流水线接口（v2）
# ---------------------------------------------------------------------------
@app.get("/api/pipelines")
def api_pipelines():
    return MANAGER.list()


@app.post("/api/pipelines")
def api_pipeline_create(payload: dict):
    name = str(payload.get("name") or "")
    config = payload.get("config") or {"nodes": [], "edges": []}
    return {"ok": True, "pipeline": MANAGER.create(name, config)}


@app.put("/api/pipelines/{pid}")
def api_pipeline_save(pid: str, payload: dict):
    try:
        return {"ok": True, "pipeline": MANAGER.save_config(pid, payload)}
    except KeyError as exc:
        return _fail(404, str(exc))


@app.post("/api/pipelines/{pid}/activate")
def api_pipeline_activate(pid: str):
    try:
        MANAGER.activate(pid)
        return {"ok": True}
    except KeyError as exc:
        return _fail(404, str(exc))


@app.post("/api/pipelines/{pid}/rename")
def api_pipeline_rename(pid: str, payload: dict):
    try:
        return {"ok": True, "pipeline": MANAGER.rename(pid, str(payload.get("name") or pid))}
    except KeyError as exc:
        return _fail(404, str(exc))


@app.post("/api/pipelines/{pid}/clone")
def api_pipeline_clone(pid: str):
    try:
        return {"ok": True, "pipeline": MANAGER.clone(pid)}
    except KeyError as exc:
        return _fail(404, str(exc))


@app.delete("/api/pipelines/{pid}")
def api_pipeline_delete(pid: str):
    try:
        return {"ok": MANAGER.remove(pid)}
    except KeyError as exc:
        return _fail(404, str(exc))


@app.post("/api/pipelines/{pid}/start")
def api_pipeline_start(pid: str, payload: dict | None = None):
    config = (payload or {}).get("config") if payload else None
    try:
        return {"ok": True, "pipeline": MANAGER.start(pid, config)}
    except KeyError as exc:
        return _fail(404, str(exc))
    except RuntimeError as exc:
        return _fail(409, str(exc))
    except Exception as exc:
        return _fail(400, f"启动失败: {exc}")


@app.post("/api/pipelines/{pid}/stop")
def api_pipeline_stop(pid: str):
    try:
        return {"ok": True, "pipeline": MANAGER.stop(pid)}
    except KeyError as exc:
        return _fail(404, str(exc))


@app.get("/api/pipelines/{pid}/status")
def api_pipeline_status_one(pid: str):
    try:
        return MANAGER.info(MANAGER._get(pid))
    except KeyError as exc:
        return _fail(404, str(exc))


# ---------------------------------------------------------------------------
# 旧版单流水线接口：映射到当前激活的流水线
# ---------------------------------------------------------------------------
@app.get("/api/pipeline")
def api_get_pipeline():
    return MANAGER.active().config


@app.put("/api/pipeline")
def api_save_pipeline(payload: dict):
    active = MANAGER.active()
    MANAGER.save_config(active.id, payload)
    log("INFO", "编排配置已保存")
    return {"ok": True}


@app.post("/api/pipeline/start")
def api_start(payload: dict):
    active = MANAGER.active()
    try:
        info = MANAGER.start(active.id, payload)
        return {"ok": True, "status": info["status"]}
    except RuntimeError as exc:
        return _fail(409, str(exc))
    except Exception as exc:
        return _fail(400, f"启动失败: {exc}")


@app.post("/api/pipeline/stop")
def api_stop():
    return {"ok": True, "pipeline": MANAGER.stop(MANAGER.active().id)}


@app.get("/api/pipeline/status")
def api_status():
    active = MANAGER.active()
    if active.pipeline is None:
        return {"running": False, "nodes": [], "edges": []}
    return active.pipeline.status()


@app.get("/api/logs")
def api_logs():
    return {"logs": list(logs)}


@app.websocket("/ws/frames/{channel}")
async def ws_frames(ws: WebSocket, channel: str):
    """按通道订阅实时帧。多流水线时通道 = 流水线ID::节点名。"""
    await ws.accept()
    # 直接订阅事件循环侧队列，避免每个连接常驻一个线程池线程
    q = hub.subscribe_async(channel, asyncio.get_running_loop())
    log("INFO", f"WebSocket 订阅: {channel}")
    try:
        # 中途加入/重连时先补发 fMP4 初始化段，否则后续分片无法解码；
        # 并请求下一帧强制 IDR——从 P 帧开始解码会一直花屏到下一个关键帧（最长 GOP=1s）
        init = hub.get_init(channel)
        if init:
            await ws.send_bytes(init)
        hub.request_keyframe(channel)
        while True:
            try:
                payload = await asyncio.wait_for(q.get(), timeout=20)
            except asyncio.TimeoutError:
                await ws.send_json({"type": "ping"})
                continue
            if isinstance(payload, (bytes, bytearray)):
                await ws.send_bytes(payload)
            else:
                await ws.send_json(payload)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log("ERROR", f"WS {channel}: {exc}")
    finally:
        hub.unsubscribe_async(channel, q)
        log("INFO", f"WebSocket 断开: {channel}")


class _NoCacheStaticFiles(StaticFiles):
    """开发期静态资源不缓存，避免浏览器一直用旧 app.js / style.css。"""
    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


app.mount("/static", _NoCacheStaticFiles(directory=STATIC_DIR), name="static")
