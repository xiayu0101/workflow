"""多流水线管理器：支持同时运行多条独立 Pipeline，可复制实例、通道隔离。

配置文件 workflow.json 使用 v2 格式::

    {
      "version": 2,
      "active": "p1",
      "pipelines": [
        {"id": "p1", "name": "工作流 1", "config": {"nodes": [], "edges": []}, "clone_of": ""}
      ]
    }

旧格式（单个 {"nodes": [], "edges": []}）会在加载时自动迁移为一条名为「工作流 1」的流水线。
"""

from __future__ import annotations

import copy
import json
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .core import Pipeline, log


def _new_id() -> str:
    return "p" + uuid.uuid4().hex[:8]


def _empty_config() -> dict:
    return {"nodes": [], "edges": []}


@dataclass
class Entry:
    id: str
    name: str
    config: dict = field(default_factory=_empty_config)
    clone_of: str = ""
    pipeline: Optional[Pipeline] = None

    def to_spec(self) -> dict:
        return {"id": self.id, "name": self.name, "config": self.config, "clone_of": self.clone_of}


class PipelineManager:
    """管理多条流水线，每条拥有独立配置、独立线程与独立推流通道。"""

    def __init__(self, config_path):
        self.config_path = Path(config_path)
        self._lock = threading.RLock()
        self.entries: Dict[str, Entry] = {}
        self.active_id: Optional[str] = None
        self.load()

    # -- 持久化 ------------------------------------------------------------
    def load(self) -> None:
        # 重新加载（切换配置文件时调用）：先清空旧条目，避免与上一份配置合并
        self.entries = {}
        self.active_id = None
        if not self.config_path.exists():
            self._add("p1", "工作流 1", _empty_config())
            self.active_id = "p1"
            return
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            log("ERROR", f"读取 {self.config_path.name} 失败: {exc}，使用空配置")
            self._add("p1", "工作流 1", _empty_config())
            self.active_id = "p1"
            return

        if isinstance(data, dict) and "pipelines" in data:
            specs = data.get("pipelines") or []
            if not specs:
                self._add("p1", "工作流 1", _empty_config())
            for spec in specs:
                if not isinstance(spec, dict):
                    continue
                eid = str(spec.get("id") or _new_id())
                cfg = spec.get("config") or _empty_config()
                self.entries[eid] = Entry(
                    id=eid,
                    name=str(spec.get("name") or eid),
                    config=cfg if isinstance(cfg, dict) else _empty_config(),
                    clone_of=str(spec.get("clone_of") or ""),
                )
            active = str(data.get("active") or "")
            self.active_id = active if active in self.entries else next(iter(self.entries))
        else:
            # 旧版单工作流配置
            cfg = data if isinstance(data, dict) else _empty_config()
            self.entries["p1"] = Entry(id="p1", name="工作流 1", config=cfg)
            self.active_id = "p1"

    def save(self) -> None:
        payload = {
            "version": 2,
            "active": self.active_id,
            "pipelines": [e.to_spec() for e in self.entries.values()],
        }
        self.config_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # -- 内部 --------------------------------------------------------------
    def _add(self, eid: str, name: str, config: dict, clone_of: str = "") -> Entry:
        entry = Entry(id=eid, name=name, config=config, clone_of=clone_of)
        self.entries[eid] = entry
        return entry

    def _get(self, pid: str) -> Entry:
        entry = self.entries.get(pid)
        if entry is None:
            raise KeyError(f"流水线不存在: {pid}")
        return entry

    DISPLAY_TYPES = ("WebDisplay", "WebDisplayH264")

    @classmethod
    def channels_of(cls, eid: str, config: dict) -> List[dict]:
        """计算该流水线里每个显示节点的实际推流通道（带流水线前缀，避免串台）。"""
        out = []
        for node in config.get("nodes", []):
            if node.get("type") not in cls.DISPLAY_TYPES:
                continue
            params = node.get("params") or {}
            raw = params.get("channel") or node.get("id")
            is_h264 = (node.get("type") == "WebDisplayH264"
                       or str(params.get("mode", "")).lower() == "h264")
            out.append({"node": node.get("id"), "channel": f"{eid}::{raw}",
                        "codec": "h264" if is_h264 else "jpeg"})
        return out

    def _prepared_config(self, entry: Entry, config: Optional[dict] = None) -> dict:
        cfg = copy.deepcopy(config if config is not None else entry.config)
        for node in cfg.get("nodes", []):
            if node.get("type") not in self.DISPLAY_TYPES:
                continue
            params = node.setdefault("params", {})
            raw = params.get("channel") or node.get("id")
            params["channel"] = f"{entry.id}::{raw}"
        return cfg

    def info(self, entry: Entry) -> dict:
        status = entry.pipeline.status() if entry.pipeline else {
            "running": False, "nodes": [], "edges": [],
        }
        return {
            "id": entry.id,
            "name": entry.name,
            "config": entry.config,
            "clone_of": entry.clone_of,
            "running": bool(status.get("running")),
            "status": status,
            "channels": self.channels_of(entry.id, entry.config),
        }

    # -- 公开操作 ----------------------------------------------------------
    def active(self) -> Entry:
        entry = self.entries.get(self.active_id or "")
        if entry is None and self.entries:
            self.active_id = next(iter(self.entries))
            entry = self.entries[self.active_id]
        if entry is None:
            entry = self._add("p1", "工作流 1", _empty_config())
            self.active_id = "p1"
        return entry

    def activate(self, pid: str) -> dict:
        self._get(pid)
        self.active_id = pid
        self.save()
        return self.summary()

    def list(self) -> dict:
        return {
            "active": self.active().id,
            "version": 2,
            "pipelines": [self.info(e) for e in self.entries.values()],
        }

    summary = list

    def create(self, name: str = "", config: Optional[dict] = None) -> dict:
        with self._lock:
            eid = _new_id()
            entry = self._add(eid, name or f"工作流 {len(self.entries) + 1}",
                              copy.deepcopy(config or _empty_config()))
            self.active_id = eid
            self.save()
            return self.info(entry)

    def clone(self, pid: str) -> dict:
        with self._lock:
            src = self._get(pid)
            eid = _new_id()
            entry = self._add(eid, f"{src.name} 副本", copy.deepcopy(src.config), clone_of=src.id)
            self.active_id = eid
            self.save()
            log("INFO", f"复制流水线 {src.id} → {eid}")
            return self.info(entry)

    def rename(self, pid: str, name: str) -> dict:
        with self._lock:
            entry = self._get(pid)
            entry.name = str(name)
            self.save()
            return self.info(entry)

    @staticmethod
    def _config_signature(config: dict):
        """忽略画布坐标 x/y，只比较节点/连线/参数，判断是否需要重启生效。"""
        nodes = tuple(sorted(
            (str(n.get("id")), str(n.get("type")),
             tuple(sorted((str(k), str(v)) for k, v in (n.get("params") or {}).items())))
            for n in config.get("nodes", [])))
        edges = tuple(sorted(tuple(map(str, e)) for e in config.get("edges", [])))
        return nodes, edges

    def save_config(self, pid: str, config: dict) -> dict:
        with self._lock:
            entry = self._get(pid)
            old_sig = self._config_signature(entry.config)
            running = bool(entry.pipeline and entry.pipeline.running)
            entry.config = copy.deepcopy(config)
            self.save()
            # 运行中改了节点/连线/参数时自动重启生效，避免画布仍是旧实例、新通道无画面
            if running and self._config_signature(entry.config) != old_sig:
                log("INFO", f"流水线 {entry.name}({pid}) 配置变更，自动重启生效")
                self.stop(pid)
                return self.start(pid)
            return self.info(entry)

    def remove(self, pid: str) -> bool:
        with self._lock:
            entry = self._get(pid)
            if entry.pipeline and entry.pipeline.running:
                entry.pipeline.stop()
            self.entries.pop(pid, None)
            if self.active_id == pid:
                self.active_id = next(iter(self.entries)) if self.entries else None
                if self.active_id is None:
                    new = self._add("p1", "工作流 1", _empty_config())
                    self.active_id = new.id
            self.save()
            log("INFO", f"删除流水线 {pid}")
            return True

    def start(self, pid: str, config: Optional[dict] = None) -> dict:
        with self._lock:
            entry = self._get(pid)
            if entry.pipeline and entry.pipeline.running:
                raise RuntimeError("该流水线已在运行")
            if config is not None:
                entry.config = copy.deepcopy(config)
            prepared = self._prepared_config(entry)
            from .nodes import load_all           # 确保节点类型已注册
            load_all()
            pipeline = Pipeline.from_config(prepared)
            pipeline.start()
            entry.pipeline = pipeline
            self.save()
            log("INFO", f"流水线 {entry.name}({pid}) 已启动，共 {len(pipeline.nodes)} 个节点")
            return self.info(entry)

    def stop(self, pid: str) -> dict:
        with self._lock:
            entry = self._get(pid)
            if entry.pipeline:
                entry.pipeline.stop()
                log("INFO", f"流水线 {entry.name}({pid}) 已停止")
            return self.info(entry)
