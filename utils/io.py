from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

'''
创建文件
'''
def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target

'''
读取YAML配置文件
'''
def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a dict: {path}")
    return data

'''
保存YAML配置(运行完后检查)
'''
def save_yaml(data: dict[str, Any], path: str | Path) -> None:
    out = Path(path)
    ensure_dir(out.parent)
    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

'''
加载json
'''
def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)

'''
保存json
'''
def save_json(data: Any, path: str | Path) -> None:
    out = Path(path)
    ensure_dir(out.parent)
    with out.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

'''
实验日志记录函数
'''
def append_jsonl(record: dict[str, Any], path: str | Path) -> None:
    out = Path(path)
    ensure_dir(out.parent)
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
