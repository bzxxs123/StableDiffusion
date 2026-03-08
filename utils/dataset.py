from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

"""
标准化提示词记录
"""
def _normalize_prompt_record(record: Any, idx: int) -> dict[str, Any]:
    if isinstance(record, str):
        return {"id": idx, "prompt": record}
    if isinstance(record, dict) and "prompt" in record:
        normalized = dict(record)
        normalized.setdefault("id", idx)
        return normalized
    raise ValueError(f"Invalid prompt record at index {idx}: {record}")


"""
加载提示提
"""
def load_prompts(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    source = Path(path)
    # 文件扩展名
    suffix = source.suffix.lower()
    records: list[dict[str, Any]] = []

    if suffix == ".json":
        raw = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("JSON prompt file must be a list")
        records = [_normalize_prompt_record(item, i) for i, item in enumerate(raw)]
    elif suffix == ".jsonl":
        lines = source.read_text(encoding="utf-8").splitlines()
        parsed = [json.loads(line) for line in lines if line.strip()]
        records = [_normalize_prompt_record(item, i) for i, item in enumerate(parsed)]
    elif suffix == ".csv":
        with source.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if "prompt" not in (reader.fieldnames or []):
                raise ValueError("CSV prompt file must contain 'prompt' column")
            records = [_normalize_prompt_record(row, i) for i, row in enumerate(reader)]
    elif suffix == ".txt":
        lines = [line.strip() for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        records = [_normalize_prompt_record(line, i) for i, line in enumerate(lines)]
    else:
        raise ValueError(f"Unsupported prompt file type: {source}")

    if limit is not None:
        return records[:limit]
    return records
