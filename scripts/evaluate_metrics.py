from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from metrics.clip_score import ClipScorer
from metrics.fid import compute_fid
from metrics.hpsv2 import batch_compute_hpsv2
from utils.io import ensure_dir, load_yaml, save_json
from utils.logger import build_logger

"""
解析命令行参数,传入配置文件和运行目录
"""
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate generated images.")
    parser.add_argument("--config", required=True, type=str, help="YAML config path")
    parser.add_argument("--run-dir", required=True, type=str, help="Run directory under experiments")
    return parser.parse_args()

"""
读取JSONL文件,解析成字典,记录到records
"""
def load_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    metrics_dir = ensure_dir(run_dir / "metrics")
    log_path = run_dir / "logs" / "evaluate.log"
    logger = build_logger("evaluate_metrics", log_path)

    manifest_path = run_dir / "artifacts" / "generation_manifest.jsonl"
    records = load_manifest(manifest_path)
    if not records:
        raise ValueError("No generation records found for evaluation")

    device = cfg.get("device", "cuda")
    clip_model_id = cfg.get("clip_model_id", "openai/clip-vit-base-patch32")
    clip_scorer = ClipScorer(model_id=clip_model_id, device=device)
    enable_hpsv2 = bool(cfg.get("enable_hpsv2", True))
    hpsv2_version = str(cfg.get("hpsv2_version", "v2.1"))
    hps_root = cfg.get("hps_root") or os.environ.get("HPS_ROOT")

    clip_items = []
    for record in records:
        image_path = PROJECT_ROOT / record["image_path"]
        if image_path.exists():
            clip_items.append((image_path, record["prompt"]))
        else:
            logger.warning("Missing generated image: %s", image_path)

    clip_scores = clip_scorer.batch_score(clip_items)
    clip_summary = {
        "count": len(clip_scores),
        "mean": statistics.mean(clip_scores) if clip_scores else None,
        "std": statistics.pstdev(clip_scores) if len(clip_scores) > 1 else 0.0,
        "min": min(clip_scores) if clip_scores else None,
        "max": max(clip_scores) if clip_scores else None,
    }

    metrics_detail = {"clip_scores": clip_scores, "clip_summary": clip_summary}
    save_json(metrics_detail, metrics_dir / "clip_scores.json")

    summary: dict[str, Any] = {"clip": clip_summary}

    if enable_hpsv2:
        try:
            hps_scores = batch_compute_hpsv2(
                clip_items,
                hps_version=hpsv2_version,
                hps_root=hps_root,
            )
            hps_summary = {
                "count": len(hps_scores),
                "mean": statistics.mean(hps_scores) if hps_scores else None,
                "std": statistics.pstdev(hps_scores) if len(hps_scores) > 1 else 0.0,
                "min": min(hps_scores) if hps_scores else None,
                "max": max(hps_scores) if hps_scores else None,
                "version": hpsv2_version,
                "hps_root": hps_root,
            }
            save_json(
                {"hpsv2_scores": hps_scores, "hpsv2_summary": hps_summary},
                metrics_dir / "hpsv2_scores.json",
            )
            summary["hpsv2"] = hps_summary
        except Exception as exc:  # noqa: BLE001
            logger.warning("HPSv2 failed: %s", exc)
            summary["hpsv2"] = {
                "count": 0,
                "value": None,
                "version": hpsv2_version,
                "hps_root": hps_root,
                "error": str(exc),
            }
    else:
        summary["hpsv2"] = {
            "count": 0,
            "value": None,
            "version": hpsv2_version,
            "hps_root": hps_root,
            "error": "HPSv2 disabled by config",
        }

    real_image_dir = cfg.get("fid_real_image_dir")
    if real_image_dir:
        try:
            fid_value = compute_fid(real_image_dir, run_dir / "images", device=device)
            summary["fid"] = {"value": fid_value}
        except Exception as exc:  # noqa: BLE001
            logger.warning("FID failed: %s", exc)
            summary["fid"] = {"value": None, "error": str(exc)}
    else:
        summary["fid"] = {"value": None, "error": "fid_real_image_dir not configured"}

    save_json(summary, metrics_dir / "metrics_summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
