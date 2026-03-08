from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from piplines.sd_base_pipeline import StableDiffusionBasePipeline
from utils.dataset import load_prompts
from utils.io import append_jsonl, ensure_dir, load_yaml, save_json, save_yaml
from utils.logger import build_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline SD1.5 generation.")
    parser.add_argument("--config", type=str, required=True, help="YAML config path")
    parser.add_argument("--exp-name", type=str, default="sd15_base")
    parser.add_argument("--run-tag", type=str, default="baseline")
    parser.add_argument("--device", type=str, default=None, help="Override config device")
    return parser.parse_args()

"""
创建实验运行目录结构
"""
def resolve_run_dirs(exp_name: str, run_tag: str) -> dict[str, Path]:
    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{run_tag}"
    root = PROJECT_ROOT / "experiments" / exp_name / run_id
    return {
        "root": root,
        "images": ensure_dir(root / "images"),
        "metrics": ensure_dir(root / "metrics"),
        "configs": ensure_dir(root / "configs"),
        "logs": ensure_dir(root / "logs"),
        "artifacts": ensure_dir(root / "artifacts"),
    }

"""
加载配置
"""
def load_config(config_path: str) -> dict[str, Any]:
    return load_yaml(config_path)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    dirs = resolve_run_dirs(args.exp_name, args.run_tag)
    logger = build_logger("run_sd", dirs["logs"] / "run.log")

    if args.device:
        cfg["device"] = args.device

    prompts = load_prompts(cfg["prompt_file"], limit=cfg.get("num_samples"))
    if not prompts:
        raise ValueError("No prompts loaded")
    
    #获取种子列表
    seeds = cfg.get("seeds")
    if not seeds:
        base_seed = int(cfg.get("seed", 42))
        seeds = [base_seed + i for i in range(len(prompts))]
    if len(seeds) < len(prompts):
        raise ValueError("Length of seeds must be >= number of prompts")

    save_yaml(cfg, dirs["configs"] / "resolved_config.yaml")
    save_json({"prompts": prompts, "seeds": seeds[: len(prompts)]}, dirs["artifacts"] / "input_snapshot.json")

    logger.info("Initializing SD pipeline...")

    pipeline = StableDiffusionBasePipeline(
        model_id=cfg["model_id"],
        device=cfg.get("device", "cuda"),
        torch_dtype=cfg.get("torch_dtype", "float16"),
        revision=cfg.get("revision"),
        use_safetensors=bool(cfg.get("use_safetensors", True)),
    )

    manifest_path = dirs["artifacts"] / "generation_manifest.jsonl"
    failed_path = dirs["logs"] / "failed_cases.jsonl"

    logger.info("Start generation: %d samples", len(prompts))
    # 生成
    for idx, sample in enumerate(prompts):
        prompt = sample["prompt"]
        seed = int(seeds[idx])
        image_name = f"{idx:04d}_seed{seed}.png"
        image_path = dirs["images"] / image_name
        try:
            result = pipeline.generate(
                prompt=prompt,
                seed=seed,
                negative_prompt=str(cfg.get("negative_prompt", "")),
                num_inference_steps=int(cfg.get("num_inference_steps", 30)),
                guidance_scale=float(cfg.get("guidance_scale", 7.5)),
                height=int(cfg.get("height", 512)),
                width=int(cfg.get("width", 512)),
            )
            result.image.save(image_path)
            record = {
                "index": idx,
                "id": sample.get("id", idx),
                "prompt": prompt,
                "seed": seed,
                "image_path": os.path.relpath(image_path, PROJECT_ROOT),
            }
            append_jsonl(record, manifest_path)
            logger.info("Generated %s", image_name)
        except Exception as exc:  # noqa: BLE001
            fail = {"index": idx, "id": sample.get("id", idx), "prompt": prompt, "seed": seed, "error": str(exc)}
            append_jsonl(fail, failed_path)
            logger.exception("Failed sample idx=%d", idx)

    summary = {
        "exp_name": args.exp_name,
        "run_id": dirs["root"].name,
        "config": str(Path(args.config)),
        "manifest_path": str(manifest_path),
        "failed_cases_path": str(failed_path),
    }
    save_json(summary, dirs["artifacts"] / "run_summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
