from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from piplines.sd_initno_pipeline import StableDiffusionInitNOPipeline
from utils.dataset import load_prompts
from utils.io import append_jsonl, ensure_dir, load_yaml, save_json, save_yaml
from utils.logger import build_logger
from utils.seed_pool import load_golden_seed_candidates


def parse_args() -> argparse.Namespace:
    """CLI for batch INITNO execution over a prompt file."""
    parser = argparse.ArgumentParser(description="Run INITNO pipeline for prompt list.")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--exp-name", default="sd_initno", type=str)
    parser.add_argument("--run-tag", default="batch", type=str)
    parser.add_argument("--device", default=None, type=str)
    return parser.parse_args()


def resolve_run_dirs(exp_name: str, run_tag: str) -> dict[str, Path]:
    """
    Create a run directory with the same layout style as other project scripts.
    This keeps experiment outputs easy to compare and trace.
    """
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


def _parse_indices(value: Any) -> list[int]:
    """
    Parse token indices from either:
    - list[int]
    - comma-separated string
    """
    if isinstance(value, list):
        return [int(x) for x in value]
    if isinstance(value, str):
        return [int(x.strip()) for x in value.split(",") if x.strip()]
    raise ValueError(f"Invalid token_indices: {value}")


def main() -> None:
    """
    Batch INITNO driver.

    High-level flow:
    1) Load config/prompts/seeds
    2) Optionally load golden seed pool (for initialization coupling)
    3) For each prompt: optimize initial noise -> generate image -> save artifacts
    4) Save manifest and failure logs
    """
    args = parse_args()
    cfg = load_yaml(args.config)
    dirs = resolve_run_dirs(args.exp_name, args.run_tag)
    logger = build_logger("run_sd_initno", dirs["logs"] / "run.log")

    if args.device:
        cfg["device"] = args.device

    prompts = load_prompts(cfg["prompt_file"], limit=cfg.get("num_samples"))
    if not prompts:
        raise ValueError("No prompts loaded for INITNO run")

    seeds = cfg.get("seeds")
    if not seeds:
        base_seed = int(cfg.get("seed", 42))
        seeds = [base_seed + i for i in range(len(prompts))]
    if len(seeds) < len(prompts):
        raise ValueError("Length of seeds must be >= number of prompts")

    save_yaml(cfg, dirs["configs"] / "resolved_config.yaml")
    save_json({"prompts": prompts, "seeds": seeds[: len(prompts)]}, dirs["artifacts"] / "input_snapshot.json")

    golden_seed_pool: list[int] = []
    if bool(cfg.get("use_golden_seed_init", False)):
        # If enabled, INITNO will initialize each round from a seed sampled
        # from this precomputed golden pool (instead of pure random seed only).
        golden_file = cfg.get("golden_seeds_file")
        if not golden_file:
            raise ValueError("use_golden_seed_init=true requires golden_seeds_file in config")
        golden_file = str((PROJECT_ROOT / golden_file).resolve()) if not Path(golden_file).is_absolute() else golden_file
        golden_seed_pool = load_golden_seed_candidates(
            golden_seeds_file=golden_file,
            pool_size=int(cfg.get("golden_seed_pool_size", 100)),
        )
        if not golden_seed_pool:
            raise ValueError(f"No golden seeds loaded from: {golden_file}")

    pipe = StableDiffusionInitNOPipeline(
        model_id=cfg["model_id"],
        device=cfg.get("device", "cuda"),
        torch_dtype=cfg.get("torch_dtype", "float16"),
        revision=cfg.get("revision"),
        use_safetensors=bool(cfg.get("use_safetensors", True)),
    )

    manifest_path = dirs["artifacts"] / "generation_manifest.jsonl"
    failed_path = dirs["logs"] / "failed_cases.jsonl"
    trace_dir = ensure_dir(dirs["artifacts"] / "trace")

    for idx, sample in enumerate(prompts):
        prompt = sample["prompt"]
        seed = int(seeds[idx])
        try:
            # V1 contract: token indices are manually provided per-sample or via config default.
            if "token_indices" in sample:
                token_indices = _parse_indices(sample["token_indices"])
            else:
                token_indices = _parse_indices(cfg.get("default_token_indices", []))
            if not token_indices:
                raise ValueError("token_indices missing (sample.token_indices or config.default_token_indices)")

            # TODO(v2): automatic target token extraction and multi-subject handling.
            result = pipe.optimize_and_generate(
                prompt=prompt,
                token_indices=token_indices,
                seed=seed,
                negative_prompt=str(cfg.get("negative_prompt", "")),
                num_inference_steps=int(cfg.get("num_inference_steps", 30)),
                guidance_scale=float(cfg.get("guidance_scale", 7.5)),
                height=int(cfg.get("height", 512)),
                width=int(cfg.get("width", 512)),
                tau_cross=float(cfg.get("tau_cross", 0.2)),
                tau_self=float(cfg.get("tau_self", 0.3)),
                max_step=int(cfg.get("max_step", 50)),
                max_round=int(cfg.get("max_round", 5)),
                opt_lr=float(cfg.get("opt_lr", 1e-2)),
                lambda_cross=float(cfg.get("lambda_cross", 1.0)),
                lambda_self=float(cfg.get("lambda_self", 1.0)),
                lambda_kl=float(cfg.get("lambda_kl", 500.0)),
                smooth_kernel=int(cfg.get("gaussian_smooth_kernel", 3)),
                smooth_sigma=float(cfg.get("gaussian_smooth_sigma", 0.5)),
                golden_seed_pool=golden_seed_pool,
                golden_seed_sampling=str(cfg.get("golden_seed_sampling", "random")),
            )

            image_name = f"{idx:04d}_seed{seed}.png"
            image_path = dirs["images"] / image_name
            result.image.save(image_path)
            # Store both optimized noise and optimization trace for later analysis.
            torch.save(result.optimized_latents.detach().cpu(), trace_dir / f"{idx:04d}_seed{seed}_noise.pt")
            save_json(result.trace, trace_dir / f"{idx:04d}_seed{seed}_trace.json")

            append_jsonl(
                {
                    "index": idx,
                    "id": sample.get("id", idx),
                    "prompt": prompt,
                    "token_indices": token_indices,
                    "seed": seed,
                    "success": result.success,
                    # This flag helps distinguish runs with/without golden-seed initialization.
                    "use_golden_seed_init": bool(cfg.get("use_golden_seed_init", False)),
                    "image_path": os.path.relpath(image_path, PROJECT_ROOT),
                },
                manifest_path,
            )
            logger.info("Generated initno image idx=%d seed=%d", idx, seed)
        except Exception as exc:  # noqa: BLE001
            append_jsonl(
                {
                    "index": idx,
                    "id": sample.get("id", idx),
                    "prompt": prompt,
                    "seed": seed,
                    "error": str(exc),
                },
                failed_path,
            )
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
