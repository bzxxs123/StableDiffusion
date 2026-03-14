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
from utils.io import ensure_dir, load_yaml, save_json, save_yaml
from utils.logger import build_logger
from utils.seed_pool import load_golden_seed_candidates


def parse_args() -> argparse.Namespace:
    """CLI for single-sample INITNO debugging/analysis."""
    parser = argparse.ArgumentParser(description="Optimize initial noise for one prompt (INITNO).")
    parser.add_argument("--config", required=True, type=str, help="Path to initno yaml.")
    parser.add_argument("--prompt", required=True, type=str, help="Input prompt.")
    parser.add_argument("--token-indices", required=True, type=str, help="Comma-separated token indices, e.g. 2,5")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-tag", type=str, default="single")
    return parser.parse_args()


def _parse_token_indices(raw: str) -> list[int]:
    """Parse comma-separated token indices, e.g. '2,5' -> [2, 5]."""
    indices = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not indices:
        raise ValueError("token-indices is empty")
    return indices


def _resolve_dirs(run_tag: str) -> dict[str, Path]:
    """Create per-run output folders for a single INITNO experiment."""
    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{run_tag}"
    root = PROJECT_ROOT / "experiments" / "initno" / run_id
    return {
        "root": root,
        "images": ensure_dir(root / "images"),
        "configs": ensure_dir(root / "configs"),
        "logs": ensure_dir(root / "logs"),
        "artifacts": ensure_dir(root / "artifacts"),
    }


def main() -> None:
    """
    Single INITNO execution flow:
    1) Load config and parse input prompt/token indices
    2) Optionally load golden seed pool
    3) Run optimize_and_generate
    4) Save image/noise/trace/summary for reproducibility
    """
    args = parse_args()
    cfg = load_yaml(args.config)
    token_indices = _parse_token_indices(args.token_indices)
    dirs = _resolve_dirs(args.run_tag)
    logger = build_logger("optimize_init_noise", dirs["logs"] / "optimize.log")

    save_yaml(cfg, dirs["configs"] / "resolved_config.yaml")
    save_json(
        {"prompt": args.prompt, "token_indices": token_indices, "seed": args.seed},
        dirs["artifacts"] / "input_snapshot.json",
    )

    golden_seed_pool: list[int] = []
    if bool(cfg.get("use_golden_seed_init", False)):
        # This connects INITNO with the golden-seed discovery stage.
        # We load pre-ranked seeds and keep only first N candidates.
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

    token_map = pipe.get_token_map(args.prompt)
    # Token map is stored to help manually verify token_indices correctness.
    save_json(token_map, dirs["artifacts"] / "token_map.json")
    logger.info("Token map: %s", token_map)

    # TODO(v2): automatic target token extraction for multi-subject prompts.
    result = pipe.optimize_and_generate(
        prompt=args.prompt,
        token_indices=token_indices,
        seed=args.seed,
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

    image_name = f"seed{args.seed}_initno.png"
    image_path = dirs["images"] / image_name
    result.image.save(image_path)
    # Persist optimized latent and full trace for thesis figures/ablation.
    torch.save(result.optimized_latents.detach().cpu(), dirs["artifacts"] / "optimized_noise.pt")
    save_json(result.trace, dirs["artifacts"] / "optimization_trace.json")

    summary: dict[str, Any] = {
        "run_dir": str(dirs["root"]),
        "image_path": os.path.relpath(image_path, PROJECT_ROOT),
        "seed": args.seed,
        "prompt": args.prompt,
        "token_indices": token_indices,
        "trace_steps": len(result.trace),
        "success": result.success,
        "use_golden_seed_init": bool(cfg.get("use_golden_seed_init", False)),
        "golden_seed_pool_size": len(golden_seed_pool),
    }
    save_json(summary, dirs["artifacts"] / "run_summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
