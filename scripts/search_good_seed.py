from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from metrics.fid import compute_fid
from metrics.hpsv2 import batch_compute_hpsv2
from piplines.sd_base_pipeline import StableDiffusionBasePipeline
from utils.dataset import load_prompts
from utils.io import append_jsonl, ensure_dir, load_json, load_yaml, save_json, save_yaml
from utils.logger import build_logger
from utils.seed_pool import build_candidate_seeds, save_seed_artifacts, select_golden_seeds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search golden seeds using FID + HPSv2 ranking intersection.")
    parser.add_argument("--config", required=True, type=str, help="Path to seed search YAML config.")
    parser.add_argument("--exp-name", default="seed_search", type=str)
    parser.add_argument("--run-tag", default="scaled", type=str)
    return parser.parse_args()


def resolve_run_dirs(exp_name: str, run_tag: str) -> dict[str, Path]:
    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{run_tag}"
    root = PROJECT_ROOT / "experiments" / exp_name / run_id
    return {
        "root": root,
        "images": ensure_dir(root / "images"),
        "validate_images": ensure_dir(root / "validate_images"),
        "metrics": ensure_dir(root / "metrics"),
        "configs": ensure_dir(root / "configs"),
        "logs": ensure_dir(root / "logs"),
        "artifacts": ensure_dir(root / "artifacts"),
    }


def _resolve_path(path_str: str | None) -> Path | None:
    if not path_str:
        return None
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


def _collect_seed_images(seed_dir: Path) -> list[Path]:
    return sorted([*seed_dir.glob("*.png"), *seed_dir.glob("*.jpg"), *seed_dir.glob("*.jpeg")])


def _generate_images_for_seed(
    pipeline: StableDiffusionBasePipeline,
    seed: int,
    prompts: list[dict[str, Any]],
    seed_dir: Path,
    cfg: dict[str, Any],
    logger_name: str,
    failed_samples_path: Path,
) -> list[Path]:
    logger = build_logger(logger_name, failed_samples_path.parent / "generation.log")
    ensure_dir(seed_dir)
    image_paths: list[Path] = []

    for idx, sample in enumerate(prompts):
        prompt = sample["prompt"]
        image_path = seed_dir / f"{idx:04d}_seed{seed}.png"
        if image_path.exists():
            image_paths.append(image_path)
            continue
        try:
            out = pipeline.generate(
                prompt=prompt,
                seed=seed,
                negative_prompt=str(cfg.get("negative_prompt", "")),
                num_inference_steps=int(cfg.get("num_inference_steps", 30)),
                guidance_scale=float(cfg.get("guidance_scale", 7.5)),
                height=int(cfg.get("height", 512)),
                width=int(cfg.get("width", 512)),
            )
            out.image.save(image_path)
            image_paths.append(image_path)
        except Exception as exc:  # noqa: BLE001
            append_jsonl(
                {
                    "seed": seed,
                    "index": idx,
                    "prompt": prompt,
                    "error": str(exc),
                },
                failed_samples_path,
            )
            logger.warning("Sample failed seed=%d idx=%d: %s", seed, idx, exc)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return image_paths


def _compute_seed_metrics(
    seed: int,
    image_paths: list[Path],
    prompts: list[dict[str, Any]],
    cfg: dict[str, Any],
    fid_real_dir: Path | None,
) -> dict[str, Any]:
    num_prompts_hps = int(cfg.get("num_prompts_hps", 32))
    num_prompts_fid = int(cfg.get("num_prompts_fid", 32))
    hpsv2_version = str(cfg.get("hpsv2_version", "v2.1"))
    hps_root = cfg.get("hps_root")
    enable_hpsv2 = bool(cfg.get("enable_hpsv2", True))

    metric: dict[str, Any] = {"seed": seed, "fid": None, "hpsv2": None, "num_images": len(image_paths), "error": None}

    try:
        if enable_hpsv2 and num_prompts_hps > 0:
            hps_items = [(image_paths[i], prompts[i]["prompt"]) for i in range(min(num_prompts_hps, len(image_paths)))]
            hps_scores = batch_compute_hpsv2(hps_items, hps_version=hpsv2_version, hps_root=hps_root)
            metric["hpsv2"] = float(mean(hps_scores)) if hps_scores else None
    except Exception as exc:  # noqa: BLE001
        metric["error"] = f"hpsv2_failed: {exc}"

    if fid_real_dir is not None:
        try:
            subset_dir = image_paths[0].parent / "_fid_subset"
            ensure_dir(subset_dir)
            for old in subset_dir.glob("*"):
                old.unlink()
            for p in image_paths[: min(num_prompts_fid, len(image_paths))]:
                target = subset_dir / p.name
                if not target.exists():
                    os.link(p, target) if hasattr(os, "link") else target.write_bytes(p.read_bytes())
            metric["fid"] = compute_fid(real_dir=fid_real_dir, fake_dir=subset_dir, device=cfg.get("device", "cuda"))
        except Exception as exc:  # noqa: BLE001
            message = f"fid_failed: {exc}"
            metric["error"] = message if metric["error"] is None else f"{metric['error']} | {message}"

    return metric


def _summarize_validation(records: list[dict[str, Any]], label: str) -> dict[str, Any]:
    fid_values = [r["fid"] for r in records if r.get("fid") is not None]
    hps_values = [r["hpsv2"] for r in records if r.get("hpsv2") is not None]
    return {
        "label": label,
        "count": len(records),
        "fid_mean": mean(fid_values) if fid_values else None,
        "fid_std": pstdev(fid_values) if len(fid_values) > 1 else 0.0 if fid_values else None,
        "hpsv2_mean": mean(hps_values) if hps_values else None,
        "hpsv2_std": pstdev(hps_values) if len(hps_values) > 1 else 0.0 if hps_values else None,
    }


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    dirs = resolve_run_dirs(args.exp_name, args.run_tag)
    logger = build_logger("search_good_seed", dirs["logs"] / "search_good_seed.log")

    save_yaml(cfg, dirs["configs"] / "resolved_config.yaml")

    prompts_search = load_prompts(cfg["prompt_file_search"], limit=cfg.get("num_prompts_search"))
    prompts_validate = load_prompts(cfg["prompt_file_validate"], limit=cfg.get("num_prompts_validate"))
    if not prompts_search:
        raise ValueError("prompt_file_search resolved to empty prompts")
    if not prompts_validate:
        raise ValueError("prompt_file_validate resolved to empty prompts")

    candidate_seeds = build_candidate_seeds(int(cfg["candidate_seed_start"]), int(cfg["candidate_seed_end"]))
    top_k_fid = int(cfg.get("top_k_fid", min(32, max(1, len(candidate_seeds) // 4))))
    top_k_hpsv2 = int(cfg.get("top_k_hpsv2", min(32, max(1, len(candidate_seeds) // 4))))
    fid_real_dir = _resolve_path(cfg.get("fid_real_image_dir"))
    if fid_real_dir is None:
        raise ValueError("fid_real_image_dir is required for golden seed search (paper method uses FID + HPSv2).")

    metrics_path = dirs["artifacts"] / "seed_metrics.json"
    seed_metrics: dict[int, dict[str, Any]] = {}
    if metrics_path.exists():
        loaded = load_json(metrics_path)
        seed_metrics = {int(k): v for k, v in loaded.items()}

    logger.info("Initializing SD pipeline")
    pipeline = StableDiffusionBasePipeline(
        model_id=cfg["model_id"],
        device=cfg.get("device", "cuda"),
        torch_dtype=cfg.get("torch_dtype", "float16"),
        revision=cfg.get("revision"),
        use_safetensors=bool(cfg.get("use_safetensors", True)),
    )

    failed_seed_path = dirs["logs"] / "failed_seeds.jsonl"
    failed_sample_path = dirs["logs"] / "failed_samples.jsonl"

    for seed in candidate_seeds:
        existing = seed_metrics.get(seed)
        if existing and existing.get("fid") is not None and existing.get("hpsv2") is not None and existing.get("error") is None:
            logger.info("Skip completed seed=%d", seed)
            continue

        logger.info("Processing seed=%d", seed)
        try:
            seed_dir = ensure_dir(dirs["images"] / f"seed_{seed:04d}")
            image_paths = _generate_images_for_seed(
                pipeline=pipeline,
                seed=seed,
                prompts=prompts_search,
                seed_dir=seed_dir,
                cfg=cfg,
                logger_name=f"seed_{seed}",
                failed_samples_path=failed_sample_path,
            )
            metric = _compute_seed_metrics(
                seed=seed,
                image_paths=image_paths,
                prompts=prompts_search,
                cfg=cfg,
                fid_real_dir=fid_real_dir,
            )
            seed_metrics[seed] = metric
            save_json(seed_metrics, metrics_path)
        except Exception as exc:  # noqa: BLE001
            append_jsonl({"seed": seed, "error": str(exc)}, failed_seed_path)
            logger.exception("Seed failed seed=%d", seed)

    golden_result = select_golden_seeds(seed_metrics=seed_metrics, top_k_fid=top_k_fid, top_k_hpsv2=top_k_hpsv2)
    save_seed_artifacts(seed_metrics=seed_metrics, golden_result=golden_result, artifacts_dir=dirs["artifacts"])

    golden_seeds = golden_result["golden_seeds"]
    if not golden_seeds:
        logger.warning("No golden seeds selected; skip validation")
        report = {"error": "no_golden_seeds", "golden_seeds": []}
        save_json(report, dirs["artifacts"] / "validation_report.json")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    random.seed(int(cfg.get("random_baseline_seed", 3407)))
    random_pool = [s for s in candidate_seeds if s not in golden_seeds]
    baseline_count = min(len(golden_seeds), len(random_pool))
    random_baseline_seeds = random.sample(random_pool, k=baseline_count) if baseline_count > 0 else []

    def evaluate_seed_group(seed_group: list[int], group_name: str) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for seed in seed_group:
            seed_dir = ensure_dir(dirs["validate_images"] / group_name / f"seed_{seed:04d}")
            paths = _generate_images_for_seed(
                pipeline=pipeline,
                seed=seed,
                prompts=prompts_validate,
                seed_dir=seed_dir,
                cfg=cfg,
                logger_name=f"validate_{group_name}_{seed}",
                failed_samples_path=failed_sample_path,
            )
            m = _compute_seed_metrics(seed=seed, image_paths=paths, prompts=prompts_validate, cfg=cfg, fid_real_dir=fid_real_dir)
            results.append(m)
        return results

    golden_validation = evaluate_seed_group(golden_seeds, "golden")
    random_validation = evaluate_seed_group(random_baseline_seeds, "random")

    validation_report = {
        "golden_seeds": golden_seeds,
        "random_baseline_seeds": random_baseline_seeds,
        "golden_summary": _summarize_validation(golden_validation, label="golden"),
        "random_summary": _summarize_validation(random_validation, label="random"),
        "golden_metrics": golden_validation,
        "random_metrics": random_validation,
    }
    save_json(validation_report, dirs["artifacts"] / "validation_report.json")

    output = {
        "run_dir": str(dirs["root"]),
        "num_candidate_seeds": len(candidate_seeds),
        "num_golden_seeds": len(golden_seeds),
        "top_k_fid": top_k_fid,
        "top_k_hpsv2": top_k_hpsv2,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
