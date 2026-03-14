from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from utils.io import ensure_dir, load_json, save_json


@dataclass
class SeedMetric:
    """
    Canonical per-seed metric record used by seed search/export.

    Notes:
    - fid: lower is better
    - hpsv2: higher is better
    - error: optional error message if this seed failed in any stage
    """
    seed: int
    fid: float | None
    hpsv2: float | None
    num_images: int
    error: str | None = None


def build_candidate_seeds(start: int, end: int) -> list[int]:
    """
    Build a closed integer interval [start, end] as candidate seed list.
    """
    if end < start:
        raise ValueError("candidate_seed_end must be >= candidate_seed_start")
    return list(range(start, end + 1))


def _valid_fid(metric: dict[str, Any]) -> bool:
    """A seed is FID-valid only if FID exists and no global error is recorded."""
    return metric.get("fid") is not None and metric.get("error") is None


def _valid_hps(metric: dict[str, Any]) -> bool:
    """A seed is HPS-valid only if HPSv2 exists and no global error is recorded."""
    return metric.get("hpsv2") is not None and metric.get("error") is None


def rank_seeds(seed_metrics: dict[int, dict[str, Any]]) -> dict[str, list[int]]:
    """
    Produce two rankings from collected metrics:
    - fid: ascending (smaller is better)
    - hpsv2: descending (larger is better)
    """
    fid_rank = sorted([seed for seed, m in seed_metrics.items() if _valid_fid(m)], key=lambda s: seed_metrics[s]["fid"])
    hps_rank = sorted([seed for seed, m in seed_metrics.items() if _valid_hps(m)], key=lambda s: seed_metrics[s]["hpsv2"], reverse=True)
    return {"fid": fid_rank, "hpsv2": hps_rank}


def select_golden_seeds(seed_metrics: dict[int, dict[str, Any]], top_k_fid: int, top_k_hpsv2: int) -> dict[str, Any]:
    """
    Paper-aligned selection rule:
    golden = Top-K(FID) intersection Top-K(HPSv2).
    """
    ranks = rank_seeds(seed_metrics)
    top_fid = set(ranks["fid"][:top_k_fid])
    top_hps = set(ranks["hpsv2"][:top_k_hpsv2])
    golden = sorted(top_fid.intersection(top_hps))
    return {
        "golden_seeds": golden,
        "top_fid_seeds": sorted(top_fid),
        "top_hpsv2_seeds": sorted(top_hps),
        "top_k_fid": top_k_fid,
        "top_k_hpsv2": top_k_hpsv2,
    }


def export_seed_ranking_csv(seed_metrics: dict[int, dict[str, Any]], output_path: str | Path) -> None:
    """
    Export a human-readable table with both raw metrics and rank positions.
    This is useful for thesis reporting and manual inspection.
    """
    out = Path(output_path)
    ensure_dir(out.parent)

    ranks = rank_seeds(seed_metrics)
    fid_pos = {seed: i + 1 for i, seed in enumerate(ranks["fid"])}
    hps_pos = {seed: i + 1 for i, seed in enumerate(ranks["hpsv2"])}

    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["seed", "fid", "hpsv2", "num_images", "error", "fid_rank", "hpsv2_rank"],
        )
        writer.writeheader()
        for seed in sorted(seed_metrics.keys()):
            metric = seed_metrics[seed]
            writer.writerow(
                {
                    "seed": seed,
                    "fid": metric.get("fid"),
                    "hpsv2": metric.get("hpsv2"),
                    "num_images": metric.get("num_images"),
                    "error": metric.get("error"),
                    "fid_rank": fid_pos.get(seed),
                    "hpsv2_rank": hps_pos.get(seed),
                }
            )


def save_seed_artifacts(
    seed_metrics: dict[int, dict[str, Any]],
    golden_result: dict[str, Any],
    artifacts_dir: str | Path,
) -> None:
    """
    Persist all seed-search artifacts in one place.
    """
    artifacts = Path(artifacts_dir)
    ensure_dir(artifacts)
    save_json(seed_metrics, artifacts / "seed_metrics.json")
    save_json(golden_result, artifacts / "golden_seeds.json")
    export_seed_ranking_csv(seed_metrics, artifacts / "seed_ranking.csv")


def load_golden_seed_candidates(golden_seeds_file: str | Path, pool_size: int | None = None) -> list[int]:
    """
    Load golden seed candidates from file and optionally truncate to first N.

    Supported file formats:
    - {"golden_seeds": [..]}
    - [..]

    Why this function exists:
    - Keep INITNO scripts independent from JSON schema details.
    - Make "use first N golden seeds" a single, reusable operation.
    """
    data = load_json(golden_seeds_file)
    if isinstance(data, dict):
        seeds = data.get("golden_seeds", [])
    elif isinstance(data, list):
        seeds = data
    else:
        raise ValueError(f"Invalid golden seed file format: {golden_seeds_file}")

    parsed = [int(x) for x in seeds]
    if pool_size is not None and pool_size > 0:
        return parsed[:pool_size]
    return parsed
