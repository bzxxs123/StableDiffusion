from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable


def _normalize_score(raw_score: object) -> float:
    if isinstance(raw_score, (int, float)):
        return float(raw_score)
    if hasattr(raw_score, "tolist"):
        values = raw_score.tolist()
        if isinstance(values, list):
            if not values:
                raise ValueError("Empty HPSv2 score output")
            return float(values[0])
        return float(values)
    if isinstance(raw_score, list):
        if not raw_score:
            raise ValueError("Empty HPSv2 score output")
        return float(raw_score[0])
    raise TypeError(f"Unsupported HPSv2 score type: {type(raw_score)!r}")


def compute_hpsv2(
    image_path: str | Path,
    prompt: str,
    hps_version: str = "v2.1",
    hps_root: str | Path | None = None,
) -> float:
    if hps_root:
        os.environ["HPS_ROOT"] = str(hps_root)

    try:
        import hpsv2
    except ImportError as exc:
        raise ImportError(
            "hpsv2 is not installed. Install it with `pip install hpsv2==1.2.0`."
        ) from exc

    score = hpsv2.score(str(Path(image_path)), prompt, hps_version=hps_version)
    return _normalize_score(score)


def batch_compute_hpsv2(
    items: Iterable[tuple[str | Path, str]],
    hps_version: str = "v2.1",
    hps_root: str | Path | None = None,
) -> list[float]:
    return [
        compute_hpsv2(image_path=image_path, prompt=prompt, hps_version=hps_version, hps_root=hps_root)
        for image_path, prompt in items
    ]
