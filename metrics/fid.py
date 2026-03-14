from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision import transforms


def _collect_images(image_dir: str | Path) -> list[Path]:
    root = Path(image_dir)
    paths: list[Path] = []
    for pattern in ("*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG"):
        paths.extend(root.glob(pattern))
    return sorted(paths)


def compute_fid(real_dir: str | Path, fake_dir: str | Path, device: str = "cuda") -> float:
    metric = FrechetInceptionDistance(feature=2048).to(device)
    to_tensor = transforms.Compose([transforms.Resize((299, 299)), transforms.ToTensor()])

    real_paths = _collect_images(real_dir)
    fake_paths = _collect_images(fake_dir)
    if not real_paths or not fake_paths:
        raise ValueError("FID requires non-empty real_dir and fake_dir with image files (png/jpg/jpeg)")

    for path in real_paths:
        img = (to_tensor(Image.open(path).convert("RGB")) * 255).to(torch.uint8).unsqueeze(0).to(device)
        metric.update(img, real=True)

    for path in fake_paths:
        img = (to_tensor(Image.open(path).convert("RGB")) * 255).to(torch.uint8).unsqueeze(0).to(device)
        metric.update(img, real=False)

    return float(metric.compute().item())
