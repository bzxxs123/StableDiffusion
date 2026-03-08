from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class ClipScorer:
    def __init__(self, model_id: str = "openai/clip-vit-base-patch32", device: str = "cuda") -> None:
        self.device = device
        self.model = CLIPModel.from_pretrained(model_id).to(device)
        self.processor = CLIPProcessor.from_pretrained(model_id)

    @torch.no_grad()
    def score(self, image_path: str | Path, prompt: str) -> float:
        image = Image.open(image_path).convert("RGB")
        # 把输入的text，image转化为张量格式
        inputs = self.processor(text=[prompt], images=image, return_tensors="pt", padding=True).to(self.device)
        # embedding文本和图像（**解包字典）
        outputs = self.model(**inputs)
        image_embeds = outputs.image_embeds / outputs.image_embeds.norm(p=2, dim=-1, keepdim=True)
        text_embeds = outputs.text_embeds / outputs.text_embeds.norm(p=2, dim=-1, keepdim=True)
        sim = (image_embeds * text_embeds).sum(dim=-1)
        return float(sim.item())

    def batch_score(self, items: Iterable[tuple[str | Path, str]]) -> list[float]:
        return [self.score(image_path, prompt) for image_path, prompt in items]
