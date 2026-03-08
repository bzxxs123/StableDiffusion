from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from diffusers import StableDiffusionPipeline

# 结果类
@dataclass
class SDGenerateResult:
    image: Any
    seed: int
    prompt: str
    num_inference_steps: int
    guidance_scale: float


class StableDiffusionBasePipeline:
    def __init__(
        self,
        model_id: str,
        device: str = "cuda",
        torch_dtype: str = "float16",
        revision: str | None = None,
        use_safetensors: bool = True,
    ) -> None:
        self.device = device
        dtype = torch.float16 if torch_dtype == "float16" else torch.float32
        self.pipeline = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            revision=revision,
            use_safetensors=use_safetensors,
        )
        self.pipeline = self.pipeline.to(device)
        if device == "cuda":
            self.pipeline.enable_attention_slicing()

    def generate(
        self,
        prompt: str,
        seed: int,
        negative_prompt: str = "",
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        height: int = 512,
        width: int = 512,
    ) -> SDGenerateResult:
        # 随机数生成器
        generator = torch.Generator(device=self.device).manual_seed(seed)
        out = self.pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt,
            generator=generator,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            height=height,
            width=width,
        )
        return SDGenerateResult(
            image=out.images[0],
            seed=seed,
            prompt=prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
        )
