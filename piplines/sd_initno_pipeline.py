from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import random
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline
from diffusers.models.attention_processor import Attention


class AttentionStore:
    @staticmethod
    def empty_store() -> dict[str, list[torch.Tensor]]:
        return {
            "down_cross": [],
            "mid_cross": [],
            "up_cross": [],
            "down_self": [],
            "mid_self": [],
            "up_self": [],
        }

    def __init__(self, attn_res: tuple[int, int]) -> None:
        """
        attn_res: attention map spatial resolution (latent H x latent W).
        """
        self.attn_res = attn_res
        self.num_att_layers = -1
        self.cur_att_layer = 0
        self.step_store = self.empty_store()
        self.attention_store: dict[str, list[torch.Tensor]] = {}

    def reset(self) -> None:
        self.cur_att_layer = 0
        self.step_store = self.empty_store()
        self.attention_store = {}

    def __call__(self, attn: torch.Tensor, is_cross: bool, place_in_unet: str) -> None:
        """
        Called by custom attention processor every attention layer forward.
        We keep only layers matching target spatial resolution for score computation.
        """
        key = f"{place_in_unet}_{'cross' if is_cross else 'self'}"
        if self.cur_att_layer >= 0 and attn.shape[1] == np.prod(self.attn_res):
            self.step_store[key].append(attn)

        self.cur_att_layer += 1
        if self.cur_att_layer == self.num_att_layers:
            self.cur_att_layer = 0
            self.attention_store = self.step_store
            self.step_store = self.empty_store()

    def aggregate_attention(self, from_where: tuple[str, ...], is_cross: bool) -> torch.Tensor:
        """
        Aggregate multi-layer/multi-head attention into one map tensor.
        """
        out = []
        attn_maps = self.attention_store
        for location in from_where:
            for item in attn_maps.get(f"{location}_{'cross' if is_cross else 'self'}", []):
                maps = item.reshape(-1, self.attn_res[0], self.attn_res[1], item.shape[-1])
                out.append(maps)
        if not out:
            raise RuntimeError("No attention maps captured. Check attention hooks or resolution.")
        out_cat = torch.cat(out, dim=0)
        return out_cat.sum(0) / out_cat.shape[0]


class InitNOAttnProcessor:
    def __init__(self, attn_store: AttentionStore, place_in_unet: str) -> None:
        self.attn_store = attn_store
        self.place_in_unet = place_in_unet

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Custom attention processor to intercept attention probabilities
        while keeping original UNet attention behavior unchanged.
        """
        batch_size, sequence_length, _ = hidden_states.shape
        attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)

        query = attn.to_q(hidden_states)
        is_cross = encoder_hidden_states is not None
        encoder_hidden_states = encoder_hidden_states if encoder_hidden_states is not None else hidden_states
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        attention_probs = attn.get_attention_scores(query, key, attention_mask)
        if attention_probs.requires_grad:
            self.attn_store(attention_probs, is_cross, self.place_in_unet)

        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states


@dataclass
class InitNOResult:
    image: Any
    optimized_latents: torch.Tensor
    trace: list[dict[str, float | int | bool]]
    success: bool
    seed: int
    prompt: str


class StableDiffusionInitNOPipeline:
    def __init__(
        self,
        model_id: str,
        device: str = "cuda",
        torch_dtype: str = "float16",
        revision: str | None = None,
        use_safetensors: bool = True,
    ) -> None:
        """
        Wrapper around StableDiffusionPipeline with INITNO optimization utilities.
        """
        self.device = device
        dtype = torch.float16 if torch_dtype == "float16" else torch.float32
        self.pipeline = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            revision=revision,
            use_safetensors=use_safetensors,
        ).to(device)
        self.pipeline.enable_attention_slicing()

        self._orig_attn_processors = dict(self.pipeline.unet.attn_processors)
        self.attn_store: AttentionStore | None = None

    def get_token_map(self, prompt: str) -> dict[int, str]:
        """Return tokenizer index -> decoded token mapping for manual token selection."""
        token_ids = self.pipeline.tokenizer(prompt, return_tensors="pt").input_ids[0].tolist()
        return {i: self.pipeline.tokenizer.decode([token_id]) for i, token_id in enumerate(token_ids)}

    def _register_attention_control(self, attn_res: tuple[int, int]) -> None:
        """Inject custom attention processors into UNet for score extraction."""
        self.attn_store = AttentionStore(attn_res=attn_res)
        attn_procs = {}
        cross_att_count = 0
        for name in self.pipeline.unet.attn_processors.keys():
            if name.startswith("mid_block"):
                place = "mid"
            elif name.startswith("up_blocks"):
                place = "up"
            elif name.startswith("down_blocks"):
                place = "down"
            else:
                place = "mid"
            cross_att_count += 1
            attn_procs[name] = InitNOAttnProcessor(self.attn_store, place)
        self.pipeline.unet.set_attn_processor(attn_procs)
        self.attn_store.num_att_layers = cross_att_count

    def _restore_attention_control(self) -> None:
        """Restore original UNet attention processors after optimization."""
        self.pipeline.unet.set_attn_processor(self._orig_attn_processors)

    @staticmethod
    def _smooth_attention(attn_map: torch.Tensor, kernel_size: int, sigma: float) -> torch.Tensor:
        """
        Small Gaussian smoothing used in paper-style attention post-processing.
        """
        if kernel_size <= 1:
            return attn_map
        coords = torch.arange(kernel_size, device=attn_map.device) - kernel_size // 2
        xx, yy = torch.meshgrid(coords, coords, indexing="ij")
        kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma * sigma))
        kernel = kernel / kernel.sum()
        kernel = kernel.view(1, 1, kernel_size, kernel_size)
        x = F.pad(attn_map.unsqueeze(0).unsqueeze(0), (kernel_size // 2,) * 4, mode="reflect")
        return F.conv2d(x, kernel).squeeze(0).squeeze(0)

    def _compute_scores(
        self,
        token_indices: list[int],
        smooth_kernel: int,
        smooth_sigma: float,
        topk: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Build INITNO scoring signals from captured attention:
        - s_cross: cross-attention response score (lower is better)
        - s_self:  self-attention conflict score (lower is better)
        """
        assert self.attn_store is not None
        cross_maps = self.attn_store.aggregate_attention(from_where=("down", "mid", "up"), is_cross=True)
        self_maps = self.attn_store.aggregate_attention(from_where=("down", "mid", "up"), is_cross=False)

        # Remove BOS/EOS like paper implementation style.
        if cross_maps.shape[-1] > 2:
            cross_maps = cross_maps[:, :, 1:-1]
            shifted = [max(0, idx - 1) for idx in token_indices]
        else:
            shifted = token_indices

        cross_scores = []
        self_masks = []
        for idx in shifted:
            idx = min(idx, cross_maps.shape[-1] - 1)
            token_cross = torch.softmax(cross_maps[:, :, idx] * 100.0, dim=-1)
            token_cross = self._smooth_attention(token_cross, kernel_size=smooth_kernel, sigma=smooth_sigma)
            cross_scores.append(1.0 - token_cross.max())

            flat = token_cross.reshape(-1)
            k = min(topk, flat.numel())
            topk_idx = torch.topk(flat, k=k, largest=True).indices
            token_self = []
            for flat_i in topk_idx:
                x = flat_i // self_maps.shape[1]
                y = flat_i % self_maps.shape[1]
                m = self_maps[x, y].view(self_maps.shape[0], self_maps.shape[1])
                m = self._smooth_attention(m, kernel_size=smooth_kernel, sigma=smooth_sigma)
                m = (m - m.min()) / (m.max() - m.min() + 1e-6)
                token_self.append(m)
            token_self_mean = sum(token_self) / len(token_self)
            th = token_self_mean.mean()
            self_masks.append((token_self_mean > th).float())

        s_cross = torch.stack(cross_scores).mean()
        if len(self_masks) <= 1:
            s_self = torch.tensor(0.0, device=s_cross.device, dtype=s_cross.dtype)
        else:
            overlaps = []
            for m1, m2 in combinations(self_masks, 2):
                inter = (m1 * m2).sum()
                union = ((m1 + m2) > 0).float().sum() + 1e-6
                overlaps.append(inter / union)
            s_self = torch.stack(overlaps).mean()
        return s_cross, s_self

    @staticmethod
    def _kl_loss(mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """KL( N(mu, sigma^2) || N(0,1) ) element-wise term."""
        sigma_sq = sigma.pow(2) + 1e-8
        return 0.5 * (mu.pow(2) + sigma_sq - torch.log(sigma_sq) - 1.0)

    def optimize_initial_noise(
        self,
        prompt: str,
        token_indices: list[int],
        seed: int,
        negative_prompt: str = "",
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        height: int = 512,
        width: int = 512,
        tau_cross: float = 0.2,
        tau_self: float = 0.3,
        max_step: int = 50,
        max_round: int = 5,
        opt_lr: float = 1e-2,
        lambda_cross: float = 1.0,
        lambda_self: float = 1.0,
        lambda_kl: float = 500.0,
        smooth_kernel: int = 3,
        smooth_sigma: float = 0.5,
        golden_seed_pool: list[int] | None = None,
        golden_seed_sampling: str = "random",
    ) -> tuple[torch.Tensor, list[dict[str, float | int | bool]], bool]:
        """
        Core INITNO optimization loop.

        Paper-aligned key points:
        - optimize distribution parameters (mu, sigma), not direct latent additive update
        - joint loss = cross + self + KL
        - valid-region thresholds (tau_cross, tau_self)
        - max_step/max_round and noise-pool fallback

        Golden-seed coupling:
        - if golden_seed_pool is provided, each round chooses an init_seed
          from that pool (random or fixed_first policy).
        """
        batch_size = 1
        rng = random.Random(seed)

        self.pipeline.scheduler.set_timesteps(num_inference_steps, device=self.device)
        t = self.pipeline.scheduler.timesteps[0]
        lat_h = height // 8
        lat_w = width // 8
        attn_res = (lat_h, lat_w)

        self._register_attention_control(attn_res=attn_res)
        trace: list[dict[str, float | int | bool]] = []
        pool: list[tuple[float, torch.Tensor]] = []
        success = False
        best_latent: torch.Tensor | None = None

        try:
            for round_idx in range(max_round):
                init_seed = seed
                if golden_seed_pool:
                    # V1 strategy: random sample from selected golden seed pool.
                    if golden_seed_sampling == "random":
                        init_seed = int(rng.choice(golden_seed_pool))
                    elif golden_seed_sampling == "fixed_first":
                        init_seed = int(golden_seed_pool[0])
                    else:
                        raise ValueError(f"Unsupported golden_seed_sampling: {golden_seed_sampling}")

                round_gen = torch.Generator(device=self.device).manual_seed(init_seed)
                z0 = torch.randn((batch_size, 4, lat_h, lat_w), generator=round_gen, device=self.device, dtype=self.pipeline.unet.dtype)
                # Learnable distribution parameters initialized as in paper: mu=0, sigma=1.
                mu = torch.nn.Parameter(torch.zeros(1, device=self.device, dtype=z0.dtype))
                sigma = torch.nn.Parameter(torch.ones(1, device=self.device, dtype=z0.dtype))
                optimizer = torch.optim.Adam([mu, sigma], lr=opt_lr)

                for step_idx in range(max_step):
                    optimizer.zero_grad()
                    z_hat = mu + sigma * z0

                    prompt_embeds, neg_prompt_embeds = self.pipeline.encode_prompt(
                        prompt=prompt,
                        device=self.device,
                        num_images_per_prompt=1,
                        do_classifier_free_guidance=True,
                        negative_prompt=negative_prompt,
                    )
                    text_embeds = torch.cat([neg_prompt_embeds, prompt_embeds], dim=0)

                    self.attn_store.reset()
                    latent_in = torch.cat([z_hat] * 2, dim=0)
                    latent_in = self.pipeline.scheduler.scale_model_input(latent_in, t)
                    _ = self.pipeline.unet(
                        latent_in,
                        t,
                        encoder_hidden_states=text_embeds,
                        return_dict=False,
                    )[0]

                    s_cross, s_self = self._compute_scores(
                        token_indices=token_indices,
                        smooth_kernel=smooth_kernel,
                        smooth_sigma=smooth_sigma,
                    )

                    valid = (s_cross < tau_cross) and (s_self < tau_self)
                    l_cross = s_cross
                    l_self = s_self
                    l_kl = self._kl_loss(mu, sigma).mean()
                    l_joint = lambda_cross * l_cross + lambda_self * l_self + lambda_kl * l_kl

                    record = {
                        "round": round_idx,
                        "init_seed": int(init_seed),
                        "step": step_idx,
                        "s_cross": float(s_cross.detach().item()),
                        "s_self": float(s_self.detach().item()),
                        "l_joint": float(l_joint.detach().item()),
                        "l_kl": float(l_kl.detach().item()),
                        "valid": bool(valid),
                    }
                    trace.append(record)
                    pool.append((record["s_cross"] + record["s_self"], z_hat.detach().clone()))

                    if valid:
                        best_latent = z_hat.detach().clone()
                        success = True
                        break

                    if torch.isnan(l_joint) or torch.isinf(l_joint):
                        # Safety stop on numerical instability.
                        break

                    l_joint.backward()
                    optimizer.step()

                if success:
                    break

            if best_latent is None:
                if not pool:
                    raise RuntimeError("Optimization failed and no candidate in noise pool.")
                # Paper fallback: choose candidate minimizing (S_cross + S_self).
                pool.sort(key=lambda x: x[0])
                best_latent = pool[0][1]

            return best_latent, trace, success
        finally:
            self._restore_attention_control()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def generate_with_latents(
        self,
        prompt: str,
        latents: torch.Tensor,
        negative_prompt: str = "",
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        height: int = 512,
        width: int = 512,
    ) -> Any:
        """Run standard SD denoising from externally provided initial latents."""
        out = self.pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt,
            latents=latents,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            height=height,
            width=width,
        )
        return out.images[0]

    def optimize_and_generate(
        self,
        prompt: str,
        token_indices: list[int],
        seed: int,
        **kwargs: Any,
    ) -> InitNOResult:
        """
        Convenience wrapper:
        1) optimize initial latents
        2) generate final image from optimized latents
        3) return image + trace + success flag
        """
        z_hat, trace, success = self.optimize_initial_noise(
            prompt=prompt,
            token_indices=token_indices,
            seed=seed,
            **kwargs,
        )
        image = self.generate_with_latents(
            prompt=prompt,
            latents=z_hat,
            negative_prompt=str(kwargs.get("negative_prompt", "")),
            num_inference_steps=int(kwargs.get("num_inference_steps", 30)),
            guidance_scale=float(kwargs.get("guidance_scale", 7.5)),
            height=int(kwargs.get("height", 512)),
            width=int(kwargs.get("width", 512)),
        )
        return InitNOResult(
            image=image,
            optimized_latents=z_hat,
            trace=trace,
            success=success,
            seed=seed,
            prompt=prompt,
        )
