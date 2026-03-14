# INITNO Design (Manual Token Indices, V1)

## Scope
- Implement INITNO core optimization in GI-Diffusion:
  - optimize initial noise in latent space via `mu` and `sigma`
  - joint loss: cross-attn + self-attn + KL alignment
  - valid-region check with `tau_cross` and `tau_self`
  - `max_step` + `max_round` + noise pool fallback
- V1 uses manual `token_indices` from prompt records/config.

## Paper Alignment
- Distribution optimization: `z_hat = mu + sigma * z0`
- Joint loss: `L = lambda_cross * L_cross + lambda_self * L_self + lambda_kl * L_kl`
- Search strategy:
  - if valid score found early, accept
  - otherwise pick best candidate in noise pool

## Files
- `piplines/sd_initno_pipeline.py`
- `scripts/optimize_init_noise.py`
- `scripts/run_sd_initno.py`
- `configs/initno.yaml`

## Outputs
- Single run:
  - optimized image
  - optimized latent tensor `.pt`
  - optimization trace `.json`
- Batch run:
  - images
  - per-sample trace/noise artifact
  - manifest + failed cases

## TODO (V2)
- Automatic target token extraction for multi-subject prompts.
- Better attribute binding token strategy.
- Initialize optimization from golden seed pool center.
