# Reproducibility Design (Small-Scale Baseline)

## Goal
- Build a minimum reproducible workflow for SD1.5:
  - generation pipeline
  - run script
  - evaluation script
- Scope: 10 prompts for quick validation.

## Reproducibility Definition
- Same config and same seed should produce same-level quality results on the same machine.
- Small numerical metric drift is acceptable.

## Output Layout
- `experiments/<exp_name>/<run_id>/`
  - `images/`
  - `metrics/`
  - `configs/`
  - `logs/`
  - `artifacts/`

## Runtime Records
- Save resolved config snapshot.
- Save prompt + seed snapshot.
- Save generation manifest (`jsonl`).
- Save failed cases (`jsonl`) without terminating full run.

## Metrics
- CLIP score: implemented.
- FID: optional, enabled only when real image dir is configured.
- HPSv2: placeholder hook for future integration.

## Next Steps
- Add environment lock and dependency checks.
- Add automated small regression test.
- Integrate Good Seed and InitNO on top of this baseline.
