# Golden Seed Selection Design (Scaled Reproduction)

## Objective
- Reproduce the Good Seed paper core strategy in a scaled setup:
  - rank seeds by FID (lower is better) and HPSv2 (higher is better)
  - select golden seeds as intersection of top-K FID and top-K HPSv2
  - validate on a different prompt subset

## Paper-Aligned Rule
- Golden seed criterion:
  - seed is in Top-K by FID
  - and in Top-K by HPSv2
- Original paper uses 1024 candidate seeds and top-256 intersection.
- Scaled mode keeps same logic with reduced candidate seeds and K.

## Scaled Setup for 6GB GPU
- Candidate seed pool: default 0..127
- Prompt subsets:
  - search set for ranking
  - validation set for generalization
- One SD pipeline instance reused for all seeds.

## Outputs
- `artifacts/seed_metrics.json`
- `artifacts/seed_ranking.csv`
- `artifacts/golden_seeds.json`
- `artifacts/validation_report.json`
- `logs/failed_samples.jsonl`
- `logs/failed_seeds.jsonl`

## Fault Tolerance
- Sample-level failures are logged and skipped.
- Seed-level metric failure does not abort full run.
- Completed seed metrics are reused for resume.

## Non-Goals
- No modification to `Reference/`.
- No algorithmic deviation from Top-K intersection criterion.
