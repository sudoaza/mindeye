# Stage 2: one locked retrieval readout

Run only after the portable EEG merge covers all 32 sub-01 runs and the corrected RAE bank has been prepared. Both commands take the same inputs. Keep one canonical merged directory on the persistent volume: the one-shot claim applies to that directory, not to independent copies.

1. Fit and check validation:
   `python scripts/score_ubm_retrieval.py validate --manifest MERGED/trials.parquet --features MERGED/features.safetensors --bank BANK.safetensors`
2. Inspect `MERGED/stage2-retrieval/validation/`. Validation is diagnostic, not a Stage 2 decision. `lock.json` freezes the input hashes, implementation, recipe, validation artifacts and all three fitted checkpoints (one safetensors file). No refit occurs on test.
3. Consume the held-out attempt:
   `python scripts/score_ubm_retrieval.py test --manifest MERGED/trials.parquet --features MERGED/features.safetensors --bank BANK.safetensors`

The scorer verifies the merge's sibling `index.json` and original `shards/`, the UBM Base release and weights, sample IDs, run coverage, disjoint split image IDs, the full candidate inventory and bank provenance. All modes fit training targets only. The shuffled control preserves each run's identity counts and minimizes unchanged assignments. The matched random-feature control uses independent Gaussian features with training-only coordinate means and standard deviations. Fit uses fixed ridge penalty 1.0, train-standardized inputs and an unpenalized intercept. It predicts raw RAE pooled vectors; retrieval uses cosine against the full unique bank including nonquery distractors.

`test/claim.json` is created exclusively before any test prediction. A failed or interrupted scoring attempt keeps its claim; do not remove it to obtain a new result. `predictions.parquet` contains aligned query IDs, ranks and top predictions; `metrics.json` contains full-pool metrics, theoretical chance, per-run summaries and collapse diagnostics. Exact cosine ties use average rank (also for Top-k); undefined zero-vector queries tie every candidate. For top-identity diagnostics only, choose the first candidate on ties.

`bootstrap.json` gives trial-weighted paired MRR differences with 10,000 whole-run percentile resamples. `gate.json` passes only if real minus shuffled MRR exceeds 0.005, its lower 95% bound is positive, real exceeds random and theoretical MRR, and real predictions do not collapse. Prespecified collapse: any zero vector, mean variance of normalized coordinates ≤ 1e-12, or fewer than two distinct top predictions. Effective rank, variance-floor count and mean pairwise cosine are diagnostics. A failed gate exits 1. Four held-out runs from one subject cannot support a population claim, and a retrieval pass is not evidence of spatial reconstruction.
