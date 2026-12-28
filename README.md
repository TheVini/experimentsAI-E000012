# E000012-r2 — Wavelet-KAN vs MLP on tabular and scientific regression benchmarks, revised version

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000012 |
| Techniques | Wav-KAN, Kolmogorov-Arnold networks, parameter-matched comparison |
| References | [1], [2], [3], [4], [5], [6], [7] |
| Pros / cons | + Wav-KAN has 2.1-4.0x lower error than the parameter-matched MLP on 3 of 4 closed-form formulas, with new data for every final seed; The advantage on the formulas holds at four times the parameters (0.22, 0.22 and 0.44 on gauss, relmom, planck); Verdicts replicate v1 on 5 of 6 tasks under independent tuning and per-seed data variation / − MLP is 1.69x better on Coulomb at 4.5k parameters (v1 1.31); at 18k parameters the difference is inconclusive (0.95) where v1 had the MLP 1.74x better; On the two real datasets the Wav-KAN is equivalent or only marginally better: california 0.95, diabetes 0.99 at 5k (0.86 at 18k); about 2-120x slower training in eager PyTorch (seconds per run on a shared GPU); Four of six tasks are noise-free closed-form formulas chosen by the author |
| Potential benefits | Guidance on where a wavelet-KAN helps in scientific regression: smooth closed-form functions with exponential or rational structure, not products over a squared input |
| Processing time | 19:29:54 |
| Conclusion | Version 1 is replicated under the stricter protocol (independent tuning draws per task and arm, 3 tuning seeds, new data for every final seed): on the primary family 5 of the 6 task verdicts agree with v1 (criterion: at least 5 of 6). The Wav-KAN has 2.1-4.0 times lower error than the parameter-matched MLP on gauss, relmom and planck, the MLP is 1.69 times better on coulomb, california is equivalent within +-10%, and diabetes is now equivalent (v1: inconclusive). The Wav-KAN needs about 2-120 times more seconds per run in eager PyTorch. |
| Concluded on | 2026-12-24 |
| Fields that may benefit | tabular regression, scientific machine learning |
| Relevance at conclusion | 2.13N 1.5 · E 3 · R 3 · T 1.25 · A 1.5 · C 2 |
| Relevance at last commit | 2.13N 1.5 · E 3 · R 3 · T 1.25 · A 1.5 · C 2 |
| DOI (Zenodo) | [10.5281/zenodo.25605886](https://doi.org/10.5281/zenodo.25605886) (all versions); v1.0.1: [10.5281/zenodo.25701639](https://doi.org/10.5281/zenodo.25701639); v1.0.0: [10.5281/zenodo.25605887](https://doi.org/10.5281/zenodo.25605887) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000012](https://huggingface.co/datasets/Vigomba/experimentsAI-E000012) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

> This is revision 2 of the experiment (`E000012-r2`): it was rerun with a revised protocol (independent tuning draws per arm, tuning as long as the final stage, a replication criterion fixed before the first run). The first version was never published in a public repository.

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

> **ERS re-scored on 2026-12-27:** ERS at conclusion 2.25 to 2.13 (E 3.5 to 3.0). Results, code and data are unchanged; only the relevance score was revised after a review of identical score vectors (see section 5 and `experiment.yaml`, `rescored_on`). The six components (N novelty, E evidence, R reproducibility, T readiness, A applicability, C timeliness) are shown under each ERS in the tables.

Status: **concluded** · Concluded on: 2026-12-24 · ERS at conclusion: 2.13 · ERS at last commit: 2.13 · Total processing time: 19:29:54 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · Revised version (r2) of E000012, whose results stay unchanged as version 1 · Plan pre-registered by commit `d93e4ea` (pushed to `origin/exp/E000012-r2` before the first tuning or final run).

## Why this revision exists

Version 1 (E000012) stays unchanged. The critical review of 2026-12-22 (`docs/rigor-checklist.md`) found that four of the six tasks are noise-free closed-form formulas and only two datasets are real, that the 10 seeds varied only the initialization on one data split per task (so the intervals understate uncertainty about the data), and that tuning used one seed with draws shared across arms. This revision keeps the question, the six tasks, the four arms and the hypotheses, and changes the protocol: **independent** random draws per (task, arm); **3 tuning seeds** per trial (score = mean validation nRMSE); and **new data for every final seed** (fresh samples for the four formulas, a fresh train/validation/test split for the two real datasets, data seed = 100 + seed), so the intervals include data variation. The tuning data (seed 777) is the same as in version 1. Note that E000026-r2 already contains an exploratory replication of the `wav_s` vs `mlp_s` AdamW comparison under a similar protocol; this experiment is the confirmatory one for that question.

**Replication criterion (decided now):** version 1 is *replicated* if the confirmatory verdict (Wav-KAN better / MLP better / equivalent / inconclusive) of the primary family (`wav_s` vs `mlp_s`) agrees with v1 on at least 5 of the 6 tasks (v1: Wav-KAN better on gauss, relmom, planck; MLP better on coulomb; california equivalent; diabetes inconclusive), and *not replicated* otherwise. The ablation family is reported with the same comparison but does not enter the criterion.

## 1. Intention and hypothesis

E000003's function-fitting win came from three hand-made synthetic functions. This experiment tests whether the advantage of a Wav-KAN over a parameter-matched MLP holds on (a) two real tabular regression datasets and (b) four closed-form physics formulas of the kind used in symbolic-regression benchmarks (Feynman-style), under the same strict protocol.

- **H1 (confirmatory family of 6 tasks, Holm):** for each task, the geometric-mean test nRMSE of the small Wav-KAN differs from that of the parameter-matched small MLP by at least **10%** (two-sided, on log nRMSE).
- **H0 (equivalence version):** a difference beyond ±10% is rejected only if TOST at α = 0.05 (margin ±ln 1.10) shows the true ratio lies inside it; otherwise "inconclusive".
- **Ablation family A1 (6 more comparisons, separate Holm):** the same comparison at about 4× the parameters (`wav_l` vs `mlp_l`).
- **Pre-registered on 2026-12-23** by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000012-r2` before any tuning or final run (a smoke test may precede it; logged and counted; results unused).

## 2. Methodology

### 2.1 Data
- `california`: California Housing (20 640 rows, 8 features, median house value), via `sklearn.datasets.fetch_california_housing` (downloaded on first use, about 1.9 MB); split 14 448 / 3 096 / 3 096 (train / validation / test; permutation seed 777 for tuning, seed 100 + final seed for each final run).
- `diabetes`: scikit-learn bundled diabetes (442 rows, 10 features, disease progression); split 309 / 66 / 67 (same seeding rule).
- `gauss`, `relmom`, `coulomb`, `planck`: noise-free closed-form formulas on uniformly sampled inputs (5 000 / 1 000 / 5 000; data seed 777 for tuning and 100 + final seed for each final run, so every final seed has its own sample): Gaussian density exp(−θ²/2σ²)/(σ√2π) (θ∈[−2,2], σ∈[0.5,2]); relativistic momentum m·v/√(1−v²) (m∈[1,5], v∈[0.1,0.9]); Coulomb q₁q₂/r² (each in [1,5]); Planck-type ω³/(e^(ω/T)−1) (ω∈[0.5,5], T∈[0.5,3]). Inputs are rescaled to [−1, 1]; real-data features are standardized with training statistics; every target is standardized with training statistics.

### 2.2 Models
Two hidden layers and a linear output, no BatchNorm in the MLP. `mlp`: SiLU, width 64 (`_s`) or 128 (`_l`). `wav`: two Wav-KAN layers (Mexican-hat wavelet per edge with learnable amplitude, translation and log-scale; BatchNorm without affine on each layer input as in E000003), with the hidden width chosen per task so that the parameter count is closest to the MLP's (matched within about 2%; exact counts reported per task).

### 2.3 Training and tuning
Full-batch AdamW, cosine schedule to zero, 1 500 steps, fp32. **Equal budget:** 12 random-search trials per (task, arm) with **independent** draws (own random stream per task and arm; v1 shared trial *i* across arms): lr log-U[1e-3, 3e-2], weight decay log-U[1e-6, 1e-2], init multiplier log-U[0.1, 3]; every trial is trained with **3 tuning seeds** (1000, 1001, 1002) on the tuning data and scored by the mean validation nRMSE; selection by that score. Final runs: seeds 0-9, each on **its own newly drawn data / split**, best configuration per (task, arm), test nRMSE after the last step (no early stopping).

### 2.4 Metrics
**Primary (one):** test nRMSE (RMSE of the standardized target), analysed as log nRMSE. **Secondary:** seconds per run (the Wav-KAN is implemented in eager PyTorch; time is reported, not interpreted), divergences, tuning spread.

### 2.5 Procedure
Tune all (task, arm) → 10 final seeds per (task, arm) → `scripts/analyze.py`. Diverged runs are scored at nRMSE 10 and counted; no run is discarded; every run is in `logs/runs.jsonl`.

### 2.6 Statistics
Per family: Welch two-sample t-test on log nRMSE (`wav` vs `mlp`), 95% CI on the geometric ratio, Cohen's d (pooled SD on log scale), Holm over the 6 tasks, TOST margin ±ln 1.10. Rule fixed in advance: Holm-significant and |ln ratio| ≥ ln 1.10 → difference; TOST significant → equivalent; neither → inconclusive. No pooling across tasks (tasks are the unit of generalization; a meta-analysis is not pre-registered).

### 2.7 Reproduce
```bash
cd experiments/E000012-r2-wavkan-regression
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0, scikit-learn (see `uv.lock`). Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan without deviations. Test nRMSE, 10 seeds per cell, each final seed on its own data (new formula samples, new split of the real data), 12 independent tuning trials per (task, arm) with 3 tuning seeds, no diverged runs reported. Seconds per run come from a GPU shared with up to three other jobs.

### 3.1 Main result (primary family: about 4.5-5k parameters, `wav_s` vs `mlp_s`)

| Task | median nRMSE (wav / mlp) | params (wav / mlp) | ratio wav/mlp (95% CI) | Cohen's d (log) | p (Holm) | p (TOST) | Verdict | s/run (wav / mlp) |
|---|---|---|---|---|---|---|---|---|
| california | 0.4397 / 0.4598 | 4789 / 4801 | 0.95 [0.94, 0.97] | -2.28 | 0.0002 | 0.0000 | equivalent | 103.5 / 6.1 |
| diabetes | 1.0423 / 1.0352 | 5005 / 4929 | 0.99 [0.94, 1.06] | -0.09 | 0.8432 | 0.0026 | equivalent | 21.5 / 7.7 |
| gauss | 0.0036 / 0.0142 | 4367 / 4417 | 0.25 [0.22, 0.28] | -10.96 | 0.0000 | 1.0000 | wav better | 36.0 / 4.9 |
| relmom | 0.0042 / 0.0090 | 4367 / 4417 | 0.47 [0.38, 0.57] | -3.67 | 0.0000 | 1.0000 | wav better | 22.4 / 2.3 |
| coulomb | 0.0137 / 0.0085 | 4478 / 4481 | 1.69 [1.42, 2.02] | +2.81 | 0.0000 | 0.9999 | mlp better | 21.9 / 2.3 |
| planck | 0.0034 / 0.0072 | 4367 / 4417 | 0.45 [0.40, 0.51] | -6.51 | 0.0000 | 1.0000 | wav better | 24.6 / 2.7 |

**Replication check (pre-registered):** version 1 is *replicated* if the verdict of the primary family agrees with v1 on at least 5 of the 6 tasks. Here the verdicts agree on gauss, relmom, planck (Wav-KAN better), coulomb (MLP better) and california (equivalent); diabetes is *equivalent* (0.99) where v1 was *inconclusive* (1.06). That is 5 of 6, so version 1 is **replicated**.

| Task | v1 ratio (Wav-KAN/MLP) | r2 ratio | verdict v1 | verdict r2 | agree |
|---|---|---|---|---|---|
| california | 0.94 | 0.95 | equivalent | equivalent | yes |
| diabetes | 1.06 | 0.99 | inconclusive | equivalent | no |
| gauss | 0.21 | 0.25 | Wav-KAN better | Wav-KAN better | yes |
| relmom | 0.36 | 0.47 | Wav-KAN better | Wav-KAN better | yes |
| coulomb | 1.31 | 1.69 | MLP better | MLP better | yes |
| planck | 0.70 | 0.45 | Wav-KAN better | Wav-KAN better | yes |

The sizes moved: the Wav-KAN advantage on relmom shrinks (0.36 to 0.47) and grows on planck (0.70 to 0.45); the Coulomb deficit grows (1.31 to 1.69).

### 3.2 Ablation A1 (about 4x the parameters, `wav_l` vs `mlp_l`, separate Holm family)

| Task | median nRMSE (wav / mlp) | params (wav / mlp) | ratio wav/mlp (95% CI) | Cohen's d (log) | p (Holm) | p (TOST) | Verdict | s/run (wav / mlp) |
|---|---|---|---|---|---|---|---|---|
| california | 0.4487 / 0.4585 | 17813 / 17793 | 0.97 [0.95, 1.00] | -1.04 | 0.0652 | 0.0000 | equivalent | 345.4 / 2.9 |
| diabetes | 0.8826 / 1.0171 | 17785 / 18049 | 0.86 [0.78, 0.94] | -1.65 | 0.0055 | 0.9147 | wav better | 17.3 / 7.3 |
| gauss | 0.0031 / 0.0139 | 16947 / 17025 | 0.22 [0.19, 0.27] | -8.12 | 0.0000 | 1.0000 | wav better | 82.9 / 4.9 |
| relmom | 0.0030 / 0.0134 | 16947 / 17025 | 0.22 [0.19, 0.25] | -10.68 | 0.0000 | 1.0000 | wav better | 73.4 / 2.7 |
| coulomb | 0.0089 / 0.0099 | 17169 / 17153 | 0.95 [0.80, 1.13] | -0.28 | 0.5454 | 0.3017 | inconclusive | 74.9 / 2.6 |
| planck | 0.0022 / 0.0052 | 16947 / 17025 | 0.44 [0.40, 0.49] | -7.69 | 0.0000 | 1.0000 | wav better | 79.5 / 3.0 |

At four times the parameters the Wav-KAN advantage persists on gauss, relmom and planck (0.22, 0.22, 0.44) and on diabetes (0.86, v1 0.88); california stays equivalent (0.97). The Coulomb comparison changes: inconclusive here (0.95, CI [0.80, 1.13]) where v1 had the MLP 1.74 times better, so the large-network Coulomb deficit of v1 is not reproduced. The ablation does not enter the replication criterion.

### 3.3 Negative and unexpected findings
- The v1 Coulomb deficit at 18k parameters (MLP 1.74 times better) disappears under independent tuning, while the 4.5k deficit grows (1.31 to 1.69).
- The Wav-KAN is far slower per run in eager PyTorch: 21-103 s against 2-8 s at 5k parameters and up to 345 s at 18k (california), on a shared GPU, so these are orders of magnitude, not precise ratios.
- On the real datasets the Wav-KAN gives no clear gain: equivalent on california (0.95), equivalent on diabetes (0.99) at 5k parameters.

### 3.4 Threats to validity
- **What the seeds vary.** Each final seed varies the initialization and the data (new samples of the formulas, a new split of the real data), so the intervals reflect both; the formulas are noise-free, closed-form and chosen by the author, and only two datasets are real, so the result does not generalize to noisy or other real tasks. The tuning seeds vary the initialization only, on one tuning dataset (seed 777).
- **Tuning.** 12 independent draws per (task, arm) with 3 tuning seeds each: independent draws mean arms can land at different tuning quality by chance, which adds variance to between-arm ratios; hyperparameters are tuned on the tuning data, not on each final dataset.
- **Scope.** Networks of about 5k (and 20k) parameters, full-batch AdamW with a cosine schedule and 1 500 steps, six tasks; conclusions apply to this setting only, not to larger networks, other optimizers or other tasks.
- **Pre-registration.** Plan committed and pushed before the first run; hash in `experiment.yaml`.
- **Replication.** A result that differs from v1 is reported as such, with both versions kept.
- **Results-time caveats.** Seconds per run depend on a shared GPU; four of the six tasks are closed-form formulas chosen by the author; the verdict on diabetes depends on a margin (+-10%) fixed before the runs and on 67 test rows per split.

### 3.5 Findings registered
- **F-104 (positive):** Wav-KAN better than the matched MLP on gauss, relmom, planck (ratios 0.25, 0.47, 0.45); supersedes F-032.
- **F-105 (negative):** Coulomb: MLP better at 4.5k parameters (1.69), inconclusive at 18k (0.95); supersedes F-033.
- **F-106 (null):** California equivalent (0.95, 0.97); diabetes equivalent at 5k (0.99), Wav-KAN better at 18k (0.86); supersedes F-034.

## 4. Paper draft

**Abstract.** Version 1 found that a Wav-KAN has 1.4-4.7 times lower error than a parameter-matched MLP on three of four physics formulas, is worse on Coulomb's law, and is about equal on two real regression datasets. With independent tuning draws per task and arm, three tuning seeds and new data for every final seed, five of six verdicts agree with version 1 (Wav-KAN better on gauss 0.25, relmom 0.47, planck 0.45; MLP better on coulomb 1.69; california equivalent 0.95; diabetes equivalent 0.99 instead of inconclusive).

**Discussion.** The advantage of a wavelet KAN is specific to smooth closed-form targets with exponential or rational structure; it does not extend to products over a squared input or to the two real tabular datasets, where it is equivalent to the MLP. The effect sizes change by up to a factor of 1.6 between protocols, so single-protocol ratios should be quoted with their intervals. The Wav-KAN is also about 2-120 times slower per run in eager PyTorch, a practical cost that the accuracy ratios ignore.

**Conclusion.** For noise-free closed-form regression, try a small Wav-KAN against an MLP when the formula is smooth and exponential or rational; keep the MLP for product-over-power targets and for real tabular data. The result does not extend to noisy data, larger networks or other optimizers.

## 5. Relevance score

Both dates: 2026-12-24. ERS = **2.13** (N 1.5, E 3.0, R 3.0, TRL 3 -> T 1.25, A 1.5, C 2.0). Re-scored on 2026-12-27 (was 2.25): E evidence 3.5 to 3.0.

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.5 | Wav-KAN (arXiv:2405.12832), KAN benchmarks on tabular data and the KAN-or-MLP fair comparison (arXiv:2407.16674) exist; the 2026-12-24 searches (snippet-level) found that KAN wins at equal parameters only on symbolic formulas, but no Wav-KAN results on California Housing or diabetes and no parameter-matched wavelet-KAN comparison with new data per seed, so the contribution is a controlled replication on four formulas and two real datasets. |
| E evidence | 3.0 | 10 seeds per cell, each on its own data sample, six tasks, 12 independent tuning trials per (task, arm) with 3 tuning seeds, Holm over 6 and TOST margin +-10%; the Wav-KAN advantage is confirmed on gauss, relmom and planck (ratios 0.25, 0.47, 0.45, Cohen's d between -10.96 and -3.67), the MLP advantage on coulomb (1.69), and the verdicts replicate version 1 on 5 of 6 tasks; diabetes is equivalent here and inconclusive in v1. Limits: noise-free formulas chosen by the author and only two real datasets. Re-scored on 2026-12-27 from 3.5 to 3.0: the formula tasks are noise-free and chosen by the author, only two real datasets are used and one of six verdicts differs from version 1, so the evidence is not above the full-protocol level of 3. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit d93e4ea), data from sklearn and seeded formulas; about 19.5 h of summed run time on one consumer GPU shared with other jobs; one-command script, but not run from a clean clone and not bit-deterministic. |
| T readiness | TRL 3 (T = 1.25) | Experimental proof of concept on small networks. |
| A applicability | 1.5 | Practical rule of thumb: a small Wav-KAN is worth trying for smooth exponential or rational formulas (2-4x lower error), not for products over a squared input or for real tabular data (equivalent), and it costs about 2-120x more seconds per run in eager PyTorch; directly usable as a model-selection guide, limit: noise-free formulas only. |
| C timeliness | 2.0 | KANs and their wavelet variants remain active in 2025-2026, with continuing fair-comparison studies. |

Search queries: "Wav-KAN wavelet Kolmogorov-Arnold network versus parameter-matched MLP tabular regression California housing diabetes"; "Kolmogorov-Arnold network versus MLP symbolic formulas Feynman equations regression equal parameters results 2025".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: PASS

`tools/validate_ers.py` run on 2026-12-27: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000009 | 0.5 | 4.0 | 2.5 | 3 | 1.25 | 1.5 | 2.0 | 2.05 |
| E000010 | 0.5 | 3.5 | 2.5 | 3 | 1.25 | 1.5 | 3.0 | 2.03 |
| E000011 | 1.5 | 4.0 | 2.5 | 3 | 1.25 | 2.5 | 3.5 | 2.60 |
| E000011-r2 | 1.5 | 4.0 | 2.5 | 3 | 1.25 | 2.0 | 3.5 | 2.53 |
| E000012 | 1.0 | 4.0 | 2.5 | 3 | 1.25 | 2.5 | 3.0 | 2.43 |
| **E000012-r2 (this)** | 1.5 | 3.0 | 3.0 | 3 | 1.25 | 1.5 | 2.0 | 2.13 |

No failure and no warning.

<!-- END:ers-validation -->

## 6. References
See `experiment.yaml`; same references as E000012.
