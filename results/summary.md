
### primary (small, ~4.5-5k parameters): `wav_s` vs `mlp_s` (test nRMSE, lower is better; ratio = geometric, Holm over 6; TOST margin ±10%)

| Task | median nRMSE (wav / mlp) | params (wav / mlp) | ratio wav/mlp (95% CI) | Cohen's d (log) | p (Holm) | p (TOST) | Verdict | s/run (wav / mlp) |
|---|---|---|---|---|---|---|---|---|
| california | 0.4397 / 0.4598 | 4789 / 4801 | 0.95 [0.94, 0.97] | -2.28 | 0.0002 | 0.0000 | equivalent | 103.5 / 6.1 |
| diabetes | 1.0423 / 1.0352 | 5005 / 4929 | 0.99 [0.94, 1.06] | -0.09 | 0.8432 | 0.0026 | equivalent | 21.5 / 7.7 |
| gauss | 0.0036 / 0.0142 | 4367 / 4417 | 0.25 [0.22, 0.28] | -10.96 | 0.0000 | 1.0000 | wav better | 36.0 / 4.9 |
| relmom | 0.0042 / 0.0090 | 4367 / 4417 | 0.47 [0.38, 0.57] | -3.67 | 0.0000 | 1.0000 | wav better | 22.4 / 2.3 |
| coulomb | 0.0137 / 0.0085 | 4478 / 4481 | 1.69 [1.42, 2.02] | +2.81 | 0.0000 | 0.9999 | mlp better | 21.9 / 2.3 |
| planck | 0.0034 / 0.0072 | 4367 / 4417 | 0.45 [0.40, 0.51] | -6.51 | 0.0000 | 1.0000 | wav better | 24.6 / 2.7 |

### ablation A1 (large, ~18-20k parameters): `wav_l` vs `mlp_l` (test nRMSE, lower is better; ratio = geometric, Holm over 6; TOST margin ±10%)

| Task | median nRMSE (wav / mlp) | params (wav / mlp) | ratio wav/mlp (95% CI) | Cohen's d (log) | p (Holm) | p (TOST) | Verdict | s/run (wav / mlp) |
|---|---|---|---|---|---|---|---|---|
| california | 0.4487 / 0.4585 | 17813 / 17793 | 0.97 [0.95, 1.00] | -1.04 | 0.0652 | 0.0000 | equivalent | 345.4 / 2.9 |
| diabetes | 0.8826 / 1.0171 | 17785 / 18049 | 0.86 [0.78, 0.94] | -1.65 | 0.0055 | 0.9147 | wav better | 17.3 / 7.3 |
| gauss | 0.0031 / 0.0139 | 16947 / 17025 | 0.22 [0.19, 0.27] | -8.12 | 0.0000 | 1.0000 | wav better | 82.9 / 4.9 |
| relmom | 0.0030 / 0.0134 | 16947 / 17025 | 0.22 [0.19, 0.25] | -10.68 | 0.0000 | 1.0000 | wav better | 73.4 / 2.7 |
| coulomb | 0.0089 / 0.0099 | 17169 / 17153 | 0.95 [0.80, 1.13] | -0.28 | 0.5454 | 0.3017 | inconclusive | 74.9 / 2.6 |
| planck | 0.0022 / 0.0052 | 16947 / 17025 | 0.44 [0.40, 0.49] | -7.69 | 0.0000 | 1.0000 | wav better | 79.5 / 3.0 |
