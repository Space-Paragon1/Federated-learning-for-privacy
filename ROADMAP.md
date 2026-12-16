# Upgrade Roadmap

This roadmap covers what it takes to turn the project from a solid course-style
prototype into a portfolio piece that holds up under a privacy or ML
researcher's questions in an interview. It starts with an audit of the
code as of commit `bfc2289`, then groups the upgrades into five phases.

---

## Audit: what an expert reviewer would catch today

Every item below was reproduced locally. The ε comparisons were checked against
Google's [`dp-accounting`](https://github.com/google/differential-privacy/tree/main/python/dp_accounting)
library.

| # | Area | Finding | Evidence |
|---|------|---------|----------|
| 1 | DP accounting | The RDP accountant uses `α·q²/(2σ²)`, which is not a valid bound for the subsampled Gaussian at q = 0.5, so ε is **under-reported by up to 2.2×**. | σ=0.5, 30 rounds: repo ε = 41.5, true ε = 90.1. σ=1.1: 15.1 vs 18.5. |
| 2 | DP mechanism | Noise `σ·C` is added to the **average** of ~10 client updates rather than the **sum**, so the mechanism injects ~10× more noise than the reported ε requires. The ε printed doesn't match the mechanism that runs, and utility is thrown away. | Effective noise multiplier = σ·m (m = clients per round). |
| 3 | DP sampling | The accountant assumes Poisson subsampling, but clients are sampled as a fixed-size set without replacement. | `server/scheduler.py` |
| 4 | Privacy unit | Nothing says whether ε protects a *school* (client-level) or a *student* (record-level). | — |
| 5 | Evaluation | F1 is computed at a fixed 0.5 threshold on data with 27% positives, so the centralized model has recall 0.15. Adding DP *raises* F1 from 0.28 to 0.42, which is a thresholding artifact, not a result. | Centralized AUROC is only 0.68. |
| 6 | Privacy attacks | Membership-inference AUC is ≈ 0.47 for **every** model, including no-DP, so the attack is too weak to detect anything and the claim that "DP reduces MIA" has no support. | `results/experiment_results.json` |
| 7 | Robustness | Krum, median and trimmed-mean are compared, but **no client is ever malicious**, so robustness is never actually tested. | — |
| 8 | Secure aggregation | Masks are real-valued Gaussians (not hiding in the cryptographic sense), there's no key agreement or dropout recovery, and the protocol isn't used in training. | `privacy/secure_aggregation.py` |
| 9 | Gradient inversion | The attack inverts *single-sample* gradients, but clients actually upload 200-step updates over ~240 students, so the threat is overstated for this protocol. | `attacks/gradient_inversion.py` |
| 10 | Data | Each client's logit is re-centred, so every school has the same ~25% base rate. The non-IID setting is covariate shift only, with no label or quantity skew. Everything is synthetic. | `data/synthetic/generate.py` |
| 11 | Statistics | Single seed, no confidence intervals. | — |
| 12 | Fairness | Fairness is measured only *across schools*, never across student subgroups (gender, disability, deprivation). | — |
| 13 | Engineering | YAML configs exist but nothing reads them (and there are 3 schemas). `eval.py --mode dp_best` crashes on an invalid f-string. `sigmoid` is defined 6×, `FEATURES` 3×. Package names like `metrics` and `server` collide on import. No packaging, CI or linting. | — |

---

## Phase 1: Correctness and foundation

Goal: every number in the README is defensible.

- [x] **Exact privacy accounting.** RDP of the Poisson-subsampled Gaussian (Mironov, Talwar & Zhang 2019) with the tighter RDP→(ε,δ) conversion (Balle et al. 2020). Unit tests cross-validate against Google `dp-accounting`.
- [x] **Correct DP-FedAvg** (McMahan et al. 2018): Poisson client sampling, per-client L2 clipping, Gaussian noise on the *sum*, fixed-denominator average. Document the privacy unit (school-level).
- [x] **Evaluation overhaul:** per-client train/val/test splits; AUROC, AUPRC and Brier score; decision threshold picked on validation data by **federated confusion-count aggregation** (clients share only counts); per-school fairness on AUROC and F1.
- [x] **Federated standardization** from per-client sufficient statistics instead of pooled raw data.
- [x] **Multi-seed experiments** with 95% confidence intervals.
- [x] **Installable `fedpriv` package** with a `fedpriv` CLI, one config schema that the CLI actually reads, and the duplication removed.
- [x] **Tooling:** `pyproject.toml`, ruff, pytest-cov, GitHub Actions CI (Python 3.10–3.12), pre-commit, Makefile.

## Phase 2: Attacks that measure something, defenses that get tested

- [x] **Byzantine attack suite:** sign-flip, scaling/model replacement, Gaussian noise, label flipping, and "A Little Is Enough" (Baruch et al. 2019), run as an attack × aggregator matrix. Add Multi-Krum and norm-bounding defenses.
- [x] **LiRA membership inference** (Carlini et al. 2022) with shadow models, reporting TPR at FPR = 0.1% and 1%.
- [x] **Privacy auditing with canaries:** an empirical ε lower bound next to the accountant's upper bound (Jagielski et al. 2020; Steinke, Nasr & Jagielski 2023).
- [x] **Student-level DP:** local DP-SGD with per-example clipping, with ε reported for both privacy units.
- [x] **Real secure aggregation** (Bonawitz et al. 2017): fixed-point encoding in ℤ/2⁶⁴ℤ (ℤ/2³²ℤ optional), X25519 key agreement feeding PRG masks, and Shamir secret sharing to recover from dropouts. Wired into the training loop and tested for bit-exactness.
- [x] **Realistic gradient inversion:** attack the update a client actually uploads (FedSGD vs multi-step FedAvg, batch size sweep).

## Phase 3: Real data, stronger models, modern algorithms

- [x] **Real dataset:** OULAD (Open University Learning Analytics, 32,593 students, CC-BY 4.0), using course presentations as natural clients. *(22 presentations, 27,538 students after the day-28 cutoff; results in `docs/results/oulad/`. UCI Student Performance was not added: two schools are too few for federated results.)*
- [x] **Synthetic generator v2** with tunable heterogeneity: Dirichlet label skew, quantity skew, covariate and concept shift, plus a nonlinear signal.
- [x] **Model abstraction:** logistic regression and an MLP behind one interface (flat parameter vectors, per-example gradients).
- [x] **Modern FL algorithms:** FedAvgM, FedAdam and FedYogi server optimizers (Reddi et al. 2021), SCAFFOLD, Ditto personalization, q-FFL fair aggregation.
- [x] **Subgroup fairness:** equal-opportunity and calibration gaps across student demographics, and how DP widens them.

## Phase 4: A real distributed system

- [x] Networked server and school clients as separate processes, with an HTTP/gRPC protocol and a Docker Compose setup for N schools.
- [x] Round deadlines, straggler handling, retries, and secure aggregation over the wire.
- [x] Observability: structured logs, per-round metrics, experiment tracking. *(JSON-lines round logs and result files; no external tracking service.)*

## Phase 5: Presentation

- [x] Benchmark tables generated into the README from results, plus a headline figure. *(A test fails if the README drifts from the results.)*
- [x] Hosted interactive dashboard (GitHub Pages) with a privacy-budget explorer. *(https://space-paragon1.github.io/Federated-learning-for-privacy/)*
- [x] Short technical report (paper-style PDF), threat model, model card and datasheet.
- [x] Resume bullets backed by the measured numbers.

## Phase 6: Extensions

- [x] **Demo GIF** of the dashboard's privacy-budget explorer at the top of the README, in light and dark versions, recorded by `make demo-gif`.
- [x] **DP-FTRL** (Kairouz et al. 2021): privacy without random sampling. Schools join on a fixed public rota, and the server releases noisy running sums through tree aggregation, with restarts and the Honaker estimator. Sensitivity is exact for the schedule and is checked against what the tree releases. Compared with amplified DP-FedAvg and a no-amplification rota baseline under three server steps, on synthetic data and OULAD. On OULAD it wins with every server step. Runs behind secure aggregation and over HTTP.
- [x] **Reference DP results at a server step of 0.1.** The DP-FTRL comparison showed the plain FedAvg step of 1 puts each round's full noise into the model. Every DP-FedAvg utility result (budget sweep, fairness, LiRA) now uses 0.1: ε = 4 costs 0.004 AUROC instead of 0.06. The canary audit keeps step 1, since no server step can add to what the mechanism leaks.

---

## Status

Progress is tracked by the checkboxes above and in the commit history. Each
phase lands as its own set of commits.
