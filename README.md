# Federated Learning for Student Data Privacy

[![CI](https://github.com/Space-Paragon1/Federated-learning-for-privacy/actions/workflows/ci.yml/badge.svg)](https://github.com/Space-Paragon1/Federated-learning-for-privacy/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)

`fedpriv` trains an early-warning model that flags students at risk of
dropping out, across schools that never share their student records. It
measures what each privacy mechanism actually costs and what it actually
protects against: differential privacy with exact accounting, cryptographic
secure aggregation, robust aggregation under malicious schools, and the
attacks (update inversion, membership inference) that motivate all of it.

> The headline results use synthetic schools. The same suite also runs on
> the public [OULAD](#on-real-data-oulad) dataset of 32,593 Open University
> students. No student records are stored in this repository.

**[Interactive dashboard](https://space-paragon1.github.io/Federated-learning-for-privacy/)**
with a privacy-budget explorer ·
[technical report (PDF)](docs/report/fedpriv-report.pdf) ·
[threat model](docs/THREAT_MODEL.md) · [model card](docs/MODEL_CARD.md) ·
[datasheet](docs/DATASHEET.md)

<a href="https://space-paragon1.github.io/Federated-learning-for-privacy/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/dashboard-dark.gif">
    <img src="docs/media/dashboard-light.gif" width="820"
         alt="The dashboard's privacy-budget explorer: dragging the noise slider moves the privacy budget epsilon between 15 and 0.5 and the measured test AUROC between 0.79 and 0.68, then hovering the charts shows epsilon after each round and AUROC at each measured budget.">
  </picture>
</a>

*Less noise buys accuracy and spends privacy. ε is computed live in the
browser with the same accountant as the Python code; AUROC comes from
measured 5-seed runs. Re-record with `make demo-gif`.*

---

## Results at a glance

5 seeds, 30 rounds, 20 schools, 10 sampled per round, logistic regression.
Values are means with 95% confidence intervals (Student-t over seeds). The
decision threshold is picked on validation data by summing per-school
confusion counts, so no school reveals its predictions.

<!-- table:headline -->

| Setting | Test AUROC | F1 | Worst-school F1 |
| --- | --- | --- | --- |
| Centralized (pooled data, no privacy) | 0.795 ± 0.021 | 0.579 ± 0.022 | — |
| FedAvg | 0.794 ± 0.022 | 0.574 ± 0.033 | 0.285 ± 0.064 |
| DP-FedAvg, ε = 16 | 0.794 ± 0.021 | 0.568 ± 0.033 | 0.273 ± 0.090 |
| DP-FedAvg, ε = 8 | 0.793 ± 0.021 | 0.569 ± 0.027 | 0.289 ± 0.074 |
| DP-FedAvg, ε = 4 | 0.790 ± 0.023 | 0.563 ± 0.017 | 0.305 ± 0.063 |
| DP-FedAvg, ε = 2 | 0.780 ± 0.030 | 0.549 ± 0.028 | 0.226 ± 0.116 |
| DP-FedAvg, ε = 1 | 0.750 ± 0.052 | 0.535 ± 0.056 | 0.254 ± 0.057 |
| QSGD 2-bit updates (89% less upload) | 0.794 ± 0.021 | 0.574 ± 0.024 | 0.320 ± 0.054 |

<!-- /table:headline -->

ε is school-level (client-level) DP at δ = 1e-5, accounted exactly (see
below). Federated training matches the centralized model. DP runs move the
model a tenth of the way toward each round's noisy average (a server step of
0.1, which leaves ε unchanged; [why](#privacy-without-random-sampling-dp-ftrl)).
With it, DP down to ε = 4 costs at most 0.004 AUROC. Below that, 20 schools
are too few to hide the noise: ε = 1 costs 0.044 and ε = 0.5 costs 0.122.
The step was chosen from three candidates by comparing these same test
results, so treat the smallest gaps as slightly optimistic.

![Privacy vs utility](docs/results/figures/privacy_utility.png)

**Update inversion.** For logistic regression, a single-record update gives
the record back exactly (x̂ = Δw / Δb). That stays true after 100 local steps,
because every step moves w along x and b by the same scalar. Batches are what
hide records: with 16 students behind an update, nothing is recovered at 1
step or 100, and larger batches stay at 2% or below. Client-side noise with std 0.1 drives recovery of
a single record to zero.

![Update inversion](docs/results/figures/gradient_leakage.png)

**Malicious schools.** Four of the 20 schools are compromised for the whole
run. Model replacement drops FedAvg from 0.794 to 0.303 AUROC, and large
Gaussian updates drop it to 0.735. Every robust rule holds at 0.78–0.79.
The subtler attacks (sign flip, label flip, ALIE, IPM) barely move even plain
FedAvg on this convex model. Krum costs about 0.01 AUROC when nobody attacks,
because it keeps a single update.

![Byzantine robustness](docs/results/figures/byzantine_robustness.png)

**Membership inference.** LiRA (Carlini et al. 2022) with 16 shadow
federations of the same training procedure, over 800 candidate students:

<!-- table:lira -->

| Global model | Attack AUC | TPR at 1% FPR | Model AUROC | ε |
| --- | --- | --- | --- | --- |
| Logistic regression | 0.472 | 0.003 | 0.818 | — |
| MLP-64 | 0.569 | 0.010 | 0.777 | — |
| MLP-64 + student-level DP-SGD | 0.520 | 0.013 | 0.814 | 8.1 (per student) |
| MLP-64 + school-level DP (ε = 8) | 0.486 | 0.008 | 0.801 | 8.0 (per school) |

<!-- /table:lira -->

The 9-parameter logistic model leaks nothing measurable. The overparameterized
MLP leaks on average, but no configuration beats chance at low FPR. Student-level
DP-SGD and school-level DP both remove most of the signal and, acting as
regularizers, also recover the accuracy the unregularized MLP lost.

![LiRA ROC](docs/results/figures/lira_roc.png)

**Privacy audit.** The accountant proves an upper bound on ε. To check that
the code does what the proof assumes, each DP-FedAvg run includes 1,000
canary schools, half of which secretly join the population and always upload
a clipped random direction. Scoring the canaries against the final model
gives a rigorous 95% lower bound (Steinke, Nasr & Jagielski 2023) and a
point estimate (Andrew et al. 2024), both from a single training run. The
audit keeps the plain server step of 1: it measures what the mechanism
leaks, and no server step can add to that.

<!-- table:audit -->

| Accountant ε | One-run estimate | 95% lower bound |
| --- | --- | --- |
| 16 | 5.68 | 2.02 |
| 8 | 4.25 | 1.30 |
| 4 | 2.65 | 0.85 |
| 2 | 1.37 | 0.32 |
| 1 | 0.83 | 0.46 |

<!-- /table:audit -->

The empirical leakage never exceeds the proven bound. The gap at large ε is
expected: the accountant assumes an attacker who sees every intermediate model,
while this audit only sees the final one.

![Privacy audit](docs/results/figures/privacy_audit.png)

**Client drift.** As the schools' true coefficients drift apart (concept
shift 0 → 2), FedAvg ends further from the pooled optimum: excess training
loss goes from 3.6 to 11.0 ×10⁻³. FedProx roughly halves that. SCAFFOLD's
control variates remove it: excess loss is 0 to machine precision at every
shift and every seed. The server optimizers FedAdam and FedYogi do not help.
They fix poorly conditioned objectives, not drift, and on this convex problem
they land slightly further out. Test AUROC falls from 0.81 to 0.74–0.75 for
every algorithm, because no single global model fits schools whose true
models differ. SCAFFOLD's lead there (0.753 vs 0.742) is inside the CI.

Excess training loss over the pooled optimum (×10⁻³), mean of 5 seeds:

<!-- table:drift -->

| Algorithm | shift 0 | shift 0.5 | shift 1 | shift 1.5 | shift 2 | AUROC at shift 2 |
| --- | --- | --- | --- | --- | --- | --- |
| FedAvg | 3.55 | 2.93 | 5.76 | 8.37 | 10.98 | 0.742 ± 0.024 |
| FedProx (μ = 0.1) | 2.30 | 1.78 | 3.33 | 4.65 | 5.93 | 0.745 ± 0.023 |
| SCAFFOLD | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.753 ± 0.024 |
| FedAdam | 4.18 | 5.16 | 8.86 | 12.15 | 13.23 | 0.740 ± 0.025 |
| FedYogi | 3.13 | 4.31 | 7.87 | 11.27 | 12.53 | 0.740 ± 0.025 |
| FedAvgM | 3.27 | 2.86 | 5.53 | 8.00 | 10.25 | 0.743 ± 0.024 |

<!-- /table:drift -->

![Client drift](docs/results/figures/heterogeneity.png)

**Fairness across schools and student subgroups.** Equal-opportunity gap is
the absolute TPR difference between the two groups of each attribute:

<!-- table:fairness -->

| Setting | AUROC | Worst-school F1 | School F1 std | EO gap: gender / low income / disability |
| --- | --- | --- | --- | --- |
| FedAvg | 0.794 | 0.285 | 0.145 | 0.048 / 0.110 / 0.096 |
| q-FFL (q = 1) | 0.793 | 0.284 | 0.144 | 0.045 / 0.111 / 0.083 |
| q-FFL (q = 5) | 0.786 | 0.283 | 0.145 | 0.030 / 0.105 / 0.107 |
| Ditto (λ = 0.1) | 0.816 | 0.272 | 0.142 | 0.035 / 0.097 / 0.085 |
| DP-FedAvg (ε = 4) | 0.790 | 0.305 | 0.141 | 0.042 / 0.093 / 0.076 |

<!-- /table:fairness -->

Ditto's per-school models gain 0.022 AUROC. q-FFL does not lift the worst
school. The lowest-F1 schools are the ones with the lowest at-risk rate
(10–15%, against 27% overall), so at a shared threshold their precision
drops. With only 6–13 at-risk students in each of their test sets, their F1
is also noisy. Reweighting the training loss fixes neither. DP lowers the
average school's F1 a little: 0.552 without DP, 0.540 at ε = 4 and 0.518
at ε = 1. It does **not** widen the subgroup gaps here. No gap at any ε
rises above the no-DP confidence interval. The low-income gap falls just
below it at four budgets (0.074–0.079, against 0.110 ± 0.031), so if
anything DP narrows it slightly, but that is weak evidence from 18
comparisons. The intervals are wide (±0.03–0.10 with 5 seeds and about
1,200 test students), so the honest statement is "no detectable widening",
not "no effect".

![Subgroup gaps under DP](docs/results/figures/fairness_under_dp.png)

### Privacy without random sampling: DP-FTRL

DP-FedAvg's ε relies on amplification by sampling. Each round the server
picks schools by a private coin flip, and nobody watching the model can
learn who was picked. Real deployments rarely work like that: schools join
when they are available, and the schedule is often known. DP-FTRL (Kairouz
et al. 2021) needs no sampling. Here the schools take turns on a fixed,
public rota: 10 of the 20 each round, so every school joins every second
round. The server adds noise to running sums of the clipped updates through
tree aggregation, so the noise in the sum after t rounds grows like log t
instead of √t. It uses the paper's restarts and the Honaker estimator, and
picks the restart period from the schedule alone. The fair baseline is the
same rota with fresh noise every round and no amplification ("DP-FedAvg,
fixed rota"). For both, the sensitivity is computed exactly from the
schedule. A test checks that number against the change in every sum the
tree releases when one school's updates are zeroed out.

Test AUROC, 5 seeds, best mechanism per column in bold:

<!-- table:dp_ftrl -->

| Server step | Mechanism | ε = 8 | ε = 4 | ε = 2 | ε = 1 |
| --- | --- | --- | --- | --- | --- |
| FedAvg step (lr 1)<br><sub>no DP: 0.794</sub> | DP-FedAvg, random sampling | 0.766 ± 0.023 | **0.737 ± 0.023** | **0.696 ± 0.050** | **0.667 ± 0.083** |
|  | DP-FedAvg, fixed rota | **0.773 ± 0.017** | 0.737 ± 0.041 | 0.668 ± 0.120 | 0.611 ± 0.205 |
|  | DP-FTRL, fixed rota | 0.730 ± 0.037 | 0.679 ± 0.076 | 0.622 ± 0.137 | 0.590 ± 0.164 |
| Smaller step (lr 0.1)<br><sub>no DP: 0.794</sub> | DP-FedAvg, random sampling | **0.793 ± 0.021** | **0.790 ± 0.023** | **0.780 ± 0.030** | **0.750 ± 0.052** |
|  | DP-FedAvg, fixed rota | 0.792 ± 0.023 | 0.786 ± 0.027 | 0.764 ± 0.044 | 0.670 ± 0.186 |
|  | DP-FTRL, fixed rota | 0.793 ± 0.021 | 0.787 ± 0.021 | 0.767 ± 0.025 | 0.687 ± 0.097 |
| FedAdam (lr 0.1)<br><sub>no DP: 0.793</sub> | DP-FedAvg, random sampling | 0.788 ± 0.021 | 0.784 ± 0.022 | 0.775 ± 0.027 | **0.751 ± 0.038** |
|  | DP-FedAvg, fixed rota | 0.782 ± 0.025 | 0.769 ± 0.031 | 0.753 ± 0.053 | 0.662 ± 0.172 |
|  | DP-FTRL, fixed rota | **0.792 ± 0.021** | **0.790 ± 0.021** | **0.782 ± 0.027** | 0.714 ± 0.115 |

<!-- /table:dp_ftrl -->

- **With the plain FedAvg server step of 1, DP-FTRL loses.** At ε = 4 it
  reaches 0.679, against 0.737 for both DP-FedAvg variants.
- **With FedAdam it is the best of the three from ε = 16 down to ε = 2:**
  0.790 at ε = 4 and 0.782 at ε = 2. That is clearly ahead of the rota with
  fresh noise, and level with random sampling within the CIs. At ε = 1 and
  below, random sampling still wins: amplification is worth most when the
  noise is large.
- **The server step matters more than the mechanism.** A step of 0.1
  instead of 1 lifts plain DP-FedAvg at ε = 4 from 0.737 to 0.790, within
  0.004 of training without DP. That is why every other DP result in this
  README uses a step of 0.1. Without DP the step makes no difference (0.794
  either way).

Why the server step decides it, at ε = 4. Noise is the standard deviation
per model coordinate, averaged over the 30 rounds. The last two columns
compare each final model with the same run with the noise switched off: how
far apart they are, and the angle between their weight vectors. Ranking
students depends only on the direction of the weights, so the angle is what
AUROC tracks:

<!-- table:dp_ftrl_noise -->

| Mechanism | σ | Noise on the running sum | Noise per step | Distance from the noise-free model: lr 1 / lr 0.1 / FedAdam | Angle between the weights: lr 1 / lr 0.1 / FedAdam |
| --- | --- | --- | --- | --- | --- |
| DP-FedAvg, random sampling | 3.38 | 1.26 | 0.34 | 1.03 / 0.22 / 0.69 | 34° / 10° / 19° |
| DP-FedAvg, fixed rota | 4.49 | 1.68 | 0.45 | 1.72 / 0.38 / 0.92 | 38° / 14° / 25° |
| DP-FTRL, fixed rota | 8.82 | 1.44 | 0.92 | 2.07 / 0.31 / 0.64 | 49° / 13° / 14° |

<!-- /table:dp_ftrl_noise -->

Without amplification the same ε needs more noise: σ = 4.49 for the rota
against 3.38 with sampling. The tree needs 8.82, because each school's
update goes into several of the sums it releases. Tree aggregation earns
that back on the running sum (1.44 against 1.68), but each round's step is
the difference of two noisy sums, and that is twice as noisy (0.92 against
0.45). With a step of 1, each round's 200 local steps pull the model most
of the way back to the schools' own optima. Older noise is largely washed
out, only the latest step's noise survives, and DP-FTRL lands furthest
from the noise-free model. A smaller step, or FedAdam's momentum, averages
the steps over several rounds. That is where the lower noise on the running
sum pays off, and with FedAdam DP-FTRL's weights point closest to the
noise-free model's (14° off, against 19° and 25°). On real data DP-FTRL
does better still: see the OULAD section below.

![DP-FTRL against DP-FedAvg](docs/results/figures/dp_ftrl.png)

To train with it: `fedpriv train --config configs/dp_ftrl.yaml`, or add
`--dp-mechanism tree` (or `cyclic`) to any DP run. It works behind secure
aggregation and in the networked deployment, where it gives the same model
as the simulator.

### On real data: OULAD

The Open University Learning Analytics Dataset (Kuzilek et al. 2017,
CC BY 4.0) has 32,593 students in 22 course presentations. Each presentation
is a client, with its own cohort, course design and assessment schedule.
The task is the same early warning, made 28 days into the course: will the
student withdraw or fail? It uses only clicks, assessments and registration
known by that day. Students who had already left are dropped, which leaves
27,538 students, 348–2,021 per presentation, 44% of them at risk. Same
protocol: 5 seeds, 30 rounds, 11 of 22 clients per round. A "school" below
is a course presentation.

<!-- table:oulad_headline -->

| Setting | Test AUROC | F1 | Worst-school F1 |
| --- | --- | --- | --- |
| Centralized (pooled data, no privacy) | 0.718 ± 0.006 | 0.656 ± 0.005 | — |
| FedAvg | 0.715 ± 0.008 | 0.651 ± 0.004 | 0.406 ± 0.074 |
| DP-FedAvg, ε = 16 | 0.716 ± 0.006 | 0.652 ± 0.004 | 0.402 ± 0.058 |
| DP-FedAvg, ε = 8 | 0.715 ± 0.006 | 0.651 ± 0.007 | 0.414 ± 0.069 |
| DP-FedAvg, ε = 4 | 0.711 ± 0.007 | 0.652 ± 0.007 | 0.414 ± 0.055 |
| DP-FedAvg, ε = 2 | 0.696 ± 0.021 | 0.644 ± 0.010 | 0.402 ± 0.058 |
| DP-FedAvg, ε = 1 | 0.649 ± 0.063 | 0.628 ± 0.022 | 0.398 ± 0.025 |

<!-- /table:oulad_headline -->

![Privacy vs utility on OULAD](docs/results/oulad/figures/privacy_utility.png)

What carries over from the synthetic results, and what does not:

- **Federation is still nearly free:** 0.715 against 0.718 for pooled
  data. The real task is harder (0.72 against 0.79): a month of clicks and
  first assessments says less than the synthetic features.
- **DP costs the same down to ε = 4 and more below it:** ε = 4 costs
  0.004 AUROC, as on synthetic data, but ε = 2 costs 0.019 and ε = 1 costs
  0.066 (0.044 on synthetic data), with seeds disagreeing by ±0.06. At
  ε = 0.5 the model is close to chance (0.575 ± 0.109). The noise is the
  same as in the synthetic run, since q and the number of rounds are the
  same; the weaker signal is drowned sooner. F1 hides this: with 44% of
  students at risk, flagging everyone already scores F1 ≈ 0.61, and F1 at
  ε = 0.5 is still 0.619.
- **Personalization pays off more:** Ditto lifts AUROC from 0.715 to 0.770,
  against +0.022 on synthetic data, because presentations differ more than
  the synthetic schools. It still does not help the worst presentation.
- **Attacks and audit hold:** model replacement by 4 malicious
  presentations drops FedAvg to 0.356, while every robust aggregator stays
  at 0.710–0.717. LiRA stays at chance (attack AUC 0.47–0.52, TPR at 1% FPR
  ≤ 0.014). The audit's 95% lower bound stays at or below 1.99 for every
  budget. At ε = 1 its point estimate (1.15) is 0.6 standard errors above
  the accountant's 1.00. That is sampling noise, and it shows the
  accounting is close to tight at small ε.

<!-- table:oulad_fairness -->

| Setting | AUROC | Worst-school F1 | School F1 std | EO gap: gender / low income / disability |
| --- | --- | --- | --- | --- |
| FedAvg | 0.715 | 0.406 | 0.099 | 0.054 / 0.023 / 0.021 |
| q-FFL (q = 1) | 0.716 | 0.402 | 0.096 | 0.055 / 0.020 / 0.017 |
| q-FFL (q = 5) | 0.715 | 0.408 | 0.093 | 0.066 / 0.027 / 0.028 |
| Ditto (λ = 0.1) | 0.770 | 0.390 | 0.097 | 0.022 / 0.030 / 0.019 |
| DP-FedAvg (ε = 4) | 0.711 | 0.414 | 0.096 | 0.052 / 0.013 / 0.012 |

<!-- /table:oulad_fairness -->

**Without random sampling, DP-FTRL wins on real data,** with all three
server steps. It is ahead in 11 of the 12 cells below, and the twelfth
(ε = 8, step 1) is a tie within the CIs:

<!-- table:oulad_dp_ftrl -->

| Server step | Mechanism | ε = 8 | ε = 4 | ε = 2 | ε = 1 |
| --- | --- | --- | --- | --- | --- |
| FedAvg step (lr 1)<br><sub>no DP: 0.715</sub> | DP-FedAvg, random sampling | **0.692 ± 0.013** | 0.651 ± 0.043 | 0.576 ± 0.114 | 0.548 ± 0.154 |
|  | DP-FedAvg, fixed rota | 0.681 ± 0.036 | 0.619 ± 0.100 | 0.574 ± 0.126 | 0.546 ± 0.111 |
|  | DP-FTRL, fixed rota | 0.688 ± 0.033 | **0.671 ± 0.045** | **0.659 ± 0.036** | **0.649 ± 0.061** |
| Smaller step (lr 0.1)<br><sub>no DP: 0.716</sub> | DP-FedAvg, random sampling | 0.715 ± 0.006 | 0.711 ± 0.007 | 0.696 ± 0.021 | 0.649 ± 0.063 |
|  | DP-FedAvg, fixed rota | 0.712 ± 0.006 | 0.702 ± 0.013 | 0.672 ± 0.031 | 0.605 ± 0.071 |
|  | DP-FTRL, fixed rota | **0.717 ± 0.006** | **0.715 ± 0.006** | **0.707 ± 0.010** | **0.683 ± 0.036** |
| FedAdam (lr 0.1)<br><sub>no DP: 0.715</sub> | DP-FedAvg, random sampling | 0.699 ± 0.009 | 0.667 ± 0.047 | 0.655 ± 0.041 | 0.649 ± 0.033 |
|  | DP-FedAvg, fixed rota | 0.695 ± 0.010 | 0.666 ± 0.038 | 0.647 ± 0.036 | 0.618 ± 0.057 |
|  | DP-FTRL, fixed rota | **0.710 ± 0.004** | **0.705 ± 0.009** | **0.695 ± 0.014** | **0.664 ± 0.018** |

<!-- /table:oulad_dp_ftrl -->

With a step of 0.1, DP-FTRL at ε = 4 matches training without DP (0.715
against 0.716). At ε = 1 it keeps 0.683, against 0.649 for DP-FedAvg with
random sampling. Even with the plain step of 1, where it lost on synthetic
data, it holds 0.649 at ε = 1 against 0.548. The noise is the same as on
synthetic data, and with a step of 1 DP-FTRL's model again lands furthest
from the noise-free one. Here, though, the extra distance is mostly in the
scale of the weights. Their direction is the closest of the three: 45° off,
against 50° for random sampling and 56° for the rota. On synthetic data it
was the furthest off (49° against 34° and 38°). So which mechanism wins
depends on the data, and on this data it is DP-FTRL.

<!-- table:oulad_dp_ftrl_noise -->

| Mechanism | σ | Noise on the running sum | Noise per step | Distance from the noise-free model: lr 1 / lr 0.1 / FedAdam | Angle between the weights: lr 1 / lr 0.1 / FedAdam |
| --- | --- | --- | --- | --- | --- |
| DP-FedAvg, random sampling | 3.38 | 1.15 | 0.31 | 1.26 / 0.28 / 0.84 | 50° / 18° / 44° |
| DP-FedAvg, fixed rota | 4.49 | 1.52 | 0.41 | 1.68 / 0.50 / 1.16 | 56° / 28° / 47° |
| DP-FTRL, fixed rota | 8.82 | 1.31 | 0.84 | 1.91 / 0.26 / 0.53 | 45° / 14° / 26° |

<!-- /table:oulad_dp_ftrl_noise -->

![DP-FTRL against DP-FedAvg on OULAD](docs/results/oulad/figures/dp_ftrl.png)

Results: [`docs/results/oulad/`](docs/results/oulad/). To reproduce,
download OULAD from the [UCI repository](https://archive.ics.uci.edu/dataset/349), then:

```bash
fedpriv oulad --raw-dir path/to/unzipped --out-dir data/oulad
fedpriv experiment --data data/oulad/students.csv --out-dir results/oulad \
  --only centralized fedavg dp_sweep fairness byzantine lira privacy_audit dp_ftrl
```

---

## What is implemented

| Area | Components |
|---|---|
| **Federated learning** | FedAvg, FedProx, SCAFFOLD (Karimireddy et al. 2020), server optimizers FedAvgM / FedAdam / FedYogi / FedAdagrad (Reddi et al. 2021), Ditto personalization (Li et al. 2021), q-FFL fair aggregation (Li et al. 2020); fixed, Poisson or rota client sampling, dropout; logistic regression and an MLP behind one flat-parameter model interface |
| **Differential privacy** | School-level DP-FedAvg (McMahan et al. 2018): Poisson sampling, per-school clipping, Gaussian noise on the sum. DP-FTRL (Kairouz et al. 2021) for schools on a fixed public rota: tree aggregation with restarts and the Honaker estimator, no sampling needed, plus a no-amplification rota baseline. Student-level DP-SGD inside each school (Abadi et al. 2016), which also holds against the server. Noise calibration to a target ε |
| **Privacy accounting** | Exact RDP of the Poisson-subsampled Gaussian (Mironov, Talwar & Zhang 2019) with the tight RDP→(ε, δ) conversion. For the rota, the exact sensitivity of every released sum under the public schedule. Cross-checked against Google's `dp-accounting` in the tests |
| **Secure aggregation** | Bonawitz et al. (2017): X25519 key agreement, HKDF + ChaCha20 pairwise and self masks over ℤ/2⁶⁴ fixed point, Shamir t-of-n sharing for dropout recovery. Wired into training; bit-exact with plain FedAvg |
| **Robustness** | Coordinate median, trimmed mean, Krum, Multi-Krum, norm bounding. Byzantine attacks: sign flip, Gaussian, model replacement, label flipping, ALIE (Baruch et al. 2019), IPM (Xie et al. 2020) |
| **Attacks and auditing** | LiRA (Carlini et al. 2022) and loss-threshold membership inference reporting TPR at low FPR; analytic update inversion against real multi-step updates; one-run canary audit of DP-FedAvg with a rigorous ε lower bound (Steinke et al. 2023) and estimate (Andrew et al. 2024) |
| **Evaluation** | AUROC, AUPRC, Brier, ECE; F1 at a federated validation threshold; per-school fairness; subgroup gaps (equal opportunity, FPR, calibration) by gender, income and disability |
| **Communication** | QSGD stochastic quantization with exact wire-size accounting |
| **Data** | Synthetic generator with tunable quantity skew, label skew, covariate shift and concept shift; an OULAD loader (32,593 real students, course presentations as clients) with a leakage-safe early-warning cutoff, evaluated end to end; federated standardization from per-school sufficient statistics |
| **Deployment** | HTTP coordinator and school client processes: registration, long-polled round tasks, round deadlines with straggler dropout, idempotent retries, secure aggregation over the wire with encrypted share relay and dropout recovery, JSON-lines round logs, evaluation from confusion counts and score histograms only. Same parameters as the simulator to 1e-9. Docker Compose with one container per school |
| **Engineering** | Installable package and CLI, one YAML config schema, multi-seed runner with CIs, 200+ tests (pytest + hypothesis), ruff, GitHub Actions on Python 3.10–3.12 |

---

## Quick start

```bash
git clone https://github.com/Space-Paragon1/Federated-learning-for-privacy.git
cd Federated-learning-for-privacy
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

```bash
fedpriv train --config configs/dp_fedavg.yaml        # DP-FedAvg at ε = 4
fedpriv train --config configs/dp_ftrl.yaml          # DP-FTRL on a fixed rota at ε = 4
fedpriv experiment --quick                           # every experiment, 2 seeds, ~1 min
fedpriv experiment                                   # reference run: 5 seeds, ~15 min
pytest                                               # test suite
```

`fedpriv train` generates the synthetic dataset on first use. To regenerate it
with other heterogeneity settings, run `fedpriv data --help`.

---

## CLI

```bash
# Training: any config key can be overridden with --set
fedpriv train --rounds 50 --client-frac 0.3 --model mlp
fedpriv train --target-epsilon 2 --clip-norm 0.5          # school-level DP, σ calibrated
fedpriv train --dp-mechanism tree --server-opt adam --server-lr 0.1   # DP-FTRL, no sampling
fedpriv train --dp-sgd --set local.dp_sgd.noise_multiplier=1.1 local.dp_sgd.sample_rate=0.05
fedpriv train --secure-agg --dropout 0.2                  # server only sees the sum
fedpriv train --aggregator krum --set aggregator_kwargs.n_byzantine=2
fedpriv train --compress --compression-bits 2 --out run.json
fedpriv train --set algorithm=scaffold                    # or server_opt=adam server_lr=0.1
fedpriv train --set personalization=ditto ditto_lambda=0.1
fedpriv train --aggregator qffl --set aggregator_kwargs.q=1.0

# Networked: coordinator plus one OS process (or container) per school
fedpriv net-demo --clients 8 --rounds 20 --secure-agg --straggler 7 --round-timeout 3
fedpriv serve --clients 20 --rounds 30 --port 8000         # on the server
fedpriv school --server http://server:8000 --data school_03.csv   # at each school
make docker-demo                                          # same, in Docker Compose

# Real data: OULAD (download it from UCI, see fedpriv/data/oulad.py)
fedpriv oulad --raw-dir ~/Downloads/OULAD --out-dir data/oulad
fedpriv train --data data/oulad/students.csv

# Privacy calculator: ε for a noise level, or the noise needed for a target ε
fedpriv privacy --sigma 1.1 --q 0.5 --rounds 30
fedpriv privacy --target-epsilon 4 --q 0.5 --rounds 30

# Experiments and figures
fedpriv experiment --only dp_sweep heterogeneity fairness lira --seeds 3
python -m fedpriv.viz.figures results/experiment_results.json
make docs        # README tables, figures and dashboard from docs/results
make report      # technical report PDF (headless Chrome)
fedpriv centralized
```

Configs in [`configs/`](configs) all use one schema, which is the
`FLConfig` dataclass in [`fedpriv/fl/trainer.py`](fedpriv/fl/trainer.py).
Unknown keys are rejected rather than ignored.

---

## Design notes

### Two privacy units

| | School-level DP (DP-FedAvg) | Student-level DP (local DP-SGD) |
|---|---|---|
| Protects | whether a school took part at all | whether one student's record was used |
| Who adds noise | the server, after summing clipped updates | each school, before its update leaves |
| Trusts the server? | yes, to add the noise (or use secure aggregation) | no |
| Accounting | Poisson rate q = fraction of schools per round, T rounds | rate = students per step, steps × rounds that school joined (worst school reported) |

### Why the accounting changed

The original accountant used `α·q²/(2σ²)` for the subsampled Gaussian. That is
not a valid bound at q = 0.5, and ε was under-reported by up to 2.2× (σ = 0.5,
30 rounds: 41.5 reported, 90.1 true). The mechanism also added `σC` noise to
the *average* of ~10 updates, roughly 10× more noise than the reported ε
needed. Both are fixed; [ROADMAP.md](ROADMAP.md) lists the full audit.

### Threshold selection without pooling predictions

Every school computes its confusion counts on its own validation split over a
grid of 99 thresholds and sends only those counts. Their sum equals the pooled
confusion matrix, so the F1-optimal threshold matches the one a central
analyst would pick. A fixed threshold of 0.5 on data with 27% positives gave
recall 0.15 in the original code.

### Secure aggregation in the training loop

The server receives only masked vectors that look uniformly random. Clients
do everything that needs their own update locally: clipping for DP, or
multiplying by their sample count and appending it, so weighted FedAvg can be
finished from the sum alone. Robust aggregators need individual updates, so
they cannot run on top of secure aggregation; the trainer refuses that
combination instead of silently weakening one of them.

### Running across machines

`fedpriv serve` is the coordinator and `fedpriv school` is one school. A
school reads only its own CSV, makes its own train/validation/test split, and
sends three kinds of message: sufficient statistics (n, Σx, Σx²) at
registration, a parameter update per round it is picked for, and at the end
confusion counts over the threshold grid plus a 1,000-bin histogram of test
scores per label. The coordinator never sees a record or a prediction, yet
reports pooled F1 at the federated threshold and AUROC exact to the bin width.

Each round has a deadline. A school that misses it is dropped for that round,
and its late update is rejected as stale rather than mixed into the next one.
Updates carry the round number, so a retry after a timeout cannot be counted
twice.

With `--secure-agg` the round runs the four stages of Bonawitz et al. over
HTTP, each with its own deadline: schools advertise two X25519 keys, send
Shamir shares to each other encrypted with ChaCha20-Poly1305 (the coordinator
relays ciphertexts it cannot read), upload masked updates, then reveal just
enough shares to strip the masks. A school that stalls after sharing its keys
is recovered from the others' shares; the coordinator only ever holds masked
vectors and their sum. Schools refuse to unmask if the coordinator claims
fewer than t survivors or names a school that never shared keys, so it cannot
trick them into exposing one update. Aggregation, DP noise and accounting
are the simulator's own functions: on the same data with full participation
the networked run reaches the simulator's parameters to within 1e-9
(`tests/test_net.py`).

`make docker-demo` runs the same system as nine containers: a coordinator
and eight schools, each mounting only its own CSV, with secure aggregation on
and school 7 sleeping past every deadline. In the run checked for this
README it finished 30 rounds at test AUROC 0.798. School 7 was picked and
dropped in 23 of them, and every one of those rounds recovered its masks
from the other schools' shares; none aborted.

---

## Repository layout

```
fedpriv/
├── cli.py, config.py           # `fedpriv` command, YAML ⇄ dataclass config
├── data/                       # synthetic generator, OULAD loader, splits, federated scaling
├── models/                     # logistic regression, MLP (flat θ, per-example grads)
├── fl/                         # client training, sampling, aggregators, server optimizers, loop
├── net/                        # HTTP coordinator, school client, wire protocol, launchers
├── privacy/                    # RDP accountant, DP-FedAvg, DP-SGD, secure aggregation, QSGD
├── attacks/                    # membership inference (loss, LiRA), update inversion, Byzantine
├── metrics/                    # classification, fairness, personalization, systems, CIs
├── experiments/                # centralized baseline, multi-seed experiment suite
└── viz/                        # figures for the README
configs/                        # example run configs
deploy/                         # Docker Compose: one coordinator, eight school containers
docs/results/                   # committed reference run (JSON + figures)
docs/report/                    # technical report (HTML source + PDF)
docs/index.html                 # dashboard with the privacy-budget explorer (GitHub Pages)
tests/                          # unit, property-based and end-to-end tests
```

---

## Roadmap

All five phases are done:
1. correctness and foundation;
2. tested attacks and defenses;
3. modern algorithms and subgroup fairness;
4. a networked deployment with secure aggregation over the wire;
5. generated result tables, a technical report, and the threat model, model
   card and datasheet.

Every roadmap item is done, including results on real data (OULAD), a
hosted dashboard and a verified Docker deployment. Two extensions followed:
the demo GIF of the dashboard and DP-FTRL. See [ROADMAP.md](ROADMAP.md).

---

## References

- McMahan et al. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data. *(FedAvg)*
- McMahan, Ramage, Talwar & Zhang (2018). Learning Differentially Private Recurrent Language Models. *(DP-FedAvg)*
- Abadi et al. (2016). Deep Learning with Differential Privacy. *(DP-SGD)*
- Mironov, Talwar & Zhang (2019). Rényi Differential Privacy of the Sampled Gaussian Mechanism.
- Balle et al. (2020). Hypothesis Testing Interpretations and Rényi Differential Privacy.
- Bonawitz et al. (2017). Practical Secure Aggregation for Privacy-Preserving Machine Learning.
- Li et al. (2020). Federated Optimization in Heterogeneous Networks. *(FedProx)*
- Karimireddy et al. (2020). SCAFFOLD: Stochastic Controlled Averaging for Federated Learning.
- Reddi et al. (2021). Adaptive Federated Optimization. *(FedAdam, FedYogi, FedAvgM)*
- Li, Sanjabi, Beirami & Smith (2020). Fair Resource Allocation in Federated Learning. *(q-FFL)*
- Li, Hu, Beirami & Smith (2021). Ditto: Fair and Robust Federated Learning Through Personalization.
- Hardt, Price & Srebro (2016). Equality of Opportunity in Supervised Learning.
- Kuzilek, Hlosta & Zdrahal (2017). Open University Learning Analytics Dataset. *Scientific Data* 4.
- Alistarh et al. (2017). QSGD: Communication-Efficient SGD via Gradient Quantization and Encoding.
- Blanchard et al. (2017). Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent. *(Krum)*
- Yin et al. (2018). Byzantine-Robust Distributed Learning: Towards Optimal Statistical Rates.
- Baruch, Baruch & Goldberg (2019). A Little Is Enough: Circumventing Defenses for Distributed Learning.
- Xie, Koyejo & Gupta (2020). Fall of Empires: Breaking Byzantine-Tolerant SGD by Inner Product Manipulation.
- Carlini et al. (2022). Membership Inference Attacks From First Principles. *(LiRA)*
- Kairouz et al. (2021). Practical and Private (Deep) Learning without Sampling or Shuffling. *(DP-FTRL)*
- Honaker (2015). Efficient Use of Differentially Private Binary Trees.
- Yeom et al. (2018). Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting.
- Zhu, Liu & Han (2019). Deep Leakage from Gradients.
- Steinke, Nasr & Jagielski (2023). Privacy Auditing with One (1) Training Run.
- Andrew et al. (2024). One-shot Empirical Privacy Estimation for Federated Learning.
- Dong, Roth & Su (2022). Gaussian Differential Privacy.
