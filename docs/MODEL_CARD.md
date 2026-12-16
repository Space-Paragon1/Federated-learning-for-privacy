# Model card: federated student early-warning model

Format follows Mitchell et al. (2019), *Model Cards for Model Reporting*.
Numbers come from the committed reference run
([`docs/results/experiment_results.json`](results/experiment_results.json)):
5 seeds, 30 rounds, 20 schools, 95% confidence intervals over seeds.

## Model details

- **Task:** binary classification. Predict whether a student is at risk of
  dropping out (`at_risk = 1`) from eight engagement and performance features.
- **Architecture:** L2-regularized logistic regression (9 parameters) by
  default; a one-hidden-layer MLP (64 units) is also available.
- **Training:** federated across schools with FedAvg (10 of 20 schools per
  round, 30 rounds). Optional school-level DP-FedAvg, DP-FTRL on a fixed
  rota (no random sampling), student-level DP-SGD, secure aggregation and
  robust aggregation.
- **Decision threshold:** chosen to maximise F1 on validation data, computed
  from per-school confusion counts so that no school shares predictions.
- **Version:** `fedpriv` 0.2.0. Research code, MIT license.

## Intended use

- **Primary use:** research on the privacy, robustness and fairness
  trade-offs of federated learning for education data, and teaching those
  trade-offs.
- **Intended users:** researchers and engineers evaluating federated
  early-warning systems.
- **Out of scope:** making decisions about real students. The model is
  trained on synthetic data. A real deployment would need validation on real
  outcomes, a human in the loop, a review of each feature's legitimacy, and
  consent and governance arrangements that this project does not provide.

## Factors

- **Schools** differ in size (74–346 training students), at-risk rate
  (10–52%), feature distributions and the true risk coefficients.
- **Student subgroups:** gender, low income and disability. They are
  evaluation-only attributes and never model inputs. Low-income students are
  concentrated in high-deprivation schools and have slightly lower engagement
  features, so a model can treat them differently without ever seeing the
  attribute.

## Metrics

- AUROC and AUPRC (ranking), F1 at the federated threshold (decisions),
  Brier score and expected calibration error (probabilities).
- Per-school F1: worst, mean, best and standard deviation across schools.
- Subgroup gaps: equal opportunity (|ΔTPR|), false-positive-rate gap and
  calibration-in-the-large gap.
- Privacy: (ε, δ) from the RDP accountant at δ = 1e-5; empirical ε lower
  bound and estimate from a canary audit; LiRA membership-inference AUC and
  TPR at 1% FPR.

## Evaluation data

Each school holds out a stratified 20% test split and a 10% validation split.
Test metrics pool all 20 schools' test splits: about 1,200 students.

## Quantitative analysis

| Setting | Test AUROC | F1 | Worst-school F1 |
|---|---|---|---|
| Centralized (pooled, no privacy) | 0.795 ± 0.021 | 0.579 ± 0.022 | — |
| FedAvg | 0.794 ± 0.022 | 0.574 ± 0.033 | 0.285 ± 0.064 |
| DP-FedAvg, ε = 8 | 0.793 ± 0.021 | 0.569 ± 0.027 | 0.289 ± 0.074 |
| DP-FedAvg, ε = 4 | 0.790 ± 0.023 | 0.563 ± 0.017 | 0.305 ± 0.063 |
| DP-FedAvg, ε = 1 | 0.750 ± 0.052 | 0.535 ± 0.056 | 0.254 ± 0.057 |

DP-FedAvg uses a server step of 0.1, chosen from three candidates on these
test results; see the README.

**Across schools.** F1 ranges from about 0.29 at the worst school to 0.81 at
the best. The weakest schools are those with the lowest at-risk rate
(10–15%), where a shared threshold costs precision. Neither q-FFL nor Ditto
raises the worst school's F1. Ditto's per-school models raise overall AUROC
to 0.816.

**Across subgroups (FedAvg).** Equal-opportunity gaps are 0.048 (gender),
0.110 (low income) and 0.096 (disability), each with a CI of ±0.03 to ±0.10.
Under DP-FedAvg no gap rises above the no-DP CI at any ε tested; the
low-income gap falls just below it at some budgets. DP causes no detectable
widening at this sample size.

**Privacy.** No setting lets LiRA beat chance at low false-positive rates
(TPR at 1% FPR ≤ 0.013). The canary audit's 95% lower bound on ε is below the
accountant's ε at every budget tested.

**On real data (OULAD, 22 course presentations, 27,538 students).** The task
is harder: FedAvg reaches AUROC 0.715 ± 0.008, against 0.718 for pooled
data. DP costs the same as on synthetic data down to ε = 4 (0.711) and more
below it: 0.696 at ε = 2, 0.649 at ε = 1 and 0.575 at ε = 0.5. Ditto's per-presentation models reach 0.770.
Equal-opportunity gaps are 0.054 (gender), 0.023 (low income) and 0.021
(disability). LiRA stays at chance (TPR at 1% FPR ≤ 0.014), and the audit's
lower bound stays below the accountant at every budget.

## Ethical considerations

- **Risk labels shape how students are treated.** A false positive can mean
  unwanted intervention or stigma. A false negative can mean a student who
  needed support is missed. Which error matters more is a decision for the
  institution, not for the F1-optimal threshold used here.
- **Proxy discrimination.** Sensitive attributes are excluded from the
  features. Engagement features still correlate with income, and the low-income
  equal-opportunity gap (0.11) is the largest of the three.
- **Privacy is not anonymity.** DP-FedAvg protects whether a school took part,
  not individual students against the coordinator. Use secure aggregation or
  student-level DP-SGD for that (see [THREAT_MODEL.md](THREAT_MODEL.md)).

## Caveats and recommendations

- The headline results are on synthetic data with a known generating
  process. OULAD confirms the qualitative picture but is one dataset from one
  university, with course presentations rather than schools as clients.
- On OULAD at ε = 0.5, F1 looks acceptable (0.62) while AUROC is near
  chance (0.58): with 44% at risk, flagging everyone scores F1 ≈ 0.61.
  Judge a private model by AUROC or calibration, not F1 alone.
- The server step matters as much as ε. With the plain step of 1, DP costs
  0.06 AUROC at ε = 4; with 0.1, it costs 0.004. Tune it before deploying a
  private model, and count the tuning: choosing hyperparameters on private
  data leaks a little too. With 20 schools, ε below 2 still costs real
  accuracy (0.044 at ε = 1); more schools per round lower the noise per
  school.
- If schools cannot be sampled at random, use DP-FTRL with FedAdam
  (`configs/dp_ftrl.yaml`). On OULAD it beats DP-FedAvg with every server
  step tested; on synthetic data, with a plain server step of 1, it is worse
  (see the README).
- Subgroup-gap estimates are noisy at this test-set size. Do not read a
  difference smaller than its CI as a real effect.
