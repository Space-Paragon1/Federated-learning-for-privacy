# Threat model

This document states who `fedpriv` protects, from whom, under which
assumptions, and where each guarantee stops. Every claim below points at the
code that implements it and the test or experiment that checks it.

## Parties and assets

| Party | Holds | Wants to protect |
|---|---|---|
| **Student** | one record at one school | whether their record was used, and its contents |
| **School** (client) | its own students' records, its local model updates | its students; also whether the school took part at all |
| **Coordinator** (server) | the global model, round schedule, aggregate statistics | the integrity of the global model |
| **Model consumer** | the released global model | correct, fair predictions |

The released global model and anything the coordinator sees are treated as
public.

## Adversaries

| Adversary | Capability | Mechanism | Where |
|---|---|---|---|
| **Curious coordinator** | follows the protocol, inspects every message | secure aggregation: sees masked vectors and their sum only | `fedpriv/net/secagg.py`, `fedpriv/privacy/secure_aggregation.py` |
| **Curious coordinator, no trust at all** | as above, and does not add DP noise honestly | student-level DP-SGD, applied by each school before its update leaves | `fedpriv/privacy/dpsgd.py` |
| **Model consumer / outsider** | sees only the final model (black-box or white-box) | school-level DP-FedAvg with exact RDP accounting | `fedpriv/privacy/dp.py`, `fedpriv/privacy/accountant.py` |
| **Malicious schools** (up to 20%) | send arbitrary updates every round, poison their own data | robust aggregation: median, trimmed mean, (Multi-)Krum, norm bounding | `fedpriv/fl/aggregators.py`, `fedpriv/attacks/byzantine.py` |
| **Network** | drops, delays or replays messages | round deadlines, round-tagged idempotent updates, AEAD on relayed shares | `fedpriv/net/server.py`, `fedpriv/net/secagg.py` |

## Guarantees and their limits

### School-level DP (DP-FedAvg)

*Guarantee.* (ε, δ)-DP with respect to adding or removing one whole school,
for any adversary who sees **every intermediate global model**. The
accountant computes exact RDP of the Poisson-subsampled Gaussian and
converts it with the tight conversion of Balle et al. (2020). It is
cross-checked against Google's `dp-accounting` (`tests/test_accountant.py`).

*Assumptions.* Schools are sampled by Poisson sampling with rate q (enforced
whenever this mechanism is on), and nobody who sees the models learns who was
sampled: the ε relies on amplification by sampling. The coordinator clips each
update and adds the noise honestly. The noise is added to the sum and divided
by the expected count qN, never the realized count, which would leak
participation.

*Limits.* This protects schools, not individual students against a
coordinator that sees individual updates. Use secure aggregation or DP-SGD
for that. With only 20 schools the utility cost climbs below ε ≈ 2: with
the server step of 0.1 used for DP runs, ε = 1 costs 0.044 AUROC. The server
step is applied to the released noisy average, so it is post-processing and
does not change ε.

*Checked by.* The one-run canary audit (`fedpriv/privacy/audit.py`). Its 95%
lower bound on ε never exceeds the accountant's ε, which it would if the
mechanism or the accounting were broken. The audit sees only the final
model, so its bound is expected to be loose.

### School-level DP without sampling (rota, DP-FTRL)

*Guarantee.* (ε, δ)-DP with respect to replacing one school's updates with
zeros (zero-out adjacency, as in Kairouz et al. 2021), for any adversary who
sees every intermediate global model **and knows the schedule**. Schools join
on a fixed, public rota, so no amplification is claimed. `cyclic` adds fresh
noise every round. `tree` (DP-FTRL) releases noisy running sums through tree
aggregation. Either way, everything released is one Gaussian mechanism whose
sensitivity is computed exactly from the schedule
(`fedpriv/privacy/tree.py`). A test checks that number against the actual
change in every block the tree releases when one school is zeroed out.

*Assumptions.* The rota is fixed before training and does not depend on the
data; the tree's restart period is chosen from the schedule alone. The
coordinator adds the noise honestly, as above.

*Limits.* Without amplification the same ε needs more noise: σ = 4.49 for
the rota at ε = 4, against 3.38 with Poisson sampling. Whether DP-FTRL wins
that back depends on the server step and on the data (see the README).

### Student-level DP (DP-SGD inside each school)

*Guarantee.* (ε, δ)-DP with respect to one student's record. It holds even
against the coordinator, because the noise is added before the update leaves
the school. The reported ε is the worst case over schools, counting local
steps × rounds that school took part in.

*Limits.* Training is slower and noisier per school. The guarantee is per
record, so a student with several records is protected per record only.

### Secure aggregation

*Guarantee.* In the honest-but-curious model, with fewer than t colluding
parties, the coordinator learns only Σ x_u over the schools that finished the
round. It learns nothing else about any single update. It cannot read the
Shamir shares it relays, because they are encrypted with ChaCha20-Poly1305
under a pairwise X25519 key, with the round and both ids as associated data.

*Robustness to dropout.* A school that drops after sharing keys has its
pairwise masks rebuilt from t shares of its mask key. A school that drops
before sharing is simply absent. Fewer than t survivors at any stage aborts
the round; under DP, the round still releases noise.

*Checks against a malicious coordinator.* A school refuses to unmask if
told that fewer than t schools sent masked inputs, or if told about a school
that never shared keys with it. Both requests would let the coordinator
collect the self-mask seed and the mask key of the same school.

*Limits.*
- There is no PKI: the coordinator relays public keys, so an actively
  malicious coordinator could substitute keys and impersonate schools. The
  real fix is the signature-based consistency checks from the paper's
  malicious-model variant, which are not implemented.
- Secure aggregation hides individual updates. Robust aggregators need those
  updates, so the two cannot be combined. Both the trainer and the
  coordinator refuse the combination.
- Fixed point over ℤ/2⁶⁴ with 24 fractional bits. Values with magnitude of
  2³⁹ or more raise an error instead of wrapping silently.

### Byzantine robustness

*Evidence, not a proof.* An attack × aggregator matrix with 4 of 20 schools
malicious for the whole run (`exp_byzantine`). Model replacement takes
FedAvg from 0.79 to 0.30 AUROC; every robust rule holds at 0.78–0.79.
Robust rules have known adaptive attacks beyond ALIE and IPM, and these
results are on a convex model.

## Attacks used to measure leakage

| Attack | What it measures | Result on this data |
|---|---|---|
| Analytic update inversion | whether one school's update gives back a record | exact for a single record, even after 100 local steps; at most 2% of records for batches of 16 or more |
| LiRA, 16 shadow federations | per-student membership in the final model | AUC ≤ 0.57, TPR@1%FPR ≤ 0.013 across settings |
| Canary audit | empirical ε of DP-FedAvg | lower bound well below the accountant at every ε |

## Out of scope

- Data poisoning that stays inside the clipping bound and the robust rule's
  tolerance, aimed at a specific subgroup.
- Side channels: timing, message sizes, the set of schools active in a round.
  Participation itself is visible to the coordinator unless DP is on.
- Model stealing and inference-time attacks on a deployed model.
- Authentication and transport security (TLS) between schools and the
  coordinator. The HTTP server here is for experiments, not for exposure to
  the internet.
