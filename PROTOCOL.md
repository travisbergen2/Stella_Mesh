# Stella Mesh — Registration Protocol E-SM1 (Variant B recovery benchmark)

**Status:** DRAFT — awaiting Travis's sign-off. No registered run may start before this line reads `APPROVED`.

Version: v1-draft, 2026-11-28. Drafted by Claude for Travis Bergen's correction.
Source design: *The Classification as a Neural Mesh — a design note* (Milo, 2026-11-27).
Source mathematics: *Cyclic Cubic Fields and Primitive Cubic Characters: A Lean-Verified
Classification* (Bergen, 2026-11-26; travisbergen2/Gaussian-IMM, branch cubic-kronecker-weber, commit f8276d3).

Grades as in the design note: [T] proved/verified · [P] proved modulo a named input · [Cj] conjecture/overlay · [Open] undecided.

---

## 0. How this protocol works

- Everything below is fixed **before** any training run. `stella_mesh/train.py` refuses to run a
  registered experiment unless this file contains the line `**Status:** APPROVED`, and it writes the
  SHA-256 of this file into every run's `meta.json`. A run whose recorded hash differs from the approved
  file's hash is not a registered run.
- Smoke runs (`--smoke`) exist only to check that the pipeline executes. They read the train split
  only, run about 30 steps, write no results, and never read validation or test data.
- After approval, no threshold, hyperparameter, split or metric changes. Any change is a new protocol
  version (E-SM1 v2) with its own approval, and every earlier result stays on record.

## 1. Question

Can a **relaxed** mesh (Variant B: soft ternary digits, complex phases, multiplicative assembly, trained
end to end) recover the conjugate character pair {Ψ, Ψ̄} of a cyclic cubic field **exactly** from local data?

The answer key is a theorem (Theorem C, [T]): the pair classifies the field. The success criterion is exact
recovery of the pair, not a loss value (design note §5).

## 2. Decisions taken (Travis, 2026-11-28)

| Open decision (design note §9) | Decision |
|---|---|
| 9.1 Carry the pair or fix an orientation? | **Carry the pair.** The loss is the minimum over the two orientations, the readout is conjugation-invariant, and either orientation counts as exact recovery. |
| 9.2 Variant A or Variant B first? | **Variant B.** The design note grades it [Cj], and it gives up the source's exactness. That trade is taken knowingly. The exact symbolic check (§6) is kept *outside* the model as the referee. |
| Input data | **Both, as two tasks** (§4), decided separately. |
| 9.3 Degree-unification reading (§7) | Not decided. It does not affect this experiment. [Open] |

## 3. Data

Generator: `python -m stella_mesh.data` (defaults below). Fully deterministic, exact integer arithmetic.

- **Node universe.** The 9-node plus every prime q ≡ 1 (mod 3) with q ≤ 200, which is 22 nodes
  (paper §3.1, §3.3 [T]).
- **Node alphabet.** Digit 0 means inactive, digit 1 means χ_q, digit 2 means χ̄_q, where χ_q(g_q) = ω for
  g_q the smallest primitive root mod q, and χ₉(2) = ω as in the paper. This is a labelling convention,
  not mathematics.
- **A field** is a nonzero digit vector up to global conjugation (d ↦ −d mod 3). Each conductor with
  t active nodes has 2^(t−1) fields (§3.2–3.3, §6 [T]; tested).
- **Observed primes.** All 46 primes p ≤ 200. Every node's prime (3 for the 9-node) is among them.
- **Splits** (seed 20261128):
  - `train` / `val` / `test_id`: an 80/10/10 random split of **all** 6,644 fields with t ∈ {1, 2, 3}
    (5,315 / 664 / 665 fields).
  - `test_t4`: 5,000 distinct fields with t = 4, sampled uniformly. Never seen in training.
  - `test_t5`: 5,000 distinct fields with t = 5, sampled uniformly. Never seen in training.
- **Content hash** (array names, dtypes, shapes and bytes; independent of the zip container):
  `910e40e2563f1050e144a2716ba8d329fe8010b980f14cc573deca11757685c7`
- **Oracle ceiling.** The exact decoder (`stella_mesh/oracle.py`) recovers every field in every split
  uniquely from its observations: identifiable fraction = 1.000 on all five splits. So the information
  suffices, and any miss is the model's.

**Correctness evidence for the answer key** (tests in `tests/`, all passing before approval):
characters are order-3 homomorphisms, and χ₉(4) = ω²; the conductor grammar rejects illegal nodes; there are
2^(t−1) fields per conductor; g(Ψ)³ assembled from local Gauss/Jacobi data equals the brute-force Gauss
sum over (ℤ/f)ˣ; known polynomials for f = 7, 9, 13 are reproduced. **Independent cross-check:** the
splitting predicted by the characters equals the root count mod p of the period polynomial, which is built by
a separate route (Gauss/Jacobi sums), at every p ∤ disc, p ≤ 300, for all fields with t ≤ 2 and samples
at t = 3, 4. Every polynomial discriminant equals f² · (a nonzero square). This is evidence, not a Lean
proof. The code is not formally verified.

**Flag for sign-off: which digit.** The digit used here is the *character exponent* at each node
(paper §3.1–3.2, the assembly side). Design-note row 4 describes a different ternary digit: the
*Kummer-radicand valuation* mod 3 at primes of ℤ[ω] (§4.3, the reconstruction side). They are different
latents. This protocol uses the character-exponent digit because it is the one splitting data determines
directly. Using the row-4 digit would be a separate experiment.

## 4. Tasks

Both tasks share the fields, the splits, the model body and the metrics. Only the per-prime input token differs.

- **Task S (splitting).** Input at each observed prime p: a_p ∈ {0, 1, 3}, the number of degree-1 primes
  of K above p (3 = split, 0 = inert, 1 = ramified). This equals 1 + Ψ(p) + Ψ̄(p) (Theorem D Euler factor,
  [T]). The input is orientation-free by construction.
- **Task P (polynomial).** Input at each observed prime p: (b, c, d) mod p for the period polynomial
  x³ + bx² + cx + d of the field (the minimal polynomial of the Gaussian period over ker Ψ, which depends
  only on the pair). The model must learn the arithmetic that task S hands it directly. The residues at
  46 primes determine the integer coefficients (CRT), so the encoding is lossless for this universe.

## 5. Model (Variant B) and training — fixed

Code: `stella_mesh/mesh.py`, `stella_mesh/train.py`.

- Each node holds a softmax distribution π over its digits {0, 1, 2}. Its soft value at prime p is
  v(p) = π₀ + π₁·χ(p) + π₂·χ̄(p) ∈ ℂ, with χ taken from the fixed alphabet table (not learned).
- Assembly is a **product** over nodes (no aggregator node, no pooling across nodes). Each node receives the
  leave-one-out product of its peers' values at every observed prime (lateral messages).
- Weights are shared by all nodes. A node's identity enters only through its alphabet row
  (permutation-equivariant; tested).
- Readout is a_hat(p) = 1 + 2·Re Ψ(p), the factorizing head of design-note row 11 [Cj as design].
- **Diversity injection** (design note §6 warning): the initial digit logits get seeded Gaussian noise
  (std 0.5). At evaluation the noise generator is seeded (12345), so predictions are deterministic.
- Loss = orientation-min cross-entropy over node digits + 0.1 × MSE(a_hat, a_p) on the observed primes.
- Hyperparameters: d = 64, rounds = 6, AdamW lr 2e-3, weight decay 0.01, batch 128, 150 epochs,
  gradient clip 1.0.
- **Model selection:** the checkpoint with the highest `val` exact recovery (ties broken by lower train
  loss). Test splits are evaluated **once**, with that checkpoint, after training ends.
- **Seeds:** 0, 1, 2 for each task (six registered runs).

## 6. Metrics

Computed by `stella_mesh/evaluate.py`. The decoded field is the per-node argmax digit vector.

- **Exact recovery (primary):** the decoded digits equal the true digits or their conjugate, at every node.
- Grammar-valid: at least one active node (f > 1).
- **Consistent:** the decoded digits, assembled *exactly* from the alphabet table, reproduce every observed
  a_p. This is the symbolic referee, outside the model and never trained on.
- **Certified:** consistent and oracle-identifiable. A certified answer is guaranteed correct, because the
  oracle shows the observations admit only one field.
- Consistent-but-wrong count. It must be 0 whenever the ceiling is 1.0. A nonzero count means a bug, not
  a result.
- Collapse rate: the fraction of truly active nodes with |π₁ − π₂| < 0.1 (the §6 symmetric-collapse warning).

**Reference points** (not thresholds):

| | test_id | test_t4 | test_t5 |
|---|---|---|---|
| Oracle (exact decoder) | 1.000 | 1.000 | 1.000 |
| Chance (correct active set, random orientations) | 0.270 | 0.125 | 0.0625 |

## 7. Decision rule — thresholds (DRAFT VALUES, for Travis to set or confirm)

Each task is decided separately. A task **PASSES** only if **all three seeds** meet **every** threshold for
that task, on exact recovery:

| Task | test_id | test_t4 (size generalization) | test_t5 (size generalization) |
|---|---|---|---|
| S (splitting) | ≥ 0.99 | ≥ 0.95 | ≥ 0.90 |
| P (polynomial) | ≥ 0.90 | ≥ 0.80 | ≥ 0.70 |

Anything else is a **FAIL** for that task and is reported as a fail, with all numbers. No retuning after the
test splits have been read. A failing result is a result.

Additional invalidation rule: if any run reports consistent-but-wrong > 0, that run is void and the cause
is investigated as a bug before anything is concluded.

## 8. What a result would and would not show (fences)

- A PASS shows that this relaxed mesh, at these settings, learned to recover the pair on this finite
  universe (conductors built from the 9-node and primes ≤ 200, t ≤ 5, 46 observed primes). It says
  nothing about larger universes, other degrees, or other architectures.
- The class is thin and solved: the exact decoder already does this task perfectly. The point is the
  testbed, not a new solver (design note §6).
- A PASS on test_t4/test_t5 is evidence for the row-10 reading (size-invariant mesh) within this
  universe, graded [Cj]. It is not a theorem.
- Nothing here touches zeros, analytic continuation, RH or GRH.
- The Python answer key is tested, not formally proved. Its agreement with the Lean theorems is by
  construction and cross-check, not by machine proof.

## 9. Procedure

```
pip install -r requirements.txt
python -m pytest -q                          # all tests must pass
python -m stella_mesh.data --out data/stella_v1.npz
#   -> check content_sha256 equals the hash in section 3
for s in 0 1 2; do
  python -m stella_mesh.train --task splitting  --seed $s
  python -m stella_mesh.train --task polynomial --seed $s
done
python -m stella_mesh.report                 # applies section 7 to runs/*/results.json
```

Each run writes `runs/<task>_seed<k>/{meta.json, log.csv, model.pt, results.json}`.

## 10. Items Travis must confirm or change before approval

1. The thresholds in §7. These are drafts. Nothing in the theory fixes them.
2. The digit choice flagged in §3 (character exponent rather than the row-4 radicand valuation).
3. The universe size (q ≤ 200, observed p ≤ 200) and the size-generalization splits (train t ≤ 3; test t = 4, 5).
4. The hyperparameters in §5, the seed count (3), and the "all seeds must pass" rule.
5. Whether the auxiliary readout loss (weight 0.1) stays. It uses only the input observations, never targets.

To approve: replace the Status line with `**Status:** APPROVED — Travis Bergen, <date>` and commit.
