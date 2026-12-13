# Honeycomb Net — Registration Protocol E-HN1 (draft skeleton)

**Status:** DRAFT — skeleton only. Sections marked **[Travis]** must be filled before any training run.

Version: v0-skeleton, 2026-12-13. Drafted by Claude for Travis Bergen.
Sources: `IMM_HoneycombAlternation.lean`, `IMM_TetraOctaRecursion.lean`, `IMM_Full_Model.lean`
(geometry, Lean-checked); Stella Mesh E-SM1 (the cubic recovery benchmark and its 𝔽₃ forcing result).

Grades: [T] proved/verified · [P] proved modulo a named input · [Cj] conjecture/overlay · [Open] undecided.

---

## 1. The claim, and what this protocol can and cannot test

Travis's intent is that the Honeycomb Net is a **universal neural architecture**. As stated, that claim
is **[Open]**. It has two separate senses, and they need different evidence:

| Sense | What it would mean | How it could be settled | Status |
|---|---|---|---|
| U1. Representational | For every continuous target function on cell inputs, some setting of the weights approximates it | A proof. Training runs cannot show this. | [Open]. One necessary condition is tested (§3). |
| U2. Practical breadth | It learns tasks of different kinds about as well as standard architectures with the same budget | A registered task battery with baselines and thresholds (§4) | [Open]. This protocol tests it. |

U1 proof route, as a sketch only and not a proof: after `diameter_rounds` rounds every output depends
on every input (tested [T]-on-this-code). Each contact slot has its own weights, so information keeps its
direction of arrival, and the per-cell MLPs are universal approximators. A proof would need to show
that the slot-wise linear messages plus residual MLP updates can route all inputs to one cell without
loss, which needs width that grows with the number of cells. That would be graded [P], modulo the MLP
universal approximation theorem. Nobody has written that proof.

## 2. What is built and verified (no training)

Code: `honeycomb/lattice.py`, `honeycomb/net.py`. Tests: `tests/test_honeycomb.py` (16 tests).

- **Lattice:** the finite periodic honeycomb (side L even, L ≥ 4). Every Lean fact used is rechecked
  on every cell: tets are regular; each tet face lies on a core on the opposite side; there are 4 distinct
  cores per tet and 8 distinct tets per core; every face is exactly one tet–core contact, seen identically
  from both sides; the Stella spikes at core (1,1,1) are the cube corners.
- **Mirror:** central inversion maps up(v) ↔ down(−v) and core c ↔ core −c, is an involution, and
  preserves every contact slot by slot (the 3D counterpart of conjugation).
- **Recursion:** between side L and side 2L, every coarse tet is exactly 4 fine tets + 1 fine core, every
  coarse core is 6 fine cores + 8 fine tets, every fine cell has exactly one parent, and volume is conserved.
  This is checked on L = 4 → 8. It is a finite check, not the infinite tiling theorem that the Lean file
  also leaves unproved.
- **Network:** every round passes tets → cores → tets, so no tet–tet or core–core edges exist (tested: after
  r rounds a tet depends on exactly the tets within r hops). It is translation equivariant (tested). With
  `mirror_tied=True` it commutes exactly with the mirror (tested); untied, it can tell the polar pair apart
  (tested). Reach is complete at exactly `diameter_rounds` and not one round earlier (tested; 3 rounds at L = 4, 6 at L = 8).
- **Pyramid:** exact volume-weighted pooling and unpooling between scales (tested on constant fields).

## 3. The forcing question (from E-SM1)

On the cubic benchmark (q ≤ 200, p ≤ 200), the split-prime equations over 𝔽₃ force the pair {Ψ, Ψ̄}
for 100% of fields with ≤ 4 nodes and 4,999 of 5,000 fields with 5 nodes. The inert data settles the
last one (exact decoder: 100%). Those constraints are sums mod 3, so they can be carried exactly across
honeycomb faces. Whether **local** propagation on the honeycomb reaches the forced state, as opposed to
a global solve, is [Open]. It is a candidate task (§4, T1, exact mode).

## 4. Task battery — **[Travis]**

Candidates. Each needs an exact answer key, a baseline with a matched parameter count, and a threshold
written before any run.

| # | Task | Answer key | Needs from Travis |
|---|---|---|---|
| T1 | Cubic recovery on the honeycomb (learned mode; exact-constraint mode) | Theorem C + exact decoder (E-SM1) | Placement of prime nodes and observations on lattice cells. No theorem fixes it. |
| T2 | Degree-2 instance: recover χ_D of a quadratic field | Kronecker character (not built yet) | Approve building the answer key |
| T3 | A native-3D task with an exact solution, e.g. the discrete Laplace/Poisson solution on the lattice, or connectivity/percolation | Linear solve / graph search | Which task(s) |
| T4 | A standard benchmark (images or sequences) mapped onto cells | Dataset labels | Which dataset, and its mapping onto cells (runs on your PC) |

Baselines **[Travis]**: e.g. 3D CNN, transformer and MLP with the same parameter count, and the same
graph with random wiring (to test whether the honeycomb wiring itself matters).

## 5. Fixed before approval — **[Travis]**

Thresholds per task, seeds, hyperparameters, splits, the decision rule (as in E-SM1: all seeds must pass),
and what a PASS on the battery is allowed to claim. A PASS on U2 does not establish U1.

## 6. Fences

- The geometry is Lean-checked. Reading cells as observers, the core as time, or the mirror as conjugation
  is a model choice [Cj] (the Lean files say the same).
- "Universal" is not claimed until §1 is settled for the sense in question.
- No training run starts before this file's Status line reads `APPROVED`.
