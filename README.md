# Stella Mesh

This repository holds two builds:

1. **Stella Mesh, Variant B** (`stella_mesh/`): the cyclic-cubic recovery benchmark. Protocol: `PROTOCOL.md` (E-SM1).
2. **Honeycomb Net** (`honeycomb/`): a neural architecture wired as the tetra–core honeycomb of
   `IMM_HoneycombAlternation.lean`, with the mirror and the scale recursion of `IMM_TetraOctaRecursion.lean`.
   Intended as a universal architecture. That claim is open, and `PROTOCOL_HONEYCOMB.md` (E-HN1, skeleton)
   says what would establish it. Built and tested; not trained.

## Build 1 — Stella Mesh, Variant B

The cyclic-cubic classification (Bergen, *Cyclic Cubic Fields and Primitive Cubic Characters: A
Lean-Verified Classification*, 2026-11-26) built as a neural **mesh**, following *The Classification as
a Neural Mesh — a design note* (2026-11-27). This repository holds **Variant B** (the relaxed mesh) and the
recovery benchmark: given local data, output the conjugate character pair {Ψ, Ψ̄}.

**Status:** built and tested. **Not trained.** Training waits on sign-off of [`PROTOCOL.md`](PROTOCOL.md).

## Layout

| File | What it is | Learned? |
|---|---|---|
| `stella_mesh/arith.py` | Node alphabets, conductor grammar, fields, a_p, exact Gauss/Jacobi period polynomials | No (exact) |
| `stella_mesh/oracle.py` | Exact decoder: every field consistent with the observations (ceiling) | No (exact) |
| `stella_mesh/data.py` | Deterministic dataset builder, two encodings (splitting / polynomial) | No |
| `stella_mesh/mesh.py` | Variant B mesh: soft digits, complex phases, product assembly, factorizing readout | **Yes** |
| `stella_mesh/evaluate.py` | Exact recovery, symbolic consistency referee, certified rate, collapse rate | No |
| `stella_mesh/train.py` | Registered training (refuses without approval) and `--smoke` pipeline check | — |
| `stella_mesh/report.py` | Applies the protocol's decision rule to the runs | — |
| `tests/` | 52 tests (answer key, oracle, referee, mesh properties, approval guard) | — |
| `honeycomb/` | Build 2: honeycomb lattice, HoneycombNet, scale pyramid (16 tests in `tests/test_honeycomb.py`) | **Yes** (net) |
| `honeycomb/coords.py` | Four-coordinate digit system: cell = floor of 4 coordinates, level 0–3 = corner/down-tet/core/up-tet, binary digits = address down the scale pyramid in any base; balanced ternary makes the mirror digit negation (19 tests in `tests/test_coords.py`) | No |
| `honeycomb/window.py` | Observer window: plane → square (0,4)², anchor "today" at (2,2) = 0.00; one continuous scale coordinate (super-logarithm: one exponential scale = shift of 1, no seams), so the observer never sees a level change (11 tests in `tests/test_window.py`) | No |
| `honeycomb/cycle.py` | Perspective → expectation → action → new perspective, batched in torch: re-anchors today at (2,2) every cycle, blind to the level and size of the data; optimistic expectation (hope where unsure); works in label-free units, labels (where today is drawn, window width, decimals) are display only (12 tests in `tests/test_cycle.py`) | No |
| `honeycomb/expect_net.py` | HoneycombNet as the cycle's expectation: recent readings drawn into the honeycomb as (re, im, age mod L), net predicts each option's success, hope bonus added, learns online from its own choice (4 tests in `tests/test_expect_net.py`) | **Yes** (net) |

## Running on your PC

Python 3.10+.

```bash
git clone https://github.com/travisbergen2/Stella_Mesh.git && cd Stella_Mesh
git checkout ccr-a6ceb399-g7mwbt
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # for an NVIDIA GPU, install torch per pytorch.org first
python -m pytest -q                                    # expect: 115 passed
python -m stella_mesh.data --out data/stella_v1.npz    # content_sha256 must equal PROTOCOL.md section 3
python -m stella_mesh.train --task splitting --smoke   # pipeline check, no results written
```

After `PROTOCOL.md` is approved:

```bash
for s in 0 1 2; do
  python -m stella_mesh.train --task splitting  --seed $s
  python -m stella_mesh.train --task polynomial --seed $s
done
python -m stella_mesh.report
```

On Windows PowerShell: `foreach ($s in 0,1,2) { python -m stella_mesh.train --task splitting --seed $s; python -m stella_mesh.train --task polynomial --seed $s }`.

The GPU is used automatically when `torch.cuda.is_available()`. Measured cost on a 4-core cloud CPU is
about 1.1 s per training step: roughly 2 h per run, roughly 13 h for all six. A GPU should be much faster,
but this has not been measured.

## What is verified, and how

- **Answer key** (`arith.py`, `oracle.py`) is checked by tests against two independent constructions. The
  splitting predicted by the characters equals the root counts mod p of period polynomials built from
  Gauss/Jacobi sums. The local-to-global Gauss sum assembly equals brute-force sums. Known fields f = 7, 9, 13
  are reproduced, and discriminants are f²·□. This is tested Python, not a Lean proof.
- **Relaxation is exact at the vertices:** with one-hot digits, the mesh's readout equals a_p exactly (test).
- **Peers:** the mesh is permutation-equivariant over nodes (test). No node is privileged.
- **Ceiling:** the exact decoder identifies 100% of fields in every split, so the data suffices.
