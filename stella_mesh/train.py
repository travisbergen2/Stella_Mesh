"""Train and test Stella Mesh Variant B on a registered task.

Registered run (needs PROTOCOL.md to carry the line  **Status:** APPROVED):
    python -m stella_mesh.train --task splitting  --seed 0
    python -m stella_mesh.train --task polynomial --seed 0

Smoke run (pipeline check only, no approval needed): touches the TRAIN split
only, runs a few steps, prints the train loss, never reads val or test data,
and writes no results.
    python -m stella_mesh.train --task splitting --smoke
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
import time

import numpy as np
import torch

from .data import content_sha256
from .evaluate import recovery_metrics
from .mesh import StellaMeshB, pair_loss

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROTOCOL = os.path.join(HERE, "PROTOCOL.md")
SPLITS = ("train", "val", "test_id", "test_t4", "test_t5")

# Registered hyperparameters (PROTOCOL.md section 5). Changing any of these
# after approval makes the run unregistered.
HP = dict(d=64, rounds=6, init_noise=0.5, lr=2e-3, weight_decay=0.01,
          batch=128, epochs=150, aux_weight=0.1, grad_clip=1.0)


def protocol_status() -> tuple[bool, str]:
    with open(PROTOCOL, "rb") as fh:
        raw = fh.read()
    approved = re.search(rb"^\*\*Status:\*\* APPROVED\b", raw, re.M) is not None
    return approved, hashlib.sha256(raw).hexdigest()


def load(path: str, task: str):
    z = np.load(path)
    arrays = {k: z[k] for k in z.files}
    key = "obs" if task == "splitting" else "res"
    splits = {s: dict(x=arrays[f"{s}/{key}"], digits=arrays[f"{s}/digits"],
                      obs=arrays[f"{s}/obs"], ident=arrays[f"{s}/identifiable"])
              for s in SPLITS}
    return arrays, splits


@torch.no_grad()
def predict(model, x, primes, device, seed=12345, batch=512):
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    preds, probs = [], []
    for i in range(0, len(x), batch):
        xb = torch.as_tensor(x[i:i + batch], device=device)
        logits, _ = model(xb, primes, generator=g)
        p = logits.softmax(-1)
        probs.append(p.cpu().numpy())
        preds.append(p.argmax(-1).cpu().numpy())
    return np.concatenate(preds), np.concatenate(probs)


def evaluate_split(model, split, primes, char_table, device):
    pred, probs = predict(model, split["x"], primes, device)
    return recovery_metrics(pred, split["digits"], split["obs"], split["ident"], char_table, probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["splitting", "polynomial"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=os.path.join(HERE, "data", "stella_v1.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-steps", type=int, default=30)
    a = ap.parse_args()

    approved, proto_sha = protocol_status()
    if not a.smoke and not approved:
        print("REFUSED: PROTOCOL.md is not approved. A registered run needs the line\n"
              "  **Status:** APPROVED\n"
              "written by Travis after reviewing the protocol. Use --smoke for a pipeline check.",
              file=sys.stderr)
        sys.exit(2)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device(a.device)
    arrays, splits = load(a.data, a.task)
    data_sha = content_sha256(arrays)
    primes = torch.as_tensor(arrays["primes"], device=device)
    char_table = arrays["char_table"]
    model = StellaMeshB(a.task, torch.as_tensor(char_table), d=HP["d"], rounds=HP["rounds"],
                        init_noise=HP["init_noise"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])

    tr = splits["train"]
    X = torch.as_tensor(tr["x"], device=device)
    Y = torch.as_tensor(tr["digits"], device=device)
    A = torch.as_tensor(tr["obs"], device=device).float()

    def step(idx):
        model.train()
        logits, a_hat = model(X[idx], primes)
        lp = pair_loss(logits, Y[idx])
        la = ((a_hat - A[idx]) ** 2).mean()
        loss = lp + HP["aux_weight"] * la
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), HP["grad_clip"])
        opt.step()
        return lp.item(), la.item()

    if a.smoke:
        print(f"SMOKE RUN (not registered; train split only). protocol approved={approved}")
        rng = np.random.default_rng(a.seed)
        sub = torch.as_tensor(rng.choice(len(X), size=min(512, len(X)), replace=False), device=device)
        for s in range(a.smoke_steps):
            idx = sub[torch.randint(len(sub), (HP["batch"],), device=device)]
            lp, la = step(idx)
            if s in (0, a.smoke_steps - 1) or s % 10 == 0:
                print(f"  step {s:3d}  pair_loss {lp:.4f}  readout_mse {la:.4f}")
        return

    run_dir = os.path.join(a.out, f"{a.task}_seed{a.seed}")
    os.makedirs(run_dir, exist_ok=True)
    meta = dict(task=a.task, seed=a.seed, hp=HP, protocol_sha256=proto_sha,
                data_content_sha256=data_sha, device=str(device), torch=torch.__version__,
                started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    with open(os.path.join(run_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    best, best_state = None, None
    log = open(os.path.join(run_dir, "log.csv"), "w")
    log.write("epoch,pair_loss,readout_mse,val_exact,val_consistent,seconds\n")
    n = len(X)
    for ep in range(HP["epochs"]):
        t0 = time.time()
        perm = torch.randperm(n, device=device)
        lps, las = [], []
        for i in range(0, n, HP["batch"]):
            lp, la = step(perm[i:i + HP["batch"]])
            lps.append(lp)
            las.append(la)
        vm = evaluate_split(model, splits["val"], primes, char_table, device)
        key = (vm["exact_recovery"], -float(np.mean(lps)))
        if best is None or key > best:
            best, best_state = key, copy.deepcopy(model.state_dict())
        log.write(f"{ep},{np.mean(lps):.5f},{np.mean(las):.5f},{vm['exact_recovery']:.5f},"
                  f"{vm['consistent']:.5f},{time.time() - t0:.1f}\n")
        log.flush()
        print(f"ep {ep:3d} pair {np.mean(lps):.4f} readout {np.mean(las):.4f} "
              f"val_exact {vm['exact_recovery']:.4f} ({time.time() - t0:.1f}s)", flush=True)
    log.close()

    # Test splits are read once, with the checkpoint chosen on validation only.
    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(run_dir, "model.pt"))
    results = {s: evaluate_split(model, splits[s], primes, char_table, device)
               for s in ("val", "test_id", "test_t4", "test_t5")}
    results["meta"] = meta
    with open(os.path.join(run_dir, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps({s: results[s] for s in ("test_id", "test_t4", "test_t5")}, indent=2))


if __name__ == "__main__":
    main()
