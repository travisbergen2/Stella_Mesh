"""Apply PROTOCOL.md section 7 to the registered runs.

    python -m stella_mesh.report

A task PASSES only if every registered seed meets every threshold on exact
recovery. Runs whose protocol hash differs from the current PROTOCOL.md, or
that report consistent_but_wrong > 0, are excluded and listed.
"""

from __future__ import annotations

import json
import os

from .train import HERE, protocol_status

THRESHOLDS = {
    "splitting": {"test_id": 0.99, "test_t4": 0.95, "test_t5": 0.90},
    "polynomial": {"test_id": 0.90, "test_t4": 0.80, "test_t5": 0.70},
}
SEEDS = (0, 1, 2)


def main():
    approved, sha = protocol_status()
    print(f"protocol approved={approved} sha256={sha}")
    for task, th in THRESHOLDS.items():
        print(f"\n== Task {task} ==")
        ok_all, missing = True, []
        for s in SEEDS:
            path = os.path.join(HERE, "runs", f"{task}_seed{s}", "results.json")
            if not os.path.exists(path):
                missing.append(s)
                continue
            r = json.load(open(path))
            void = []
            if r["meta"]["protocol_sha256"] != sha:
                void.append("protocol hash mismatch")
            if any(r[k]["consistent_but_wrong"] > 0 for k in th):
                void.append("consistent_but_wrong > 0 (bug)")
            row = "  ".join(f"{k}={r[k]['exact_recovery']:.4f}(>={v})" for k, v in th.items())
            meets = all(r[k]["exact_recovery"] >= v for k, v in th.items())
            print(f"  seed {s}: {row}  -> {'meets' if meets else 'misses'}"
                  + (f"  VOID: {', '.join(void)}" if void else ""))
            ok_all &= meets and not void
        if missing:
            print(f"  INCOMPLETE: seeds {missing} have no results")
        else:
            print(f"  VERDICT: {'PASS' if ok_all else 'FAIL'}")


if __name__ == "__main__":
    main()
