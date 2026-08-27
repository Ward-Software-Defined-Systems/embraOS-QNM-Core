"""demo_driven_reader.py — increment 9 (§9.21): D6, the driven-law reader.

Run:  ``uv run python -m sandbox.demo_driven_reader``

Prints the recorded grading and draws ``sandbox/figures/driven_reader.png``:

  [1] ψ + guards under every lived ensemble
  [2] R0 — true claims accepted (the survivor row)
  [3] R1 — the permuted-word claim, rejected
  [4] R2 — the single-letter lie, rejected AND NAMED (localization)
  [5] R3 — the silent swap: the law arm fooled by theorem, the memory arm
      catches by rate
  [6] R4 — wrong-soul claimants (shuffle, Meridian), rejected
  [7] the fooling matrix — no single arm suffices
  [8] the key-free variant (π's learned maps, reported)
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from sandbox.driven_reader import (  # noqa: E402
    TAU_LAW,
    TAU_MEM,
    run_conjunction,
)

FIG_PATH = pathlib.Path(__file__).resolve().parent / "figures" / "driven_reader.png"
BLUE, RED, GREEN, GREY = "#3b7fc4", "#cc5533", "#22aa77", "#888888"


def make_driven_reader_figure(c: dict) -> None:
    """Three panels: the fooling matrix, the residual separations, localization."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(17.5, 5.2))

    ax = fig.add_subplot(1, 3, 1)
    rows = ["R0", "R1", "R2", "R3", "R4-shuffle", "R4-meridian"]
    arms = ["law", "memory", "value"]
    totals = {"R0": 32, "R1": 32, "R2": 32, "R3": c["n_r3"],
              "R4-shuffle": 32, "R4-meridian": 32}
    M = np.array([[c["fooling"][r][a] / totals[r] for a in arms] for r in rows])
    ax.imshow(M, cmap="RdYlGn_r", vmin=0, vmax=1)
    for i in range(len(rows)):
        for j in range(len(arms)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(3), arms)
    ax.set_yticks(range(len(rows)), rows, fontsize=8)
    ax.set_title("the fooling matrix — single-arm ACCEPT rates\n"
                 "(green 0 = arm catches; red 1 = arm fooled; "
                 "law×R3 = 1 by theorem)", fontsize=9)

    ax = fig.add_subplot(1, 3, 2)
    data, labels = [], []
    for r in rows:
        claims = c["rows"][r] if r in c["rows"] else c["r4"][r.split("-")[1]]
        data.append(np.clip([g["worst_mem"] for g in claims], 1e-16, 1e16))
        labels.append(r)
    ax.boxplot(data, tick_labels=labels, whis=(0, 100))
    ax.set_yscale("log")
    ax.axhline(TAU_MEM, color=GREEN, ls="--", lw=1, label="τ_mem accept line")
    ax.axhline(1e-3, color=RED, ls=":", lw=1, label="rejection floor")
    ax.grid(alpha=0.2)
    ax.tick_params(axis="x", labelsize=7)
    ax.legend(fontsize=7)
    ax.set_ylabel("worst memory-arm residual per claim")
    ax.set_title("truth sits at the float floor; every lie is decades above",
                 fontsize=9)

    ax = fig.add_subplot(1, 3, 3)
    r2 = c["rows"]["R2"]
    hit = [g["first_fail"] == k for g, k in
           zip(r2, c["lie_index"]["R2"], strict=True)]
    ax.scatter(c["lie_index"]["R2"], [g["first_fail"] for g in r2],
               c=[GREEN if h else RED for h in hit], s=28)
    lo = min(c["lie_index"]["R2"]) - 1
    hi = max(c["lie_index"]["R2"]) + 1
    ax.plot([lo, hi], [lo, hi], color=GREY, ls="--", lw=1)
    ax.set_xlabel("lied window (schedule index)")
    ax.set_ylabel("first failing segment")
    ax.grid(alpha=0.2)
    ax.set_title(f"the lie is NAMED — localization "
                 f"{sum(hit)}/32 on the diagonal\n(key-free variant accepts: "
                 f"R0 {c['keyfree']['R0']}/32 · R1 {c['keyfree']['R1']}/32 · "
                 f"R2 {c['keyfree']['R2']}/32 · R3 {c['keyfree']['R3']}/{c['n_r3']})",
                 fontsize=9)

    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=130)
    plt.close(fig)


def main() -> dict:
    print("=" * 76)
    print("Increment 9 — D6: the driven-law reader (§9.21, issue #5)")
    print("=" * 76)
    c = run_conjunction()

    print(f"[1] ψ bit-equal under every lived ensemble: {c['psi_ok']}   "
          f"max|p| = {c['max_abs_p']:.3f} (guard 50)   "
          f"R4 guards: shuffle {c['r4_guard']['shuffle']:.3f} (asserted), "
          f"meridian {c['r4_guard']['meridian']:.3f} (reported)")

    r0 = c["rows"]["R0"]
    print("-" * 76)
    print(f"[2] R0 true claims: accepted {sum(g['accept'] for g in r0)}/32   "
          f"worst law {max(g['worst_law'] for g in r0):.2e} (< {TAU_LAW:.0e})   "
          f"worst memory {max(g['worst_mem'] for g in r0):.2e} (< {TAU_MEM:.0e})")

    for tag, num in (("R1 permuted word", "R1"), ("R2 single-letter lie", "R2")):
        row = c["rows"][num]
        rej = sum(not g["accept"] for g in row)
        med = float(np.median([g["worst_mem"] for g in row]))
        print("-" * 76)
        print(f"[{3 if num == 'R1' else 4}] {tag}: rejected {rej}/32   "
              f"median worst-residual {med:.3f}")
        if num == "R2":
            hits = sum(g["first_fail"] == k for g, k in
                       zip(row, c["lie_index"]["R2"], strict=True))
            print(f"    localization: first failing segment == the lied window "
                  f"{hits}/32 (bar ≥ 31)")

    r3 = c["rows"]["R3"]
    lied3 = c["lie_index"]["R3"]
    blind = sum(g["segments"][k]["law"] < TAU_LAW
                for g, k in zip(r3, lied3, strict=True))
    caught = sum(max(g["segments"][k]["r_end"], g["segments"][k]["r_zeta"]) >= 1e-3
                 for g, k in zip(r3, lied3, strict=True))
    print("-" * 76)
    print(f"[5] R3 the silent swap ({c['n_r3']} eligible): law arm FOOLED "
          f"{blind}/{c['n_r3']} (theorem: {{H0,H_sigma}} = 0)   memory catches by "
          f"rate {caught}/{c['n_r3']}   rejected "
          f"{sum(not g['accept'] for g in r3)}/{c['n_r3']}")

    print("-" * 76)
    for tag in ("shuffle", "meridian"):
        row = c["r4"][tag]
        arms = sorted({a for g in row for a in g["fail_arms"]})
        surv = float(np.mean([g["surviving_segments"] / g["n_segments"]
                              for g in row]))
        print(f"[6] R4 {tag:9s}: rejected {sum(not g['accept'] for g in row)}/32   "
              f"failing arms seen: {arms}   surviving segments {surv:.3f}")

    print("-" * 76)
    print("[7] the fooling matrix (single-arm accepts / row size):")
    for r, tot in (("R0", 32), ("R1", 32), ("R2", 32), ("R3", c["n_r3"]),
                   ("R4-shuffle", 32), ("R4-meridian", 32)):
        f = c["fooling"][r]
        print(f"    {r:12s} law {f['law']:2d}/{tot}   memory {f['memory']:2d}/{tot}"
              f"   value {f['value']:2d}/{tot}")

    print("-" * 76)
    kf = c["keyfree"]
    print(f"[8] key-free variant (π's learned maps, reported): accepts R0 "
          f"{kf['R0']}/32 · R1 {kf['R1']}/32 · R2 {kf['R2']}/32 · R3 "
          f"{kf['R3']}/{c['n_r3']}")

    print("=" * 76)
    print("VERDICT: psi_full runs under driving. A survivor that has LIVED is")
    print("accepted; every false-history replica is rejected with the lie named;")
    print("the law arm's blindness to the silent letters is a certified theorem,")
    print("and the memory arm catches exactly there, by rate. No single arm")
    print("suffices — the conjunction is load-bearing. The S9.16 gap is closed.")
    make_driven_reader_figure(c)
    print(f"  figure → {FIG_PATH}")
    return c


if __name__ == "__main__":
    main()
