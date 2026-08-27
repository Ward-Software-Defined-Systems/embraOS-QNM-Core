"""demo_alphabet.py — increment 7 (§9.19): the authored alphabet meets the battery.

Run:  ``uv run python -m sandbox.demo_alphabet``   (numpy-only; no extras needed)

  [1] ψ sweep — the theorem check at authored dwells (+ the sin² "EMBRA" run)
  [2] energy visibility per symbol — who is loud, who is at the floor
  [3] pairwise distinguishability — 231 pairs on a shared clock
  [4] order sensitivity — word vs shuffle, state and ζ
  [5] the † boundary — unchanged, alphabet-independent
  [6] gradient-consistency — "every symbol IS a Hamiltonian", measured
  [7] bookkeeping ceiling — per symbol, per authored dwell (the dt-adequacy check)
  [8] rank & kernel — the set spans the 8-space; the kernel is the Casimir alone
  [9] base-coordinate readout — every row decomposed; pairs honestly absent

Numbers are the §9.19 record (deterministic battery, pinned constants); content
flags are FINDINGS — freely iterable, the mechanism bars never move.
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from sandbox.alphabet import (  # noqa: E402
    FAINT_DH0,
    SIGMA0_KEYS,
    load_alphabet,
    run_battery,
)

FIG_PATH = pathlib.Path(__file__).resolve().parent / "figures" / "alphabet_battery.png"

ANCHOR_DH0 = 9.4e-3  # §9.16's recorded median event |ΔH₀| — the default-alphabet yardstick


def _row_readout(coeffs: np.ndarray) -> str:
    parts = [f"{k}{c:+.3f}" for k, c in zip(SIGMA0_KEYS, coeffs, strict=True) if c != 0.0]
    return " ".join(parts)


def make_alphabet_figure(b: dict) -> None:
    """Three panels for §9.19:
    (A) per-symbol median event |ΔH₀| (log) against the faint flag and the §9.16 anchor,
        with the bookkeeping maxima riding two decades below — items 2 + 7 in one frame;
    (B) the 231-pair endpoint-distance matrix at the common horizon, the collinear ±d₁
        triple outlined — item 3;
    (C) the coefficient singular values — rank 8, no ninth direction — item 8."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    names = list(b["item2"]["names"])
    med = np.asarray(b["item2"]["median_dh0"])
    book = np.asarray(b["per_symbol"]["max_dtotal"])
    faint = set(b["item2"]["faint"])

    fig = plt.figure(figsize=(17.5, 5))
    ax_a = fig.add_subplot(1, 3, 1)
    ax_b = fig.add_subplot(1, 3, 2)
    ax_c = fig.add_subplot(1, 3, 3)

    # Panel A — visibility + bookkeeping (one axis: both are energies, log scale).
    x = np.arange(len(names))
    blue = [i for i, nm in enumerate(names) if nm not in faint]
    red = [i for i, nm in enumerate(names) if nm in faint]
    ax_a.bar(x[blue], med[blue], color="#3b7fc4", width=0.72,
             label=r"median event $|\Delta H_0|$")
    ax_a.bar(x[red], med[red], color="#cc5533", width=0.72,
             label=r"pure ±d₁ — silent by theorem: $\{H_0, H_{d_1}\} = 0$")
    ax_a.plot(x, book, "D", color="#888888", ms=4, ls="none",
              label=r"max $|\Delta(H_0{+}H_\sigma)|$ (bookkeeping)")
    line_box = {"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85}
    ax_a.axhline(FAINT_DH0, color="#888888", ls="--", lw=1)
    ax_a.text(0.15, FAINT_DH0 * 1.35, "faint flag $10^{-3}$", ha="left", fontsize=7,
              color="#555555", bbox=line_box)
    ax_a.axhline(ANCHOR_DH0, color="#888888", ls=":", lw=1)
    ax_a.text(0.15, ANCHOR_DH0 * 1.35, "§9.16 anchor", ha="left", fontsize=7,
              color="#555555", bbox=line_box)
    i_w = names.index("W")
    ax_a.annotate(f"W — authored at the amp floor,\nstill above the flag "
                  f"({med[i_w]:.2e})", (i_w, med[i_w] * 1.4),
                  xytext=(i_w - 8.5, med[i_w] * 40.0), fontsize=7, color="#333333",
                  bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#bbbbbb",
                        "alpha": 0.9},
                  arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.8})
    ax_a.set_yscale("log")
    ax_a.set_xticks(x, names, fontsize=7)
    ax_a.set_xlabel("authored symbol")
    ax_a.set_ylabel(r"energy motion per event (log)")
    ax_a.set_title("Energy visibility per event — self-modulation (±d₁) is silent by theorem")
    ax_a.legend(loc="lower left", fontsize=7)
    ax_a.grid(alpha=0.2, axis="y")

    # Panel B — pairwise endpoint distance at the common horizon (sequential, one hue).
    e = b["item3"]["end_median"]
    im = ax_b.imshow(e, cmap="Blues", origin="upper")
    ax_b.set_xticks(x, names, fontsize=6)
    ax_b.set_yticks(x, names, fontsize=6)
    for u, v in (("L", "R"), ("L", "S"), ("R", "S")):
        i, j = names.index(u), names.index(v)
        for r, c in ((i, j), (j, i)):
            ax_b.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False,
                                     edgecolor="#cc5533", lw=1.2))
    ax_b.set_title("231 pairs on a shared clock — the pure ±d₁ triple outlined\n"
                   "(median endpoint distance at T = 2.5)")
    fig.colorbar(im, ax=ax_b, fraction=0.046, pad=0.03)

    # Panel C — the spectrum of the set: eight singular values, no ninth direction.
    svs = np.asarray(b["item8"]["coeff_svs"])
    ax_c.bar(np.arange(1, 9), svs, color="#3b7fc4", width=0.6)
    ax_c.text(1, svs[0] + 0.05, f"{svs[0]:.3f}", ha="center", fontsize=7, color="#333333")
    ax_c.text(8, svs[7] + 0.05, f"{svs[7]:.3f}", ha="center", fontsize=7, color="#333333")
    ax_c.set_xticks(np.arange(1, 9), [f"σ{i}" for i in range(1, 9)], fontsize=8)
    ax_c.set_ylim(0, svs[0] * 1.18)
    ax_c.set_xlabel("coefficient singular values (22 × 8)")
    ax_c.set_title(f"The set spans the whole perturbation space — rank "
                   f"{b['item8']['flow_rank']}, σ₈ = {svs[7]:.3f}\n"
                   f"(base-9 kernel = the Casimir alone, overlap "
                   f"{b['item8']['base9_null_overlap']:.6f})")
    ax_c.grid(alpha=0.2, axis="y")

    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=130)
    plt.close(fig)


def main() -> dict:
    alph = load_alphabet()
    b = run_battery(alph)
    i1, i2, i3 = b["item1"], b["item2"], b["item3"]
    i4, i5, i6 = b["item4"], b["item5"], b["item6"]
    i7, i8, i9 = b["item7"], b["item8"], b["item9"]
    names = list(i2["names"])

    print("=" * 74)
    print("  Increment 7 — the authored alphabet meets the battery (§9.19)")
    print("=" * 74)
    print(f"  {alph.source}: {alph.n} symbols over Σ₀, frozen (sha256 {alph.sha256[:12]}…);")
    print("  every event at its AUTHORED dwell (A4 resolved: run_word honors, batched refuses)")
    print("-" * 74)
    print("  [1] ψ sweep — the theorem check across the authored set")
    print(f"      max ψ dev, EVERY battery trajectory  = {b['psi_max_all']:.1e}   (bar 1e-10)")
    print(f"      sin² 'EMBRA' sub-run                 = {i1['sin2_psi_max']:.1e}   (bar 1e-10)")
    print(f"      median along-word H₀ range           = {i1['median_h0_range']:.3f}   "
          f"(the law moves; recorded)")
    print(f"      antipode certificate: {b['n_tripped_words']}/{i1['n_words']} words tripped "
          f"(min antipode distance {b['min_antipode_dist']:.4f})")
    print("-" * 74)
    print("  [2] energy visibility per symbol (median event |ΔH₀| over 32 geneses)")
    order = np.argsort(i2["median_dh0"])
    faint_str = ", ".join(i2["faint"]) if i2["faint"] else "none"
    print("      faintest: " + "  ".join(f"{names[k]} {i2['median_dh0'][k]:.2e}"
                                         for k in order[:3]))
    print(f"      loudest : {names[order[-1]]} {i2['median_dh0'][order[-1]]:.2e}   "
          f"· flagged faint (< {FAINT_DH0:.0e}): {faint_str}   (finding, not a bar)")
    print("-" * 74)
    print("  [3] pairwise distinguishability (231 pairs, shared clock T = 2.5)")
    print(f"      closest pair {i3['closest_pair'][0]}~{i3['closest_pair'][1]}: median "
          f"endpoint distance {i3['closest_end_median']:.3f}   "
          f"· near-duplicate flags: {len(i3['flags'])}")
    print("      the pure ±d₁ triple (R~S intensity variants; L~R, L~S opposites) —"
          " structure, recorded")
    print("-" * 74)
    print("  [4] order sensitivity — 32 word/shuffle duos, matched schedules")
    print(f"      median endpoint separation = {i4['median_end_sep']:.3f}   (bar 0.01)   "
          f"min = {i4['min_end_sep']:.3f}")
    print(f"      median |Δζ|                = {i4['median_dzeta']:.3f}   (bar 0.01)   "
          f"min = {i4['min_dzeta']:.3f}")
    print("-" * 74)
    print("  [5] the † boundary (unchanged; alphabet-independent)")
    print(f"      ψ change: with one † = {i5['psi_change_with']:.4f}   "
          f"without = {i5['psi_change_without']:.1e}   (bars 0.01 / 1e-10)")
    print("-" * 74)
    print("  [6] gradient-consistency certificate — every symbol IS a Hamiltonian, measured")
    print(f"      max |FD(h) − grad_h| over 22 × {i6['n_points']} × 3 = {i6['max_err']:.1e}"
          f"   (bar 1e-8; h present on all 22: {i6['all_h_present']})")
    print("-" * 74)
    print("  [7] bookkeeping ceiling, per symbol per authored dwell (n_ev 25–150)")
    worst = int(np.argmax(i7["ratio"]))
    print(f"      worst ratio |Δ(H₀+H_σ)| / own median |ΔH₀| = {i7['ratio'][worst]:.1e} "
          f"({names[worst]})   (bar 0.1 on {len(i7['asserted'])}/22 asserted rows)")
    if i7["recorded_only"]:
        ro = ", ".join(f"{nm} {i7['ratio'][names.index(nm)]:.1e}"
                       for nm in i7["recorded_only"])
        print(f"      under the faint flag — recorded, not asserted: {ro}")
    print("-" * 74)
    print("  [8] rank & kernel — the §2 measurement, standing")
    print(f"      authored flow rank = {i8['flow_rank']}   (bar == 8; σ₈/σ₁ = "
          f"{i8['flow_sv_ratio_8']:.3f}, σ₉/σ₁ = {i8['flow_sv_ratio_9']:.1e})")
    print(f"      base-9 nullity = {i8['base9_nullity']}, kernel = (q₁₁+q₂₂+q₃₃)/√3 "
          f"(overlap {i8['base9_null_overlap']:.6f})   (bars == 1, > 0.999)")
    print("-" * 74)
    print("  [9] base-coordinate readout — every authored row, decomposed")
    for k, nm in enumerate(names):
        dur = alph.durs[k]
        print(f"      {nm} · {_row_readout(alph.coeffs[k]):<52s} amp {alph.amps[k]:5.3f}"
              f" · dur {dur:.2f} · intensity {i9['intensities'][k]:.3f}")
    print(f"      residues: all 0.0 exactly (sigma0-encoded) · norm rounding ≤ "
          f"{i9['norm_dev_max']:.1e} (slider export)")
    print(f"      pairs: {i9['pairs_note']}")
    print("-" * 74)
    print("  VERDICT: the loader seam works and the battery runs green on the mechanism —")
    print("  ψ is exact over every authored word at every authored dwell, every row is a")
    print("  measured Hamiltonian, the set spans the full 8-space with the Casimir as its")
    print("  only silence, and energy motion is attributed to physics per authored dwell.")
    print("  The headline FINDING inverts the static sizing: the faint rows are not W")
    print("  (authored at the amp floor, it still clears the flag) but the pure ±d₁ triple")
    print("  L/R/S — H_d₁ = 2.0381·H₀ − 0.6228·ψ, so {H₀, H_d₁} = 0: self-modulation is")
    print("  energy-silent by the bracket algebra while the state still moves (time-dilated")
    print("  free flow; the triple stays state-distinguishable). Also recorded: no pairs")
    print("  registered, and k₃ is reached only through Z. Findings are freely iterable;")
    print("  the bars never move.")
    print("=" * 74)
    make_alphabet_figure(b)
    print(f"  figure → {FIG_PATH}")
    return b


if __name__ == "__main__":
    main()
