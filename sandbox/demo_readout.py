"""demo_readout.py — increment 8 (§9.20): π, the trajectory→symbol readout.

Run:  ``uv run python -m sandbox.demo_readout``

Prints the recorded battery and draws ``sandbox/figures/readout_battery.png``:

  [1] ψ partition + standing certificates (bit equality, coercivity/rate clauses,
      guard, absolute bookkeeping, the energy-visibility table)
  [2] calibration identifiability (counts, design rank, training exactness)
  [3] held-out decode + the mean-template contrast
  [4] the silent letters (L/R/S told apart; the H₀-trace baseline blind)
  [5] wrong-w separation per impostor row (the pair of absolutes + margin-AUC)
  [6] symmetric liveness through the readout (the shuffle soul reads itself)
  [7] order and sequence (the pinned (A,E) pair; the (Z,A) zero control)
  [8] key/MAC hygiene (PI_SIDE introspection; the reported attacker probe)
  [9] π is read-only (w bit-identical after the whole battery)
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from sandbox.readout import GAP_LABEL, run_battery  # noqa: E402

FIG_PATH = pathlib.Path(__file__).resolve().parent / "figures" / "readout_battery.png"

BLUE, RED, GREEN, GREY = "#3b7fc4", "#cc5533", "#22aa77", "#888888"


def make_readout_figure(b: dict) -> None:
    """Three panels: the held-out confusion matrix, the wrong-w collapse, and the
    silent letters heard through the bracket."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(17.5, 5.2))
    classes = [*b["letters"], GAP_LABEL]

    ax = fig.add_subplot(1, 3, 1)
    C = b["item3"]["confusion"]
    row = C.sum(axis=1, keepdims=True)
    ax.imshow(C / np.where(row > 0, row, 1.0), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, fontsize=6)
    ax.set_yticks(range(len(classes)), classes, fontsize=6)
    ax.set_xlabel("decoded")
    ax.set_ylabel("driven")
    ax.set_title(f"held-out event windows — pooled {b['item3']['pooled_event']:.4f}, "
                 f"MI {b['item3']['mi_bits']:.2f}/{b['item3']['entropy_true_bits']:.2f} bits\n"
                 f"(mean-template contrast: {b['item3']['contrast_pooled_event']:.2f})",
                 fontsize=9)

    ax = fig.add_subplot(1, 3, 2)
    rows = list(b["item5"]["rows"])
    accs = [b["item5"]["rows"][r]["forced_acc"] for r in rows]
    aucs = [b["item5"]["rows"][r]["margin_auc"] for r in rows]
    resids = [b["item5"]["rows"][r]["median_label_resid"] for r in rows]
    x = np.arange(len(rows))
    ax.bar(x - 0.2, accs, 0.38, color=RED, label="forced-choice acc (reported)")
    ax.bar(x + 0.2, aucs, 0.38, color=BLUE, label="margin-AUC (bar)")
    ax.axhline(b["item3"]["pooled_event"], color=BLUE, ls="--", lw=1,
               label="true-substrate acc")
    ax.axhline(1 / len(classes), color=GREY, ls=":", lw=1, label="chance")
    for xi, md in enumerate(resids):
        ax.annotate(f"resid {md:.2f}", (xi, 0.03), ha="center", fontsize=7,
                    color="black")
    ax.set_xticks(x, rows, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=7, loc="center right")
    ax.set_title("wrong-w rows: margins collapse, residuals blow up\n"
                 f"(true median label residual {b['item5']['true_median_label_resid']:.1e})",
                 fontsize=9)

    ax = fig.add_subplot(1, 3, 3)
    sil = ["L", "R", "S", GAP_LABEL]
    pi_rec = [b["item4"]["recalls"][c] for c in sil]
    x = np.arange(len(sil))
    ax.bar(x - 0.2, pi_rec, 0.38, color=GREEN, label="π recall")
    ax.bar(x + 0.2, [b["item4"]["baseline_macro"]] * len(sil), 0.38, color=GREY,
           label="H₀-trace baseline (macro)")
    ax.axhline(0.25, color=RED, ls=":", lw=1, label="fixed-guess 1/4")
    ax.set_xticks(x, ["L (×2 time)", "R (reversal)", "S (freeze)", "∅ (silence)"],
                  fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=7, loc="center right")
    ax.set_title(f"the silent letters — macro {b['item4']['macro']:.4f} vs baseline "
                 f"{b['item4']['baseline_macro']:.2f}\n(in-window H₀ range "
                 f"< {b['item4']['flatness_max']:.1e} — the bracket, not loudness)",
                 fontsize=9)

    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=130)
    plt.close(fig)


def main() -> dict:
    print("=" * 76)
    print("Increment 8 — π: the trajectory→symbol readout (§9.20, issue #4)")
    print("=" * 76)
    b = run_battery()

    i1 = b["item1"]
    print("[1] ψ partition + certificates")
    print(f"    psi bit-equal (cal/held): {i1['psi_ok']}   max|Δw| = {i1['psi_max_delta']}")
    print(f"    min-eig over mixed rows = {i1['min_eig_mixed']:+.4f} (bar ≥ 0.0109−1e-6)")
    print("    rates: " + "  ".join(f"{k} {v:+.6f}" for k, v in i1["rates"].items()))
    print(f"    max|p| = {i1['max_abs_p']:.3f} (guard 50)   bookkeeping max = "
          f"{i1['bookkeeping_max']:.2e} (bar < 1e-10)")
    faint = sorted(i1["energy_medians"], key=i1["energy_medians"].get)[:4]
    print("    energy medians |ΔH₀| — faintest: " +
          "  ".join(f"{k} {i1['energy_medians'][k]:.1e}" for k in faint))

    i2 = b["item2"]
    print("-" * 76)
    print("[2] calibration identifiability")
    print(f"    class-count min = {i2['count_min']} (bar ≥ 150; sized 207)   "
          f"design rank min = {i2['rank_min']} (=101)   sv_min = {i2['sv_min']:.3f}")
    print(f"    max training residual = {i2['train_resid_max']:.2e} (bar < 1e-8)")
    cp = i2["closest_pair"]
    print(f"    closest maps: ({cp[0]}, {cp[1]}) at {cp[2]:.3f}")

    i3 = b["item3"]
    print("-" * 76)
    print("[3] held-out decode")
    print(f"    pooled event acc = {i3['pooled_event']:.4f} (bar ≥ 0.95; chance 0.043, "
          f"dwell ceiling 0.182)")
    worst = min((v, k) for k, v in i3["recalls"].items() if k != GAP_LABEL)
    print(f"    worst letter recall = {worst[1]} {worst[0]:.3f} (bar ≥ 0.80)   "
          f"gap recall = {i3['gap_recall']:.4f} (reported)")
    print(f"    MI = {i3['mi_bits']:.3f} of {i3['entropy_true_bits']:.3f} bits   "
          f"median margin = {i3['median_label_margin']:.3f}   "
          f"abstain = {i3['abstain_rate']:.4f}")
    print(f"    mean-template contrast = {i3['contrast_pooled_event']:.4f} "
          f"(the map-vs-mean lesson)")

    i4 = b["item4"]
    print("-" * 76)
    print("[4] the silent letters")
    print(f"    macro(L,R,S,∅) = {i4['macro']:.4f} (bar ≥ 0.95)   recalls: " +
          "  ".join(f"{k} {v:.2f}" for k, v in i4["recalls"].items()))
    print(f"    flatness max = {i4['flatness_max']:.2e} (bar < 1e-10)   "
          f"H₀-baseline macro = {i4['baseline_macro']:.4f} (bar ≤ 0.35)")
    print(f"    W median |ΔH₀| = {i4['w_letter_median_dh0']:.2e} (content finding)")

    i5 = b["item5"]
    print("-" * 76)
    print("[5] wrong-w separation (true median label resid = "
          f"{i5['true_median_label_resid']:.2e}, bar ≤ 1e-8)")
    for tag, r in i5["rows"].items():
        print(f"    {tag:9s} resid {r['median_label_resid']:8.3f} (bar ≥ 0.01)   "
              f"AUC {r['margin_auc']:.4f}   acc {r['forced_acc']:.3f} (reported)   "
              f"abstain {r['abstain_rate']:.3f}   trips {r['trip_fraction']:.3f}   "
              f"ψ {r['psi_ok']}")

    i6 = b["item6"]
    print("-" * 76)
    print(f"[6] symmetric liveness: shuffle-π reads its own soul at "
          f"{i6['pooled_event']:.4f} (bar ≥ 0.95)   ψ {i6['psi_ok']}")

    i7 = b["item7"]
    print("-" * 76)
    print(f"[7] order — (A,E) comm {i7['comm_pair']:+.4f}: " +
          "  ".join(f"{k} {v}/16" for k, v in i7["pair"]["ok"].items()) +
          " (bar ≥ 13/16 each)")
    print(f"    control (Z,A) comm {i7['comm_control']:+.1e}: " +
          "  ".join(f"{k} {v}/16" for k, v in i7["control"]["ok"].items()) +
          f"   median end gap {i7['control']['median_end_gap']:.3f} (recorded)")

    i8 = b["item8"]
    print("-" * 76)
    print(f"[8] key/MAC — PI_SIDE signatures clean: {i8['sig_clean']}   "
          f"w-arrays in π state: {i8['state_w_leaks']}")
    at = i8["attacker"]
    print(f"    attacker probe (reported): rel error {at['rel_error']:.2e}, "
          f"residual {at['residual']:.2e}, {at['n_equations']} equations — §6's bound, "
          f"quantified")

    print("-" * 76)
    print(f"[9] read-only: w₀ bit-identical after the battery = "
          f"{b['item9']['w0_bit_identical']}")

    print("=" * 76)
    print("VERDICT: π reads the life it calibrated on and goes quiet — in residual")
    print("and in margin — on every wrong-w life; the silent letters are told apart")
    print("through the bracket while the energy channel is provably blind; the")
    print("shuffle soul reads itself, so the quiet is mismatch, not noise; and w was")
    print("never an operand of the readout.")
    make_readout_figure(b)
    print(f"  figure → {FIG_PATH}")
    return b


if __name__ == "__main__":
    main()
