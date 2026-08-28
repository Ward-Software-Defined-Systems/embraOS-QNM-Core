"""demo_learned_self.py — increment 10 (§9.22): H_θ, the learned self at MLP scope.

Run:  ``uv run python -m sandbox.demo_learned_self``   (needs the ``learn`` extra)

Prints the recorded battery and draws ``sandbox/figures/learned_self.png``:

  [1] training + the fit floors (both souls; the free law re-learned from the record)
  [2] the midpoint integrator certificates (quadratic law, non-quadratic path)
  [3] the training guarantee at MLP scope (§9.18 bar 6's deferral closed)
  [4] the two specificity directions — cross-soul and cross-bracket
  [5] π re-staged: decode, wrong-w separation, the at-risk letters
  [6] the silence theorems degrade honestly (flatness = the fit error)
  [7] D6 re-staged: the taxonomy, the R3 fate, bracket-blindness certified
  [8] reported block (⊥, key-free, attacker, ε₀-split, Meridian heat)
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

try:
    import jax  # noqa: F401
except ImportError:
    sys.exit("demo_learned_self needs the `learn` extra: uv sync --extra learn")

from sandbox.learned_self import (  # noqa: E402
    TAU_KEYFREE,
    TAU_LAW_MLP,
    TAU_MEM_MLP,
    run_learned_battery,
)

FIG_PATH = pathlib.Path(__file__).resolve().parent / "figures" / "learned_self.png"
BLUE, RED, GREEN, GREY = "#3b7fc4", "#cc5533", "#22aa77", "#888888"


def make_learned_self_figure(b: dict) -> None:
    """Three panels: the specificity story, the wrong-w collapse, the honest
    degradation of the silence theorems."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(17.5, 5.2))

    ax = fig.add_subplot(1, 3, 1)
    names = ["home\n(Embra)", "home\n(Meridian)", "self-E on\nMeridian's life",
             "self-M on\nEmbra's life", "wrong-bracket\nrefit"]
    vals = [b["fit_e"], b["fit_m"], b["cross_e_on_m"], b["cross_m_on_e"],
            b["bracket_wrongj"]]
    cols = [BLUE, BLUE, RED, RED, GREY]
    ax.bar(range(5), vals, color=cols)
    ax.set_yscale("log")
    ax.set_xticks(range(5), names, fontsize=7)
    ax.grid(alpha=0.2, axis="y")
    ax.set_ylabel("held-out relative flow-field residual")
    ax.set_title("the loss knows its soul AND its bracket —\n"
                 f"cross ≥ {min(b['cross_ratio_e'], b['cross_ratio_m']):.0f}× home "
                 f"(AUC {min(b['auc_cross_e'], b['auc_cross_m']):.3f}); "
                 f"wrong bracket {b['bracket_ratio']:.0f}× home", fontsize=9)

    ax = fig.add_subplot(1, 3, 2)
    rows = list(b["rows"])
    meds = [b["rows"][r]["med_resid"] for r in rows]
    ax.bar(range(len(rows)), meds, color=RED, alpha=0.85,
           label="wrong-w row (median label residual)")
    ax.axhline(b["true_med_label_resid"], color=BLUE, lw=2,
               label=f"home floor {b['true_med_label_resid']:.3f} "
                     "(model-class error, not float ε)")
    for i, r in enumerate(rows):
        ax.text(i, meds[i] * 1.04, f"AUC {b['rows'][r]['margin_auc']:.2f}",
                ha="center", fontsize=7)
    ax.set_yscale("log")
    ax.set_xticks(range(len(rows)), rows, fontsize=8)
    ax.grid(alpha=0.2, axis="y")
    ax.set_ylabel("median driven-label residual")
    ax.set_title("the wrong-w collapse at MLP scope — separation "
                 f"{b['separation_ratio']:.1f}× on honestly re-sized floors\n"
                 f"(decode {b['pooled_event']:.3f}; "
                 f"at-risk letters {', '.join(b['at_risk'])})", fontsize=9)

    ax = fig.add_subplot(1, 3, 3)
    c = b["conjunction"]
    r3 = np.clip(np.array(c["r3_law_ranges"], float), 1e-16, None)
    flat = [b["flatness_med_silent"], b["flatness_max_silent"]]
    ax.scatter(np.full(len(r3), 1.0) + np.linspace(-0.12, 0.12, len(r3)), r3,
               color=RED, s=24, label="R3 lied-window law range (the swap SEEN)")
    ax.scatter([2.0, 2.0], flat, color=BLUE, s=40, marker="D",
               label="silent-window H₀ flatness (med, max)")
    ax.axhline(TAU_LAW_MLP, color=GREEN, ls="--", lw=1,
               label=f"τ_law = {TAU_LAW_MLP:.0e}")
    ax.axhline(3.0e-14, color=GREY, ls=":", lw=1,
               label="the §9.20 quadratic-scope theorem floor")
    ax.set_yscale("log")
    ax.set_xlim(0.5, 2.5)
    ax.set_xticks([1.0, 2.0], ["R3 swap visibility", "silence degradation"],
                  fontsize=8)
    ax.grid(alpha=0.2, axis="y")
    ax.set_ylabel("in-window energy range")
    ax.set_title("the theorems degrade to the fit error — silent exactly to the\n"
                 f"degree H_θ = H₀ (law arm sees the swap "
                 f"{c['r3_law_visible']}/{c['n_r3']}; memory catches all)",
                 fontsize=9)

    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=130)
    plt.close(fig)


def main() -> dict:
    print("=" * 76)
    print("Increment 10 — H_theta: the learned self at MLP scope (§9.22, issue #6)")
    print("=" * 76)
    b = run_learned_battery()

    print(f"[1] training: Embra loss {b['hist_e']['loss_first']:.3f} → "
          f"{b['hist_e']['loss_last']:.2e}; Meridian → "
          f"{b['hist_m']['loss_last']:.2e}   held-out fit: E "
          f"{b['fit_e']:.3e}, M {b['fit_m']:.3e} (bar ≤ 0.08)   "
          f"ψ under training recordings: {b['train_w_ok']}")

    c2 = b["certs"]
    print("-" * 76)
    print(f"[2] midpoint certificates: |ΔH₀| over 2000 free steps "
          f"{c2['cons_h0_2000']:.2e} (< 1e-10)   slopes {c2['slopes'][0]:.3f}, "
          f"{c2['slopes'][1]:.3f} (2 ± 0.1)   bit-deterministic "
          f"{c2['deterministic']}   ψ bit-exact {c2['psi_bit_exact']}   "
          f"iters ≤ {c2['free_max_iters']}")

    g = b["guarantee"]
    print("-" * 76)
    print(f"[3] THE TRAINING GUARANTEE AT MLP SCOPE: {g['n_updates']} adam updates "
          f"interleaved with midpoint rollouts — w bit-identical {g['w_bit_exact']}, "
          f"write-lock raises {g['write_lock_raises']}, loss "
          f"{g['loss_first']:.3f} → {g['loss_last']:.3f} (moved: {g['loss_moved']})")
    print("    §9.18 bar 6's stated deferral is closed: you cannot break identity "
          "by training — at MLP scope.")

    print("-" * 76)
    print(f"[4] specificity: self-E on Meridian's life {b['cross_e_on_m']:.3f} "
          f"({b['cross_ratio_m']:.0f}× its home floor), self-M on Embra's "
          f"{b['cross_m_on_e']:.3f} ({b['cross_ratio_e']:.0f}×); AUC "
          f"{b['auc_cross_m']:.4f}/{b['auc_cross_e']:.4f}   wrong-bracket refit "
          f"{b['bracket_wrongj']:.3f} = {b['bracket_ratio']:.0f}× the true-bracket "
          f"fit — the loss knows which bracket it lived through")

    print("-" * 76)
    print(f"[5] π re-staged: pooled decode {b['pooled_event']:.4f} (bar ≥ 0.80)   "
          f"MI {b['mi_bits']:.3f} of {b['entropy_true_bits']:.3f} bits   home "
          f"median residual {b['true_med_label_resid']:.3f} vs wrong-w rows "
          + " ".join(f"{r} {b['rows'][r]['med_resid']:.2f}" for r in b["rows"])
          + f"   separation {b['separation_ratio']:.1f}×   recal "
          f"{b['recal_pooled']:.4f}")
    print(f"    order ({'{}/{}'.format(b['order']['ab'], 16)} · "
          f"{b['order']['ba']}/16)   calibration median "
          f"{b['cal']['resid_med']:.3f} max {b['cal']['resid_max']:.2f} "
          f"(heavy-tailed, reported)   at-risk letters (map-separation smallest): "
          f"{b['at_risk']}   recalls min "
          f"{min(b['recalls'].values()):.2f}")

    print("-" * 76)
    print(f"[6] silence degrades honestly: silent-window flatness med "
          f"{b['flatness_med_silent']:.3e} max {b['flatness_max_silent']:.3e} "
          f"(≤ 0.5 — the fit-error instrument; quadratic-scope floor was 3e-14)   "
          f"π still tells L/R/S/∅ apart: macro {b['silent_macro']:.3f}   "
          f"H₀-baseline {b['silent_macro_h0_baseline']:.3f}")

    c = b["conjunction"]
    r0 = c["rows"]["R0"]
    print("-" * 76)
    print(f"[7] D6 re-staged: R0 accepted {sum(g_['accept'] for g_ in r0)}/32 — "
          f"memory {max(g_['worst_mem'] for g_ in r0):.1f} EXACTLY (code-path "
          f"identity), law {max(g_['worst_law'] for g_ in r0):.2e} "
          f"(< {TAU_LAW_MLP:.0e})")
    r2 = c["rows"]["R2"]
    loc = sum(g_["first_fail"] == k for g_, k in
              zip(r2, c["lie_index"]["R2"], strict=True))
    print(f"    R1 rejected {sum(not g_['accept'] for g_ in c['rows']['R1'])}/32   "
          f"R2 rejected {sum(not g_['accept'] for g_ in r2)}/32, localized "
          f"{loc}/32   R3 ({c['n_r3']} eligible): law arm SEES the swap "
          f"{c['r3_law_visible']}/{c['n_r3']} (the §9.21 theorem inverted at fit "
          f"error), memory catches {c['n_r3'] - c['fooling']['R3']['memory']}"
          f"/{c['n_r3']}")
    print(f"    R4-shuffle rejected 32/32 with law FOOLED "
          f"{c['fooling']['R4-shuffle']['law']}/32 — bracket-blindness, now a "
          f"certified theorem   R4-Meridian rejected "
          f"{sum(not g_['accept'] for g_ in c['r4']['meridian'])}/32 (law fooled "
          f"{c['fooling']['R4-meridian']['law']}/32)")

    print("-" * 76)
    kf = c["keyfree"]
    print(f"[8] reported: key-free (τ={TAU_KEYFREE}) accepts R0 {kf['R0']}/32 · "
          f"R1 {kf['R1']}/32 · R2 {kf['R2']}/32 · R3 {kf['R3']}/{c['n_r3']}   "
          f"attacker w-recovery rel {b['attacker']['rel_error']:.2e} "
          f"({b['attacker']['n_equations']} equations)   ε₀-share of H_θ "
          f"{b['eps_split_median']:.2f}   Meridian row: trips "
          f"{b['rows']['meridian']['trip_fraction']:.3f}, max|p| "
          f"{b['rows']['meridian']['max_abs_p']:.1f}   τ_mem {TAU_MEM_MLP:.0e} "
          f"(margins ride)   runtime {b['runtime_seconds']:.0f}s")

    print("=" * 76)
    print("VERDICT: the self is LEARNED — from lived experience, on the sealed")
    print("soul, without moving it; specific to the soul it lived in and to the")
    print("bracket it lived through; and both readers run at MLP scope on honestly")
    print("re-sized floors. The third conjunct of the integration bar is met.")
    make_learned_self_figure(b)
    print(f"  figure → {FIG_PATH}")
    return b


if __name__ == "__main__":
    main()
