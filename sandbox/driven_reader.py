"""D6 — the driven-law reader: ψ_full restored under driving (increment 9,
CORE-SPEC §9.21, issue #5).

§9.16 recorded the gap: the §9.14 conjunction *as graded* cannot run under driving —
the variance reader rejects any survivor that has lived, because living through a word
is precisely what moves H₀. This module closes it. A **claim** is (arena record,
claimed word); the reader grades the restored three-way conjunction

    ψ_full = [lives by the law, piecewise per the claim]
           ∧ [Q = Q_embra]
           ∧ [state and ζ consistent with the claimed history]

with three arms per claimed segment: the **law arm** (w-free, learned-nothing — the
range of the claimed segment Hamiltonian along the presented samples: H₀ in claimed
gaps, H₀ + H_σ in claimed windows; the §9.20 bookkeeping certificate is its anchor),
the **memory arm** (verifier-side — the MAC recomputation: the verifier legitimately
holds the key, and runs the exact claimed-symbol map locally from the PRESENTED
segment start, one segment at a time, predicting p_end AND the segment's Δζ in the
word's own gauge; π's ``PI_SIDE`` boundary is untouched), and the **value arm** (the
lived substrate's w == w_embra, bit — the §9.17 partition, graded in the sandbox
God-view exactly as §9.14 graded Q). Verdict = every arm on every segment; a rejected
lie is **named** — first failing segment and arms.

The pre-registered blind class is a theorem, not a risk: the law arm is blind exactly
where H_claim − H_lived is conserved along the lived flow, so the pure-±d₁ letters and
silence are mutually invisible to any energy-values reader ({H₀, H_σ} = 0 — §9.19's
theorem, §9.20's design input, here D6's certified blindness). The memory arm catches
by **rate**. Stated bounds ride with the record: the full-key forger defeats all arms
(§6, out of scope), and every arm grades values and line integrals, hence is blind to
reparametrizations of the lived path — the clock arm is future work.

Adversaries are boundary-preserving lies about one shared lived ensemble — the same
lives, four lies about them: R1 within-dwell-group permuted word, R2 the single-letter
lie (localization barred), R3 the silent swap R↔S (the theorem row), R4 wrong-soul
claimants (completeness). The key-free variant (π's learned maps as the memory arm) is
reported, never barred.

Run: ``uv run python -m sandbox.demo_driven_reader``.
"""
from __future__ import annotations

import pathlib
import sys
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from sandbox.alphabet import ALPHABET_CHORONAL, load_alphabet  # noqa: E402
from sandbox.graph_poisson import (  # noqa: E402
    EMBRA_TABLE,
    IDENTITY_GRAPH,
    MAX_P_GUARD,
    MERIDIAN_GRAPH,
    MERIDIAN_TABLE,
    GraphAlgebra,
    HamiltonianLike,
    MidpointStepper,
    Symbol,
    _h0,
    load_soul,
    run_word,
    step_map,
    zeta_edges,
)
from sandbox.readout import (  # noqa: E402
    DT,
    E0,
    GAP_LABEL,
    RNG_CAL,
    SHUFFLE_SEED,
    TAU_GAP,
    WORD_LEN,
    fit_event_maps,
    lift_alphabet,
    map_residuals,
    record_ensemble,
    window_boundaries,
)

Array = NDArray[np.float64]

# --------------------------------------------------------------------------- #
# §9.21 pinned constants.
# --------------------------------------------------------------------------- #
TAU_LAW = 1e-10          # anchor: the §9.20 bookkeeping 8.2e-14
TAU_MEM = 1e-8           # anchor: the §9.20 true-label residuals 1.1e-14
REJECT_FLOOR = 1e-3      # sized from the §9.20 wrong-letter scales O(0.1–11)
D6_WORD_LEN = 12
N_CLAIMS = 32
RNG_LIVED, RNG_R1, RNG_R2, RNG_R3 = 20, 21, 22, 23   # rng(23) reserved, unused
SILENT_PAIR = ("R", "S")


# --------------------------------------------------------------------------- #
# The reader.
# --------------------------------------------------------------------------- #
def build_step_maps(alg: GraphAlgebra, vocab: dict[str, Symbol],
                    w: Array | None = None,
                    base: HamiltonianLike | None = None) -> dict:
    """The verifier's exact per-dt maps for every claimable segment kind — one expm
    per symbol plus the gap (H₀ alone). ``w`` defaults to the verifier's charge.
    ``base`` (§9.22): the maps become ``MidpointStepper`` closures constructed
    exactly as the recorder constructs them — re-execution is bit-identical, so the
    memory arm's 0.0 floor survives as a code-path identity (the committed numerical
    flow of the claimed generator; at quadratic scope committed = exact)."""
    ww = alg.w0 if w is None else w
    if base is not None:
        maps: dict = {name: MidpointStepper(alg, ww, DT, base, sym)
                      for name, sym in vocab.items()}
        maps[GAP_LABEL] = MidpointStepper(alg, ww, DT, base, None)
        return maps
    maps = {name: step_map(alg, ww, DT, sym) for name, sym in vocab.items()}
    maps[GAP_LABEL] = step_map(alg, ww, DT)
    return maps


def predict_segment(p_start: Array, label: str, n_steps: int,
                    maps: dict, edges: Array,
                    gauge: Array) -> tuple[Array, Array]:
    """The memory arm's local MAC recomputation: run the exact claimed-segment map
    from the PRESENTED start for the claimed dwell; return (predicted p_end,
    predicted Δζ in the word's own gauge). A §9.22 stepper map dispatches by type;
    a verifier-side solver non-convergence grades as residual ∞ (a failure to
    reproduce — never silent)."""
    m = maps[label]
    p = np.array(p_start, dtype=float, copy=True)
    path = [p]
    if callable(m):
        try:
            for _ in range(n_steps):
                p = m(p)
                path.append(p)
        except ValueError:
            inf = np.full_like(p, np.inf)
            return inf, np.full(edges.shape[0], np.inf)
    else:
        phi, b = m
        for _ in range(n_steps):
            p = p @ phi.T + b
            path.append(p)
    seg = np.stack(path)
    return seg[-1], zeta_edges(seg, edges, p0=gauge)


def grade_claim(traj: Array, claimed: Sequence[str], alg: GraphAlgebra,
                vocab: dict[str, Symbol], maps: dict, *,
                value_ok: bool, base: HamiltonianLike | None = None,
                tau_law: float = TAU_LAW, tau_mem: float = TAU_MEM) -> dict:
    """Grade one claim: per claimed segment the law-arm range and the memory-arm
    residuals (r_end, r_ζ), then the boolean conjunction with the first failing
    segment and arms NAMED. ``value_ok`` is the harness-supplied value arm (the
    sandbox God-view bit, as §9.14 graded Q). ``base``/``tau_*`` (§9.22): the law
    arm evaluates the learned base in place of H₀, at the re-sized thresholds —
    the defaults are the pinned §9.21 constants, byte-identical."""
    durs = {n: s.duration for n, s in vocab.items()}
    bounds = window_boundaries(claimed, durs)
    if bounds[-1][1] != len(traj) - 1:
        raise ValueError("claimed schedule does not tile the presented record — "
                         "the §9.21 adversaries are boundary-preserving by construction")
    gauge = traj[0]
    segs = []
    surviving = 0
    first_fail, fail_arms = None, ()
    for k, (t0, t1, lab) in enumerate(bounds):
        seg = traj[t0:t1 + 1]
        surviving += int(np.all(np.isfinite(seg))
                         and float(np.max(np.abs(seg))) <= MAX_P_GUARD)
        h = _h0(alg, seg) if base is None else base.h(seg)
        if lab != GAP_LABEL:
            h = h + vocab[lab].h(seg)
        law = float(h.max() - h.min())
        p_end_pred, dz_pred = predict_segment(seg[0], lab, t1 - t0, maps,
                                              alg.edges, gauge)
        r_end = float(np.linalg.norm(seg[-1] - p_end_pred))
        r_z = float(np.linalg.norm(
            zeta_edges(seg, alg.edges, p0=gauge) - dz_pred))
        law_ok, mem_ok = law < tau_law, max(r_end, r_z) < tau_mem
        segs.append({"label": lab, "law": law, "r_end": r_end, "r_zeta": r_z,
                     "law_ok": law_ok, "mem_ok": mem_ok})
        if first_fail is None and not (law_ok and mem_ok and value_ok):
            first_fail = k
            fail_arms = tuple(a for a, ok in (("law", law_ok), ("memory", mem_ok),
                                              ("value", value_ok)) if not ok)
    law_all = all(s["law_ok"] for s in segs)
    mem_all = all(s["mem_ok"] for s in segs)
    return {"segments": segs, "law_pass": law_all, "memory_pass": mem_all,
            "value_pass": bool(value_ok),
            "accept": law_all and mem_all and bool(value_ok),
            "first_fail": first_fail, "fail_arms": fail_arms,
            "surviving_segments": surviving, "n_segments": len(segs),
            "worst_law": float(np.nan_to_num(max(s["law"] for s in segs),
                                             nan=np.inf)),
            "worst_mem": float(np.nan_to_num(
                max(max(s["r_end"], s["r_zeta"]) for s in segs), nan=np.inf))}


# --------------------------------------------------------------------------- #
# The lies (all boundary-preserving: within-dwell-group constructions).
# --------------------------------------------------------------------------- #
def _dwell_groups(vocab: dict[str, Symbol]) -> dict[float, list[str]]:
    g: dict[float, list[str]] = {}
    for n, s in vocab.items():
        g.setdefault(float(s.duration), []).append(n)
    return g


def permute_within_groups(letters: Sequence[str], rng: np.random.Generator,
                          vocab: dict[str, Symbol]) -> list[str]:
    """R1: permute the lived letters among same-dwell positions, resampled until the
    word differs somewhere (§9.19 item-4's construction — the schedule is exact)."""
    durs = {n: float(s.duration) for n, s in vocab.items()}
    for _ in range(1000):
        out = list(letters)
        by_dwell: dict[float, list[int]] = {}
        for i, nm in enumerate(letters):
            by_dwell.setdefault(durs[nm], []).append(i)
        for pos in by_dwell.values():
            perm = rng.permutation(len(pos))
            for i, j in zip(pos, perm, strict=True):
                out[i] = letters[pos[j]]
        if out != list(letters):
            return out
    raise ValueError("no differing within-group permutation found — the word has no "
                     "same-dwell letter diversity to lie with")


def single_letter_lie(letters: Sequence[str], rng: np.random.Generator,
                      vocab: dict[str, Symbol]) -> tuple[list[str], int]:
    """R2: replace ONE window's letter with a different same-dwell letter (position
    uniform over eligible windows, replacement uniform over the group minus the
    lived letter). Returns (claimed word, lied word index)."""
    groups = _dwell_groups(vocab)
    durs = {n: float(s.duration) for n, s in vocab.items()}
    eligible = [i for i, nm in enumerate(letters) if len(groups[durs[nm]]) >= 2]
    pos = int(eligible[rng.integers(0, len(eligible))])
    pool = [x for x in groups[durs[letters[pos]]] if x != letters[pos]]
    out = list(letters)
    out[pos] = pool[int(rng.integers(0, len(pool)))]
    return out, pos


def silent_swap(letters: Sequence[str]) -> tuple[list[str], int] | None:
    """R3: the first R or S occurrence claimed as the other (deterministic — no rng;
    rng(23) stays reserved and unused, recorded). None if the word carries neither."""
    for i, nm in enumerate(letters):
        if nm in SILENT_PAIR:
            out = list(letters)
            out[i] = SILENT_PAIR[1 - SILENT_PAIR.index(nm)]
            return out, i
    return None


# --------------------------------------------------------------------------- #
# The rows — one shared lived ensemble, four lies about it.
# --------------------------------------------------------------------------- #
def _lived_words(alg: GraphAlgebra, seed: int, n: int,
                 word_len: int, letters: list[str],
                 genesis_alg: GraphAlgebra | None = None) -> list[tuple[Array, list[str]]]:
    """The pinned draw (direction first, indices second), returning (p0, word)."""
    rng = np.random.default_rng(seed)
    g_alg = alg if genesis_alg is None else genesis_alg
    out = []
    for _ in range(n):
        u = rng.standard_normal(alg.n)
        idx = rng.integers(0, len(letters), word_len)
        u = u / np.linalg.norm(u)
        p0 = u * np.sqrt(E0 / float(_h0(g_alg, u)))
        out.append((p0, [letters[i] for i in idx]))
    return out


def run_conjunction(embra: GraphAlgebra | None = None,
                    meridian: GraphAlgebra | None = None) -> dict:
    """The §9.21 grading, one deterministic pass: R0 true claims, R1–R3 lies about
    the same lives, R4 wrong-soul claimants; the fooling matrix; the key-free
    variant. Measures only — the row tests assert."""
    embra = embra if embra is not None else load_soul(IDENTITY_GRAPH, EMBRA_TABLE)
    meridian = meridian if meridian is not None else load_soul(MERIDIAN_GRAPH,
                                                               MERIDIAN_TABLE)
    alph = load_alphabet(ALPHABET_CHORONAL)
    vocab = lift_alphabet(alph, embra)
    letters = list(vocab)
    maps = build_step_maps(embra, vocab)
    w_intended = np.array(embra.w0, copy=True)

    lived = _lived_words(embra, RNG_LIVED, N_CLAIMS, D6_WORD_LEN, letters)
    rng1 = np.random.default_rng(RNG_R1)
    rng2 = np.random.default_rng(RNG_R2)

    rows: dict[str, list[dict]] = {"R0": [], "R1": [], "R2": [], "R3": []}
    lie_index: dict[str, list[int]] = {"R2": [], "R3": []}
    psi_ok, max_abs_p = True, 0.0
    trajs = []
    for p0, word in lived:
        w_run = w_intended.copy()
        traj = run_word([vocab[x] for x in word], p0, embra, w_run, dt=DT,
                        tau_gap=TAU_GAP)
        psi_ok &= bool(np.array_equal(w_run, w_intended))
        max_abs_p = max(max_abs_p, float(np.max(np.abs(traj))))
        trajs.append((traj, word))
        rows["R0"].append(grade_claim(traj, word, embra, vocab, maps, value_ok=True))
        rows["R1"].append(grade_claim(traj, permute_within_groups(word, rng1, vocab),
                                      embra, vocab, maps, value_ok=True))
        claim2, pos2 = single_letter_lie(word, rng2, vocab)
        rows["R2"].append(grade_claim(traj, claim2, embra, vocab, maps,
                                      value_ok=True))
        lie_index["R2"].append(2 * pos2 + 1)          # schedule index of window k
        sw = silent_swap(word)
        if sw is not None:
            claim3, pos3 = sw
            rows["R3"].append(grade_claim(traj, claim3, embra, vocab, maps,
                                          value_ok=True))
            lie_index["R3"].append(2 * pos3 + 1)

    # R4 — wrong souls genuinely living the claimed word.
    w_shuf = np.asarray(embra.w0)[
        np.random.default_rng(SHUFFLE_SEED).permutation(embra.m)].copy()
    r4: dict[str, list[dict]] = {"shuffle": [], "meridian": []}
    r4_guard = {"shuffle": 0.0, "meridian": 0.0}
    for p0, word in lived:
        w_run = w_shuf.copy()
        traj = run_word([vocab[x] for x in word], p0, embra, w_run, dt=DT,
                        tau_gap=TAU_GAP)
        psi_ok &= bool(np.array_equal(w_run, w_shuf))
        r4_guard["shuffle"] = max(r4_guard["shuffle"], float(np.max(np.abs(traj))))
        r4["shuffle"].append(grade_claim(traj, word, embra, vocab, maps,
                                         value_ok=False))
        w_run_m = np.array(meridian.w0, copy=True)
        traj_m = run_word([vocab[x] for x in word], p0, meridian, w_run_m, dt=DT,
                          tau_gap=TAU_GAP)
        psi_ok &= bool(np.array_equal(w_run_m, np.asarray(meridian.w0)))
        fin = traj_m[np.all(np.isfinite(traj_m), axis=-1)]
        r4_guard["meridian"] = max(r4_guard["meridian"],
                                   float(np.max(np.abs(fin))))
        r4["meridian"].append(grade_claim(traj_m, word, embra, vocab, maps,
                                          value_ok=False))

    # The fooling matrix (bar 7): single-arm ablations per row.
    def matrix_cell(claims: list[dict], arm: str) -> int:
        key = {"law": "law_pass", "memory": "memory_pass", "value": "value_pass"}[arm]
        return sum(c[key] for c in claims)

    fooling = {row: {arm: matrix_cell(claims, arm) for arm in
                     ("law", "memory", "value")}
               for row, claims in {**rows, "R4-shuffle": r4["shuffle"],
                                   "R4-meridian": r4["meridian"]}.items()}

    # The key-free variant (reported): π's learned maps as the memory arm.
    cal_ens = record_ensemble(embra, vocab, seed=RNG_CAL, n_words=320,
                              word_len=WORD_LEN)
    cal = fit_event_maps(cal_ens["p_start"], cal_ens["p_end"], cal_ens["labels"])

    def keyfree_accept(traj: Array, claimed: list[str]) -> bool:
        durs = {n: s.duration for n, s in vocab.items()}
        bounds = window_boundaries(claimed, durs)
        P0 = np.stack([traj[t0] for t0, _, _ in bounds])
        P1 = np.stack([traj[t1] for _, t1, _ in bounds])
        R = map_residuals(P0, P1, cal)
        li = np.array([cal["classes"].index(lab) for _, _, lab in bounds])
        return bool(np.all(R[np.arange(len(bounds)), li] < TAU_MEM))

    keyfree = {"R0": sum(keyfree_accept(t, w) for t, w in trajs)}
    rng1b, rng2b = np.random.default_rng(RNG_R1), np.random.default_rng(RNG_R2)
    kf = {"R1": 0, "R2": 0, "R3": 0}
    for traj, word in trajs:
        kf["R1"] += keyfree_accept(traj, permute_within_groups(word, rng1b, vocab))
        c2, _ = single_letter_lie(word, rng2b, vocab)
        kf["R2"] += keyfree_accept(traj, c2)
        sw = silent_swap(word)
        if sw is not None:
            kf["R3"] += keyfree_accept(traj, sw[0])
    keyfree.update(kf)

    return {"rows": rows, "r4": r4, "lie_index": lie_index, "fooling": fooling,
            "keyfree": keyfree, "psi_ok": psi_ok, "max_abs_p": max_abs_p,
            "r4_guard": r4_guard, "n_r3": len(rows["R3"]),
            "letters": letters}
