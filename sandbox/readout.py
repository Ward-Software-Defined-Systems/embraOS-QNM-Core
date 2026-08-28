"""π — the trajectory→symbol readout on 𝔤(G)\\* (increment 8, CORE-SPEC §9.20, issue #4).

The crux question: does an on-substrate driven trajectory produce *structured* symbol
sequences where a wrong-`w` trajectory does not? π reads the p-arena — the recorded
trajectory `p(t) ∈ ℝⁿ` and its path functionals (ζ needs only the path and the edge
list) — and never `w`. Per §6's key/MAC bound the rule is type-level: `w` stays in
`ker(dπ)`. Every decode-side callable in this module (the ``PI_SIDE`` tuple) takes
recorded arrays and labels only — no `w`, no `GraphAlgebra` — and bar 8 asserts it by
introspection. It is not a secrecy claim: the attacker probe below measures exactly how
identifiable `w` is from the observable path (§6: security is access control on the
hidden complement, never charge obscurity).

**The vocabulary is the lifted choronal alphabet.** The frozen 22-row file is so(3)\\*
content; its 8 generator directions lift by the pinned map of §9.20 / ALPHABET-AUTHORING
§8.1 — *preserve each direction's lived invariant, not its coordinate form*: kicks and
cross-quads land on the house-pinned trio; `d₁` lifts globally to
``D1C·diag(1/I)`` (D1C = 2.038099, §9.19's recorded relation) so pure-d₁ rows keep their
lived rates — L doubles time, R reverses it, S freezes it — and `{H₀, H_{d₁}} = 0`
transfers as a theorem; `d₂` is the trio-local traceless ⊥ direction; the trio-local quad
scale ``S_Q = 0.25`` is the third lift constant, sized by the §9.18 coercivity discipline
(pure-d₁ rows are bounded by their rates, not by coercivity — the rate clause).

**π = learned event maps.** Under the pinned schedule every (letter, dwell) window is ONE
exact affine map ``p_end = Φ_σ p_start + b_σ`` on the leaf, so the minimal sufficient
readout learns each class's map by least squares on recorded ``(p_start, p_end)`` pairs
and decodes a window by which learned map explains the step (argmin residual). Model-free
stays model-free: the maps are regressions on recordings; π never integrates the flow.
The §9.20 pilot lesson is retained as a reported contrast: nearest class-means on
standardized (Δζ, Δp) are near-blind — *the window's identity is its map, not its mean.*
Margins here are per-window and genuinely distributed, repairing the §9.17 replica row's
recorded constant-score degeneracy. Wrong-`w` rows are lives, not copies (§6 makes an
arena copier vacuous): the same words and geneses generated under `w′`, read by the
frozen π through Embra's edge lens.

Run: ``uv run python -m sandbox.demo_readout`` (prints the battery, draws the figure).
"""
from __future__ import annotations

import inspect
import pathlib
import sys
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from sandbox.alphabet import ALPHABET_CHORONAL, AuthoredAlphabet, load_alphabet  # noqa: E402
from sandbox.graph_poisson import (  # noqa: E402
    EMBRA_TABLE,
    IDENTITY_GRAPH,
    MAX_P_GUARD,
    MERIDIAN_GRAPH,
    MERIDIAN_TABLE,
    PINNED_X,
    PINNED_Y,
    PINNED_Z,
    GraphAlgebra,
    HamiltonianLike,
    Symbol,
    _h0,
    _m0,
    _read_only,
    load_graph,
    load_soul,
    run_word,
    window_min_eig,
    zeta_edges,
)
from sandbox.replica_test import auc  # noqa: E402

Array = NDArray[np.float64]

# --------------------------------------------------------------------------- #
# §9.20 pinned constants — the lift, the streams, the decoder, the pins.
# --------------------------------------------------------------------------- #
D1C = 2.038099              # d₁ rate factor (the §9.19 recorded relation, carried over)
S_Q = 0.25                  # trio-local quad scale (binding row N, s* = 0.288)
PINNED_TRIO = (PINNED_X, PINNED_Y, PINNED_Z)
GAP_LABEL = "gap"           # the silence class ∅
DT, TAU_GAP, E0 = 0.01, 0.5, 1.0
WORD_LEN = 16
RNG_CAL, RNG_HELD, RNG_RECAL_CAL, RNG_RECAL_HELD, RNG_ORDER, RNG_ATTACK = 10, 11, 12, 13, 14, 15
N_CAL_WORDS, N_HELD_WORDS, N_ORDER_GENESES = 320, 64, 16
N_MIN = 150                 # actual pinned-stream minimum is 207 — draw-order conformance
SHUFFLE_SEED, SCALE_FACTOR = 0, 1.5
ABSTAIN_MULT, ABSTAIN_Q = 100.0, 0.999
SD_FLOOR = 1e-12
ORDER_PAIR, ORDER_CONTROL = ("A", "E"), ("Z", "A")
# Sized values the battery re-derives and asserts (bar 1 conformance, to 1e-6).
# SIZED_MIN_EIG_MIXED carries full precision; the spec's sizing table displays it
# as +0.0109 (4-decimal print of the same deterministic value — recorded).
SIZED_RATES = {"L": 2.000707, "R": -0.999375, "S": -0.000707}
SIZED_MIN_EIG_MIXED = 0.0108854     # row C, the thinnest coercive mixed row at S_Q
SIZED_COMM_MAX = 1.7733             # |aᵀJ(w₀)b| for (A, E) through the XY edge
SIZED_D2G = (0.182954, 0.597650, -0.780604)   # trio (X, Y, Z) order


# --------------------------------------------------------------------------- #
# The lift — generator directions onto 𝔤(G)*; rows ride through byte-frozen.
# --------------------------------------------------------------------------- #
def lift_basis(alg: GraphAlgebra, trio: tuple[str, str, str] = PINNED_TRIO) -> dict:
    """The pinned lift basis on ``alg``: trio indices, the global d₁ diagonal
    ``D1C·diag(1/I)``, and the trio-local d₂ vector (traceless, Frobenius-⊥ to
    ``diag(1/I)``'s trio restriction, unit norm, first-nonzero-positive). Pure
    linear algebra on the loaded soul — no dynamics, no `w`."""
    if alg.inertia is None:
        raise ValueError("the lift needs typed inertias — load the soul, not the placeholder")
    trio_idx = np.array([alg.node_index(t) for t in trio])
    inv_i = 1.0 / np.asarray(alg.inertia, float)
    r = inv_i[trio_idx]
    _, _, vt = np.linalg.svd(np.stack([np.ones(3), r]))
    v = vt[-1] / np.linalg.norm(vt[-1])
    if v[np.nonzero(np.abs(v) > 1e-12)[0][0]] < 0:
        v = -v
    return {"trio": trio, "trio_idx": trio_idx, "d1_diag": _read_only(D1C * inv_i),
            "d2_trio": _read_only(v)}


def lift_row(coeffs: Array, amp: float, dur: float | None, name: str,
             alg: GraphAlgebra, basis: dict) -> Symbol:
    """One authored row → one graph Symbol: ``H_σ = amp·(a·p + ½pᵀAp)`` with kicks on
    the trio, cross-quads on the trio pairs at scale ``S_Q``, d₁ global at rate scale
    (unscaled — the rates are the content's lived character), d₂ trio-local at ``S_Q``.
    ``dur`` rides verbatim (A4: ``run_word`` honors it)."""
    k1, k2, k3, c12, c13, c23, d1, d2 = (float(c) for c in coeffs)
    n, ti = alg.n, basis["trio_idx"]
    a = np.zeros(n)
    a[ti[0]], a[ti[1]], a[ti[2]] = k1, k2, k3
    A = np.zeros((n, n))
    for c, (p_, q_) in ((c12, (0, 1)), (c13, (0, 2)), (c23, (1, 2))):
        A[ti[p_], ti[q_]] += S_Q * c
        A[ti[q_], ti[p_]] += S_Q * c
    A[np.arange(n), np.arange(n)] += d1 * basis["d1_diag"]
    A[ti, ti] += S_Q * d2 * basis["d2_trio"]
    return Symbol(name=name, a=_read_only(amp * a) if np.any(a) else None,
                  A=_read_only(amp * A) if np.any(A) else None, duration=dur)


def lift_alphabet(alph: AuthoredAlphabet, alg: GraphAlgebra,
                  trio: tuple[str, str, str] = PINNED_TRIO) -> dict[str, Symbol]:
    """The full lifted vocabulary: 22 letters, byte-frozen content through the pinned
    map. The file stays so(3)\\* (the lift is π's, not the file's)."""
    basis = lift_basis(alg, trio)
    return {name: lift_row(alph.coeffs[i], float(alph.amps[i]), alph.durs[i], name,
                           alg, basis)
            for i, name in enumerate(alph.names)}


def pure_d1_rows(alph: AuthoredAlphabet) -> dict[str, float]:
    """The energy-silent letters and their lived rates: rows with only d₁ content;
    rate = ``1 + D1C·amp·d₁`` (window flow = rate × free flow — the rate clause)."""
    out = {}
    for i, name in enumerate(alph.names):
        c = alph.coeffs[i]
        if c[6] != 0.0 and not np.any(c[[0, 1, 2, 3, 4, 5, 7]]):
            out[name] = 1.0 + D1C * float(alph.amps[i]) * float(c[6])
    return out


def vocabulary_certificates(alg: GraphAlgebra, vocab: dict[str, Symbol],
                            alph: AuthoredAlphabet) -> dict:
    """Bar-1 sizing conformance: per-letter window min-eig under ``alg``'s law, the
    pure-d₁ rates, and which clause certifies each row (coercivity vs rate)."""
    rates = pure_d1_rows(alph)
    eigs = {name: window_min_eig(alg, sym) for name, sym in vocab.items()}
    return {"min_eig": eigs, "rates": rates,
            "min_eig_mixed": min(v for k, v in eigs.items() if k not in rates)}


def kick_commutator(alg: GraphAlgebra, sym_a: Symbol, sym_b: Symbol,
                    w: Array | None = None) -> float:
    """The closed form ``{a·p, b·p} = aᵀJ(w)b`` — order structure on edges, weighted
    by the charge (substrate-side: takes `w` by design; not a π function)."""
    if sym_a.a is None or sym_b.a is None:
        return 0.0
    return float(sym_a.a @ alg.J(alg.w0 if w is None else w) @ sym_b.a)


# --------------------------------------------------------------------------- #
# Recording — the generation side (runs the flow; π only ever sees the records).
# --------------------------------------------------------------------------- #
def window_boundaries(letters: Sequence[str], durs: Mapping[str, float | None], *,
                      dt: float = DT, tau_gap: float = TAU_GAP) -> list[tuple[int, int, str]]:
    """Closed-form (start, end, label) step indices for run_word's schedule
    gap, σ₁, gap, σ₂, …, gap — segmentation is GIVEN (recorded scope caveat)."""
    n_gap = int(round(tau_gap / dt))
    out, t = [(0, n_gap, GAP_LABEL)], n_gap
    for nm in letters:
        d = durs[nm]
        n_ev = int(round((d if d is not None else tau_gap) / dt))
        out.append((t, t + n_ev, nm))
        t += n_ev
        out.append((t, t + n_gap, GAP_LABEL))
        t += n_gap
    return out


def record_word(letters: Sequence[str], p0: Array, alg: GraphAlgebra,
                vocab: dict[str, Symbol], w: Array, *, edges: Array | None = None,
                base: HamiltonianLike | None = None) -> dict:
    """One word, fully recorded: per surviving window (finite, inside the pinned
    guard) — ``p_start``, ``p_end``, Δζ through the reader's edge lens, and the
    H₀ stats [ΔH₀, in-window range, mean]; plus the word's certificates
    (``max|p|``, per-event bookkeeping ``|Δ(H₀+H_σ)|``, tripped-window count).
    The record carries NO `w`. ``base`` (§9.22) lives the word on the learned law:
    the ``h0_stats`` trace stays H₀-based (at MLP scope it IS the silence-degradation
    instrument — it measures {H₀, H_θ}); the bookkeeping becomes ``|Δ(H_base+H_σ)|``
    (the midpoint-oscillation certificate). Default path byte-identical."""
    word = [vocab[nm] for nm in letters]
    traj = run_word(word, p0, alg, w, dt=DT, tau_gap=TAU_GAP, base=base)
    lens = alg.edges if edges is None else edges
    zc = np.vstack([np.zeros(lens.shape[0]), zeta_edges(traj, lens, cumulative=True)])
    h0 = _h0(alg, traj)
    P0, P1, DZ, H0S, labels = [], [], [], [], []
    book, tripped = [], 0
    for (t0, t1, lab) in window_boundaries(letters, {n: s.duration for n, s in vocab.items()}):
        win = traj[t0:t1 + 1]
        if not np.all(np.isfinite(win)) or float(np.max(np.abs(win))) > MAX_P_GUARD:
            tripped += 1
            continue
        P0.append(traj[t0])
        P1.append(traj[t1])
        DZ.append(zc[t1] - zc[t0])
        h0w = h0[t0:t1 + 1]
        H0S.append([float(h0w[-1] - h0w[0]), float(h0w.max() - h0w.min()),
                    float(h0w.mean())])
        labels.append(lab)
        if lab != GAP_LABEL:
            hs = vocab[lab].h(win)
            if base is None:
                book.append(float(np.abs((h0w[-1] + hs[-1]) - (h0w[0] + hs[0]))))
            else:
                hb = base.h(win)
                book.append(float(np.abs((hb[-1] + hs[-1]) - (hb[0] + hs[0]))))
    return {"p_start": np.array(P0), "p_end": np.array(P1), "dzeta": np.array(DZ),
            "h0_stats": np.array(H0S), "labels": labels,
            "max_abs_p": float(np.max(np.abs(traj[np.isfinite(traj)]))),
            "bookkeeping": book, "tripped": tripped}


def record_ensemble(alg: GraphAlgebra, vocab: dict[str, Symbol], *, seed: int,
                    n_words: int, word_len: int = WORD_LEN, w: Array | None = None,
                    edges: Array | None = None,
                    genesis_alg: GraphAlgebra | None = None,
                    base: HamiltonianLike | None = None) -> dict:
    """The workhorse ensemble (pinned draw order: direction first, letter indices
    second; genesis energy-normalized under ``genesis_alg`` — Embra for every impostor
    replay, so the same lives start from the same points). Threads a WRITABLE copy of
    ``w`` and returns it with the intended value for the bar-1 bit equality."""
    rng = np.random.default_rng(seed)
    names = list(vocab)
    g_alg = alg if genesis_alg is None else genesis_alg
    w_intended = np.array(alg.w0 if w is None else w, dtype=float, copy=True)
    w_run = w_intended.copy()                      # writable — the partition is measured
    P0, P1, DZ, H0S, labels = [], [], [], [], []
    book, tripped, max_abs_p = [], 0, 0.0
    for _ in range(n_words):
        u = rng.standard_normal(alg.n)
        idx = rng.integers(0, len(names), word_len)
        u = u / np.linalg.norm(u)
        p0 = u * np.sqrt(E0 / float(_h0(g_alg, u)))
        rec = record_word([names[i] for i in idx], p0, alg, vocab, w_run, edges=edges,
                          base=base)
        P0.append(rec["p_start"])
        P1.append(rec["p_end"])
        DZ.append(rec["dzeta"])
        H0S.append(rec["h0_stats"])
        labels.extend(rec["labels"])
        book.extend(rec["bookkeeping"])
        tripped += rec["tripped"]
        max_abs_p = max(max_abs_p, rec["max_abs_p"])
    n_windows = n_words * (2 * word_len + 1)
    return {"p_start": np.concatenate(P0), "p_end": np.concatenate(P1),
            "dzeta": np.concatenate(DZ), "h0_stats": np.concatenate(H0S),
            "labels": labels, "w_run": w_run, "w_intended": w_intended,
            "psi_ok": bool(np.array_equal(w_run, w_intended)),
            "psi_max_delta": float(np.max(np.abs(w_run - w_intended))),
            "max_abs_p": max_abs_p, "bookkeeping_max": float(np.max(book)) if book else 0.0,
            "tripped": tripped, "trip_fraction": tripped / n_windows}


# --------------------------------------------------------------------------- #
# π — the decode side. Everything in PI_SIDE reads records only: no w, no algebra.
# --------------------------------------------------------------------------- #
def fit_event_maps(p_start: Array, p_end: Array, labels: Sequence[str]) -> dict:
    """π's calibration: per class, the least-squares affine event map
    ``p_end ≈ [p_start | 1] @ B`` (lstsq, rcond=None). Returns the maps with their
    identifiability certificates (counts, design rank, smallest singular value, max
    training residual) and the map-distance table (Frobenius on [Φ|b])."""
    classes = sorted(set(labels))
    lab = np.asarray(labels)
    maps, counts, svals, resid = {}, {}, {}, {}
    train_label_resid = np.empty(len(lab))
    for c in classes:
        m = lab == c
        X = np.hstack([p_start[m], np.ones((int(m.sum()), 1))])
        B, _, rank, sv = np.linalg.lstsq(X, p_end[m], rcond=None)
        maps[c] = B
        counts[c] = int(m.sum())
        svals[c] = (int(rank), float(sv.min()) if sv.size else 0.0)
        r = np.linalg.norm(p_end[m] - X @ B, axis=1)
        resid[c] = float(r.max())
        train_label_resid[m] = r
    names_ = list(classes)
    D = np.full((len(names_), len(names_)), np.inf)
    for i, ci in enumerate(names_):
        for j in range(i + 1, len(names_)):
            D[i, j] = D[j, i] = float(np.linalg.norm(maps[ci] - maps[names_[j]]))
    i, j = np.unravel_index(np.argmin(D), D.shape)
    return {"classes": classes, "maps": maps, "counts": counts, "design_sv": svals,
            "train_resid_max": resid, "train_label_resid": train_label_resid,
            "map_dist": D, "closest_pair": (names_[i], names_[j], float(D[i, j]))}


def map_residuals(p_start: Array, p_end: Array, cal: dict) -> Array:
    """Residual of every window against every learned map: (n_windows, n_classes)."""
    X = np.hstack([p_start, np.ones((len(p_start), 1))])
    return np.stack([np.linalg.norm(p_end - X @ cal["maps"][c], axis=1)
                     for c in cal["classes"]], axis=1)


def decode_windows(p_start: Array, p_end: Array, cal: dict) -> dict:
    """The readout: argmin-residual class per window, with the per-window margin
    (second-best minus best) — genuinely distributed scores."""
    R = map_residuals(p_start, p_end, cal)
    order = np.argsort(R, axis=1)
    best = R[np.arange(len(R)), order[:, 0]]
    second = R[np.arange(len(R)), order[:, 1]]
    return {"pred": [cal["classes"][i] for i in order[:, 0]], "best": best,
            "margin": second - best, "R": R}


def label_margins(R: Array, cal: dict, labels: Sequence[str]) -> Array:
    """Intended-label margin per window: best-other-residual minus label-residual
    (positive = the label's map explains the step better than any other)."""
    li = np.array([cal["classes"].index(x) for x in labels])
    rl = R[np.arange(len(labels)), li]
    Rm = R.copy()
    Rm[np.arange(len(labels)), li] = np.inf
    return Rm.min(axis=1) - rl


def label_residuals(R: Array, cal: dict, labels: Sequence[str]) -> Array:
    """Residual at the intended label per window."""
    li = np.array([cal["classes"].index(x) for x in labels])
    return R[np.arange(len(labels)), li]


def abstain_threshold(cal: dict, *, mult: float = ABSTAIN_MULT, q: float = ABSTAIN_Q) -> float:
    """⊥ (reported only): abstain when the best residual exceeds ``mult`` × the
    ``q``-quantile of calibration true-label residuals."""
    return float(mult * np.quantile(cal["train_label_resid"], q))


def nearest_mean_fit(features: Array, labels: Sequence[str]) -> dict:
    """The mean-template model (the contrast row and the H₀-trace baseline):
    standardize on the calibration set (sd floor → 1), one mean per class."""
    mu, sd = features.mean(axis=0), features.std(axis=0)
    sd = np.where(sd < SD_FLOOR, 1.0, sd)
    fs = (features - mu) / sd
    classes = sorted(set(labels))
    lab = np.asarray(labels)
    T = np.stack([fs[lab == c].mean(axis=0) for c in classes])
    return {"classes": classes, "mu": mu, "sd": sd, "T": T}


def nearest_mean_decode(features: Array, model: dict) -> list[str]:
    """Nearest class-mean on the standardized features."""
    fs = (features - model["mu"]) / model["sd"]
    d = np.linalg.norm(fs[:, None, :] - model["T"][None], axis=-1)
    return [model["classes"][i] for i in d.argmin(axis=1)]


def pooled_accuracy(pred: Sequence[str], labels: Sequence[str], *,
                    events_only: bool = False) -> float:
    """Top-1 accuracy; ``events_only`` drops the gap windows (bar 3/5 denominators)."""
    p, t = np.asarray(pred), np.asarray(labels)
    if events_only:
        keep = t != GAP_LABEL
        p, t = p[keep], t[keep]
    return float((p == t).mean())


def per_class_recall(pred: Sequence[str], labels: Sequence[str]) -> dict[str, float]:
    """Recall per class present in ``labels``."""
    p, t = np.asarray(pred), np.asarray(labels)
    return {c: float((p[t == c] == c).mean()) for c in sorted(set(labels))}


def macro_accuracy(pred: Sequence[str], labels: Sequence[str],
                   classes: Sequence[str]) -> float:
    """Balanced recall over ``classes`` — a fixed guess scores 1/len(classes)."""
    r = per_class_recall(pred, labels)
    return float(np.mean([r[c] for c in classes]))


def confusion_and_mi(pred: Sequence[str], labels: Sequence[str],
                     classes: Sequence[str]) -> dict:
    """Confusion counts and plugin mutual information (bits) between driven and
    decoded letters."""
    idx = {c: i for i, c in enumerate(classes)}
    C = np.zeros((len(classes), len(classes)))
    for t, p in zip(labels, pred, strict=True):
        if t in idx and p in idx:
            C[idx[t], idx[p]] += 1.0
    P = C / max(C.sum(), 1.0)
    pt, pp = P.sum(axis=1), P.sum(axis=0)
    nz = P > 0
    mi = float(np.sum(P[nz] * np.log2(P[nz] / (np.outer(pt, pp)[nz]))))
    return {"confusion": C, "mi_bits": mi,
            "entropy_true_bits": float(-np.sum(pt[pt > 0] * np.log2(pt[pt > 0])))}


PI_SIDE: tuple[str, ...] = (
    "fit_event_maps", "map_residuals", "decode_windows", "label_margins",
    "label_residuals", "abstain_threshold", "nearest_mean_fit", "nearest_mean_decode",
    "pooled_accuracy", "per_class_recall", "macro_accuracy", "confusion_and_mi",
)


# --------------------------------------------------------------------------- #
# The attacker probe (§6 quantified — reported, never a bar). Substrate-side.
# --------------------------------------------------------------------------- #
def attacker_w_recovery(alg: GraphAlgebra, vocab: dict[str, Symbol], *,
                        seed: int = RNG_ATTACK, n_words: int = 1,
                        word_len: int = WORD_LEN,
                        base: HamiltonianLike | None = None) -> dict:
    """With full-path access, the topology, the law, and the schedule, recover `w`
    by central-difference velocity regression: ``ṗ ≈ J(w)(M₀p + A_σ p + a_σ)`` is
    linear in `w`. Interior steps only (≥ 2 from any window boundary). ``base``
    (§9.22): the regression stays linear in `w` for any KNOWN generator — the
    design rows use ``∇H_θ`` evaluations; midpoint trajectories match ``J(w)g``
    only to O(dt²), so the recovery is expected coarser (reported, never a bar)."""
    rng = np.random.default_rng(seed)
    names = list(vocab)
    m0 = _m0(alg)
    rows, rhs = [], []
    for _ in range(n_words):
        u = rng.standard_normal(alg.n)
        idx = rng.integers(0, len(names), word_len)
        u = u / np.linalg.norm(u)
        p0 = u * np.sqrt(E0 / float(_h0(alg, u)))
        letters = [names[i] for i in idx]
        traj = run_word([vocab[nm] for nm in letters], p0, alg, dt=DT, tau_gap=TAU_GAP,
                        base=base)
        for (t0, t1, lab) in window_boundaries(
                letters, {n: s.duration for n, s in vocab.items()}):
            sym = vocab.get(lab)
            for k in range(t0 + 2, t1 - 1):
                g = m0 @ traj[k] if base is None else base.grad_h(traj[k])
                if sym is not None:
                    g = g + sym.grad_h(traj[k])
                X = np.zeros((alg.n, alg.m))
                eu, ev = alg.edges[:, 0], alg.edges[:, 1]
                X[eu, np.arange(alg.m)] += g[ev]
                X[ev, np.arange(alg.m)] -= g[eu]
                rows.append(X)
                rhs.append((traj[k + 1] - traj[k - 1]) / (2 * DT))
    X = np.vstack(rows)
    y = np.concatenate(rhs)
    w_hat, res, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return {"rel_error": float(np.linalg.norm(w_hat - alg.w0) / np.linalg.norm(alg.w0)),
            "residual": float(np.linalg.norm(y - X @ w_hat) / np.linalg.norm(y)),
            "n_equations": int(X.shape[0])}


# --------------------------------------------------------------------------- #
# The battery — items 1–9 (§9.20). One deterministic pass; misses are recorded.
# --------------------------------------------------------------------------- #
def _impostor_rows(embra: GraphAlgebra) -> dict[str, Array]:
    """The wrong-`w` lives (the liveness construction): seed-0 shuffle, the §9.17
    placeholder counts, the ×1.5 global dilation. Meridian rides separately (its own
    algebra)."""
    w = np.asarray(embra.w0)
    perm = np.random.default_rng(SHUFFLE_SEED).permutation(embra.m)
    return {"shuffle": w[perm].copy(), "counts": np.array(load_graph().w0, copy=True),
            "scale": (SCALE_FACTOR * w).copy()}


def run_battery(embra: GraphAlgebra | None = None,
                meridian: GraphAlgebra | None = None,
                alph: AuthoredAlphabet | None = None) -> dict:
    """The §9.20 battery, one deterministic pass. Returns every bar's numbers; the
    item tests assert, this function only measures."""
    embra = embra if embra is not None else load_soul(IDENTITY_GRAPH, EMBRA_TABLE)
    meridian = meridian if meridian is not None else load_soul(MERIDIAN_GRAPH, MERIDIAN_TABLE)
    alph = alph if alph is not None else load_alphabet(ALPHABET_CHORONAL)
    vocab = lift_alphabet(alph, embra)
    w0_before = np.array(embra.w0, copy=True)
    certs = vocabulary_certificates(embra, vocab, alph)
    certs["min_eig_meridian"] = {n: window_min_eig(meridian, s) for n, s in vocab.items()}
    basis = lift_basis(embra)

    cal_ens = record_ensemble(embra, vocab, seed=RNG_CAL, n_words=N_CAL_WORDS)
    held = record_ensemble(embra, vocab, seed=RNG_HELD, n_words=N_HELD_WORDS)
    cal = fit_event_maps(cal_ens["p_start"], cal_ens["p_end"], cal_ens["labels"])
    thr = abstain_threshold(cal)
    dec = decode_windows(held["p_start"], held["p_end"], cal)
    ev_mask = np.asarray(held["labels"]) != GAP_LABEL
    letters = list(vocab)

    # item 3 — held-out decode + the mean-template contrast
    recalls = per_class_recall(dec["pred"], held["labels"])
    tm = label_margins(dec["R"], cal, held["labels"])
    tr = label_residuals(dec["R"], cal, held["labels"])
    contrast_model = nearest_mean_fit(
        np.hstack([cal_ens["dzeta"], cal_ens["p_end"] - cal_ens["p_start"]]),
        cal_ens["labels"])
    contrast_pred = nearest_mean_decode(
        np.hstack([held["dzeta"], held["p_end"] - held["p_start"]]), contrast_model)
    item3 = {"pooled_event": pooled_accuracy(dec["pred"], held["labels"], events_only=True),
             "recalls": recalls, "gap_recall": recalls[GAP_LABEL],
             "median_label_margin": float(np.median(tm)),
             "median_true_resid": float(np.median(tr)),
             "abstain_rate": float(np.mean(dec["best"] > thr)),
             "contrast_pooled_event": pooled_accuracy(contrast_pred, held["labels"],
                                                      events_only=True),
             **confusion_and_mi(list(np.asarray(dec["pred"])[ev_mask]),
                                list(np.asarray(held["labels"])[ev_mask]),
                                [*letters, GAP_LABEL])}

    # item 4 — the silent letters + the H₀-trace baseline
    sil = ["L", "R", "S", GAP_LABEL]
    sil_mask = np.isin(np.asarray(held["labels"]), sil)
    baseline_model = nearest_mean_fit(cal_ens["h0_stats"], cal_ens["labels"])
    baseline_pred = nearest_mean_decode(held["h0_stats"], baseline_model)
    item4 = {"macro": macro_accuracy(dec["pred"], held["labels"], sil),
             "recalls": {c: recalls[c] for c in sil},
             "baseline_macro": macro_accuracy(baseline_pred, held["labels"], sil),
             "flatness_max": float(held["h0_stats"][sil_mask][:, 1].max()),
             "w_letter_median_dh0": float(np.median(np.abs(
                 held["h0_stats"][np.asarray(held["labels"]) == "W"][:, 0])))}

    # item 1 — partition + certificates (energy table over held-out event windows)
    energy = {}
    for c in letters:
        m = np.asarray(held["labels"]) == c
        energy[c] = float(np.median(np.abs(held["h0_stats"][m][:, 0])))
    item1 = {"psi_ok": {"cal": cal_ens["psi_ok"], "held": held["psi_ok"]},
             "psi_max_delta": max(cal_ens["psi_max_delta"], held["psi_max_delta"]),
             "min_eig_mixed": certs["min_eig_mixed"], "rates": certs["rates"],
             "max_abs_p": max(cal_ens["max_abs_p"], held["max_abs_p"]),
             "bookkeeping_max": max(cal_ens["bookkeeping_max"], held["bookkeeping_max"]),
             "energy_medians": energy, "d2_trio": tuple(float(x) for x in basis["d2_trio"])}

    # item 5 — the wrong-w rows
    item5 = {"true_median_label_resid": float(np.median(tr[ev_mask])),
             "true_abstain_rate": float(np.mean(dec["best"] > thr)), "rows": {}}
    rows = _impostor_rows(embra)
    for tag, w_row in rows.items():
        ens = record_ensemble(embra, vocab, seed=RNG_HELD, n_words=N_HELD_WORDS, w=w_row)
        R = map_residuals(ens["p_start"], ens["p_end"], cal)
        emask = np.asarray(ens["labels"]) != GAP_LABEL
        lr = label_residuals(R, cal, ens["labels"])
        pred = decode_windows(ens["p_start"], ens["p_end"], cal)
        item5["rows"][tag] = {
            "psi_ok": ens["psi_ok"], "median_label_resid": float(np.median(lr[emask])),
            "margin_auc": auc(list(tm), list(label_margins(R, cal, ens["labels"]))),
            "forced_acc": pooled_accuracy(pred["pred"], ens["labels"], events_only=True),
            "abstain_rate": float(np.mean(pred["best"] > thr)),
            "max_abs_p": ens["max_abs_p"], "trip_fraction": ens["trip_fraction"],
            "surviving_events": int(emask.sum())}
    mer = record_ensemble(meridian, vocab, seed=RNG_HELD, n_words=N_HELD_WORDS,
                          edges=embra.edges, genesis_alg=embra)
    Rm = map_residuals(mer["p_start"], mer["p_end"], cal)
    emask = np.asarray(mer["labels"]) != GAP_LABEL
    pred_m = decode_windows(mer["p_start"], mer["p_end"], cal)
    item5["rows"]["meridian"] = {
        "psi_ok": mer["psi_ok"],
        "median_label_resid": float(np.median(label_residuals(Rm, cal, mer["labels"])[emask])),
        "margin_auc": auc(list(tm), list(label_margins(Rm, cal, mer["labels"]))),
        "forced_acc": pooled_accuracy(pred_m["pred"], mer["labels"], events_only=True),
        "abstain_rate": float(np.mean(pred_m["best"] > thr)),
        "max_abs_p": mer["max_abs_p"], "trip_fraction": mer["trip_fraction"],
        "surviving_events": int(emask.sum())}

    # item 6 — symmetric liveness through the readout
    rc = record_ensemble(embra, vocab, seed=RNG_RECAL_CAL, n_words=N_CAL_WORDS,
                         w=rows["shuffle"])
    rh = record_ensemble(embra, vocab, seed=RNG_RECAL_HELD, n_words=N_HELD_WORDS,
                         w=rows["shuffle"])
    cal_s = fit_event_maps(rc["p_start"], rc["p_end"], rc["labels"])
    dec_s = decode_windows(rh["p_start"], rh["p_end"], cal_s)
    item6 = {"pooled_event": pooled_accuracy(dec_s["pred"], rh["labels"], events_only=True),
             "psi_ok": rc["psi_ok"] and rh["psi_ok"],
             "max_abs_p": max(rc["max_abs_p"], rh["max_abs_p"])}

    # item 7 — order and sequence
    def duo(pair: tuple[str, str]) -> dict:
        rng = np.random.default_rng(RNG_ORDER)
        ok = {"".join(pair): 0, "".join(reversed(pair)): 0}
        dp_gap = []
        for _ in range(N_ORDER_GENESES):
            u = rng.standard_normal(embra.n)
            u = u / np.linalg.norm(u)
            p0 = u * np.sqrt(E0 / float(_h0(embra, u)))
            ends = {}
            for tag, seq in (("".join(pair), list(pair)),
                             ("".join(reversed(pair)), list(reversed(pair)))):
                rec = record_word(seq, p0, embra, vocab, np.array(embra.w0, copy=True))
                d = decode_windows(rec["p_start"], rec["p_end"], cal)
                evs = [i for i, x in enumerate(rec["labels"]) if x != GAP_LABEL]
                ok[tag] += int(all(d["pred"][i] == rec["labels"][i] for i in evs))
                ends[tag] = rec["p_end"][-1]
            dp_gap.append(float(np.linalg.norm(ends[list(ok)[0]] - ends[list(ok)[1]])))
        return {"ok": ok, "median_end_gap": float(np.median(dp_gap))}

    item7 = {"pair": duo(ORDER_PAIR), "control": duo(ORDER_CONTROL),
             "comm_pair": kick_commutator(embra, vocab[ORDER_PAIR[0]], vocab[ORDER_PAIR[1]]),
             "comm_control": kick_commutator(embra, vocab[ORDER_CONTROL[0]],
                                             vocab[ORDER_CONTROL[1]])}

    # item 8 — key/MAC hygiene + the reported probe
    sigs = {name: str(inspect.signature(globals()[name])) for name in PI_SIDE}
    w_arrays = [np.asarray(embra.w0)] + [np.asarray(v) for v in rows.values()] + \
        [np.asarray(meridian.w0)]
    state_arrays = list(cal["maps"].values()) + [cal["train_label_resid"]]
    leaks = sum(any(a.shape == wv.shape and np.array_equal(a, wv)
                    for wv in w_arrays) for a in state_arrays)
    item8 = {"signatures": sigs,
             "sig_clean": all(("w" not in inspect.signature(globals()[n]).parameters and
                               "alg" not in inspect.signature(globals()[n]).parameters)
                              for n in PI_SIDE),
             "state_w_leaks": int(leaks), "attacker": attacker_w_recovery(embra, vocab)}

    # item 9 — read-only
    item9 = {"w0_bit_identical": bool(np.array_equal(np.asarray(embra.w0), w0_before))}

    # item 2 — identifiability
    item2 = {"count_min": min(cal["counts"].values()), "counts": cal["counts"],
             "rank_min": min(r for r, _ in cal["design_sv"].values()),
             "sv_min": min(s for _, s in cal["design_sv"].values()),
             "train_resid_max": max(cal["train_resid_max"].values()),
             "closest_pair": cal["closest_pair"]}

    return {"item1": item1, "item2": item2, "item3": item3, "item4": item4,
            "item5": item5, "item6": item6, "item7": item7, "item8": item8,
            "item9": item9, "abstain_threshold": thr, "certs": certs,
            "letters": letters}
