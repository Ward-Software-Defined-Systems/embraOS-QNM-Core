"""alphabet.py — the authored-alphabet loader seam + the §9.19 battery (increment 7).

The choronal alphabet (``docs/alphabet_choronal.json``, frozen at commit ``0540751``) is
authored CONTENT: 22 named points in the Σ₀ perturbation space of the so(3)* toy, each with
intensity (``amp``) and dwell (``dur``). This module is the seam ALPHABET-AUTHORING §9
promised: parse the ``embraos.alphabet/1`` schema, build every row as one
``lie_poisson.blend`` Symbol, and run the §6 validation battery — nine items whose bars were
pre-registered in CORE-SPEC §9.19 (and server-timestamped as GitHub issue #3) before this
file existed.

The numeric authority for the sigma0 → (a, A) mapping is the app's ``app/src/core/lie.ts``
(``symMatrix``/``buildSymbol``), mirrored exactly: off-diagonal ``A_ij = c_ij`` (one unit of
``c_ij`` is H = L_iL_j), diagonal ``d₁·D1 + d₂·D2``, ``H_σ = amp·(a·L + ½ LᵀAL)``.
Deliberate divergences from the app's parser, recorded: this loader is FAIL-FAST
(``ValueError``) where ``parseAlphabet`` is diagnostics-returning — same shapes rejected,
different reporting channel; ``basis`` must be absent or exactly canonical (the app's
permutation affordance is dead code here); ``schema``/``substrate`` are strict equality; an
exactly-silent row (amp = 0 or all-zero coefficients) is a loader error (the graph loader's
silent-coordinate precedent), while FAINTNESS is a battery finding, never an error.

A4, resolved (§9.19): every battery item runs on ``run_word`` paths, which honor the authored
``duration``; ``run_words_batched`` refuses duration-carrying symbols outright.

Battery philosophy (ALPHABET-AUTHORING §6, standing): misses are findings about *content*,
freely iterable — the bars on the *mechanism* never move.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from sandbox.lie_poisson import (
    Symbol,
    _read_only,
    blend,
    casimir,
    dissipation_control,
    grad_h0,
    h0,
    rkmk2_step,
    run_word,
    solid_angle_zeta,
)

Array = NDArray[np.float64]

SCHEMA_ID = "embraos.alphabet/1"
SUBSTRATE = "so(3)*"
SIGMA0_KEYS = ("k1", "k2", "k3", "c12", "c13", "c23", "d1", "d2")
# The pinned traceless diagonals (ALPHABET-AUTHORING §2; app/src/core/lie.ts D1/D2):
# D1 = traceless part of diag(1/I) normalized — the identity's own law direction; D2 ⊥ D1.
D1 = _read_only(np.array([7.0, -2.0, -5.0]) / np.sqrt(78.0))
D2 = _read_only(np.array([1.0, -4.0, 3.0]) / np.sqrt(26.0))

ALPHABET_CHORONAL = Path(__file__).resolve().parents[1] / "docs" / "alphabet_choronal.json"
ALPHABET_SHA256 = "5de07ba54b687b1dcf5ab47ddbdca394106b926922398003b9f4402547047973"

FAINT_DH0 = 1e-3  # item-2 finding flag: 0.3% of the H₀ span 1/3 (§9.19 pinned)
NEAR_DUP_DIST = 0.01  # item-3 finding flag: endpoint AND ζ medians both under this
DUR_MAX = 1.5  # the frozen file's longest dwell — the common horizon is τ_gap + 1.5 + τ_gap
SIN2_WORD = "EMBRA"  # item-1 sin² sub-run: five authored letters (§9.19 pinned)


# --------------------------------------------------------------------------- #
# The Σ₀ coordinate maps (the lie.ts contract, mirrored).
# --------------------------------------------------------------------------- #
def sigma0_to_aA(coeffs: Array) -> tuple[Array, Array]:
    """8-vector over Σ₀ → (a, A): ``a = (k₁, k₂, k₃)``; ``A`` has off-diagonals c₁₂/c₁₃/c₂₃
    (so one unit of c_ij is exactly H = L_iL_j) and diagonal ``d₁·D1 + d₂·D2`` (traceless by
    construction). Mirrors ``app/src/core/lie.ts symMatrix`` entry for entry."""
    c = np.asarray(coeffs, float)
    a = c[:3].copy()
    diag = c[6] * D1 + c[7] * D2
    A = np.array([[diag[0], c[3], c[4]],
                  [c[3], diag[1], c[5]],
                  [c[4], c[5], diag[2]]])
    return a, A


def aA_to_sigma0(a: Array, A: Array) -> tuple[Array, float]:
    """(a, A) → (8-vector over Σ₀, silent residue). Only sym(A) enters; the isotropic part
    tr(A)/3·I is split off and returned as the residue coefficient — its Hamiltonian is a
    function of ψ alone (the silent direction), so the effective content is the traceless
    remainder, decomposed on D1/D2 (exact: they are an orthonormal basis of the traceless
    diagonals). This is battery item 9's decomposition, and the app's ``coeffsFromAA``."""
    a = np.asarray(a, float)
    A = np.asarray(A, float)
    A = 0.5 * (A + A.T)
    residue = float(np.trace(A) / 3.0)
    diag = np.diag(A) - residue
    c = np.array([a[0], a[1], a[2], A[0, 1], A[0, 2], A[1, 2],
                  float(diag @ D1), float(diag @ D2)])
    return c, residue


def _sym3(raw, name: str) -> Array:
    """The §3 ``A`` encodings: 5 numbers ``[A₁₁ A₂₂ A₁₂ A₁₃ A₂₃]`` (A₃₃ = −A₁₁−A₂₂),
    6 numbers ``[A₁₁ A₂₂ A₃₃ A₁₂ A₁₃ A₂₃]``, or a full 3×3 (symmetrized)."""
    arr = np.asarray(raw, dtype=object)
    if arr.shape == (3, 3):
        m = np.asarray(raw, float)
        return 0.5 * (m + m.T)
    flat = np.asarray(raw, float).ravel() if arr.ndim == 1 else None
    if flat is not None and flat.size == 5:
        a11, a22, a12, a13, a23 = flat
        return np.array([[a11, a12, a13], [a12, a22, a23], [a13, a23, -a11 - a22]])
    if flat is not None and flat.size == 6:
        a11, a22, a33, a12, a13, a23 = flat
        return np.array([[a11, a12, a13], [a12, a22, a23], [a13, a23, a33]])
    raise ValueError(f"symbol {name!r}: A must be 5 numbers [A11 A22 A12 A13 A23], "
                     "6 numbers [A11 A22 A33 A12 A13 A23], or a 3x3 matrix")


# --------------------------------------------------------------------------- #
# The loader (fail-fast; the graph loader's conventions).
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, eq=False)
class AuthoredAlphabet:
    """One parsed + built authored alphabet. ``coeffs`` holds the raw Σ₀ coordinates exactly
    as authored (item 9's readout table; read-only), ``residues`` the silent isotropic part
    split off (a, A)-encoded rows — 0.0 exactly for sigma0-encoded rows; ``symbols`` are the
    built ``blend`` Symbols carrying the authored duration; ``sha256`` fingerprints the
    frozen file bytes."""

    schema: str
    substrate: str
    source: str
    sha256: str
    names: tuple[str, ...]
    coeffs: Array  # (n, 8) — read-only
    amps: Array  # (n,) — read-only
    durs: tuple[float | None, ...]
    residues: Array  # (n,) — read-only
    symbols: dict[str, Symbol]
    pairs: tuple[tuple[str, str], ...]

    @property
    def n(self) -> int:
        return len(self.names)

    def word(self, letters: str) -> list[Symbol]:
        """A string of authored single-letter names → the Symbol word (A7 convention)."""
        return [self.symbols[c] for c in letters]


_TOP_KEYS = {"schema", "substrate", "basis", "symbols", "pairs"}
_ROW_KEYS = {"name", "sigma0", "a", "A", "amp", "dur", "reading"}


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x)


def load_alphabet(path: Path = ALPHABET_CHORONAL) -> AuthoredAlphabet:
    """Alphabet JSON → built symbols, fail-fast. Pure ``{"_comment": ...}`` divider objects
    inside ``symbols`` are permitted and skipped (the standing positive-filter convention —
    the guard test asserts nothing else ever is); underscore-prefixed keys are ignored
    everywhere. Every row builds through ``blend`` from its *effective* (traceless) Σ₀
    coordinates, so ``h`` is always defined (A5) and membership in the Hamiltonian class is
    the constructor's; the silent residue of an (a, A)-encoded row is recorded, never built
    (its flow contribution is identically zero)."""
    source = Path(path).name
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"alphabet {source}: top level must be a JSON object")
    for k in data:
        if not k.startswith("_") and k not in _TOP_KEYS:
            raise ValueError(f"alphabet {source}: unknown key {k!r}")
    if data.get("schema") != SCHEMA_ID:
        raise ValueError(f"alphabet {source}: schema must be {SCHEMA_ID!r}, "
                         f"got {data.get('schema')!r}")
    if data.get("substrate") != SUBSTRATE:
        raise ValueError(f"alphabet {source}: substrate must be {SUBSTRATE!r}, "
                         f"got {data.get('substrate')!r}")
    if "basis" in data and tuple(data["basis"]) != SIGMA0_KEYS:
        raise ValueError(f"alphabet {source}: basis must be the canonical Σ₀ order "
                         f"{list(SIGMA0_KEYS)}")
    if not isinstance(data.get("symbols"), list):
        raise ValueError(f"alphabet {source}: symbols missing or not a list")

    names: list[str] = []
    coeffs: list[Array] = []
    amps: list[float] = []
    durs: list[float | None] = []
    residues: list[float] = []
    symbols: dict[str, Symbol] = {}
    for i, entry in enumerate(data["symbols"]):
        if not isinstance(entry, dict):
            raise ValueError(f"alphabet {source}: symbols[{i}] is not an object")
        if "name" not in entry:
            if set(entry) == {"_comment"}:
                continue  # a pure divider — the only thing ever skipped
            raise ValueError(f"alphabet {source}: divider objects must carry only _comment, "
                             f"got {sorted(entry)}")
        for k in entry:
            if not k.startswith("_") and k not in _ROW_KEYS:
                raise ValueError(f"alphabet {source}: symbol {entry.get('name')!r}: "
                                 f"unknown key {k!r}")
        name = entry["name"]
        if not (isinstance(name, str) and len(name) == 1 and name.isascii()
                and name.isalpha()):
            raise ValueError(f"alphabet {source}: symbol name must be a single ASCII "
                             f"letter (A7), got {name!r}")
        if name in symbols:
            raise ValueError(f"alphabet {source}: duplicate name {name!r}")

        has_sigma0 = "sigma0" in entry
        has_aA = "a" in entry or "A" in entry
        if has_sigma0 == has_aA:
            raise ValueError(f"alphabet {source}: symbol {name!r} must give exactly one "
                             "encoding — sigma0, or (a, A)")
        if has_sigma0:
            s0 = entry["sigma0"]
            c = np.zeros(8)
            if isinstance(s0, dict):
                for k, v in s0.items():
                    if k not in SIGMA0_KEYS:
                        raise ValueError(f"alphabet {source}: symbol {name!r}: unknown "
                                         f"sigma0 key {k!r}")
                    if not _finite(v):
                        raise ValueError(f"alphabet {source}: symbol {name!r}: sigma0[{k!r}] "
                                         "must be a finite number")
                    c[SIGMA0_KEYS.index(k)] = float(v)
            elif isinstance(s0, list) and len(s0) == 8 and all(_finite(v) for v in s0):
                c = np.array([float(v) for v in s0])
            else:
                raise ValueError(f"alphabet {source}: symbol {name!r}: sigma0 must be a "
                                 "sparse object over Σ₀ keys or an array of 8 numbers")
            residue = 0.0
        else:
            a_raw = entry.get("a", [0.0, 0.0, 0.0])
            if not (isinstance(a_raw, list) and len(a_raw) == 3
                    and all(_finite(v) for v in a_raw)):
                raise ValueError(f"alphabet {source}: symbol {name!r}: a must be 3 finite "
                                 "numbers")
            A_m = _sym3(entry["A"], name) if "A" in entry else np.zeros((3, 3))
            if not np.all(np.isfinite(A_m)):
                raise ValueError(f"alphabet {source}: symbol {name!r}: A entries must be "
                                 "finite numbers")
            c, residue = aA_to_sigma0(np.array([float(v) for v in a_raw]), A_m)

        amp = entry.get("amp", 1.0)
        if not _finite(amp):
            raise ValueError(f"alphabet {source}: symbol {name!r}: amp must be a finite "
                             "number")
        if amp == 0.0 or not np.any(c):
            raise ValueError(f"alphabet {source}: symbol {name!r} is exactly silent "
                             "(amp = 0 or all-zero coefficients) — a do-nothing event is a "
                             "loader error; faintness is a battery finding")
        dur = entry.get("dur")
        if dur is not None and not (_finite(dur) and dur > 0):
            raise ValueError(f"alphabet {source}: symbol {name!r}: dur must be a positive "
                             "finite number")

        a_vec, A_mat = sigma0_to_aA(c)
        names.append(name)
        coeffs.append(c)
        amps.append(float(amp))
        durs.append(float(dur) if dur is not None else None)
        residues.append(residue)
        symbols[name] = blend(a_vec, A_mat, name, amp=float(amp),
                              duration=float(dur) if dur is not None else None)

    pairs: list[tuple[str, str]] = []
    for j, p in enumerate(data.get("pairs", [])):
        if isinstance(p, dict) and set(p) == {"_comment"}:
            continue
        if not (isinstance(p, dict) and isinstance(p.get("do"), str)
                and isinstance(p.get("undo"), str)):
            raise ValueError(f"alphabet {source}: pairs entries must be objects with "
                             f"'do' and 'undo' (pairs[{j}])")
        for side in (p["do"], p["undo"]):
            if side not in symbols:
                raise ValueError(f"alphabet {source}: pair name {side!r} is not an authored "
                                 "symbol")
        pairs.append((p["do"], p["undo"]))

    return AuthoredAlphabet(
        schema=data["schema"], substrate=data["substrate"], source=source,
        sha256=hashlib.sha256(raw).hexdigest(), names=tuple(names),
        coeffs=_read_only(np.stack(coeffs)), amps=_read_only(np.array(amps)),
        durs=tuple(durs), residues=_read_only(np.array(residues)), symbols=symbols,
        pairs=tuple(pairs),
    )


# --------------------------------------------------------------------------- #
# The §9.19 battery (items 1–9; every run on run_word — durations honored).
# --------------------------------------------------------------------------- #
def _geneses(rng: np.random.Generator, n: int) -> Array:
    u = rng.standard_normal((n, 3))
    return u / np.linalg.norm(u, axis=-1, keepdims=True)


def battery_psi_sweep(alph: AuthoredAlphabet, *, seed: int = 0, n_words: int = 32,
                      word_len: int = 12, sin2_word: str = SIN2_WORD, sin2_seed: int = 5,
                      dt: float = 0.01, tau_gap: float = 0.5) -> dict:
    """Item 1 — the theorem check across random words of the authored set, at authored
    dwells. Draw order per word (pinned by this code): genesis first, then the indices. The
    sin² sub-run drives the word "EMBRA" (five authored letters) with the smooth envelope.
    The antipode certificate is pooled; a trip is a recorded finding, never a re-draw."""
    ordered = [alph.symbols[nm] for nm in alph.names]
    rng = np.random.default_rng(seed)
    psi_max = 0.0
    h0_ranges = []
    n_tripped = 0
    max_excess, min_anti = 0.0, np.inf
    for _ in range(n_words):
        u = rng.standard_normal(3)
        L0 = u / np.linalg.norm(u)
        idx = rng.integers(0, alph.n, word_len)
        traj = run_word([ordered[k] for k in idx], L0, dt=dt, tau_gap=tau_gap)
        psi_max = max(psi_max, float(np.max(np.abs(casimir(traj) - 1.0))))
        e = h0(traj)
        h0_ranges.append(float((e.max() - e.min()) / e[0]))
        _, cert = solid_angle_zeta(traj, return_certificate=True)
        n_tripped += int(cert["max_step_excess"] > 0.5)
        max_excess = max(max_excess, cert["max_step_excess"])
        min_anti = min(min_anti, cert["min_antipode_dist"])
    rng2 = np.random.default_rng(sin2_seed)
    u = rng2.standard_normal(3)
    smooth = run_word(alph.word(sin2_word), u / np.linalg.norm(u), dt=dt, tau_gap=tau_gap,
                      envelope="sin2")
    return {
        "psi_max": psi_max,
        "sin2_psi_max": float(np.max(np.abs(casimir(smooth) - 1.0))),
        "median_h0_range": float(np.median(h0_ranges)),
        "n_words": n_words, "word_len": word_len, "n_tripped": n_tripped,
        "max_step_excess": max_excess, "min_antipode_dist": float(min_anti),
    }


def battery_per_symbol(alph: AuthoredAlphabet, *, seed: int = 4, n_geneses: int = 32,
                       dt: float = 0.01, tau_gap: float = 0.5) -> dict:
    """The shared single-event ensemble behind items 2, 3, and 7: per symbol, the one-event
    word [σ] from 32 shared geneses at the authored dwell — so the event window is exactly
    [n_gap, n_gap + n_ev(σ)] with pure free flow around it (no multi-event windowing exists
    to get wrong) — then free-padded to the common horizon T = τ_gap + DUR_MAX + τ_gap so
    endpoints and ζ compare on a shared clock. ζ gauge = each shared genesis."""
    rng = np.random.default_rng(seed)
    L0 = _geneses(rng, n_geneses)
    n_gap = int(round(tau_gap / dt))
    n_total = n_gap + int(round(DUR_MAX / dt)) + n_gap
    median_dh0, max_dtotal, endpoints, zetas, n_evs = [], [], [], [], []
    psi_max = 0.0
    max_excess, min_anti = 0.0, np.inf
    for nm in alph.names:
        sym = alph.symbols[nm]
        traj = run_word([sym], L0, dt=dt, tau_gap=tau_gap)
        n_ev = int(round((sym.duration if sym.duration is not None else 0.5) / dt))
        n_evs.append(n_ev)  # 0.5 = run_word's default τ_event (unused on the frozen file)
        s, t = n_gap, n_gap + n_ev
        h0_s, h0_t = h0(traj[s]), h0(traj[t])
        median_dh0.append(float(np.median(np.abs(h0_t - h0_s))))
        max_dtotal.append(float(np.max(np.abs((h0_t + sym.h(traj[t]))
                                              - (h0_s + sym.h(traj[s]))))))
        states = list(traj)
        while len(states) - 1 < n_total:
            states.append(rkmk2_step(lambda q: grad_h0(q), states[-1], dt))
        full = np.stack(states)
        psi_max = max(psi_max, float(np.max(np.abs(casimir(full) - 1.0))))
        endpoints.append(full[-1])
        z, cert = solid_angle_zeta(full, return_certificate=True)
        zetas.append(z)
        max_excess = max(max_excess, cert["max_step_excess"])
        min_anti = min(min_anti, cert["min_antipode_dist"])
    median_dh0 = np.array(median_dh0)
    max_dtotal = np.array(max_dtotal)
    return {
        "names": alph.names, "n_ev": n_evs,
        "median_dh0": median_dh0, "max_dtotal": max_dtotal,
        "ratio": max_dtotal / median_dh0,
        "faint": [nm for nm, m in zip(alph.names, median_dh0, strict=True) if m < FAINT_DH0],
        "endpoints": np.stack(endpoints), "zetas": np.stack(zetas),
        "psi_max": psi_max, "horizon_steps": n_total,
        "max_step_excess": max_excess, "min_antipode_dist": float(min_anti),
    }


def battery_pairwise(per: dict, *, near_dup: float = NEAR_DUP_DIST) -> dict:
    """Item 3 — all pairs from the shared ensemble (no new runs): median-over-geneses
    endpoint distance and |Δζ| at the common horizon; a pair is flagged near-duplicate iff
    BOTH medians sit under the flag distance."""
    names, ends, zetas = per["names"], per["endpoints"], per["zetas"]
    n = len(names)
    end_med = np.zeros((n, n))
    zeta_med = np.zeros((n, n))
    flags = []
    closest = (None, np.inf)
    for i in range(n):
        for j in range(i + 1, n):
            de = float(np.median(np.linalg.norm(ends[i] - ends[j], axis=-1)))
            dz = float(np.median(np.abs(zetas[i] - zetas[j])))
            end_med[i, j] = end_med[j, i] = de
            zeta_med[i, j] = zeta_med[j, i] = dz
            if de < near_dup and dz < near_dup:
                flags.append((names[i], names[j]))
            if de < closest[1]:
                closest = ((names[i], names[j]), de)
    return {
        "end_median": end_med, "zeta_median": zeta_med, "flags": flags,
        "n_pairs": n * (n - 1) // 2, "closest_pair": closest[0],
        "closest_end_median": float(closest[1]),
    }


def battery_order(alph: AuthoredAlphabet, *, seed: int = 1, n_duos: int = 32,
                  word_len: int = 12, dt: float = 0.01, tau_gap: float = 0.5) -> dict:
    """Item 4 — random word vs its shuffle, same genesis, matched schedules (a shuffle
    preserves the duration multiset). Draw order per duo (pinned by this code): genesis,
    indices, then permutations until the shuffled sequence differs somewhere."""
    ordered = [alph.symbols[nm] for nm in alph.names]
    rng = np.random.default_rng(seed)
    end_seps, dzetas = [], []
    psi_max = 0.0
    for _ in range(n_duos):
        u = rng.standard_normal(3)
        L0 = u / np.linalg.norm(u)
        idx = rng.integers(0, alph.n, word_len)
        for _ in range(1000):
            perm = rng.permutation(word_len)
            if not np.array_equal(idx[perm], idx):
                break
        else:  # pragma: no cover — needs an all-repeats word (probability 22^-11)
            raise RuntimeError("no differing shuffle found for a degenerate word")
        t1 = run_word([ordered[k] for k in idx], L0, dt=dt, tau_gap=tau_gap)
        t2 = run_word([ordered[k] for k in idx[perm]], L0, dt=dt, tau_gap=tau_gap)
        assert t1.shape == t2.shape  # the duration multiset is permutation-invariant
        psi_max = max(psi_max, float(np.max(np.abs(casimir(t1) - 1.0))),
                      float(np.max(np.abs(casimir(t2) - 1.0))))
        end_seps.append(float(np.linalg.norm(t1[-1] - t2[-1])))
        dzetas.append(float(abs(solid_angle_zeta(t1) - solid_angle_zeta(t2))))
    return {
        "median_end_sep": float(np.median(end_seps)), "min_end_sep": float(np.min(end_seps)),
        "median_dzeta": float(np.median(dzetas)), "min_dzeta": float(np.min(dzetas)),
        "psi_max": psi_max, "n_duos": n_duos,
    }


def battery_gradient_certificate(alph: AuthoredAlphabet, *, seed: int = 2,
                                 n_points: int = 64, fd_step: float = 1e-6) -> dict:
    """Item 6 — membership in the Hamiltonian class, MEASURED: central finite differences of
    each symbol's ``h`` against its ``grad_h`` at seeded sphere points. Every authored H is
    degree ≤ 2, for which central differencing is analytically exact — the residual is float
    cancellation (~1e-10 at step 1e-6). Required-``h`` (A5) is asserted here too."""
    rng = np.random.default_rng(seed)
    pts = _geneses(rng, n_points)
    max_err = 0.0
    all_h = True
    for nm in alph.names:
        sym = alph.symbols[nm]
        all_h &= sym.h is not None
        grad = sym.grad_h(pts)
        for k in range(3):
            e = np.zeros(3)
            e[k] = fd_step
            fd = (sym.h(pts + e) - sym.h(pts - e)) / (2.0 * fd_step)
            max_err = max(max_err, float(np.max(np.abs(fd - grad[:, k]))))
    return {"max_err": max_err, "all_h_present": bool(all_h), "n_points": n_points}


def battery_rank_kernel(alph: AuthoredAlphabet, *, seed: int = 3, n_points: int = 40,
                        cutoff: float = 1e-10) -> dict:
    """Item 8 — the §2 measurement, standing: stack each symbol's flow field L × ∇H_σ at
    seeded sphere points; the authored set must span the full 8-dimensional perturbation
    space, and the base-9 stack (3 kicks + the 6 spanning quads) must have exactly the
    Casimir kernel (q₁₁+q₂₂+q₃₃ = quad(I), whose flow is L × L = 0)."""
    rng = np.random.default_rng(seed)
    q = _geneses(rng, n_points)

    def flow_row(sym: Symbol) -> Array:
        return np.cross(q, sym.grad_h(q)).ravel()

    flow = np.stack([flow_row(alph.symbols[nm]) for nm in alph.names])
    sv = np.linalg.svd(flow, compute_uv=False)
    e = np.eye(3)
    base9 = [blend(e[i], np.zeros((3, 3)), f"k{i + 1}") for i in range(3)]
    base9 += [blend(np.zeros(3), np.outer(e[i], e[i]), f"q{i + 1}{i + 1}") for i in range(3)]
    base9 += [blend(np.zeros(3), np.outer(e[i], e[j]) + np.outer(e[j], e[i]), f"c{i + 1}{j + 1}")
              for i, j in ((0, 1), (0, 2), (1, 2))]
    b = np.stack([flow_row(s) for s in base9])
    u9, s9, _ = np.linalg.svd(b)
    target = np.zeros(9)
    target[3:6] = 1.0 / np.sqrt(3.0)
    return {
        "flow_rank": int(np.sum(sv > cutoff * sv[0])),
        "flow_sv_ratio_8": float(sv[7] / sv[0]), "flow_sv_ratio_9": float(sv[8] / sv[0]),
        "base9_nullity": int(np.sum(s9 < cutoff * s9[0])),
        "base9_null_overlap": float(abs(u9[:, 8] @ target)),
        "coeff_svs": [float(x) for x in np.linalg.svd(alph.coeffs, compute_uv=False)],
    }


def battery_readout(alph: AuthoredAlphabet, *, seed: int = 0, dt: float = 0.01,
                    tau_gap: float = 0.5) -> dict:
    """Item 9 — the §3 decomposition done mechanically: every row's Σ₀ 8-vector, silent
    residue, and intensity |amp|·‖c‖; plus the actual return distance for every registered
    do/undo pair, measured against the free twin at matched total duration (H₀ keeps
    running, so "return" means back to where silence would have put you — A2: opposites,
    not inverses). The frozen file registers none — recorded, not padded over."""
    norms = np.linalg.norm(alph.coeffs, axis=1)
    inten = np.abs(alph.amps) * norms
    i_min = int(np.argmin(inten))
    pair_return = []
    if alph.pairs:
        rng = np.random.default_rng(seed)
        u = rng.standard_normal(3)
        L0 = u / np.linalg.norm(u)
        for do, undo in alph.pairs:
            traj = run_word([alph.symbols[do], alph.symbols[undo]], L0, dt=dt,
                            tau_gap=tau_gap)
            free = L0
            for _ in range(traj.shape[0] - 1):
                free = rkmk2_step(lambda q: grad_h0(q), free, dt)
            pair_return.append((do, undo, float(np.linalg.norm(traj[-1] - free))))
    return {
        "names": alph.names, "coeffs": alph.coeffs, "residues": alph.residues,
        "intensities": inten, "norm_dev_max": float(np.max(np.abs(norms - 1.0))),
        "min_intensity": float(inten[i_min]), "min_intensity_name": alph.names[i_min],
        "pair_return": pair_return,
        "pairs_note": ("" if alph.pairs
                       else "no pairs registered — no return distances to report"),
    }


def run_battery(alph: AuthoredAlphabet | None = None) -> dict:
    """The nine §9.19 items, one deterministic pass. Item 5 is ``dissipation_control()``
    verbatim (†, alphabet-independent by §6's own clause); items 2/3/7 share one single-event
    ensemble; ψ is pooled over every trajectory the battery runs anywhere."""
    if alph is None:
        alph = load_alphabet()
    item1 = battery_psi_sweep(alph)
    per = battery_per_symbol(alph)
    item3 = battery_pairwise(per)
    item4 = battery_order(alph)
    item5 = dissipation_control()
    item6 = battery_gradient_certificate(alph)
    item8 = battery_rank_kernel(alph)
    item9 = battery_readout(alph)
    above = [nm for nm in per["names"] if nm not in per["faint"]]
    return {
        "item1": item1,
        "item2": {"names": per["names"], "median_dh0": per["median_dh0"],
                  "faint": per["faint"]},
        "item3": item3, "item4": item4, "item5": item5, "item6": item6,
        "item7": {"names": per["names"], "ratio": per["ratio"],
                  "max_dtotal": per["max_dtotal"], "asserted": above,
                  "recorded_only": per["faint"]},
        "item8": item8, "item9": item9, "per_symbol": per,
        "psi_max_all": max(item1["psi_max"], item1["sin2_psi_max"], per["psi_max"],
                           item4["psi_max"]),
        "max_step_excess": max(item1["max_step_excess"], per["max_step_excess"]),
        "min_antipode_dist": min(item1["min_antipode_dist"], per["min_antipode_dist"]),
        "n_tripped_words": item1["n_tripped"],
    }
