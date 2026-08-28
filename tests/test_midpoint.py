"""§9.22 machinery — the implicit-midpoint stepper seam (numpy-only, NO skip:
this file guards the frozen substrate in every environment, jax-less included).

Synthetic souls only (the §9.20/§9.21 fixture recipe, third copy — house style).
The recorded §9.22 battery lives in ``tests/test_learned_self.py``; nothing here
touches an authored ensemble.
"""
import json

import numpy as np
import pytest

from sandbox.alphabet import load_alphabet
from sandbox.driven_reader import TAU_LAW, TAU_MEM, build_step_maps, grade_claim
from sandbox.graph_poisson import (
    GraphAlgebra,
    MidpointStepper,
    _h0,
    h0_base,
    run_word,
    step_map,
)
from sandbox.readout import lift_alphabet, record_word, window_boundaries

SYN_TRIO = ("n0", "n1", "n2")


def _syn_soul() -> GraphAlgebra:
    ids = tuple(f"n{i}" for i in range(8))
    edges = np.array(sorted([(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (3, 5), (4, 5),
                             (4, 6), (5, 7), (6, 7), (1, 6), (0, 7)]), int)
    w0 = np.array([0.9, -0.6, 0.7, 1.2, 0.5, 0.8, 1.0, 0.4, 1.1, 0.65, 0.75, 0.55])
    inertia = np.array([3.0, 1.4, 1.6, 0.8, 1.2, 0.5, 2.0, 1.0])
    J0 = np.zeros((8, 8))
    for k, (u, v) in enumerate(edges):
        J0[u, v], J0[v, u] = w0[k], -w0[k]
    alg = GraphAlgebra(ids=ids, edges=edges, w0=w0.copy(), n=8, m=len(edges),
                       rank_j0=int(np.linalg.matrix_rank(J0)), index=len(edges),
                       perfect_matching=True,
                       _node_index={t: i for i, t in enumerate(ids)},
                       _pair_index={(int(u), int(v)): k for k, (u, v) in enumerate(edges)},
                       inertia=inertia.copy())
    alg.w0.setflags(write=False)
    return alg


_SYN_ROWS = {
    "a": ({"k1": 0.96, "k2": 0.28}, 1.0, 0.5),
    "e": ({"k1": 0.14, "k2": 0.99}, 1.0, 0.5),
    "d": ({"k1": 0.15, "k2": 0.34, "c12": 0.93}, 1.0, 0.25),
    "q": ({"k1": -0.07, "k2": -0.5, "c13": -0.12, "c23": -0.8, "d1": -0.3}, 1.0, 1.0),
    "l": ({"d1": 1.0}, 0.491, 0.5),
    "r": ({"d1": -1.0}, 0.981, 1.0),
    "s": ({"d1": -1.0}, 0.491, 1.0),
    "w": ({"c12": -0.47, "d1": 0.87, "d2": 0.15}, 0.1, 1.0),
}


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    alg = _syn_soul()
    path = tmp_path_factory.mktemp("alpha") / "syn_alphabet.json"
    path.write_text(json.dumps({
        "schema": "embraos.alphabet/1", "substrate": "so(3)*",
        "basis": ["k1", "k2", "k3", "c12", "c13", "c23", "d1", "d2"],
        "symbols": [{"name": n, "sigma0": s, "amp": a, "dur": d}
                    for n, (s, a, d) in _SYN_ROWS.items()]}))
    alph = load_alphabet(path)
    vocab = lift_alphabet(alph, alg, trio=SYN_TRIO)
    return alg, alph, vocab


def _genesis(alg, seed=4, e0=1.0):
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(alg.n)
    u /= np.linalg.norm(u)
    return u * np.sqrt(e0 / float(_h0(alg, u)))


def test_midpoint_conserves_quadratic_h(syn):
    """Implicit midpoint conserves quadratic invariants exactly; the measured
    level is fixed-point-tolerance accumulation (the bar-2(a) mechanism)."""
    alg, _, _ = syn
    p = _genesis(alg)
    st = MidpointStepper(alg, alg.w0, 0.01, h0_base(alg))
    h0s = [float(_h0(alg, p))]
    for _ in range(500):
        p = st(p)
        h0s.append(float(_h0(alg, p)))
    assert float(np.max(np.abs(np.array(h0s) - h0s[0]))) < 1e-11


def test_midpoint_matches_exact_affine_slope2(syn):
    """Global error against the exact-affine flow is O(dt²) — slope ≈ 2."""
    alg, _, _ = syn
    p0 = _genesis(alg)
    T, errs = 0.5, []
    phi, _ = step_map(alg, alg.w0, T)
    p_ex = p0 @ phi.T
    for dt in (0.01, 0.005, 0.0025):
        st = MidpointStepper(alg, alg.w0, dt, h0_base(alg))
        q = p0.copy()
        for _ in range(int(round(T / dt))):
            q = st(q)
        errs.append(float(np.linalg.norm(q - p_ex)))
    slopes = (np.log2(errs[0] / errs[1]), np.log2(errs[1] / errs[2]))
    assert abs(slopes[0] - 2.0) < 0.2 and abs(slopes[1] - 2.0) < 0.2


def test_midpoint_bit_deterministic(syn):
    """Same floats in, same iterates out — the D6 code-path-identity mechanism."""
    alg, _, vocab = syn
    p0 = _genesis(alg)
    word = [vocab[nm] for nm in ("a", "l", "q", "r")]
    t1 = run_word(word, p0, alg, base=h0_base(alg))
    t2 = run_word(word, p0, alg, base=h0_base(alg))
    assert np.array_equal(t1, t2)


def test_midpoint_raises_on_max_iter(syn):
    """The cap raises rather than silently returning an unconverged step."""
    alg, _, _ = syn
    st = MidpointStepper(alg, alg.w0, 0.01, h0_base(alg), max_iter=1)
    with pytest.raises(ValueError, match="did not converge"):
        st(_genesis(alg))


def test_run_word_base_schedule_shape_and_envelope_guard(syn):
    """The midpoint path mirrors run_word's schedule exactly (window_boundaries
    indexes both) and refuses envelope shaping (the A4-guard pattern)."""
    alg, _, vocab = syn
    p0 = _genesis(alg)
    letters = ["a", "l", "q", "r", "s"]
    word = [vocab[nm] for nm in letters]
    t_b = run_word(word, p0, alg, base=h0_base(alg))
    t_a = run_word(word, p0, alg)
    assert t_b.shape == t_a.shape
    bounds = window_boundaries(letters, {n: s.duration for n, s in vocab.items()})
    assert bounds[-1][1] == len(t_b) - 1
    with pytest.raises(ValueError, match="envelope"):
        run_word(word, p0, alg, envelope="sin2", base=h0_base(alg))


def test_psi_bit_exact_under_midpoint_word(syn):
    """The partition rides the midpoint stepper: a writable charge copy is
    bit-identical after a full driven word."""
    alg, _, vocab = syn
    w_run = np.array(alg.w0, copy=True)
    word = [vocab[nm] for nm in ("a", "e", "d", "q", "w")]
    run_word(word, _genesis(alg), alg, w_run, base=h0_base(alg))
    assert np.array_equal(w_run, alg.w0)


def test_solver_divergence_writes_inf_forward(syn):
    """A non-convergent window writes inf forward: the shape survives and the
    standing guard clauses grade the remaining windows as tripped."""
    alg, _, vocab = syn

    class Runaway:
        duration = None

        def h(self, p):
            return np.sum(p * p, axis=-1) * 1e9

        def grad_h(self, p):
            return 2e9 * p

    letters = ["a", "l"]
    w_run = np.array(alg.w0, copy=True)
    with np.errstate(invalid="ignore", over="ignore"):   # inf path, expected here
        rec = record_word(letters, _genesis(alg), alg, vocab, w_run, base=Runaway())
    assert rec["tripped"] > 0
    assert np.array_equal(w_run, alg.w0)


def test_default_kwargs_are_inert(syn):
    """The threaded kwargs at their defaults are bitwise the recorded paths."""
    alg, _, vocab = syn
    p0 = _genesis(alg)
    letters = ["a", "l", "q"]
    w_run = np.array(alg.w0, copy=True)
    r1 = record_word(letters, p0, alg, vocab, w_run)
    r2 = record_word(letters, p0, alg, vocab, w_run, base=None)
    assert np.array_equal(r1["p_start"], r2["p_start"])
    assert np.array_equal(r1["p_end"], r2["p_end"])
    maps = build_step_maps(alg, vocab)
    assert all(isinstance(m, tuple) for m in maps.values())
    traj = run_word([vocab[x] for x in letters], p0, alg, w_run)
    g_default = grade_claim(traj, letters, alg, vocab, maps, value_ok=True)
    g_explicit = grade_claim(traj, letters, alg, vocab, maps, value_ok=True,
                             base=None, tau_law=TAU_LAW, tau_mem=TAU_MEM)
    assert g_default == g_explicit
    assert g_default["worst_mem"] == 0.0


def test_predict_segment_stepper_dispatch_bit_identity(syn):
    """The verifier's midpoint stepper reproduces the recorder's word bit-for-bit
    (the bar-11(a) mechanism at machinery scope)."""
    alg, _, vocab = syn
    p0 = _genesis(alg)
    letters = ["a", "l", "q", "r"]
    base = h0_base(alg)
    traj = run_word([vocab[x] for x in letters], p0, alg, base=base)
    maps = build_step_maps(alg, vocab, base=base)
    g = grade_claim(traj, letters, alg, vocab, maps, value_ok=True,
                    base=base, tau_law=1e30, tau_mem=1e-8)
    assert g["worst_mem"] == 0.0
    assert g["accept"]
