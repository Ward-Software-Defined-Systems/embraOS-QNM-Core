"""Increment 7 (§9.19): the authored alphabet — blend at the loader seam, the §6 battery.

The nine §9.19 bars were pre-registered in git (commit ``083ce11``) AND server-timestamped
(GitHub issue #3) BEFORE this file existed; the authored content was frozen one commit
earlier (``0540751``). Unit/math tests pin ``blend``, the Σ₀ coordinate maps, and the loader
on SYNTHETIC files; the recorded protocol lives in the ``item`` tests, which run the battery
on the real frozen file — the first execution is the recorded run.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from sandbox.alphabet import (
    ALPHABET_CHORONAL,
    ALPHABET_SHA256,
    SIGMA0_KEYS,
    _sym3,
    aA_to_sigma0,
    battery_readout,
    load_alphabet,
    run_battery,
    sigma0_to_aA,
)
from sandbox.lie_poisson import (
    blend,
    kick,
    make_default_alphabet,
    quad,
    run_word,
    run_words_batched,
    twist,
)


# --------------------------------------------------------------------------- #
# Unit / math / loader (synthetic files — dev-safe)
# --------------------------------------------------------------------------- #
def _write_alphabet(tmp_path, obj, name="alph"):
    path = tmp_path / f"{name}.alphabet.json"
    path.write_text(json.dumps(obj))
    return path


def _base(symbols, **extra):
    return {"schema": "embraos.alphabet/1", "substrate": "so(3)*",
            "symbols": symbols, **extra}


OK_ROW = {"name": "m", "sigma0": {"k1": 0.6, "c23": 0.4}, "amp": 1.0, "dur": 0.5}


def test_blend_special_cases():
    """blend is the general constructor: kick(a) = blend(a, 0), quad(A) = blend(0, A),
    twist(a) = blend(0, a·aᵀ) — grads AND h, on a random batch."""
    rng = np.random.default_rng(7)
    a = rng.standard_normal(3)
    A = rng.standard_normal((3, 3))
    L = rng.standard_normal((50, 3))
    z3 = np.zeros((3, 3))
    assert np.allclose(blend(a, z3).grad_h(L), kick(a).grad_h(L), atol=1e-12)
    assert np.allclose(blend(a, z3).h(L), kick(a).h(L), atol=1e-12)
    assert np.allclose(blend(np.zeros(3), A).grad_h(L), quad(A).grad_h(L), atol=1e-12)
    assert np.allclose(blend(np.zeros(3), A).h(L), quad(A).h(L), atol=1e-12)
    assert np.allclose(blend(np.zeros(3), np.outer(a, a)).h(L), twist(a).h(L), atol=1e-12)
    # amplitude multiplies H linearly (A3) — for a kick, blend(a, 0, amp=c) ≡ kick(c·a)
    assert np.allclose(blend(a, z3, amp=0.3).grad_h(L), kick(0.3 * a).grad_h(L), atol=1e-14)


def test_blend_matches_app_mapping_on_worked_row():
    """The Python↔TS seam, pinned on row C of the frozen file: sigma0 {k1: 0.406, k2: 0.469,
    c13: 0.162, c23: 0.187, d1: −0.744}, amp 0.6, evaluated at L = (0.6, −0.5, 0.4). The
    expected literals were derived BY HAND from app/src/core/lie.ts symMatrix/buildSymbol
    (a = (k1, k2, 0); A off-diag = c's; A diag = d1·D1, D1 = diag(7, −2, −5)/√78)."""
    c8 = np.zeros(8)
    for k, v in {"k1": 0.406, "k2": 0.469, "c13": 0.162, "c23": 0.187, "d1": -0.744}.items():
        c8[SIGMA0_KEYS.index(k)] = v
    a, A = sigma0_to_aA(c8)
    assert abs(np.trace(A)) < 1e-15  # the diagonal basis is traceless by construction
    assert np.allclose(np.diag(A), [-0.589689879383, 0.168482822681, 0.421207056702],
                       atol=1e-12)
    sym = blend(a, A, "C", amp=0.6)
    L = np.array([0.6, -0.5, 0.4])
    assert float(sym.h(L)) == pytest.approx(-0.024484356551, abs=1e-12)
    assert np.allclose(sym.grad_h(L),
                       [0.070191643422, 0.275735153196, 0.103309693608], atol=1e-12)


def test_blend_defensive_copy_and_lock():
    """An authored row cannot be mutated after load: blend captures defensive, write-locked
    copies — mutating the caller's arrays changes nothing."""
    a = np.array([1.0, 0.0, 0.0])
    A = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    sym = blend(a, A, "b")
    L = np.array([0.4, 0.5, -0.3])
    h_before = float(sym.h(L))
    g_before = sym.grad_h(L).copy()
    a[:] = 99.0
    A[:] = 99.0
    assert float(sym.h(L)) == h_before
    assert np.array_equal(sym.grad_h(L), g_before)


def test_sigma0_aa_roundtrip_and_residue():
    """The coordinate maps invert exactly on traceless content; a traced A splits off its
    isotropic (silent) part as the residue; the three A encodings agree."""
    rng = np.random.default_rng(11)
    for _ in range(5):
        c = rng.standard_normal(8)
        back, residue = aA_to_sigma0(*sigma0_to_aA(c))
        assert np.allclose(back, c, atol=1e-14)
        # The roundtrip re-derives tr(A) in float, so its residue is float-zero, not
        # bit-zero; the LOADER's sigma0 path never computes a trace — 0.0 exactly there.
        assert abs(residue) < 1e-15
    a = rng.standard_normal(3)
    A = rng.standard_normal((3, 3))
    A = 0.5 * (A + A.T) + 0.7 * np.eye(3)  # symmetric, deliberately traced
    c, residue = aA_to_sigma0(a, A)
    assert residue == pytest.approx(np.trace(A) / 3.0, abs=1e-14)
    _, A_eff = sigma0_to_aA(c)
    assert np.allclose(A_eff, A - residue * np.eye(3), atol=1e-14)  # the traceless part
    m5 = [0.3, -0.1, 0.2, 0.4, -0.5]  # [A11 A22 A12 A13 A23], A33 = -A11-A22
    m6 = [0.3, -0.1, -0.2, 0.2, 0.4, -0.5]
    m33 = [[0.3, 0.2, 0.4], [0.2, -0.1, -0.5], [0.4, -0.5, -0.2]]
    assert np.allclose(_sym3(m5, "x"), _sym3(m6, "x"), atol=1e-15)
    assert np.allclose(_sym3(m5, "x"), _sym3(m33, "x"), atol=1e-15)


def test_loader_rejects_malformed(tmp_path):
    """The fail-fast contract, case by case (the graph loader's convention: distinctive
    ValueError substrings, total refusal — no partial loads)."""
    load_alphabet(_write_alphabet(tmp_path, _base([OK_ROW]), "ok"))  # baseline: loads
    with pytest.raises(ValueError, match="top level must be"):
        load_alphabet(_write_alphabet(tmp_path, [1, 2], "t01"))
    with pytest.raises(ValueError, match="schema must be"):
        load_alphabet(_write_alphabet(tmp_path, {**_base([OK_ROW]), "schema": "v2"}, "t02"))
    with pytest.raises(ValueError, match="substrate must be"):
        load_alphabet(_write_alphabet(
            tmp_path, {**_base([OK_ROW]), "substrate": "g(G)*"}, "t03"))
    with pytest.raises(ValueError, match="basis must be the canonical"):
        load_alphabet(_write_alphabet(tmp_path, _base([OK_ROW], basis=["k2", "k1"]), "t04"))
    with pytest.raises(ValueError, match="unknown key"):
        load_alphabet(_write_alphabet(tmp_path, _base([OK_ROW], extra=1), "t05"))
    with pytest.raises(ValueError, match="missing or not a list"):
        load_alphabet(_write_alphabet(
            tmp_path, {"schema": "embraos.alphabet/1", "substrate": "so(3)*"}, "t06"))
    with pytest.raises(ValueError, match="is not an object"):
        load_alphabet(_write_alphabet(tmp_path, _base([3]), "t07"))
    with pytest.raises(ValueError, match="must carry only"):
        load_alphabet(_write_alphabet(
            tmp_path, _base([{"_comment": "x", "oops": 1}]), "t08"))
    with pytest.raises(ValueError, match="unknown key"):
        load_alphabet(_write_alphabet(
            tmp_path, _base([{**OK_ROW, "axis": [1, 0, 0]}]), "t09"))
    with pytest.raises(ValueError, match="single ASCII letter"):
        load_alphabet(_write_alphabet(
            tmp_path, _base([{**OK_ROW, "name": "mm"}]), "t10"))
    with pytest.raises(ValueError, match="duplicate name"):
        load_alphabet(_write_alphabet(tmp_path, _base([OK_ROW, OK_ROW]), "t11"))
    with pytest.raises(ValueError, match="exactly one encoding"):
        load_alphabet(_write_alphabet(
            tmp_path, _base([{**OK_ROW, "a": [1, 0, 0]}]), "t12"))
    with pytest.raises(ValueError, match="exactly one encoding"):
        load_alphabet(_write_alphabet(tmp_path, _base([{"name": "m"}]), "t13"))
    with pytest.raises(ValueError, match="unknown sigma0 key"):
        load_alphabet(_write_alphabet(
            tmp_path, _base([{"name": "m", "sigma0": {"k9": 1.0}}]), "t14"))
    with pytest.raises(ValueError, match="8 numbers"):
        load_alphabet(_write_alphabet(
            tmp_path, _base([{"name": "m", "sigma0": [1, 0, 0]}]), "t15"))
    with pytest.raises(ValueError, match="finite number"):
        load_alphabet(_write_alphabet(
            tmp_path, _base([{"name": "m", "sigma0": {"k1": "loud"}}]), "t16"))
    with pytest.raises(ValueError, match="3 finite numbers"):
        load_alphabet(_write_alphabet(
            tmp_path, _base([{"name": "m", "a": [1, 0]}]), "t17"))
    with pytest.raises(ValueError, match="5 numbers"):
        load_alphabet(_write_alphabet(
            tmp_path, _base([{"name": "m", "A": [1, 0, 0, 0]}]), "t18"))
    with pytest.raises(ValueError, match="amp must be"):
        load_alphabet(_write_alphabet(
            tmp_path, _base([{**OK_ROW, "amp": "loud"}]), "t19"))
    with pytest.raises(ValueError, match="positive finite"):
        load_alphabet(_write_alphabet(
            tmp_path, _base([{**OK_ROW, "dur": -0.5}]), "t20"))
    with pytest.raises(ValueError, match="pairs entries must be"):
        load_alphabet(_write_alphabet(tmp_path, _base([OK_ROW], pairs=[3]), "t21"))


def test_loader_rejects_silent_rows(tmp_path):
    """An exactly-silent row is a loader error (the graph loader's silent-coordinate
    precedent); FAINTNESS is a battery finding, never an error."""
    with pytest.raises(ValueError, match="exactly silent"):
        load_alphabet(_write_alphabet(tmp_path, _base([{**OK_ROW, "amp": 0.0}]), "s1"))
    with pytest.raises(ValueError, match="exactly silent"):
        load_alphabet(_write_alphabet(
            tmp_path, _base([{"name": "m", "sigma0": {}}]), "s2"))
    faint = {"name": "w", "sigma0": {"k1": 1.0}, "amp": 1e-6}
    assert load_alphabet(_write_alphabet(tmp_path, _base([faint]), "s3")).n == 1


def test_loader_accepts_both_encodings_equivalently(tmp_path):
    """§3 promises both encodings. A sigma0 row and its (a, A) twin load to identical
    coefficients and identical symbols; a traced A additionally records its silent residue
    while building the SAME (traceless-effective) flow and energy."""
    c8 = np.zeros(8)
    c8[SIGMA0_KEYS.index("k1")] = 0.6
    c8[SIGMA0_KEYS.index("c23")] = 0.4
    a, A = sigma0_to_aA(c8)
    row_s = {"name": "m", "sigma0": {"k1": 0.6, "c23": 0.4}, "amp": 0.8}
    row_a = {"name": "m", "a": [0.6, 0.0, 0.0],
             "A": [[A[0, 0], A[0, 1], A[0, 2]], [A[1, 0], A[1, 1], A[1, 2]],
                   [A[2, 0], A[2, 1], A[2, 2]]], "amp": 0.8}
    al_s = load_alphabet(_write_alphabet(tmp_path, _base([row_s]), "e1"))
    al_a = load_alphabet(_write_alphabet(tmp_path, _base([row_a]), "e2"))
    assert np.allclose(al_s.coeffs, al_a.coeffs, atol=1e-15)
    assert al_s.residues[0] == 0.0 and al_a.residues[0] == 0.0
    rng = np.random.default_rng(2)
    L = rng.standard_normal((20, 3))
    assert np.allclose(al_s.symbols["m"].h(L), al_a.symbols["m"].h(L), atol=1e-14)
    A_traced = np.asarray(row_a["A"]) + 0.9 * np.eye(3)
    row_t = {**row_a, "A": A_traced.tolist()}
    al_t = load_alphabet(_write_alphabet(tmp_path, _base([row_t]), "e3"))
    assert al_t.residues[0] == pytest.approx(0.9, abs=1e-12)  # the silent part, recorded
    assert np.allclose(al_t.coeffs, al_s.coeffs, atol=1e-14)  # effective content unchanged
    assert np.allclose(al_t.symbols["m"].h(L), al_s.symbols["m"].h(L), atol=1e-14)


def test_loader_pairs_and_return_distance(tmp_path):
    """Registered do/undo pairs parse and item 9 measures their ACTUAL return distance
    against the free twin — macroscopically nonzero, because opposites are not inverses
    (A2: H₀ keeps running through both events)."""
    rows = [{"name": "p", "sigma0": {"k1": 1.0}},
            {"name": "n", "sigma0": {"k1": -1.0}}]
    al = load_alphabet(_write_alphabet(
        tmp_path, _base(rows, pairs=[{"do": "p", "undo": "n"}]), "p1"))
    assert al.pairs == (("p", "n"),)
    r = battery_readout(al)
    (do, undo, dist), = r["pair_return"]
    assert (do, undo) == ("p", "n")
    assert dist > 1e-3  # semantic opposites, measured: NOT an exact undo
    assert r["pairs_note"] == ""
    with pytest.raises(ValueError, match="not an authored symbol"):
        load_alphabet(_write_alphabet(
            tmp_path, _base(rows, pairs=[{"do": "p", "undo": "z"}]), "p2"))


def test_batched_raises_on_authored_durations():
    """The A4 resolution, mechanical: the batched path REFUSES duration-carrying symbols
    (silent ignoring is impossible) while the recorded default-alphabet path is untouched."""
    e1 = np.array([1.0, 0.0, 0.0])
    durationed = blend(e1, np.zeros((3, 3)), "d", duration=0.25)
    L0 = np.array([[0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="pinned schedule only"):
        run_words_batched(np.zeros((1, 1), dtype=int), [durationed], L0)
    symbols = list(make_default_alphabet().values())  # duration-less: the guard is inert
    out = run_words_batched(np.zeros((1, 2), dtype=int), symbols, L0)
    assert out.shape[0] == 3 * 50 + 2 * 50 + 1  # the §9.16 shared schedule, unchanged


def test_run_word_duration_step_counts():
    """Every authored dwell is an exact step multiple at dt = 0.01 — n_ev = 25/50/100/150
    (pins the rounding so an int-truncation regression cannot hide)."""
    e1 = np.array([1.0, 0.0, 0.0])
    L0 = np.array([0.0, 0.0, 1.0])
    for dur, n_ev in ((0.25, 25), (0.5, 50), (1.0, 100), (1.5, 150)):
        sym = blend(e1, np.zeros((3, 3)), "d", duration=dur)
        traj = run_word([sym], L0)
        assert traj.shape[0] == 50 + n_ev + 50 + 1  # gap · event(dur) · gap


# --------------------------------------------------------------------------- #
# The frozen file (structure only — no dynamics)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def alph():
    return load_alphabet()


@pytest.fixture(scope="module")
def battery(alph):
    return run_battery(alph)


def test_alphabet_file_frozen_facts(alph):
    """The frozen content, re-derived at load: sha256 pin, 22 single-letter rows in authored
    order, the amp/dur tallies, slider-rounding norms — and the guard that makes the loader's
    divider skip safe (an entry is a real row or a PURE _comment, nothing else)."""
    raw_bytes = ALPHABET_CHORONAL.read_bytes()
    assert hashlib.sha256(raw_bytes).hexdigest() == ALPHABET_SHA256 == alph.sha256
    raw = json.loads(raw_bytes)
    for entry in raw["symbols"]:
        assert "name" in entry or set(entry) == {"_comment"}  # nothing else is ever skipped
    assert alph.n == len(raw["symbols"]) == 22  # no divider objects in the frozen file
    assert "".join(alph.names) == "ABCDEFGHIKLMNOPQRSTVWZ"
    assert int(np.sum(alph.amps == 1.0)) == 17  # the amp tally, as frozen
    assert sorted(alph.amps[alph.amps != 1.0].tolist()) == [0.1, 0.491, 0.491, 0.6, 0.981]
    assert sorted(alph.durs) == [0.25] * 5 + [0.5] * 9 + [1.0] * 7 + [1.5]
    norms = np.linalg.norm(alph.coeffs, axis=1)
    assert float(np.max(np.abs(norms - 1.0))) < 5.2e-4  # slider export, 3 dp — recorded
    assert alph.pairs == ()


def test_loader_deterministic_and_locked(alph):
    """Two independent loads are bit-identical; the parsed arrays come back write-locked."""
    again = load_alphabet()
    assert np.array_equal(alph.coeffs, again.coeffs)
    assert np.array_equal(alph.amps, again.amps)
    assert np.array_equal(alph.residues, again.residues)
    assert alph.names == again.names and alph.durs == again.durs
    with pytest.raises((ValueError, RuntimeError)):
        alph.coeffs[0, 0] = 9.0
    with pytest.raises((ValueError, RuntimeError)):
        alph.amps[0] = 9.0


# --------------------------------------------------------------------------- #
# The nine §9.19 battery items (the real frozen file; first execution = recorded)
# --------------------------------------------------------------------------- #
def test_item1_psi_sweep_and_sin2(battery):
    assert battery["psi_max_all"] < 1e-10  # ψ exact over EVERY battery trajectory
    assert battery["item1"]["sin2_psi_max"] < 1e-10  # smooth ∂H/∂t ≠ 0: same exactness
    assert battery["item1"]["median_h0_range"] > 0.1  # …while the law visibly moves


def test_item2_visibility_complete(battery):
    r = battery["item2"]
    assert len(r["median_dh0"]) == 22
    assert np.all(np.isfinite(r["median_dh0"])) and np.all(r["median_dh0"] > 0)
    assert set(r["faint"]) <= set(r["names"])  # flags are findings, recorded not asserted


def test_item3_pairwise_complete(battery):
    r = battery["item3"]
    assert r["n_pairs"] == 231
    e, z = r["end_median"], r["zeta_median"]
    assert np.all(np.isfinite(e)) and np.all(np.isfinite(z))
    assert np.array_equal(e, e.T) and np.array_equal(z, z.T)


def test_item4_order_sensitivity(battery):
    r = battery["item4"]
    assert r["median_end_sep"] > 0.01  # order reaches the state…
    assert r["median_dzeta"] > 0.01  # …and the carried memory


def test_item5_dagger_unchanged(battery):
    r = battery["item5"]
    assert r["psi_change_with"] > 0.01  # † (non-Hamiltonian) breaks ψ on cue…
    assert r["psi_change_without"] < 1e-10  # …the same word without † does not


def test_item6_gradient_certificate(battery):
    r = battery["item6"]
    assert r["max_err"] < 1e-8  # central FD is exact at degree ≤ 2; residual = float noise
    assert r["all_h_present"]  # A5: every authored symbol IS a Hamiltonian, with its h


def test_item7_bookkeeping_ceiling(battery):
    r = battery["item7"]
    for i, nm in enumerate(r["names"]):
        if nm in r["asserted"]:
            assert r["ratio"][i] < 0.1  # |Δ(H₀+H_σ)| ≪ the symbol's own event |ΔH₀|
        else:
            assert nm in r["recorded_only"]  # under the faint flag: recorded, not asserted


def test_item8_rank_kernel(battery):
    r = battery["item8"]
    assert r["flow_rank"] == 8  # the authored set spans the whole perturbation space
    assert r["base9_nullity"] == 1  # …whose sole silent direction is the Casimir:
    assert r["base9_null_overlap"] > 0.999  # kernel = (q₁₁+q₂₂+q₃₃)/√3 = quad(I)
    assert np.allclose(r["coeff_svs"],
                       [2.402, 2.213, 1.999, 1.632, 1.405, 1.108, 0.931, 0.778],
                       atol=1e-3)  # the §9.19 sizing values, re-derived at load


def test_item9_readout_complete(battery, alph):
    r = battery["item9"]
    raw = json.loads(ALPHABET_CHORONAL.read_text())
    expected = np.zeros((22, 8))
    for i, row in enumerate(raw["symbols"]):
        for k, v in row["sigma0"].items():
            expected[i, SIGMA0_KEYS.index(k)] = v
    assert np.array_equal(r["coeffs"], expected)  # the readout is the file, bit-equal
    assert np.all(r["residues"] == 0.0)  # every frozen row is sigma0-encoded: no residue
    assert r["min_intensity_name"] == "W"
    assert r["min_intensity"] == pytest.approx(0.100, abs=1e-3)
    assert r["pair_return"] == []
    assert r["pairs_note"] == "no pairs registered — no return distances to report"

def test_recorded_findings_pinned(battery):
    """The first-execution finding state of the deterministic battery — pinned at the record
    commit so regressions stay visible (the §9.16 n_tripped precedent). The headline finding
    INVERTS the static sizing: the faint rows are not W (authored at the amp floor, it clears
    the flag by 5%) but the pure ±d₁ triple — D1 = 2.038099·diag(1/I) − 1.245505·I exactly,
    so H_d₁ ∝ 2.0381·H₀ − 0.6228·ψ and {H₀, H_d₁} = 0: self-modulation is energy-silent by
    the bracket algebra, while the state still moves (time-dilated free flow — the triple
    stays state-distinguishable in item 3). The static span probe measures H_σ as a
    function; item 2 measures the bracket. Recorded, not fixed."""
    assert battery["item2"]["faint"] == ["L", "R", "S"]  # the ±d₁ triple — NOT W
    names = list(battery["item2"]["names"])
    med = battery["item2"]["median_dh0"]
    assert med[names.index("W")] == pytest.approx(1.053e-3, rel=1e-2)  # above the flag: 5%
    assert med[names.index("S")] < 1e-11  # theorem-level zero, at the integrator floor
    assert battery["item3"]["flags"] == []  # no dynamical near-duplicates anywhere
    assert battery["item3"]["closest_pair"] == ("L", "W")
    assert battery["item3"]["closest_end_median"] == pytest.approx(0.071, abs=5e-3)
    assert battery["item7"]["recorded_only"] == ["L", "R", "S"]  # the escape clause, earned
    worst_asserted = max(battery["item7"]["ratio"][i] for i, nm in enumerate(names)
                         if nm in battery["item7"]["asserted"])
    assert worst_asserted < 2e-4  # measured 1.85e-4 (K) — the §9.16 anchor scale
    assert battery["n_tripped_words"] == 2  # antipode certificate: recorded, never re-drawn
    assert battery["min_antipode_dist"] < 0.05  # genuine near-antipode passages
