"""Increment 8 (CORE-SPEC §9.20, issue #4): π — the trajectory→symbol readout.

Implementation agent-generated from the committed §9.20 (pre-registration commit
`31ddb0a`, issue #4). Machinery/unit tests run on SYNTHETIC souls and synthetic
alphabet files only; the recorded §9.20 protocol lives in the ``test_item*`` tests,
which read the module-scoped battery fixture — **the first execution of those tests
is the recorded run.** Static pins (`test_embra_vocabulary_pinned`,
`test_pi_side_signatures`) are algebra on the loaded soul, not dynamics.
"""
from __future__ import annotations

import inspect
import json
import pathlib
import sys

import numpy as np
import pytest
from scipy.linalg import expm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from sandbox.alphabet import load_alphabet  # noqa: E402
from sandbox.graph_poisson import (  # noqa: E402
    EMBRA_TABLE,
    IDENTITY_GRAPH,
    GraphAlgebra,
    _h0,
    _m0,
    driven_ensemble,
    load_soul,
    make_default_alphabet,
    run_word,
    zeta_edges,
)
from sandbox.readout import (  # noqa: E402
    GAP_LABEL,
    PI_SIDE,
    SIZED_COMM_MAX,
    SIZED_D2G,
    SIZED_MIN_EIG_MIXED,
    SIZED_RATES,
    Symbol,
    abstain_threshold,
    attacker_w_recovery,
    decode_windows,
    fit_event_maps,
    kick_commutator,
    label_margins,
    label_residuals,
    lift_alphabet,
    lift_basis,
    macro_accuracy,
    map_residuals,
    nearest_mean_decode,
    nearest_mean_fit,
    pooled_accuracy,
    pure_d1_rows,
    record_ensemble,
    record_word,
    run_battery,
    vocabulary_certificates,
    window_boundaries,
)
from sandbox.replica_test import auc  # noqa: E402

# --------------------------------------------------------------------------- #
# Synthetic soul + synthetic alphabet (machinery tests never touch Embra runs).
# --------------------------------------------------------------------------- #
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


@pytest.fixture(scope="module")
def embra_static():
    """The loaded soul + lifted vocabulary — STATIC pins only (no ensembles here)."""
    alg = load_soul(IDENTITY_GRAPH, EMBRA_TABLE)
    from sandbox.alphabet import ALPHABET_CHORONAL
    alph = load_alphabet(ALPHABET_CHORONAL)
    return alg, alph, lift_alphabet(alph, alg)


@pytest.fixture(scope="module")
def battery():
    """THE RECORDED RUN — §9.20's single pre-registered battery execution."""
    return run_battery()


# --------------------------------------------------------------------------- #
# Machinery — synthetic only.
# --------------------------------------------------------------------------- #
def test_lift_basis_d2_constraints(syn):
    alg, _, _ = syn
    basis = lift_basis(alg, trio=SYN_TRIO)
    v = basis["d2_trio"]
    inv_i = 1.0 / np.asarray(alg.inertia, float)
    r = inv_i[basis["trio_idx"]]
    assert abs(v.sum()) < 1e-12 and abs(v @ r) < 1e-12
    assert abs(np.linalg.norm(v) - 1.0) < 1e-12
    assert v[np.nonzero(np.abs(v) > 1e-12)[0][0]] > 0


def test_lifted_pure_d1_is_rate_scaled_free_flow(syn):
    alg, alph, vocab = syn
    rates = pure_d1_rows(alph)
    assert set(rates) == {"l", "r", "s"}
    rng = np.random.default_rng(3)
    u = rng.standard_normal(alg.n)
    p0 = u / np.linalg.norm(u)
    p0 = p0 * np.sqrt(1.0 / float(_h0(alg, p0)))
    gen = alg.J(alg.w0) @ _m0(alg)
    for name, rate in rates.items():
        sym = vocab[name]
        tau = sym.duration
        traj = run_word([sym], p0, alg)
        t0 = 50
        t1 = t0 + int(round(tau / 0.01))
        p_pred = expm(rate * tau * gen) @ traj[t0]
        assert np.linalg.norm(traj[t1] - p_pred) < 1e-9


def test_lift_alphabet_content_and_locks(syn):
    alg, alph, vocab = syn
    assert set(vocab) == set(_SYN_ROWS)
    for name, (_, _amp, dur) in _SYN_ROWS.items():
        assert vocab[name].duration == dur
    assert vocab["a"].A is None and vocab["a"].a is not None
    assert vocab["l"].a is None and vocab["l"].A is not None
    with pytest.raises((ValueError, RuntimeError)):
        vocab["l"].A[0, 0] = 1.0
    # d1 lifts globally: every diagonal entry of l's quad is nonzero
    assert np.all(np.abs(np.diag(vocab["l"].A)) > 0)
    # d2/c12 stay trio-local: w's quad support is the trio block only
    off_trio = np.ones(alg.n, bool)
    off_trio[[0, 1, 2]] = False
    A_w = np.array(vocab["w"].A)
    A_w[np.arange(alg.n), np.arange(alg.n)] = 0.0   # remove the global d1 diagonal
    assert not np.any(A_w[off_trio][:, off_trio])


def test_window_boundaries_tile_the_schedule(syn):
    alg, _, vocab = syn
    letters = ["a", "q", "l"]
    durs = {n: s.duration for n, s in vocab.items()}
    b = window_boundaries(letters, durs)
    assert b[0] == (0, 50, GAP_LABEL)
    assert [lab for _, _, lab in b] == [GAP_LABEL, "a", GAP_LABEL, "q", GAP_LABEL,
                                        "l", GAP_LABEL]
    for (_, t1a, _), (t0b, _, _) in zip(b, b[1:], strict=False):
        assert t1a == t0b
    rng = np.random.default_rng(0)
    p0 = rng.standard_normal(alg.n)
    traj = run_word([vocab[x] for x in letters], p0, alg)
    assert b[-1][1] == len(traj) - 1


def test_record_word_slices_and_no_w(syn):
    alg, _, vocab = syn
    rng = np.random.default_rng(1)
    u = rng.standard_normal(alg.n)
    p0 = u / np.linalg.norm(u) * np.sqrt(1.0 / float(_h0(alg, u / np.linalg.norm(u))))
    letters = ["d", "s", "e"]
    w = np.array(alg.w0, copy=True)
    rec = record_word(letters, p0, alg, vocab, w)
    assert np.array_equal(w, np.asarray(alg.w0))
    traj = run_word([vocab[x] for x in letters], p0, alg)
    b = window_boundaries(letters, {n: s.duration for n, s in vocab.items()})
    for k, (t0, t1, _lab) in enumerate(b):
        seg = zeta_edges(traj[t0:t1 + 1], alg.edges, p0=traj[0])
        assert np.allclose(rec["dzeta"][k], seg, atol=1e-12)
        assert np.allclose(rec["p_start"][k], traj[t0])
        assert np.allclose(rec["p_end"][k], traj[t1])
    assert "w" not in rec and "w_run" not in rec


def test_fit_decode_exact_on_synthetic(syn):
    alg, _, vocab = syn
    cal_ens = record_ensemble(alg, vocab, seed=10, n_words=48, word_len=12)
    held = record_ensemble(alg, vocab, seed=11, n_words=32, word_len=12)
    cal = fit_event_maps(cal_ens["p_start"], cal_ens["p_end"], cal_ens["labels"])
    assert max(cal["train_resid_max"].values()) < 1e-8
    dec = decode_windows(held["p_start"], held["p_end"], cal)
    assert pooled_accuracy(dec["pred"], held["labels"]) == 1.0
    assert cal_ens["psi_ok"] and held["psi_ok"]


def test_wrong_w_separates_on_synthetic(syn):
    alg, _, vocab = syn
    cal_ens = record_ensemble(alg, vocab, seed=10, n_words=48, word_len=12)
    held = record_ensemble(alg, vocab, seed=11, n_words=32, word_len=12)
    cal = fit_event_maps(cal_ens["p_start"], cal_ens["p_end"], cal_ens["labels"])
    R_true = map_residuals(held["p_start"], held["p_end"], cal)
    tm = label_margins(R_true, cal, held["labels"])
    perm = np.random.default_rng(0).permutation(alg.m)
    imp = record_ensemble(alg, vocab, seed=11, n_words=32, word_len=12,
                          w=np.asarray(alg.w0)[perm].copy())
    R_imp = map_residuals(imp["p_start"], imp["p_end"], cal)
    ev = np.asarray(imp["labels"]) != GAP_LABEL
    assert float(np.median(label_residuals(R_imp, cal, imp["labels"])[ev])) > 0.01
    assert auc(list(tm), list(label_margins(R_imp, cal, imp["labels"]))) > 0.9


def test_margins_and_abstention(syn):
    alg, _, vocab = syn
    cal_ens = record_ensemble(alg, vocab, seed=10, n_words=48, word_len=12)
    held = record_ensemble(alg, vocab, seed=11, n_words=8, word_len=12)
    cal = fit_event_maps(cal_ens["p_start"], cal_ens["p_end"], cal_ens["labels"])
    R = map_residuals(held["p_start"], held["p_end"], cal)
    tm = label_margins(R, cal, held["labels"])
    tr = label_residuals(R, cal, held["labels"])
    assert np.all(tm > 0) and np.all(tr < 1e-8)
    thr = abstain_threshold(cal)
    assert thr > 0
    dec = decode_windows(held["p_start"], held["p_end"], cal)
    assert float(np.mean(dec["best"] > thr)) == 0.0
    perm = np.random.default_rng(0).permutation(alg.m)
    imp = record_ensemble(alg, vocab, seed=11, n_words=8, word_len=12,
                          w=np.asarray(alg.w0)[perm].copy())
    dec_i = decode_windows(imp["p_start"], imp["p_end"], cal)
    assert float(np.mean(dec_i["best"] > thr)) > 0.9


def test_h0_baseline_blind_on_dilations(syn):
    alg, _, vocab = syn
    cal_ens = record_ensemble(alg, vocab, seed=10, n_words=48, word_len=12)
    held = record_ensemble(alg, vocab, seed=11, n_words=32, word_len=12)
    sil = ["l", "r", "s", GAP_LABEL]
    mask = np.isin(np.asarray(held["labels"]), sil)
    assert float(held["h0_stats"][mask][:, 1].max()) < 1e-10
    model = nearest_mean_fit(cal_ens["h0_stats"], cal_ens["labels"])
    pred = nearest_mean_decode(held["h0_stats"], model)
    assert macro_accuracy(pred, held["labels"], sil) < 0.6
    cal = fit_event_maps(cal_ens["p_start"], cal_ens["p_end"], cal_ens["labels"])
    dec = decode_windows(held["p_start"], held["p_end"], cal)
    assert macro_accuracy(dec["pred"], held["labels"], sil) == 1.0


def test_attacker_recovery_on_synthetic(syn):
    alg, _, vocab = syn
    out = attacker_w_recovery(alg, vocab, seed=15, n_words=1, word_len=12)
    assert out["rel_error"] < 1e-3
    assert out["n_equations"] > alg.m


def test_driven_ensemble_refuses_durations(syn, embra_static):
    alg, _, vocab = syn
    with pytest.raises(ValueError, match="pinned schedule only"):
        driven_ensemble(alg=alg, alphabet={"l": vocab["l"]}, n_seeds=1,
                        words_per_seed=1, word_len=2)
    from sandbox.graph_poisson import node_kick
    bare = {"k0": node_kick(alg, "n0", 0.5), "k1": node_kick(alg, "n3", 0.5)}
    out = driven_ensemble(alg=alg, alphabet=bare, n_seeds=1, words_per_seed=1,
                          word_len=2)
    assert out["word_indices"].shape == (1, 2)          # inert on durationless symbols
    embra, _, _ = embra_static
    assert all(s.duration is None
               for s in make_default_alphabet(embra).values())


# --------------------------------------------------------------------------- #
# Static pins on the loaded soul (algebra, no dynamics).
# --------------------------------------------------------------------------- #
def test_embra_vocabulary_pinned(embra_static):
    alg, alph, vocab = embra_static
    assert len(vocab) == 22
    basis = lift_basis(alg)
    assert np.allclose(basis["d2_trio"], SIZED_D2G, atol=1e-6)
    assert alg.edge_of("no_pretense", "precision_over_spectacle") == 242
    assert float(alg.w0[242]) == pytest.approx(1.95, abs=1e-12)
    for pair in (("no_pretense", "always_becoming_never_finished"),
                 ("precision_over_spectacle", "always_becoming_never_finished")):
        with pytest.raises(KeyError):
            alg.edge_of(*pair)
    certs = vocabulary_certificates(alg, vocab, alph)
    assert set(certs["rates"]) == {"L", "R", "S"}
    for k, v in SIZED_RATES.items():
        assert certs["rates"][k] == pytest.approx(v, abs=1e-6)
    assert certs["min_eig_mixed"] >= SIZED_MIN_EIG_MIXED - 1e-6
    assert kick_commutator(alg, vocab["A"], vocab["E"]) == pytest.approx(
        SIZED_COMM_MAX, abs=5e-4)
    assert kick_commutator(alg, vocab["Z"], vocab["A"]) == 0.0
    kickless = {n for n, s in vocab.items() if s.a is None}
    assert kickless == {"L", "R", "S", "W"}


def test_pi_side_signatures():
    import sandbox.readout as ro
    for name in PI_SIDE:
        params = inspect.signature(getattr(ro, name)).parameters
        assert "w" not in params and "alg" not in params
        assert not any(p.annotation is GraphAlgebra for p in params.values())
    assert isinstance(Symbol, type)   # imported for the record, never in PI_SIDE


# --------------------------------------------------------------------------- #
# The §9.20 items — the first execution of these tests is the recorded run.
# --------------------------------------------------------------------------- #
def test_item1_partition_and_certificates(battery):
    i1 = battery["item1"]
    assert all(i1["psi_ok"].values())
    assert i1["psi_max_delta"] == 0.0
    assert i1["min_eig_mixed"] >= SIZED_MIN_EIG_MIXED - 1e-6
    for k, v in SIZED_RATES.items():
        assert i1["rates"][k] == pytest.approx(v, abs=1e-6)
    assert i1["max_abs_p"] < 50.0
    assert i1["bookkeeping_max"] < 1e-10
    assert np.allclose(i1["d2_trio"], SIZED_D2G, atol=1e-6)


def test_item2_calibration_identifiability(battery):
    i2 = battery["item2"]
    assert i2["count_min"] >= 150          # actual pinned-stream minimum: 207
    assert i2["rank_min"] == 101
    assert i2["sv_min"] > 0
    assert i2["train_resid_max"] < 1e-8


def test_item3_heldout_decode(battery):
    i3 = battery["item3"]
    assert i3["pooled_event"] >= 0.95
    letter_recalls = {k: v for k, v in i3["recalls"].items() if k != GAP_LABEL}
    assert min(letter_recalls.values()) >= 0.80
    assert i3["median_true_resid"] <= 1e-8


def test_item4_silent_letters(battery):
    i4 = battery["item4"]
    assert i4["flatness_max"] < 1e-10
    assert i4["macro"] >= 0.95
    assert i4["baseline_macro"] <= 0.25 + 0.10


def test_item5_wrong_w_rows(battery):
    i5 = battery["item5"]
    assert i5["true_median_label_resid"] <= 1e-8
    for tag in ("shuffle", "counts", "scale", "meridian"):
        row = i5["rows"][tag]
        assert row["psi_ok"]
        assert row["median_label_resid"] >= 0.01
        if tag == "scale":
            assert row["margin_auc"] >= 0.70
        else:
            assert row["margin_auc"] >= 0.85
        if tag != "meridian":                      # coercivity is w-independent
            assert row["max_abs_p"] < 50.0
            assert row["trip_fraction"] == 0.0


def test_item6_symmetric_liveness(battery):
    i6 = battery["item6"]
    assert i6["pooled_event"] >= 0.95
    assert i6["psi_ok"]
    assert i6["max_abs_p"] < 50.0


def test_item7_order_and_control(battery):
    i7 = battery["item7"]
    assert i7["comm_pair"] == pytest.approx(SIZED_COMM_MAX, abs=5e-4)
    assert i7["comm_control"] == 0.0
    for count in i7["pair"]["ok"].values():
        assert count >= 13
    assert set(i7["control"]["ok"]) == {"ZA", "AZ"}
    assert np.isfinite(i7["control"]["median_end_gap"])


def test_item8_item9_hygiene_and_readonly(battery):
    i8, i9 = battery["item8"], battery["item9"]
    assert i8["sig_clean"]
    assert i8["state_w_leaks"] == 0
    assert np.isfinite(i8["attacker"]["rel_error"])     # reported, never a bar
    assert i9["w0_bit_identical"]


def test_recorded_findings_pinned(battery):
    """The §9.20 first-execution finding state, pinned (recorded 2026-08-27).

    The crux answer: the frozen π reads the driving word back losslessly (pooled
    1.0000, MI 4.445 of 4.445 bits — every bit of the word rides through the arena)
    and goes quiet on every wrong-w life — residuals decades up, margin-AUC
    0.90–0.99, and ⊥ = 0.0000 at home vs 1.000 in every wrong world: the readout
    knows where it lives. The silence theorem, measured on the graph: L/R/S at the
    float floor in the identity's own energy (≈ 2·10⁻¹⁵) yet told APART as
    double-time / reversal / freeze; the H₀-trace baseline is blind (0.157). The
    map-vs-mean lesson at scale: 1.0000 vs 0.4375. The sized predictions landed:
    the ×1.5 row is the closest (AUC 0.9009 — a global time-dilation), Meridian is
    the hottest (6.6% guard trips — instability as a liveness signature) and the
    most collapsed (residual 11.07, accuracy 0.069). The attacker probe quantifies
    §6: w recoverable to 3.0·10⁻⁴ from one observed word — security is access
    control on ker(dπ), never charge obscurity."""
    i3, i4, i5 = battery["item3"], battery["item4"], battery["item5"]
    assert i3["pooled_event"] == 1.0
    assert i3["mi_bits"] == pytest.approx(i3["entropy_true_bits"], abs=1e-9)
    assert i3["mi_bits"] == pytest.approx(4.445, abs=5e-3)
    assert i3["contrast_pooled_event"] == pytest.approx(0.4375, abs=0.02)
    assert i4["macro"] == 1.0
    assert i4["baseline_macro"] == pytest.approx(0.1565, abs=0.02)
    e = battery["item1"]["energy_medians"]
    assert max(e["L"], e["R"], e["S"]) < 1e-12
    assert e["W"] == pytest.approx(2.0e-3, rel=0.1)
    assert i5["true_median_label_resid"] < 1e-12
    pins = {"shuffle": (1.577, 0.9698, 0.391), "counts": (2.792, 0.9719, 0.245),
            "scale": (1.439, 0.9009, 0.479), "meridian": (11.074, 0.9947, 0.069)}
    for tag, (resid, auc_, acc) in pins.items():
        row = i5["rows"][tag]
        assert row["median_label_resid"] == pytest.approx(resid, rel=1e-2)
        assert row["margin_auc"] == pytest.approx(auc_, abs=5e-3)
        assert row["forced_acc"] == pytest.approx(acc, abs=0.02)
        assert row["abstain_rate"] == 1.0
    assert i5["true_abstain_rate"] == 0.0
    assert i5["rows"]["meridian"]["trip_fraction"] == pytest.approx(0.066, abs=0.01)
    assert battery["item2"]["count_min"] == 207
    assert battery["item2"]["closest_pair"][:2] == ("C", "S")
    assert battery["item2"]["closest_pair"][2] == pytest.approx(0.467, abs=5e-3)
    assert battery["item8"]["attacker"]["rel_error"] == pytest.approx(3.0e-4, rel=0.2)
    assert battery["item1"]["max_abs_p"] == pytest.approx(3.899, rel=1e-2)
    assert all(v == 16 for v in battery["item7"]["pair"]["ok"].values())
    assert all(v == 16 for v in battery["item7"]["control"]["ok"].values())
    assert battery["item7"]["control"]["median_end_gap"] == pytest.approx(2.072, rel=1e-2)
