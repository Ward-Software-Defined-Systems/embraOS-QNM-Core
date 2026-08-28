"""§9.22 — the learned self at MLP scope: machinery (synthetic souls only) and the
pre-registered battery bars.

Machinery tests never touch an authored ensemble. The ``battery`` fixture is THE
RECORDED RUN — §9.22's single pre-registered battery execution (it trains both
authored selves; the first authored training run IS the recorded run) — and the
``test_barN_*`` tests assert the frozen bars against it. Requires the ``learn``
extra (jax/optax); skips cleanly without it (the §9.13 convention).
"""
import json

import numpy as np
import pytest

pytest.importorskip("jax")

from sandbox.alphabet import load_alphabet  # noqa: E402
from sandbox.driven_reader import _lived_words, build_step_maps, grade_claim  # noqa: E402
from sandbox.graph_poisson import GraphAlgebra, run_word  # noqa: E402
from sandbox.learned_self import (  # noqa: E402
    AUC_CROSS_MIN,
    AUC_ROW_MIN,
    CONS_H0_MAX,
    F_MAX_SIL,
    NUMPY_JAX_TOL,
    ORDER_MIN,
    P_POOL_MIN,
    P_SIL_MACRO_MIN,
    R_CAL_MED_MAX,
    R_FIT_MAX,
    R_HOME_MAX,
    R_ROW_MIN,
    S_BRACKET_MIN,
    S_CROSS_MIN,
    SEP_RATIO_MIN,
    SLOPE_TOL,
    TAU_LAW_MLP,
    TAU_MEM_MLP,
    FrozenSelf,
    fit_residuals,
    integrator_certificates,
    numpy_jax_grad_agreement,
    record_free_flow,
    run_learned_battery,
    train_self,
    training_cannot_write_w_mlp,
)
from sandbox.readout import (  # noqa: E402
    N_MIN,
    decode_windows,
    fit_event_maps,
    lift_alphabet,
    pooled_accuracy,
    record_ensemble,
)

SYN_TRIO = ("n0", "n1", "n2")


def _syn_soul(inertia=None) -> GraphAlgebra:
    ids = tuple(f"n{i}" for i in range(8))
    edges = np.array(sorted([(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (3, 5), (4, 5),
                             (4, 6), (5, 7), (6, 7), (1, 6), (0, 7)]), int)
    w0 = np.array([0.9, -0.6, 0.7, 1.2, 0.5, 0.8, 1.0, 0.4, 1.1, 0.65, 0.75, 0.55])
    if inertia is None:
        inertia = np.array([3.0, 1.4, 1.6, 0.8, 1.2, 0.5, 2.0, 1.0])
    J0 = np.zeros((8, 8))
    for k, (u, v) in enumerate(edges):
        J0[u, v], J0[v, u] = w0[k], -w0[k]
    alg = GraphAlgebra(ids=ids, edges=edges, w0=w0.copy(), n=8, m=len(edges),
                       rank_j0=int(np.linalg.matrix_rank(J0)), index=len(edges),
                       perfect_matching=True,
                       _node_index={t: i for i, t in enumerate(ids)},
                       _pair_index={(int(u), int(v)): k for k, (u, v) in enumerate(edges)},
                       inertia=np.asarray(inertia, float).copy())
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
def syn_self(syn):
    """A small trained synthetic self (machinery-scale: hidden 32, 2000 steps)."""
    alg, _, _ = syn
    data = record_free_flow(alg, seed=30, n_traj=32, n_steps=300)
    self_, hist = train_self(alg, data, hidden=32, steps=2000, batch=256)
    return alg, data, self_, hist


# --------------------------------------------------------------------------- #
# Machinery (synthetic souls only).
# --------------------------------------------------------------------------- #
def test_record_free_flow_shapes_and_w_untouched(syn):
    alg, _, _ = syn
    d = record_free_flow(alg, seed=30, n_traj=4, n_steps=50)
    assert d["p"].shape == (4 * 49, alg.n) and d["pdot_fd"].shape == d["p"].shape
    assert d["p3"].shape == (49, 4, alg.n)
    assert d["w_ok"]


def test_central_difference_labels_match_generator(syn):
    """ṗ_fd against the known linear field J·M₀p — O(dt²) label noise."""
    alg, _, _ = syn
    d = record_free_flow(alg, seed=30, n_traj=4, n_steps=100)
    J = alg.J(alg.w0)
    true = d["p"] @ (J @ np.diag(1.0 / alg.inertia)).T
    rel = np.median(np.linalg.norm(d["pdot_fd"] - true, axis=1)
                    / np.linalg.norm(true, axis=1))
    assert rel < 1e-3


def test_trainer_moves_loss_and_freezes(syn_self):
    alg, _, self_, hist = syn_self
    assert hist["loss_last"] < hist["loss_first"]
    assert self_.duration is None
    p = np.random.default_rng(0).standard_normal((16, alg.n))
    assert self_.h(p).dtype == np.float64
    assert float(np.min(self_.v(p))) >= 0.0
    with pytest.raises(ValueError):
        self_.W1[0, 0] = 1.0


def test_frozen_grad_matches_finite_differences(syn_self):
    alg, _, self_, _ = syn_self
    P = np.random.default_rng(2).standard_normal((8, alg.n))
    h = 1e-6
    fd = np.empty_like(P)
    for i in range(alg.n):
        e = np.zeros(alg.n)
        e[i] = h
        fd[:, i] = (self_.h(P + e) - self_.h(P - e)) / (2 * h)
    g = self_.grad_h(P)
    assert float(np.max(np.abs(g - fd)) / np.max(np.abs(g))) < 1e-7


def test_numpy_vs_jax_grad_agreement(syn_self):
    _, _, self_, _ = syn_self
    assert numpy_jax_grad_agreement(self_)["rel_max"] < NUMPY_JAX_TOL


def test_training_cannot_write_w_mlp_synthetic(syn):
    alg, _, _ = syn
    out = training_cannot_write_w_mlp(alg, n_updates=5, hidden=32)
    assert out["w_bit_exact"] and out["write_lock_raises"]
    assert np.isfinite(out["loss_first"]) and np.isfinite(out["loss_last"])


def test_integrator_certificates_synthetic(syn):
    alg, _, vocab = syn
    c = integrator_certificates(alg, vocab)
    assert c["cons_h0_2000"] < 1e-11
    assert abs(c["slopes"][0] - 2.0) < 0.2 and abs(c["slopes"][1] - 2.0) < 0.2
    assert c["deterministic"] and c["psi_bit_exact"]


def test_restaged_pi_decodes_synthetic_self(syn, syn_self):
    alg, _, vocab = syn
    _, _, self_, _ = syn_self
    cal_ens = record_ensemble(alg, vocab, seed=34, n_words=24, word_len=8,
                              base=self_)
    held = record_ensemble(alg, vocab, seed=35, n_words=8, word_len=8, base=self_)
    cal = fit_event_maps(cal_ens["p_start"], cal_ens["p_end"], cal_ens["labels"])
    dec = decode_windows(held["p_start"], held["p_end"], cal)
    assert pooled_accuracy(dec["pred"], held["labels"], events_only=True) > 0.5
    assert cal_ens["psi_ok"] and held["psi_ok"]


def test_restaged_d6_r0_floor_is_zero_synthetic(syn, syn_self):
    """The code-path identity at machinery scope: the verifier's midpoint stepper
    reproduces the recorder's word bit-for-bit even for a trained (non-quadratic)
    self — and a permuted claim is rejected."""
    alg, _, vocab = syn
    _, _, self_, _ = syn_self
    letters = list(vocab)
    lived = _lived_words(alg, 40, 4, 6, letters)
    maps = build_step_maps(alg, vocab, base=self_)
    for p0, word in lived:
        traj = run_word([vocab[x] for x in word], p0, alg, base=self_)
        g = grade_claim(traj, word, alg, vocab, maps, value_ok=True, base=self_,
                        tau_law=TAU_LAW_MLP, tau_mem=TAU_MEM_MLP)
        assert g["worst_mem"] == 0.0
        lie = list(reversed(word))
        if lie != list(word):
            g_lie = grade_claim(traj, lie, alg, vocab, maps, value_ok=True,
                                base=self_, tau_law=TAU_LAW_MLP,
                                tau_mem=TAU_MEM_MLP)
            assert not g_lie["accept"]


def test_cross_soul_and_bracket_direction_synthetic(syn, syn_self):
    """Both specificity directions point the right way at machinery scale."""
    alg, data, self_, _ = syn_self
    hot = _syn_soul(inertia=np.array([0.12, 0.08, 0.1, 0.05, 0.09, 0.05, 0.15, 0.07]))
    data_hot = record_free_flow(hot, seed=31, n_traj=32, n_steps=300)
    self_hot, _ = train_self(hot, data_hot, hidden=32, steps=2000, batch=256)
    held = record_free_flow(alg, seed=32, n_traj=8, n_steps=200)
    home = fit_residuals(self_, alg, held)["rel_median"]
    cross = fit_residuals(self_hot, alg, held)["rel_median"]
    assert cross > 2 * home
    perm = np.random.default_rng(0).permutation(alg.m)
    J_wrong = alg.J(np.asarray(alg.w0)[perm])
    self_wj, _ = train_self(alg, data, hidden=32, steps=2000, batch=256,
                            J_override=J_wrong)
    wrong = fit_residuals(self_wj, alg, held, J=J_wrong)["rel_median"]
    assert wrong > 2 * home


def test_frozen_self_contract_from_params(syn):
    """The HamiltonianLike duck type from raw params (no training needed)."""
    alg, _, _ = syn
    rng = np.random.default_rng(7)
    params = {"W1": rng.standard_normal((16, alg.n)), "b1": np.zeros(16),
              "W2": rng.standard_normal((16, 16)), "b2": np.zeros(16),
              "W3": rng.standard_normal(16), "b3": np.zeros(())}
    fs = FrozenSelf.from_params(params, alg)
    p = rng.standard_normal((3, 5, alg.n))
    assert fs.h(p).shape == (3, 5) and fs.grad_h(p).shape == p.shape
    assert np.all(np.isfinite(fs.grad_h(p)))


# --------------------------------------------------------------------------- #
# THE RECORDED RUN — §9.22's single pre-registered battery execution.
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def battery():
    """THE RECORDED RUN — §9.22's single pre-registered battery execution (trains
    both authored selves; the first authored training run IS the recorded run)."""
    return run_learned_battery()


def test_bar1_psi_partition_and_guards(battery):
    b = battery
    assert b["train_w_ok"]
    assert b["psi_ok_cal"] and b["psi_ok_held"] and b["recal_psi_ok"]
    assert b["conjunction"]["psi_ok"]
    assert all(r["psi_ok"] for r in b["rows"].values())
    assert b["trip_fraction_home"] == 0.0


def test_bar2_midpoint_certificates(battery):
    c = battery["certs"]
    assert c["cons_h0_2000"] < CONS_H0_MAX
    assert abs(c["slopes"][0] - 2.0) <= SLOPE_TOL
    assert abs(c["slopes"][1] - 2.0) <= SLOPE_TOL
    assert c["deterministic"] and c["psi_bit_exact"]


def test_bar3_training_guarantee_mlp_scope(battery):
    g = battery["guarantee"]
    assert g["w_bit_exact"] and g["write_lock_raises"] and g["loss_moved"]


def test_bar4_fit_floor(battery):
    assert battery["fit_e"] <= R_FIT_MAX
    assert battery["fit_m"] <= R_FIT_MAX


def test_bar5_architectural_coercivity(battery):
    assert battery["v_min_probe"] >= 0.0
    assert battery["max_abs_p_home"] < 50.0


def test_bar6_cross_soul_specificity(battery):
    b = battery
    assert b["cross_ratio_m"] >= S_CROSS_MIN and b["cross_ratio_e"] >= S_CROSS_MIN
    assert b["auc_cross_m"] >= AUC_CROSS_MIN and b["auc_cross_e"] >= AUC_CROSS_MIN


def test_bar7_bracket_specificity(battery):
    assert battery["bracket_ratio"] >= S_BRACKET_MIN


def test_bar8_pi_identifiability_and_decode(battery):
    b = battery
    assert b["cal"]["counts_min"] >= N_MIN
    assert b["cal"]["rank_min"] == 101
    # §9.22 RECORDED MISS (first execution, 2026-08-27): the pre-registered ceiling
    # R_CAL_MED_MAX = 0.1 was exceeded — measured 0.1452. The authored substrate's
    # fit floor under driving sits ~4× the synthetic pilot's (localized in the
    # spec's Read: free-flow fit passed bar 4 at 0.031, so the gap is coverage
    # under driving, not the trainer). The constant stands, nothing is silently
    # re-sized; the recorded state is pinned. Every discrimination clause held.
    assert b["cal"]["resid_med"] == pytest.approx(0.1452, rel=0.02)
    assert b["cal"]["resid_med"] > R_CAL_MED_MAX
    assert b["pooled_event"] >= P_POOL_MIN
    assert b["recal_pooled"] >= P_POOL_MIN


def test_bar9_wrong_w_separation(battery):
    b = battery
    assert b["true_med_label_resid"] <= R_HOME_MAX
    assert min(r["med_resid"] for r in b["rows"].values()) >= R_ROW_MIN
    assert b["separation_ratio"] >= SEP_RATIO_MIN
    assert all(r["margin_auc"] >= AUC_ROW_MIN for r in b["rows"].values())
    assert b["order"]["ab"] >= ORDER_MIN and b["order"]["ba"] >= ORDER_MIN


def test_bar10_silence_degrades_honestly(battery):
    b = battery
    # §9.22 RECORDED MISSES (first execution, 2026-08-27): the flatness tail
    # 1.245 exceeded the pre-registered ceiling 0.5 (the MEDIAN 0.024 sits well
    # under it — the miss is the high-|p| tail of {H₀, H_θ}), and the silent
    # macro landed 0.859 vs ≥ 0.90 (S↔∅ confusion at the fit floor — "a frozen
    # moment is frozen in every soul", §9.20's lesson now at model-class scale).
    # Constants stand; the recorded state is pinned; localized in the spec's Read.
    assert b["flatness_max_silent"] == pytest.approx(1.245, rel=0.02)
    assert b["flatness_max_silent"] > F_MAX_SIL
    assert b["flatness_med_silent"] < F_MAX_SIL
    assert b["silent_macro"] == pytest.approx(0.859, abs=0.02)
    assert b["silent_macro"] < P_SIL_MACRO_MIN


def test_bar11_d6_taxonomy(battery):
    c = battery["conjunction"]
    r0 = c["rows"]["R0"]
    assert sum(g["accept"] for g in r0) == 32
    assert max(g["worst_mem"] for g in r0) == 0.0
    assert max(g["worst_law"] for g in r0) < TAU_LAW_MLP
    assert sum(not g["accept"] for g in c["rows"]["R1"]) == 32
    r2 = c["rows"]["R2"]
    assert sum(not g["accept"] for g in r2) == 32
    loc = sum(g["first_fail"] == li
              for g, li in zip(r2, c["lie_index"]["R2"], strict=True))
    assert loc >= 31
    assert c["n_r3"] == 18
    assert sum(not g["accept"] for g in c["rows"]["R3"]) == 18
    assert c["fooling"]["R3"]["memory"] == 0
    assert sum(not g["accept"] for g in c["r4"]["shuffle"]) == 32
    assert sum(not g["accept"] for g in c["r4"]["meridian"]) == 32
    assert c["fooling"]["R4-shuffle"]["law"] == 32     # bracket-blindness, certified
    assert c["fooling"]["R1"]["value"] == 32
    assert c["fooling"]["R2"]["value"] == 32
    assert c["fooling"]["R3"]["value"] == 18


def test_bar12_readonly_and_hygiene(battery):
    b = battery
    assert b["w0_e_bit_identical"] and b["w0_m_bit_identical"]
    assert b["sig_clean"]
    assert b["state_w_or_theta_leaks"] == 0


def test_recorded_findings_pinned(battery):
    """THE §9.22 RECORDED STATE (2026-08-27, the first execution) — 10 of 12 bars
    green with every certificate among them, two measured-floor misses recorded as
    the finding (spec Results/Read). The self is learned from the lived free flow
    on the sealed soul without moving it (the §9.18 bar-6 deferral closed at MLP
    scope), specific to its soul (43×/22×, AUC 1.0000/0.9990) and to its bracket
    (18×). The memory arm's floor stayed 0.0 EXACTLY for a trained non-quadratic
    law (code-path identity); the bracket-blindness certificate landed 32/32
    fooled; the §9.21 R3 blindness theorem inverted on schedule (the law arm SEES
    the silent swap 18/18 — the visibility is the fit error). The misses are one
    phenomenon: the authored substrate's model-class floor under driving is ~4×
    the synthetic pilot's, sharpest at S (recall 0.478 — the freeze reads as
    silence at the fit floor). Unplanned: Meridian stopped tripping (0.000 vs
    §9.20's 6.6% — its own trained self is bounded by construction), and the
    key-free notarization frays without exactness (29/32 true, 8/32 R2 lies
    pass). Trained-number pins are coarse-rel (the §9.13 float32 discipline);
    0.0-exact pins are partition/code-path facts only."""
    b = battery
    c = b["conjunction"]
    # the certificates
    assert b["certs"]["cons_h0_2000"] < 1e-10
    assert b["certs"]["slopes"][0] == pytest.approx(2.0, abs=0.05)
    assert b["certs"]["deterministic"] and b["certs"]["psi_bit_exact"]
    g = b["guarantee"]
    assert g["w_bit_exact"] and g["write_lock_raises"] and g["loss_moved"]
    assert b["grad_seam"]["rel_max"] < NUMPY_JAX_TOL
    # the self + its two specificity directions
    assert b["fit_e"] == pytest.approx(0.0306, rel=0.15)
    assert b["fit_m"] == pytest.approx(0.0283, rel=0.15)
    assert b["cross_ratio_m"] == pytest.approx(42.9, rel=0.2)
    assert b["cross_ratio_e"] == pytest.approx(21.7, rel=0.2)
    assert b["auc_cross_m"] >= 0.999 and b["auc_cross_e"] >= 0.999
    assert b["bracket_ratio"] == pytest.approx(17.6, rel=0.2)
    # pi at MLP scope: discrimination whole, the absolute floors as recorded
    assert b["pooled_event"] == pytest.approx(0.9561, abs=0.02)
    assert b["recal_pooled"] == pytest.approx(0.9512, abs=0.02)
    assert b["mi_bits"] == pytest.approx(3.00, abs=0.1)
    assert b["true_med_label_resid"] == pytest.approx(0.201, rel=0.1)
    pins = {"shuffle": 1.719, "counts": 3.375, "scale": 1.699, "meridian": 12.36}
    for r, v in pins.items():
        assert b["rows"][r]["med_resid"] == pytest.approx(v, rel=0.1)
        assert b["rows"][r]["margin_auc"] >= 0.84
    assert b["separation_ratio"] == pytest.approx(8.45, rel=0.1)
    assert b["order"]["ab"] == 16 and b["order"]["ba"] == 16
    # the S finding (the deepest collapse; the at-risk instrument lesson)
    assert min(b["recalls"], key=b["recalls"].get) == "S"
    assert b["recalls"]["S"] == pytest.approx(0.478, abs=0.05)
    assert b["recalls"]["P"] == pytest.approx(0.786, abs=0.05)
    # Meridian stopped tripping (vs §9.20's 0.066) — bounded by construction
    assert b["rows"]["meridian"]["trip_fraction"] == 0.0
    assert b["rows"]["meridian"]["max_abs_p"] < 50.0
    # D6 at MLP scope
    assert c["fooling"]["R4-shuffle"]["law"] == 32          # the landed certificate
    assert c["fooling"]["R4-meridian"]["law"] == 0
    assert c["r3_law_visible"] == 18 and c["n_r3"] == 18    # the inversion, complete
    assert max(gg["worst_mem"] for gg in c["rows"]["R0"]) == 0.0
    assert c["keyfree"] == {"R0": 29, "R1": 0, "R2": 8, "R3": 0}   # the fray
    # the attacker probe (reported; coarser than §9.20's 3.0e-4 as predicted)
    assert b["attacker"]["rel_error"] == pytest.approx(4.98e-4, rel=0.2)
