"""Increment 9 (CORE-SPEC §9.21, issue #5): D6 — the driven-law reader.

Implementation agent-generated from the committed §9.21 (pre-registration commit
`7603cb4`, issue #5). Machinery/unit tests run on a SYNTHETIC soul + synthetic
alphabet only; the recorded §9.21 protocol lives in the ``test_bar*`` tests, which
read the module-scoped conjunction fixture — **the first execution of those tests is
the recorded run.**
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from sandbox.alphabet import load_alphabet  # noqa: E402
from sandbox.driven_reader import (  # noqa: E402
    N_CLAIMS,
    REJECT_FLOOR,
    TAU_LAW,
    TAU_MEM,
    build_step_maps,
    grade_claim,
    permute_within_groups,
    run_conjunction,
    silent_swap,
    single_letter_lie,
)
from sandbox.graph_poisson import GraphAlgebra, _h0, run_word  # noqa: E402
from sandbox.readout import lift_alphabet  # noqa: E402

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
    path = tmp_path_factory.mktemp("d6") / "syn_alphabet.json"
    path.write_text(json.dumps({
        "schema": "embraos.alphabet/1", "substrate": "so(3)*",
        "basis": ["k1", "k2", "k3", "c12", "c13", "c23", "d1", "d2"],
        "symbols": [{"name": n, "sigma0": s, "amp": a, "dur": d}
                    for n, (s, a, d) in _SYN_ROWS.items()]}))
    alph = load_alphabet(path)
    vocab = lift_alphabet(alph, alg, trio=SYN_TRIO)
    maps = build_step_maps(alg, vocab)
    return alg, vocab, maps


def _syn_traj(alg, vocab, word, seed=7):
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(alg.n)
    u = u / np.linalg.norm(u)
    p0 = u * np.sqrt(1.0 / float(_h0(alg, u)))
    return run_word([vocab[x] for x in word], p0, alg)


@pytest.fixture(scope="module")
def conjunction():
    """THE RECORDED RUN — §9.21's single pre-registered grading of the rows."""
    return run_conjunction()


# --------------------------------------------------------------------------- #
# Machinery — synthetic only.
# --------------------------------------------------------------------------- #
def test_true_claim_accepted_synthetic(syn):
    alg, vocab, maps = syn
    word = ["a", "s", "d", "q"]
    traj = _syn_traj(alg, vocab, word)
    g = grade_claim(traj, word, alg, vocab, maps, value_ok=True)
    assert g["accept"] and g["first_fail"] is None
    assert g["worst_law"] < 1e-12 and g["worst_mem"] < 1e-10
    assert g["surviving_segments"] == g["n_segments"] == 9


def test_wrong_letter_caught_and_localized_synthetic(syn):
    alg, vocab, maps = syn
    word = ["a", "d", "e", "q"]
    traj = _syn_traj(alg, vocab, word)
    lie = list(word)
    lie[2] = "a"                                     # same dwell group (0.5)
    g = grade_claim(traj, lie, alg, vocab, maps, value_ok=True)
    assert not g["accept"]
    assert g["first_fail"] == 2 * 2 + 1
    assert set(g["fail_arms"]) <= {"law", "memory"} and g["fail_arms"]
    assert g["segments"][5]["r_end"] > REJECT_FLOOR


def test_silent_swap_theorem_synthetic(syn):
    alg, vocab, maps = syn
    word = ["a", "r", "e"]
    traj = _syn_traj(alg, vocab, word)
    lie = ["a", "s", "e"]
    g = grade_claim(traj, lie, alg, vocab, maps, value_ok=True)
    lied = g["segments"][3]
    assert lied["law"] < TAU_LAW                     # the arm is fooled, by theorem
    assert max(lied["r_end"], lied["r_zeta"]) > REJECT_FLOOR   # rate catches
    assert not g["accept"]


def test_boundary_mismatch_raises(syn):
    alg, vocab, maps = syn
    word = ["a", "d"]
    traj = _syn_traj(alg, vocab, word)
    with pytest.raises(ValueError, match="boundary-preserving"):
        grade_claim(traj, ["a", "q"], alg, vocab, maps, value_ok=True)  # 0.25 vs 1.0


def test_permute_within_groups_properties(syn):
    _, vocab, _ = syn
    word = ["a", "e", "a", "d", "r", "s", "q", "w"]
    out1 = permute_within_groups(word, np.random.default_rng(5), vocab)
    out2 = permute_within_groups(word, np.random.default_rng(5), vocab)
    assert out1 == out2 and out1 != word
    durs = {n: s.duration for n, s in vocab.items()}
    for d in {durs[x] for x in word}:
        assert sorted(x for x in out1 if durs[x] == d) == \
            sorted(x for x in word if durs[x] == d)


def test_single_letter_lie_properties(syn):
    _, vocab, _ = syn
    word = ["a", "d", "q", "e"]
    lie, pos = single_letter_lie(word, np.random.default_rng(3), vocab)
    diffs = [i for i in range(len(word)) if lie[i] != word[i]]
    assert diffs == [pos]
    durs = {n: s.duration for n, s in vocab.items()}
    assert durs[lie[pos]] == durs[word[pos]]


def test_silent_swap_selection(syn):
    assert silent_swap(["a", "e"]) is None
    out = silent_swap(["a", "S", "R"])
    assert out is not None and out[1] == 1 and out[0] == ["a", "R", "R"]


def test_value_arm_gates(syn):
    alg, vocab, maps = syn
    word = ["a", "d"]
    traj = _syn_traj(alg, vocab, word)
    g = grade_claim(traj, word, alg, vocab, maps, value_ok=False)
    assert not g["accept"] and g["first_fail"] == 0 and g["fail_arms"] == ("value",)
    assert g["law_pass"] and g["memory_pass"]        # only the value arm objects


# --------------------------------------------------------------------------- #
# The §9.21 rows — the first execution of these tests is the recorded run.
# --------------------------------------------------------------------------- #
def test_bar1_psi_and_guards(conjunction):
    c = conjunction
    assert c["psi_ok"]
    assert c["max_abs_p"] < 50.0
    assert c["r4_guard"]["shuffle"] < 50.0           # coercivity is w-independent
    assert np.isfinite(c["r4_guard"]["meridian"])    # reported (sized to run hot)


def test_bar2_true_accepted(conjunction):
    r0 = conjunction["rows"]["R0"]
    assert len(r0) == N_CLAIMS
    assert all(g["accept"] for g in r0)
    assert max(g["worst_law"] for g in r0) < TAU_LAW
    assert max(g["worst_mem"] for g in r0) < TAU_MEM


def test_bar3_r1_rejected(conjunction):
    r1 = conjunction["rows"]["R1"]
    assert len(r1) == N_CLAIMS
    assert not any(g["accept"] for g in r1)
    assert all(g["fail_arms"] for g in r1)


def test_bar4_r2_rejected_and_localized(conjunction):
    r2 = conjunction["rows"]["R2"]
    lied = conjunction["lie_index"]["R2"]
    assert len(r2) == N_CLAIMS
    assert not any(g["accept"] for g in r2)
    hits = sum(g["first_fail"] == k for g, k in zip(r2, lied, strict=True))
    assert hits >= 31                                # the lie is NAMED


def test_bar5_silent_swap_theorem(conjunction):
    r3 = conjunction["rows"]["R3"]
    lied = conjunction["lie_index"]["R3"]
    assert len(r3) == 25                             # eligibility, sized at rng(20)
    for g, k in zip(r3, lied, strict=True):
        seg = g["segments"][k]
        assert seg["law"] < TAU_LAW                  # (a) the law arm is FOOLED
        assert max(seg["r_end"], seg["r_zeta"]) >= REJECT_FLOOR   # (b) rate catches
        assert not g["accept"]


def test_bar6_wrong_souls_rejected(conjunction):
    for tag in ("shuffle", "meridian"):
        row = conjunction["r4"][tag]
        assert len(row) == N_CLAIMS
        assert not any(g["accept"] for g in row)
        assert not any(g["value_pass"] for g in row)
        assert all(g["fail_arms"] for g in row)


def test_bar7_fooling_matrix(conjunction):
    f = conjunction["fooling"]
    assert f["R0"] == {"law": 32, "memory": 32, "value": 32}
    assert f["R3"]["law"] == 25                      # law ALONE accepts the silent lie
    assert f["R1"]["value"] == 32 and f["R2"]["value"] == 32 and f["R3"]["value"] == 25
    assert f["R1"]["memory"] == 0 and f["R2"]["memory"] == 0 and f["R3"]["memory"] == 0
    assert f["R4-shuffle"]["value"] == 0 and f["R4-meridian"]["value"] == 0


def test_recorded_findings_pinned(conjunction):
    """The §9.21 first-execution finding state, pinned (recorded 2026-08-27).

    ψ_full runs under driving: true claims 32/32 with the memory arm's local MAC
    recomputation reproducing the record EXACTLY (worst residual 0.0 — same maps,
    same order of operations); every lie rejected and named (localization 32/32);
    the silent-swap theorem certificate 25/25 on all three clauses. The headline
    unplanned finding — THE LAW ARM IS BRACKET-BLIND: conservation of the claimed
    Hamiltonian holds under any w ({H,H} = 0 for every bracket), so the shuffle
    row's law arm is fooled 32/32 and the arm semantics sharpen — law certifies
    the event, memory the manner of living it, value the soul. One R2 claim drew
    its replacement inside the silent pair (law-blind by the same theorem, caught
    by memory). The key-free variant graded the whole taxonomy without the key."""
    c = conjunction
    r0 = c["rows"]["R0"]
    assert max(g["worst_mem"] for g in r0) == 0.0
    assert max(g["worst_law"] for g in r0) < 1e-13
    hits = sum(g["first_fail"] == k for g, k in
               zip(c["rows"]["R2"], c["lie_index"]["R2"], strict=True))
    assert hits == 32
    assert c["n_r3"] == 25
    f = c["fooling"]
    assert f["R4-shuffle"]["law"] == 32              # bracket-blindness, the finding
    assert f["R4-meridian"]["law"] == 0              # a different H0 FUNCTION is seen
    assert f["R2"]["law"] == 1                       # the silent-pair replacement draw
    assert f["R1"]["law"] == 0
    assert c["r4_guard"]["meridian"] == pytest.approx(687.2, rel=1e-2)
    assert c["r4_guard"]["shuffle"] == pytest.approx(1.857, rel=1e-2)
    assert c["max_abs_p"] == pytest.approx(2.980, rel=1e-2)
    assert c["keyfree"] == {"R0": 32, "R1": 0, "R2": 0, "R3": 0}
    med_r1 = float(np.median([g["worst_mem"] for g in c["rows"]["R1"]]))
    assert med_r1 == pytest.approx(3.442, rel=1e-2)
