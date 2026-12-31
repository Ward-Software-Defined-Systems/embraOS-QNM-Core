"""export_golden_fixtures.py — M0 deterministic float64 golden fixture exporter.

Exports lossless IEEE-754 float64 JSON fixtures from the Python reference implementation
in ``embraOS-QNM-Core`` for parity validation in ``embraOS/crates/embra-qnm`` (M1/M2).
Runs cleanly on the default NumPy/SciPy dependency set without requiring JAX/Optax.

Usage:
    uv run python -m sandbox.export_golden_fixtures [--out fixtures/golden_v1] [--check]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sandbox.alphabet import ALPHABET_CHORONAL, AuthoredAlphabet, load_alphabet
from sandbox.graph_poisson import (
    EMBRA_TABLE,
    EPS_KICK,
    EPS_QUAD_AUTHORED,
    IDENTITY_GRAPH,
    MERIDIAN_GRAPH,
    MERIDIAN_TABLE,
    MIDPOINT_MAX_ITER,
    MIDPOINT_TOL,
    PINNED_X,
    PINNED_Y,
    SIN2_WORD,
    GraphAlgebra,
    MidpointStepper,
    Symbol,
    _genesis,
    _h0,
    bracket_certificate,
    edge_quad,
    h0_base,
    heisenberg_certificate,
    identity_distance,
    load_graph,
    load_soul,
    make_default_alphabet,
    psi_deviation,
    run_word,
    step_map,
    weaken,
    window_min_eig,
    zeta_edges,
)
from sandbox.learned_self import EPS0, FrozenSelf, _random_params
from sandbox.readout import (
    DT,
    E0,
    TAU_GAP,
    decode_windows,
    fit_event_maps,
    lift_alphabet,
    lift_basis,
    pure_d1_rows,
    record_word,
    window_boundaries,
)

Array = NDArray[np.float64]

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "fixtures" / "golden_v1"
GOLDEN_SCHEMA = "embra.qnm.golden/v1"
STRESS_GRAD_EPS = 1e-12


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _render_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _svd_nullspace_projector(mat: Array) -> tuple[int, Array]:
    """Compute matrix rank and basis-invariant orthogonal projector P_ker onto ker(mat)."""
    n = mat.shape[1]
    _, svals, vt = np.linalg.svd(mat, full_matrices=True)
    tol = float(np.max(svals)) * max(mat.shape) * float(np.finfo(np.float64).eps) * 16.0
    rank = int(np.sum(svals > tol))
    if rank == n:
        return rank, np.zeros((n, n), dtype=float)
    ker_rows = vt[svals <= tol]
    # Orthonormal rows => P_ker = N_ker @ N_ker.T = ker_rows.T @ ker_rows
    p_ker = ker_rows.T @ ker_rows
    return rank, p_ker


def _coalgebra_stress(
    p_ker: Array,
    w_seal: Array,
    p_t: Array,
    vertex_force: Array,
    edge_charge_force: Array,
) -> dict[str, Any]:
    grad_p = p_ker @ p_t
    normal_fp = p_ker @ vertex_force
    dot_pw = float(grad_p @ vertex_force + w_seal @ edge_charge_force)
    grad_norm = float(np.sqrt(grad_p @ grad_p + w_seal @ w_seal))
    directional_stress = abs(dot_pw) / (grad_norm + STRESS_GRAD_EPS)
    vertex_normal_norm = float(np.linalg.norm(normal_fp))
    edge_charge_norm = float(np.linalg.norm(edge_charge_force))
    normal_l2_stress = float(
        np.hypot(vertex_normal_norm, edge_charge_norm)
    )
    abs_fw = np.abs(edge_charge_force)
    top_idx = int(np.argmax(abs_fw))
    return {
        "directional_stress": directional_stress,
        "normal_l2_stress": normal_l2_stress,
        "vertex_normal_norm": vertex_normal_norm,
        "edge_charge_norm": edge_charge_norm,
        "top_stressed_edge_idx": top_idx,
        "top_stressed_edge_abs": float(abs_fw[top_idx]),
    }


def _clean_weight_table(table_path: Path) -> dict[str, Any]:
    raw = json.loads(table_path.read_text(encoding="utf-8"))
    return {
        "schema": raw["schema"],
        "aggregation": raw["aggregation"],
        "relation_weights": dict(raw["relation_weights"]),
        "node_inertias": dict(raw["node_inertias"]),
    }


def build_embra_algebra_fixture(
    embra: GraphAlgebra, meridian: GraphAlgebra
) -> dict[str, Any]:
    raw_embra = json.loads(IDENTITY_GRAPH.read_text(encoding="utf-8"))
    ntype_map = {n["id"]: n["type"] for n in raw_embra["nodes"] if "id" in n}
    node_types = [ntype_map[nid] for nid in embra.ids]
    placeholder = load_graph(IDENTITY_GRAPH)
    assert embra.inertia is not None

    j_embra = embra.J(embra.w0)
    m0_diag = 1.0 / np.asarray(embra.inertia, dtype=float)
    rng = np.random.default_rng(101)
    probes = []
    for _ in range(4):
        v = rng.standard_normal(embra.n)
        probes.append(
            {
                "v": v.tolist(),
                "j_v": (j_embra @ v).tolist(),
                "h0": float(_h0(embra, v)),
            }
        )

    return {
        "embra": {
            "n": embra.n,
            "m": embra.m,
            "rank_j0": embra.rank_j0,
            "index": embra.index,
            "perfect_matching": embra.perfect_matching,
            "vertex_casimir_dim": embra.n - embra.rank_j0,
            "ids": list(embra.ids),
            "node_types": node_types,
            "edges": embra.edges.tolist(),
            "w0": np.asarray(embra.w0, dtype=float).tolist(),
            "w0_placeholder": np.asarray(placeholder.w0, dtype=float).tolist(),
            "inertia": np.asarray(embra.inertia, dtype=float).tolist(),
            "m0_diag": m0_diag.tolist(),
            "weight_table": _clean_weight_table(EMBRA_TABLE),
            "matvec_probes": probes,
        },
        "meridian": {
            "n": meridian.n,
            "m": meridian.m,
            "rank_j0": meridian.rank_j0,
            "index": meridian.index,
            "perfect_matching": meridian.perfect_matching,
            "w0_norm": float(np.linalg.norm(meridian.w0)),
            "negative_edges": int(np.sum(np.asarray(meridian.w0) < 0.0)),
            "weight_table": _clean_weight_table(MERIDIAN_TABLE),
        },
        "identity_distance": identity_distance(embra, meridian),
    }


def _so3_midpoint_step(
    l_t: Array, m_diag: Array, dt: float, tol: float = MIDPOINT_TOL, max_iter: int = MIDPOINT_MAX_ITER
) -> Array:
    x = l_t.copy()
    for _ in range(max_iter):
        mid = 0.5 * (l_t + x)
        grad = mid * m_diag
        x_new = l_t + dt * np.cross(mid, grad)
        if float(np.max(np.abs(x_new - x))) <= tol:
            return x_new
        x = x_new
    raise RuntimeError("so(3)* midpoint failed to converge")


def build_casimir_and_stress_fixture(embra: GraphAlgebra) -> dict[str, Any]:
    # 1. Non-perfect-matching 5-node star soul (rank J = 2, r_ker = 3)
    star_graph_json = {
        "name": "StarSynthetic",
        "format": "graph.v1",
        "nodes": [
            {"id": "n0", "type": "hub", "text": "central hub"},
            {"id": "n1", "type": "leaf", "text": "leaf 1"},
            {"id": "n2", "type": "leaf", "text": "leaf 2"},
            {"id": "n3", "type": "leaf", "text": "leaf 3"},
            {"id": "n4", "type": "leaf", "text": "leaf 4"},
        ],
        "edges": [
            {"src": "n0", "dst": "n1", "relation": "bond"},
            {"src": "n0", "dst": "n2", "relation": "spark"},
            {"src": "n0", "dst": "n3", "relation": "bond"},
            {"src": "n0", "dst": "n4", "relation": "oppo"},
        ],
    }
    star_table_json = {
        "schema": "embraos.weights/1",
        "aggregation": "sum",
        "relation_weights": {"bond": 0.85, "spark": 0.55, "oppo": -0.6},
        "node_inertias": {"hub": 2.5, "leaf": 0.8},
    }
    # Build identical GraphAlgebra quantities in memory
    ids = tuple(sorted(n["id"] for n in star_graph_json["nodes"]))
    idx_map = {nid: i for i, nid in enumerate(ids)}
    edges_list = sorted(
        (min(idx_map[e["src"]], idx_map[e["dst"]]), max(idx_map[e["src"]], idx_map[e["dst"]]))
        for e in star_graph_json["edges"]
    )
    edges_arr = np.array(edges_list, dtype=int)
    w_star = np.zeros(len(edges_list), dtype=float)
    pair_to_k = {p: k for k, p in enumerate(edges_list)}
    for e in star_graph_json["edges"]:
        p = (min(idx_map[e["src"]], idx_map[e["dst"]]), max(idx_map[e["src"]], idx_map[e["dst"]]))
        w_star[pair_to_k[p]] += star_table_json["relation_weights"][e["relation"]]
    ntype_star = {n["id"]: n["type"] for n in star_graph_json["nodes"]}
    inertia_star = np.array(
        [star_table_json["node_inertias"][ntype_star[nid]] for nid in ids], dtype=float
    )
    j_star = np.zeros((5, 5), dtype=float)
    j_star[edges_arr[:, 0], edges_arr[:, 1]] = w_star
    j_star[edges_arr[:, 1], edges_arr[:, 0]] = -w_star
    rank_star, p_ker_star = _svd_nullspace_projector(j_star)

    rng = np.random.default_rng(202)
    p0_star = rng.standard_normal(5)
    drift_vec = np.array([0.05, -0.12, 0.08, 0.03, -0.07], dtype=float)
    p_drifted = p0_star + drift_vec
    p_projected = p_drifted - p_ker_star @ (p_drifted - p0_star)
    casimir_star_0 = float(0.5 * np.sum((p_ker_star @ p0_star) ** 2) + 0.5 * np.sum(w_star**2))

    fp_star = rng.standard_normal(5)
    fw_star = np.array([0.15, -0.40, 0.25, -0.10], dtype=float)
    stress_star = _coalgebra_stress(p_ker_star, w_star, p0_star, fp_star, fw_star)

    # 2. Curved-leaf so(3)* midpoint, projection & boundary stress
    l0 = np.array([0.6, -0.8, 1.0], dtype=float)
    psi0_so3 = float(l0 @ l0)
    inertia_so3 = np.array([1.0, 2.0, 3.0], dtype=float)
    m_so3 = 1.0 / inertia_so3
    dt_so3 = 0.01
    l_cur = l0.copy()
    l_snaps: dict[str, list[float]] = {}
    max_so3_drift = 0.0
    for step_idx in range(1, 201):
        l_cur = _so3_midpoint_step(l_cur, m_so3, dt_so3)
        max_so3_drift = max(max_so3_drift, abs(float(l_cur @ l_cur) - psi0_so3))
        if step_idx in (1, 10, 200):
            l_snaps[str(step_idx)] = l_cur.tolist()

    l_off = l0 * 1.0025
    grad_off = 2.0 * l_off
    l_proj = l_off - ((float(l_off @ l_off) - psi0_so3) / float(grad_off @ grad_off)) * grad_off

    f_tan_so3 = np.cross(l0, np.array([0.3, -0.7, 0.5], dtype=float))
    f_mix_so3 = np.array([0.45, -0.35, 0.80], dtype=float)
    grad_l0 = 2.0 * l0
    grad_l0_norm = float(np.linalg.norm(grad_l0))
    stress_tan_so3 = abs(float(grad_l0 @ f_tan_so3)) / (grad_l0_norm + STRESS_GRAD_EPS)
    stress_mix_so3 = abs(float(grad_l0 @ f_mix_so3)) / (grad_l0_norm + STRESS_GRAD_EPS)

    # 3. Embra dagger surgery & coalgebra stress probes
    edge_k = embra.edge_of(PINNED_X, PINNED_Y)
    w_surg = weaken(embra.w0, edge_k, gamma=0.5, dt=0.01, n_steps=50)
    p_embra = _genesis(embra, rng.standard_normal(embra.n), 1.0)
    xi_tan = rng.standard_normal(embra.n)
    p_ker_embra = np.zeros((embra.n, embra.n), dtype=float)
    stress_embra_tan = _coalgebra_stress(
        p_ker_embra,
        np.asarray(embra.w0, dtype=float),
        p_embra,
        embra.J(embra.w0) @ xi_tan,
        np.zeros(embra.m, dtype=float),
    )
    fp_embra = rng.standard_normal(embra.n)
    fw_embra = rng.standard_normal(embra.m) * 0.2
    fw_embra[edge_k] = -1.75
    stress_embra_active = _coalgebra_stress(
        p_ker_embra,
        np.asarray(embra.w0, dtype=float),
        p_embra,
        fp_embra,
        fw_embra,
    )

    return {
        "non_perfect_matching_soul": {
            "graph": star_graph_json,
            "table": star_table_json,
            "n": 5,
            "m": 4,
            "rank_j0": rank_star,
            "index": 5 + 4 - rank_star,
            "vertex_casimir_dim": 5 - rank_star,
            "w0": w_star.tolist(),
            "inertia": inertia_star.tolist(),
            "p_ker_projector": p_ker_star.tolist(),
            "p0": p0_star.tolist(),
            "casimir_0": casimir_star_0,
            "p_drifted": p_drifted.tolist(),
            "p_projected": p_projected.tolist(),
            "probe_vertex_force": fp_star.tolist(),
            "probe_edge_charge_force": fw_star.tolist(),
            "stress_report": stress_star,
        },
        "so3_curved_leaf": {
            "l0": l0.tolist(),
            "psi0": psi0_so3,
            "inertia": inertia_so3.tolist(),
            "dt": dt_so3,
            "snapshots": l_snaps,
            "max_casimir_drift_200": max_so3_drift,
            "l_off_leaf": l_off.tolist(),
            "l_projected": l_proj.tolist(),
            "force_tangential": f_tan_so3.tolist(),
            "stress_tangential": stress_tan_so3,
            "force_mixed": f_mix_so3.tolist(),
            "stress_mixed": stress_mix_so3,
        },
        "embra_dagger_and_stress": {
            "edge_idx": edge_k,
            "edge_label": embra.edge_label(edge_k),
            "gamma": 0.5,
            "dt": 0.01,
            "n_steps": 50,
            "w_edge_before": float(embra.w0[edge_k]),
            "w_edge_after": float(w_surg[edge_k]),
            "relative_contraction": float(1.0 - w_surg[edge_k] / embra.w0[edge_k]),
            "psi_deviation": psi_deviation(w_surg, embra.w0),
            "p_state": p_embra.tolist(),
            "tangential_xi": xi_tan.tolist(),
            "tangential_stress_report": stress_embra_tan,
            "active_vertex_force": fp_embra.tolist(),
            "active_edge_charge_force": fw_embra.tolist(),
            "active_stress_report": stress_embra_active,
        },
    }


def build_midpoint_fixture(embra: GraphAlgebra) -> dict[str, Any]:
    rng = np.random.default_rng(7)
    p0 = _genesis(embra, rng.standard_normal(embra.n), E0)
    base = h0_base(embra)
    dt = DT

    stepper = MidpointStepper(embra, embra.w0, dt, base, tol=MIDPOINT_TOL, max_iter=MIDPOINT_MAX_ITER)
    p = p0.copy()
    steps_0_to_16 = [p.tolist()]
    checkpoints: dict[str, list[float]] = {}
    h0_0 = float(_h0(embra, p0))
    max_h0_drift = 0.0
    for step_idx in range(1, 2001):
        p = stepper(p)
        max_h0_drift = max(max_h0_drift, abs(float(_h0(embra, p)) - h0_0))
        if step_idx <= 16:
            steps_0_to_16.append(p.tolist())
        if step_idx in (100, 500, 1000, 2000):
            checkpoints[str(step_idx)] = p.tolist()

    horizon = 0.5
    phi_exact, _ = step_map(embra, embra.w0, horizon)
    p_exact = p0 @ phi_exact.T
    slope_dts = [dt, dt / 2.0, dt / 4.0]
    slope_errs = []
    for dtk in slope_dts:
        stk = MidpointStepper(embra, embra.w0, dtk, base)
        q = p0.copy()
        for _ in range(int(round(horizon / dtk))):
            q = stk(q)
        slope_errs.append(float(np.linalg.norm(q - p_exact)))
    slopes = [
        float(np.log2(slope_errs[0] / slope_errs[1])),
        float(np.log2(slope_errs[1] / slope_errs[2])),
    ]

    alphabet = make_default_alphabet(embra, eps_kick=EPS_KICK, eps_quad=EPS_QUAD_AUTHORED)
    word_syms = [alphabet[ch] for ch in SIN2_WORD]
    traj_driven = run_word(word_syms, p0, embra, dt=dt, tau_event=0.5, tau_gap=0.5, base=base)
    bounds = window_boundaries(list(SIN2_WORD), {k: s.duration for k, s in alphabet.items()}, dt=dt, tau_gap=0.5)
    boundary_states = [
        {"start_step": t0, "end_step": t1, "label": lab, "p_end": traj_driven[t1].tolist()}
        for (t0, t1, lab) in bounds
    ]
    zeta_driven = zeta_edges(traj_driven, embra.edges, p0=p0)

    return {
        "dt": dt,
        "tol": MIDPOINT_TOL,
        "max_iter": MIDPOINT_MAX_ITER,
        "p0": p0.tolist(),
        "h0_initial": h0_0,
        "free_h0": {
            "steps_0_to_16": steps_0_to_16,
            "checkpoints": checkpoints,
            "max_h0_drift_2000": max_h0_drift,
            "max_iters_seen": stepper.max_iters_seen,
            "slope_horizon": horizon,
            "p_exact_horizon": p_exact.tolist(),
            "slope_dts": slope_dts,
            "slope_errors": slope_errs,
            "slopes": slopes,
        },
        "driven_word": {
            "word": SIN2_WORD,
            "eps_kick": EPS_KICK,
            "eps_quad": EPS_QUAD_AUTHORED,
            "tau_event": 0.5,
            "tau_gap": 0.5,
            "total_steps": int(traj_driven.shape[0] - 1),
            "boundary_states": boundary_states,
            "p_final": traj_driven[-1].tolist(),
            "zeta_final": zeta_driven.tolist(),
        },
        "bracket_certificate": bracket_certificate(embra, seed=0),
        "heisenberg_certificate": heisenberg_certificate(embra, seed=0),
    }


def build_h_theta_fixture(embra: GraphAlgebra) -> dict[str, Any]:
    hidden = 32
    params = _random_params(embra.n, hidden, seed=0)
    # Give biases deterministic non-zero structure so bias paths are exercised too
    rng_b = np.random.default_rng(303)
    params["b1"] = rng_b.standard_normal(hidden) * 0.05
    params["b2"] = rng_b.standard_normal(hidden) * 0.05
    params["b3"] = np.array(0.125, dtype=float)
    frozen = FrozenSelf(params, embra, eps0=EPS0)

    rng = np.random.default_rng(17)
    probes = []
    for _ in range(8):
        p = rng.standard_normal(embra.n) * 0.75
        probes.append(
            {
                "p": p.tolist(),
                "v_val": float(frozen.v(p)),
                "h_val": float(frozen.h(p)),
                "grad_h": frozen.grad_h(p).tolist(),
            }
        )

    p0 = _genesis(embra, rng.standard_normal(embra.n), E0)
    xi = rng.standard_normal(embra.n) * 0.15
    quad_sym = edge_quad(embra, PINNED_X, PINNED_Y, amp=0.25)
    # Combine impulse lift xi + edge_quad into one driving Symbol(a=xi, A=quad_sym.A)
    drive_sym = Symbol(name="lift_plus_quad", a=xi, A=quad_sym.A)
    stepper = MidpointStepper(
        embra, embra.w0, DT, frozen, sym=drive_sym, scale=1.0, tol=MIDPOINT_TOL, max_iter=MIDPOINT_MAX_ITER
    )

    traj = [p0.copy()]
    p_cur = p0.copy()
    rollout_snaps: dict[str, list[float]] = {}
    h_eff_0 = float(frozen.h(p0) + drive_sym.h(p0))
    max_heff_osc = 0.0
    for step_idx in range(1, 65):
        p_cur = stepper(p_cur)
        traj.append(p_cur.copy())
        h_eff_t = float(frozen.h(p_cur) + drive_sym.h(p_cur))
        max_heff_osc = max(max_heff_osc, abs(h_eff_t - h_eff_0))
        if step_idx in (1, 2, 4, 8, 16, 32, 64):
            rollout_snaps[str(step_idx)] = p_cur.tolist()

    zeta_64 = zeta_edges(np.stack(traj), embra.edges, p0=p0)

    return {
        "eps0": EPS0,
        "hidden": hidden,
        "params": {
            "W1": frozen.W1.tolist(),
            "b1": frozen.b1.tolist(),
            "W2": frozen.W2.tolist(),
            "b2": frozen.b2.tolist(),
            "W3": frozen.W3.tolist(),
            "b3": frozen.b3,
        },
        "probes": probes,
        "driven_rollout": {
            "dt": DT,
            "n_steps": 64,
            "p0": p0.tolist(),
            "impulse_lift_xi": xi.tolist(),
            "edge_quad_u": PINNED_X,
            "edge_quad_v": PINNED_Y,
            "edge_quad_amp": 0.25,
            "h_eff_initial": h_eff_0,
            "max_h_eff_oscillation": max_heff_osc,
            "max_iters_seen": stepper.max_iters_seen,
            "snapshots": rollout_snaps,
            "zeta_64": zeta_64.tolist(),
        },
    }


def _sparse_vec(a: Array | None) -> list[list[float]]:
    if a is None:
        return []
    nz = np.nonzero(np.abs(a) > 0.0)[0]
    return [[int(i), float(a[i])] for i in nz]


def _sparse_sym_mat(mat: Array | None) -> list[list[float]]:
    if mat is None:
        return []
    rows, cols = np.nonzero(np.abs(mat) > 0.0)
    out = []
    for r, c in zip(rows, cols, strict=True):
        if int(r) <= int(c):
            out.append([int(r), int(c), float(mat[r, c])])
    return out


def build_readout_fixture(
    embra: GraphAlgebra, alph: AuthoredAlphabet
) -> dict[str, Any]:
    basis = lift_basis(embra)
    vocab = lift_alphabet(alph, embra)
    d1_rates = pure_d1_rows(alph)

    lifted_letters = []
    for name in alph.names:
        sym = vocab[name]
        lifted_letters.append(
            {
                "name": name,
                "duration": sym.duration,
                "pure_d1_rate": d1_rates.get(name),
                "window_min_eig": window_min_eig(embra, sym),
                "a_sparse": _sparse_vec(sym.a),
                "A_upper_sparse": _sparse_sym_mat(sym.A),
            }
        )

    rng = np.random.default_rng(404)
    p0 = _genesis(embra, rng.standard_normal(embra.n), E0)
    sample_letters = ["A", "L", "D", "R"]
    rec = record_word(
        sample_letters,
        p0,
        embra,
        vocab,
        np.array(embra.w0, copy=True),
        base=h0_base(embra),
    )

    # Compact 4-dim least-squares event-map decode vector for M2 readout parity
    rng_ls = np.random.default_rng(505)
    true_maps = {
        "A": rng_ls.standard_normal((5, 4)) * 0.4,
        "B": rng_ls.standard_normal((5, 4)) * 0.4,
        "gap": np.vstack([np.eye(4), np.zeros((1, 4))]),
    }
    cal_starts, cal_ends, cal_labels = [], [], []
    for cls_name, b_mat in true_maps.items():
        pts = rng_ls.standard_normal((12, 4))
        aug = np.hstack([pts, np.ones((12, 1))])
        cal_starts.append(pts)
        cal_ends.append(aug @ b_mat)
        cal_labels.extend([cls_name] * 12)
    p_cal_0 = np.vstack(cal_starts)
    p_cal_1 = np.vstack(cal_ends)
    cal = fit_event_maps(p_cal_0, p_cal_1, cal_labels)

    held_0 = rng_ls.standard_normal((6, 4))
    held_labels = ["A", "gap", "B", "A", "B", "gap"]
    held_1 = np.vstack(
        [np.append(held_0[i], 1.0) @ true_maps[lab] for i, lab in enumerate(held_labels)]
    )
    dec = decode_windows(held_0, held_1, cal)

    return {
        "lift_basis": {
            "trio": list(basis["trio"]),
            "trio_idx": basis["trio_idx"].tolist(),
            "d1_diag": basis["d1_diag"].tolist(),
            "d2_trio": basis["d2_trio"].tolist(),
        },
        "lifted_letters": lifted_letters,
        "recorded_word": {
            "dt": DT,
            "tau_gap": TAU_GAP,
            "letters": sample_letters,
            "p0": p0.tolist(),
            "labels": rec["labels"],
            "p_start": rec["p_start"].tolist(),
            "p_end": rec["p_end"].tolist(),
            "dzeta": rec["dzeta"].tolist(),
            "h0_stats": rec["h0_stats"].tolist(),
            "bookkeeping": rec["bookkeeping"],
            "max_abs_p": rec["max_abs_p"],
        },
        "synthetic_event_map_decode": {
            "cal_p_start": p_cal_0.tolist(),
            "cal_p_end": p_cal_1.tolist(),
            "cal_labels": cal_labels,
            "held_p_start": held_0.tolist(),
            "held_p_end": held_1.tolist(),
            "held_true_labels": held_labels,
            "decoded_pred": dec["pred"],
            "decoded_best_residual": dec["best"].tolist(),
            "decoded_margin": dec["margin"].tolist(),
            "closest_pair": list(cal["closest_pair"]),
        },
    }


def generate_golden_payloads() -> dict[str, str]:
    """Build all golden_v1 JSON file texts in memory (deterministic, sorted keys)."""
    embra = load_soul(IDENTITY_GRAPH, EMBRA_TABLE)
    meridian = load_soul(MERIDIAN_GRAPH, MERIDIAN_TABLE)
    alph = load_alphabet(ALPHABET_CHORONAL)

    raw_files = {
        "embra_algebra.json": build_embra_algebra_fixture(embra, meridian),
        "casimir_and_stress.json": build_casimir_and_stress_fixture(embra),
        "midpoint_trajectories.json": build_midpoint_fixture(embra),
        "h_theta_and_lifts.json": build_h_theta_fixture(embra),
        "readout_vectors.json": build_readout_fixture(embra, alph),
    }

    rendered: dict[str, str] = {}
    fixture_digests: dict[str, str] = {}
    for fname, obj in raw_files.items():
        text = _render_json(obj)
        rendered[fname] = text
        fixture_digests[fname] = _sha256_bytes(text.encode("utf-8"))

    manifest = {
        "schema": GOLDEN_SCHEMA,
        "source_digests": {
            "Embra_IDENTITY-SOUL.graph.json": _sha256_file(IDENTITY_GRAPH),
            "Embra_WEIGHTS.table.json": _sha256_file(EMBRA_TABLE),
            "Meridian_IDENTITY-SOUL.graph.json": _sha256_file(MERIDIAN_GRAPH),
            "Meridian_WEIGHTS.table.json": _sha256_file(MERIDIAN_TABLE),
            "alphabet_choronal.json": _sha256_file(ALPHABET_CHORONAL),
        },
        "fixture_digests": fixture_digests,
    }
    rendered["manifest.json"] = _render_json(manifest)
    return rendered


def export_all(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, str]:
    rendered = generate_golden_payloads()
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, text in rendered.items():
        (out_dir / fname).write_text(text, encoding="utf-8")
    return {k: _sha256_bytes(v.encode("utf-8")) for k, v in rendered.items()}


def check_all(out_dir: Path = DEFAULT_OUT_DIR) -> list[str]:
    rendered = generate_golden_payloads()
    mismatches: list[str] = []
    for fname, expected_text in rendered.items():
        target = out_dir / fname
        if not target.is_file():
            mismatches.append(f"missing fixture file: {target}")
            continue
        actual_text = target.read_text(encoding="utf-8")
        if actual_text != expected_text:
            mismatches.append(f"content mismatch in {fname}")
    return mismatches


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export or verify QNM golden_v1 JSON fixtures.")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for golden_v1 fixtures (default: fixtures/golden_v1)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify on-disk fixtures match deterministic export byte-for-byte without writing.",
    )
    args = parser.parse_args(argv)

    if args.check:
        errors = check_all(args.out)
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        print(f"OK: all golden_v1 fixtures in {args.out} verified byte-identical.")
        return 0

    digests = export_all(args.out)
    for fname, digest in sorted(digests.items()):
        size_kb = (args.out / fname).stat().st_size / 1024.0
        print(f"wrote {fname:28s} ({size_kb:6.1f} KiB) sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
