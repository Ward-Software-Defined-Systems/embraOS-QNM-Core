"""§9.22 — the learned self: H_θ at MLP scope on the authored geometry.

*Soul = given = w, sealed; self = learned = H_θ* (§9.18's seal). This module is the
learned half at the scope §9.18 deferred: ``H_θ = ε₀·H₀ + V_θ`` with
``V_θ = softplus(MLP(p)) ≥ 0`` — coercive BY CONSTRUCTION (``H_θ ≥ ε₀·H₀``: bounded
level sets; §9.13's flat-tail caveat retires structurally) — trained by
derivative-matching on the LIVED free flow through the SEALED bracket:

    L(θ) = mean ‖J(w)·(ε₀·M₀p + ∇V_θ(p)) − ṗ_fd‖²,   ṗ_fd = (p_{t+1} − p_{t−1})/2dt

(observation-only central-difference labels — the trainer sees the record, never the
generator; J(w) is a constant of the loss, the bracket is part of the model). jax
float32 trains; θ freezes to a numpy-float64 ``FrozenSelf`` with hand-written analytic
forward and ∇_p — the recorded dynamics never touch jax, and the ``Symbol`` type-level
guarantee survives as gradient-by-construction.

The battery re-stages the FULL §9.20 π items and §9.21 D6 taxonomy on the learned base
(a parallel battery — the frozen drivers and their pins run untouched on the quadratic
substrate), plus the §9.22-specific bars: the midpoint integrator certificates, the
training guarantee at MLP scope (the headline — §9.18 bar 6's stated deferral closed),
and the two specificity directions (cross-soul, cross-bracket). Thresholds are the
§9.22 pinned constants below, each with its anchor; ``run_learned_battery`` measures
only — the bar tests assert. The first authored training run and the battery's first
execution are the recorded run.

Run: ``uv run python -m sandbox.demo_learned_self`` (needs the ``learn`` extra).
"""
from __future__ import annotations

import inspect
import pathlib
import sys
import time
import typing
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import sandbox.readout as _readout_mod  # noqa: E402  (the PI_SIDE hygiene item)
from sandbox.alphabet import ALPHABET_CHORONAL, load_alphabet  # noqa: E402
from sandbox.driven_reader import (  # noqa: E402
    D6_WORD_LEN,
    N_CLAIMS,
    _lived_words,
    build_step_maps,
    grade_claim,
    permute_within_groups,
    silent_swap,
    single_letter_lie,
)
from sandbox.graph_poisson import (  # noqa: E402
    EMBRA_TABLE,
    IDENTITY_GRAPH,
    MERIDIAN_GRAPH,
    MERIDIAN_TABLE,
    GraphAlgebra,
    MidpointStepper,
    Symbol,
    _h0,
    _read_only,
    h0_base,
    load_graph,
    load_soul,
    run_word,
    step_map,
)
from sandbox.readout import (  # noqa: E402
    DT,
    E0,
    GAP_LABEL,
    N_ORDER_GENESES,
    ORDER_CONTROL,
    ORDER_PAIR,
    SCALE_FACTOR,
    SHUFFLE_SEED,
    TAU_GAP,
    attacker_w_recovery,
    confusion_and_mi,
    decode_windows,
    fit_event_maps,
    label_margins,
    label_residuals,
    lift_alphabet,
    macro_accuracy,
    map_residuals,
    nearest_mean_decode,
    nearest_mean_fit,
    per_class_recall,
    pooled_accuracy,
    record_ensemble,
    record_word,
    window_boundaries,
)
from sandbox.replica_test import auc  # noqa: E402

Array = NDArray[np.float64]

# --------------------------------------------------------------------------- #
# §9.22 pinned constants. Every threshold carries its anchor; "pilot" = the
# disclosed scratch pilot (synthetic 8-node soul + a synthetic 100-node scaling
# probe; never committed — no Embra/Meridian ensembles ran before the record).
# --------------------------------------------------------------------------- #
EPS0 = 0.1                   # the architectural floor H_θ = ε₀H₀ + V_θ (decided)
MLP_HIDDEN = 128             # pilot: 64 generalization-limited at n=100, 128 ≈ 256
TRAIN_STEPS = 30_000         # pilot: held fit saturated by 30k at n=100
TRAIN_LR, TRAIN_LR_END = 3e-3, 1e-4   # adam, cosine decay (hnn's 3e-3 convention)
TRAIN_WD = 1e-4              # hnn's weight decay
TRAIN_BATCH = 512
INIT_SEED = 0                # numpy init, BOTH souls (the §9.13 same-init convention)
N_TRAIN_TRAJ, N_TRAIN_STEPS = 256, 1000   # pilot lesson (i): coverage binds — dense
N_HELD_TRAJ, N_HELD_STEPS = 32, 300
E_TRAIN_LO, E_TRAIN_HI = 0.25, 8.0        # pilot: [0.25, 4] left a coverage tail
NUMPY_JAX_TOL = 1e-5         # float32-limited ∇ agreement (pilot 5.6e-7; ×18 margin)
TAU_LAW_MLP = 1e-3           # anchor: true-claim bookkeeping tails ≤ 1.3e-4 (pilot)
TAU_MEM_MLP = 1e-8           # anchor: the code-path-identity floor (0.0 measured)
TAU_KEYFREE = 1.0            # reported-only (pilot: true p99.9 0.74 vs lie 1.8 — thin)
R_FIT_MAX = 0.08             # bar 4 (pilot: 2.3e-2 at n=100 dense, 1.8e-2 at n=8)
R_CAL_MED_MAX = 0.1          # bar 8 median calibration residual (pilot 3.4e-2)
P_POOL_MIN = 0.80            # bar 8 pooled decode (pilot 0.8555, faithful trio)
P_SIL_MACRO_MIN = 0.90       # bar 10(b) (pilot 0.999)
R_HOME_MAX = 0.3             # bar 9 home median true-label residual (pilot 0.12)
R_ROW_MIN = 0.8              # bar 9 wrong-row medians (pilot 1.53–3.0; §9.20 ≥ 1.439)
SEP_RATIO_MIN = 4.0          # bar 9 (pilot 12–14×)
AUC_ROW_MIN = 0.70           # bar 9 per-row margin AUC (pilot 0.78–0.99; scale closest)
S_CROSS_MIN = 10.0           # bar 6 (pilot 52× / 243× on the adjacent synthetic pair)
AUC_CROSS_MIN = 0.99         # bar 6 (pilot 1.0000)
S_BRACKET_MIN = 5.0          # bar 7 (pilot 24.6× at n=8, 27.2× at n=100)
F_MAX_SIL = 0.5              # bar 10(a) flatness ceiling — the fit-error instrument
ORDER_MIN = 14               # bar 9 of N_ORDER_GENESES=16 (pilot 8/8 both ways)
N_CAL_MLP, N_HELD_MLP = 320, 64           # §9.20 comparability (runtime rule met)
CONS_H0_MAX = 1e-10          # bar 2(a) (pilot 8.2e-14 n=8 / ≤ 1.2e-12 n=100)
SLOPE_TOL = 0.1              # bar 2(b) (pilot 2.000, 2.000)
N_GUARANTEE_UPDATES = 20     # bar 3 (§9.18 bar 6's count, at MLP scope)
SILENT_SET = ("L", "R", "S", GAP_LABEL)
# Streams (rng 30–42; rng(23) stays reserved-unused — the §9.21 pin):
RNG_TRAIN_E, RNG_TRAIN_M = 30, 31
RNG_FIT_HELD_E, RNG_FIT_HELD_M = 32, 33
RNG_MLP_CAL, RNG_MLP_HELD = 34, 35
RNG_MLP_RECAL_CAL, RNG_MLP_RECAL_HELD = 36, 37
RNG_MLP_ORDER, RNG_MLP_ATTACK = 38, 39
RNG_MLP_LIVED, RNG_MLP_R1, RNG_MLP_R2 = 40, 41, 42


# --------------------------------------------------------------------------- #
# FrozenSelf — numpy float64 forward + analytic ∇_p (the recorded dynamics
# never touch jax). Satisfies the HamiltonianLike duck type; duration = None.
# --------------------------------------------------------------------------- #
class FrozenSelf:
    """``H_θ(p) = ε₀·H₀(p) + softplus(MLP(p))`` frozen to numpy float64. The head's
    type gives ``V_θ ≥ 0`` hence ``H_θ ≥ ε₀·H₀`` — bounded level sets by
    construction (``|p| ≤ √(2·I_max·H_θ/ε₀)``). ``grad_h`` is the hand-written
    chain rule (verified against jax to float32 precision and against finite
    differences — gradient-by-construction replaces the ``(a, A)`` type wall)."""

    def __init__(self, params: dict, alg: GraphAlgebra, *, eps0: float = EPS0,
                 name: str = "H_theta"):
        self.W1 = _read_only(np.array(params["W1"], dtype=float))
        self.b1 = _read_only(np.array(params["b1"], dtype=float))
        self.W2 = _read_only(np.array(params["W2"], dtype=float))
        self.b2 = _read_only(np.array(params["b2"], dtype=float))
        self.W3 = _read_only(np.array(params["W3"], dtype=float).reshape(-1))
        self.b3 = float(np.asarray(params["b3"], float).reshape(()))
        self.m0_diag = _read_only(np.ones(alg.n) if alg.inertia is None
                                  else np.array(1.0 / alg.inertia, dtype=float))
        self.eps0 = float(eps0)
        self.name = name
        self.duration: float | None = None

    def _fwd(self, p: Array) -> tuple[Array, Array, Array]:
        h1 = np.tanh(p @ self.W1.T + self.b1)
        h2 = np.tanh(h1 @ self.W2.T + self.b2)
        return h1, h2, h2 @ self.W3 + self.b3

    def v(self, p: Array) -> Array:
        """V_θ alone (the ε₀-vs-V split report)."""
        p = np.asarray(p, float)
        _, _, z3 = self._fwd(p)
        return np.logaddexp(0.0, z3)

    def h(self, p: Array) -> Array:
        p = np.asarray(p, float)
        return self.eps0 * 0.5 * np.sum(p * p * self.m0_diag, axis=-1) + self.v(p)

    def grad_h(self, p: Array) -> Array:
        p = np.asarray(p, float)
        h1, h2, z3 = self._fwd(p)
        sig = 1.0 / (1.0 + np.exp(-z3))
        u2 = (1.0 - h2 * h2) * self.W3
        u1 = (u2 @ self.W2) * (1.0 - h1 * h1)
        return self.eps0 * (p * self.m0_diag) + sig[..., None] * (u1 @ self.W1)

    @classmethod
    def from_params(cls, params: dict, alg: GraphAlgebra, *, eps0: float = EPS0,
                    name: str = "H_theta") -> FrozenSelf:
        return cls(params, alg, eps0=eps0, name=name)


def _random_params(n: int, hidden: int, seed: int) -> dict:
    """hnn's init convention: normal/√fan_in, zero biases."""
    rng = np.random.default_rng(seed)
    return {"W1": rng.standard_normal((hidden, n)) / np.sqrt(n),
            "b1": np.zeros(hidden),
            "W2": rng.standard_normal((hidden, hidden)) / np.sqrt(hidden),
            "b2": np.zeros(hidden),
            "W3": rng.standard_normal(hidden) / np.sqrt(hidden),
            "b3": np.zeros(())}


# --------------------------------------------------------------------------- #
# The lived free flow (training data): the recorded law recording itself.
# --------------------------------------------------------------------------- #
def record_free_flow(alg: GraphAlgebra, *, seed: int, n_traj: int = N_TRAIN_TRAJ,
                     n_steps: int = N_TRAIN_STEPS, dt: float = DT,
                     e_lo: float = E_TRAIN_LO, e_hi: float = E_TRAIN_HI) -> dict:
    """Exact-affine free rollouts (one hoisted map), genesis directions then
    log-uniform energies (draw order pinned), central-difference velocity labels at
    interior samples — observation-only, O(dt²) label noise, said plainly. Returns
    flat arrays plus the (T−2, n_traj, n) shapes for per-trajectory statistics;
    ``w_ok`` is the charge's bit-equality across the recording."""
    rng = np.random.default_rng(seed)
    w_before = np.array(alg.w0, copy=True)
    phi, _ = step_map(alg, alg.w0, dt)
    U = rng.standard_normal((n_traj, alg.n))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    E = np.exp(rng.uniform(np.log(e_lo), np.log(e_hi), n_traj))
    P = U * np.sqrt(E / _h0(alg, U))[:, None]
    traj = np.empty((n_steps + 1, n_traj, alg.n))
    traj[0] = P
    for t in range(n_steps):
        P = P @ phi.T
        traj[t + 1] = P
    p3 = traj[1:-1]
    pdot3 = (traj[2:] - traj[:-2]) / (2.0 * dt)
    return {"p": p3.reshape(-1, alg.n), "pdot_fd": pdot3.reshape(-1, alg.n),
            "p3": p3, "pdot3": pdot3, "energies": E,
            "w_ok": bool(np.array_equal(w_before, alg.w0))}


# --------------------------------------------------------------------------- #
# The trainer (jax float32 — lazily imported; the frozen output is numpy).
# --------------------------------------------------------------------------- #
def _jax_v_single():
    import jax
    import jax.numpy as jnp

    def v_single(params, p):
        h1 = jnp.tanh(p @ params["W1"].T + params["b1"])
        h2 = jnp.tanh(h1 @ params["W2"].T + params["b2"])
        return jax.nn.softplus(h2 @ params["W3"] + params["b3"])

    return jax, jnp, v_single


def train_self(alg: GraphAlgebra, data: dict, *, eps0: float = EPS0,
               hidden: int = MLP_HIDDEN, steps: int = TRAIN_STEPS,
               lr: float = TRAIN_LR, lr_end: float = TRAIN_LR_END,
               wd: float = TRAIN_WD, batch: int = TRAIN_BATCH,
               seed: int = INIT_SEED,
               J_override: Array | None = None) -> tuple[FrozenSelf, dict]:
    """Derivative matching through the sealed bracket, jax/optax float32 (adam,
    cosine decay). ``J_override`` serves the bracket-specificity refit (bar 7): the
    same lived data explained through a wrong bracket. Returns the frozen numpy
    self and the loss history endpoints."""
    import optax

    jax, jnp, v_single = _jax_v_single()
    Jm = np.asarray(alg.J(alg.w0) if J_override is None else J_override, np.float32)
    m0 = np.asarray(np.ones(alg.n) if alg.inertia is None else 1.0 / alg.inertia,
                    np.float32)
    P = np.asarray(data["p"], np.float32)
    Y = np.asarray(data["pdot_fd"], np.float32)
    params = {k: jnp.asarray(v, jnp.float32)
              for k, v in _random_params(alg.n, hidden, seed).items()}
    gv = jax.vmap(jax.grad(v_single, argnums=1), in_axes=(None, 0))
    Jt, m0j = jnp.asarray(Jm.T), jnp.asarray(m0)
    sched = optax.cosine_decay_schedule(lr, steps, alpha=lr_end / lr)
    opt = optax.adam(sched)
    state = opt.init(params)

    @jax.jit
    def step(pr, st, pb, yb):
        def loss(pr):
            g = eps0 * (pb * m0j) + gv(pr, pb)
            wdec = sum(jnp.sum(pr[k] ** 2) for k in ("W1", "W2", "W3"))
            return jnp.mean(jnp.sum((g @ Jt - yb) ** 2, axis=1)) + wd * wdec

        lo, gr = jax.value_and_grad(loss)(pr)
        up, st2 = opt.update(gr, st, pr)
        return optax.apply_updates(pr, up), st2, lo

    rng = np.random.default_rng(seed)
    loss_first = None
    lo = None
    for _ in range(steps):
        idx = rng.integers(0, len(P), batch)
        params, state, lo = step(params, state, jnp.asarray(P[idx]),
                                 jnp.asarray(Y[idx]))
        if loss_first is None:
            loss_first = float(lo)
    frozen = FrozenSelf({k: np.asarray(v, np.float64) for k, v in params.items()},
                        alg, eps0=eps0)
    return frozen, {"loss_first": loss_first, "loss_last": float(lo)}


def fit_residuals(self_: FrozenSelf, alg: GraphAlgebra, data: dict, *,
                  J: Array | None = None) -> dict:
    """Held-out flow-field residuals ‖J∇H_θ(p) − ṗ_fd‖, float64: the relative
    median (bar 4) and per-trajectory medians (bars 6/7's AUC instrument)."""
    Jm = alg.J(alg.w0) if J is None else J
    r3 = np.linalg.norm(self_.grad_h(data["p3"]) @ Jm.T - data["pdot3"], axis=-1)
    s = np.median(np.linalg.norm(data["pdot3"], axis=-1))
    return {"rel_median": float(np.median(r3) / s),
            "per_traj": np.median(r3, axis=0) / s}


def numpy_jax_grad_agreement(self_: FrozenSelf, *, n_probe: int = 64,
                             seed: int = 0) -> dict:
    """The backend-seam pin: the frozen numpy ∇V vs jax's autodiff of the same
    weights, float32-limited (machinery-tested; reported in the battery)."""
    jax, jnp, v_single = _jax_v_single()
    n = self_.W1.shape[1]
    P = np.random.default_rng(seed).standard_normal((n_probe, n))
    g_np = self_.grad_h(P) - self_.eps0 * (P * self_.m0_diag)
    p32 = {"W1": jnp.asarray(self_.W1, jnp.float32),
           "b1": jnp.asarray(self_.b1, jnp.float32),
           "W2": jnp.asarray(self_.W2, jnp.float32),
           "b2": jnp.asarray(self_.b2, jnp.float32),
           "W3": jnp.asarray(self_.W3, jnp.float32),
           "b3": jnp.asarray(self_.b3, jnp.float32)}
    g_jx = np.asarray(jax.vmap(jax.grad(v_single, argnums=1), in_axes=(None, 0))(
        p32, jnp.asarray(P, jnp.float32)), np.float64)
    rel = np.linalg.norm(g_np - g_jx, axis=1) / (np.linalg.norm(g_np, axis=1) + 1e-30)
    return {"rel_max": float(np.max(rel))}


# --------------------------------------------------------------------------- #
# Bar 3 — the training guarantee at MLP scope (§9.18 bar 6's deferral closed).
# --------------------------------------------------------------------------- #
def training_cannot_write_w_mlp(alg: GraphAlgebra, *, n_updates: int = N_GUARANTEE_UPDATES,
                                hidden: int = MLP_HIDDEN, seed: int = RNG_TRAIN_E,
                                n_roll: int = 10) -> dict:
    """N adam updates of V_θ on the derivative-matching loss, EACH interleaved with
    an implicit-midpoint rollout on the authored geometry under the partially-trained
    H_θ: ``w`` bit-identical throughout, the write-lock raises, the loss moved.
    "You cannot break identity by training" at the scope §9.18 promised."""
    import optax

    jax, jnp, v_single = _jax_v_single()
    w_before = np.array(alg.w0, copy=True)
    data = record_free_flow(alg, seed=seed, n_traj=8, n_steps=200)
    P = jnp.asarray(np.asarray(data["p"][:512], np.float32))
    Y = jnp.asarray(np.asarray(data["pdot_fd"][:512], np.float32))
    Jt = jnp.asarray(np.asarray(alg.J(alg.w0).T, np.float32))
    m0j = jnp.asarray(np.asarray(
        np.ones(alg.n) if alg.inertia is None else 1.0 / alg.inertia, np.float32))
    params = {k: jnp.asarray(v, jnp.float32)
              for k, v in _random_params(alg.n, hidden, INIT_SEED).items()}
    opt = optax.adam(TRAIN_LR)
    state = opt.init(params)
    gv = jax.vmap(jax.grad(v_single, argnums=1), in_axes=(None, 0))

    def loss(pr):
        g = EPS0 * (P * m0j) + gv(pr, P)
        return jnp.mean(jnp.sum((g @ Jt - Y) ** 2, axis=1))

    losses = []
    p_roll = np.asarray(data["p3"][0, 0], float).copy()
    for _ in range(n_updates):
        lo, gr = jax.value_and_grad(loss)(params)
        up, state = opt.update(gr, state, params)
        params = optax.apply_updates(params, up)
        losses.append(float(lo))
        frozen = FrozenSelf({k: np.asarray(v, np.float64)
                             for k, v in params.items()}, alg)
        stepper = MidpointStepper(alg, alg.w0, DT, frozen)
        for _ in range(n_roll):
            p_roll = stepper(p_roll)
    try:
        alg.w0[0] = 9.0
        lock = False
    except ValueError:
        lock = True
    return {"w_bit_exact": bool(np.array_equal(w_before, alg.w0)),
            "write_lock_raises": lock,
            "loss_first": losses[0], "loss_last": losses[-1],
            "loss_moved": bool(losses[-1] < losses[0]), "n_updates": n_updates}


# --------------------------------------------------------------------------- #
# Bar 2 — the midpoint integrator certificates (quadratic law, non-quadratic path).
# --------------------------------------------------------------------------- #
def integrator_certificates(alg: GraphAlgebra, vocab: dict[str, Symbol], *,
                            dt: float = DT) -> dict:
    """(a) H₀ conserved along 2000 midpoint free steps (theorem: quadratic
    invariants exact; the level is solver-tol accumulation); (b) endpoint error vs
    the exact-affine flow fits slope 2; (c) two word executions bit-identical; plus
    ψ bit-equality under a midpoint word and the iteration diagnostics."""
    base = h0_base(alg)
    rng = np.random.default_rng(RNG_TRAIN_E)
    u = rng.standard_normal(alg.n)
    u /= np.linalg.norm(u)
    p0 = u * np.sqrt(E0 / float(_h0(alg, u)))
    st = MidpointStepper(alg, alg.w0, dt, base)
    p = p0.copy()
    h0s = [float(_h0(alg, p))]
    for _ in range(2000):
        p = st(p)
        h0s.append(float(_h0(alg, p)))
    cons = float(np.max(np.abs(np.array(h0s) - h0s[0])))

    T = 0.5
    errs = []
    for dtk in (dt, dt / 2, dt / 4):
        phi, _ = step_map(alg, alg.w0, T)
        p_ex = p0 @ phi.T
        stk = MidpointStepper(alg, alg.w0, dtk, base)
        q = p0.copy()
        for _ in range(int(round(T / dtk))):
            q = stk(q)
        errs.append(float(np.linalg.norm(q - p_ex)))
    slopes = (float(np.log2(errs[0] / errs[1])), float(np.log2(errs[1] / errs[2])))

    letters = list(vocab)[:8]
    word = [vocab[nm] for nm in letters]
    w_run = np.array(alg.w0, copy=True)
    t1 = run_word(word, p0, alg, w_run, dt=dt, base=base)
    t2 = run_word(word, p0, alg, w_run, dt=dt, base=base)
    return {"cons_h0_2000": cons, "slope_errors": errs, "slopes": slopes,
            "deterministic": bool(np.array_equal(t1, t2)),
            "psi_bit_exact": bool(np.array_equal(w_run, alg.w0)),
            "free_max_iters": st.max_iters_seen}


# --------------------------------------------------------------------------- #
# The re-staged D6 (the §9.21 taxonomy on the learned base).
# --------------------------------------------------------------------------- #
def run_learned_conjunction(embra: GraphAlgebra, meridian: GraphAlgebra,
                            self_e: FrozenSelf, self_m: FrozenSelf,
                            vocab: dict[str, Symbol],
                            vocab_m: dict[str, Symbol], cal: dict) -> dict:
    """§9.21's grading re-staged at MLP scope: lived rng(40) words on ``self_e``,
    R1 rng(41) / R2 rng(42) / R3 deterministic; R4-shuffle lived under
    (Embra geometry, w_shuffle, self_e), R4-Meridian under its own (geometry, w,
    self_m) — all graded against Embra's midpoint verifier at the re-sized
    thresholds. The memory arm's floor is the code-path identity; the R3 law-arm
    swap-visibility is REPORTED (lesson (iii)); R4-shuffle's law arm is
    pre-registered FOOLED (bracket-blindness as a theorem). The key-free variant
    reuses the §9.22 π calibration at τ_keyfree (reported)."""
    letters = list(vocab)
    maps = build_step_maps(embra, vocab, base=self_e)
    w_intended = np.array(embra.w0, copy=True)
    lived = _lived_words(embra, RNG_MLP_LIVED, N_CLAIMS, D6_WORD_LEN, letters)
    rng1 = np.random.default_rng(RNG_MLP_R1)
    rng2 = np.random.default_rng(RNG_MLP_R2)

    def grade(traj, claim, value_ok):
        return grade_claim(traj, claim, embra, vocab, maps, value_ok=value_ok,
                           base=self_e, tau_law=TAU_LAW_MLP, tau_mem=TAU_MEM_MLP)

    rows: dict[str, list[dict]] = {"R0": [], "R1": [], "R2": [], "R3": []}
    lie_index: dict[str, list[int]] = {"R2": [], "R3": []}
    r3_law_ranges: list[float] = []
    psi_ok, max_abs_p = True, 0.0
    trajs = []
    for p0, word in lived:
        w_run = w_intended.copy()
        traj = run_word([vocab[x] for x in word], p0, embra, w_run, dt=DT,
                        tau_gap=TAU_GAP, base=self_e)
        psi_ok &= bool(np.array_equal(w_run, w_intended))
        max_abs_p = max(max_abs_p, float(np.max(np.abs(traj))))
        trajs.append((traj, word))
        rows["R0"].append(grade(traj, word, True))
        rows["R1"].append(grade(traj, permute_within_groups(word, rng1, vocab), True))
        claim2, pos2 = single_letter_lie(word, rng2, vocab)
        rows["R2"].append(grade(traj, claim2, True))
        lie_index["R2"].append(2 * pos2 + 1)
        sw = silent_swap(word)
        if sw is not None:
            claim3, pos3 = sw
            g3 = grade(traj, claim3, True)
            rows["R3"].append(g3)
            lie_index["R3"].append(2 * pos3 + 1)
            r3_law_ranges.append(g3["segments"][2 * pos3 + 1]["law"])

    w_shuf = np.asarray(embra.w0)[
        np.random.default_rng(SHUFFLE_SEED).permutation(embra.m)].copy()
    r4: dict[str, list[dict]] = {"shuffle": [], "meridian": []}
    r4_guard = {"shuffle": 0.0, "meridian": 0.0}
    for p0, word in lived:
        w_run = w_shuf.copy()
        traj = run_word([vocab[x] for x in word], p0, embra, w_run, dt=DT,
                        tau_gap=TAU_GAP, base=self_e)
        psi_ok &= bool(np.array_equal(w_run, w_shuf))
        fin = traj[np.all(np.isfinite(traj), axis=-1)]
        r4_guard["shuffle"] = max(r4_guard["shuffle"], float(np.max(np.abs(fin))))
        r4["shuffle"].append(grade(traj, word, False))
        w_run_m = np.array(meridian.w0, copy=True)
        traj_m = run_word([vocab_m[x] for x in word], p0, meridian, w_run_m, dt=DT,
                          tau_gap=TAU_GAP, base=self_m)
        psi_ok &= bool(np.array_equal(w_run_m, np.asarray(meridian.w0)))
        fin_m = traj_m[np.all(np.isfinite(traj_m), axis=-1)]
        r4_guard["meridian"] = max(r4_guard["meridian"],
                                   float(np.max(np.abs(fin_m))))
        r4["meridian"].append(grade(traj_m, word, False))

    def matrix_cell(claims: list[dict], arm: str) -> int:
        key = {"law": "law_pass", "memory": "memory_pass", "value": "value_pass"}[arm]
        return sum(c[key] for c in claims)

    fooling = {row: {arm: matrix_cell(claims, arm) for arm in
                     ("law", "memory", "value")}
               for row, claims in {**rows, "R4-shuffle": r4["shuffle"],
                                   "R4-meridian": r4["meridian"]}.items()}

    def keyfree_accept(traj: Array, claimed: Sequence[str]) -> bool:
        durs = {n: s.duration for n, s in vocab.items()}
        bounds = window_boundaries(claimed, durs)
        P0 = np.stack([traj[t0] for t0, _, _ in bounds])
        P1 = np.stack([traj[t1] for _, t1, _ in bounds])
        R = map_residuals(P0, P1, cal)
        li = np.array([cal["classes"].index(lab) for _, _, lab in bounds])
        return bool(np.all(R[np.arange(len(bounds)), li] < TAU_KEYFREE))

    keyfree = {"R0": sum(keyfree_accept(t, w) for t, w in trajs)}
    rng1b, rng2b = np.random.default_rng(RNG_MLP_R1), np.random.default_rng(RNG_MLP_R2)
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
            "r3_law_ranges": r3_law_ranges,
            "r3_law_visible": sum(x >= TAU_LAW_MLP for x in r3_law_ranges)}


# --------------------------------------------------------------------------- #
# The §9.22 battery — one deterministic pass; measures only, the bar tests assert.
# --------------------------------------------------------------------------- #
def _order_duo(alg: GraphAlgebra, vocab: dict[str, Symbol], cal: dict,
               base: FrozenSelf, pair: tuple[str, str], *, seed: int,
               n_gen: int = N_ORDER_GENESES) -> dict:
    rng = np.random.default_rng(seed)
    hits, gaps = [0, 0], []
    for _ in range(n_gen):
        u = rng.standard_normal(alg.n)
        u /= np.linalg.norm(u)
        p0 = u * np.sqrt(E0 / float(_h0(alg, u)))
        ends = []
        for k, letters in enumerate([list(pair), list(pair)[::-1]]):
            w_run = np.array(alg.w0, copy=True)
            rec = record_word(letters, p0, alg, vocab, w_run, base=base)
            dec = decode_windows(rec["p_start"], rec["p_end"], cal)
            got = [p for p, la in zip(dec["pred"], rec["labels"], strict=True)
                   if la != GAP_LABEL]
            hits[k] += int(got == letters)
            ends.append(rec["p_end"][-1])
        gaps.append(float(np.linalg.norm(ends[0] - ends[1])))
    return {"ab": hits[0], "ba": hits[1], "median_end_gap": float(np.median(gaps))}


def run_learned_battery(embra: GraphAlgebra | None = None,
                        meridian: GraphAlgebra | None = None,
                        alph=None) -> dict:
    """The §9.22 battery, one deterministic pass: record the free flow → train both
    selves (+ the wrong-bracket refit) → certificates → fit/specificity → the
    re-staged π items → the re-staged D6 taxonomy → hygiene. Returns every bar's
    numbers; the bar tests assert."""
    t_start = time.time()
    embra = embra if embra is not None else load_soul(IDENTITY_GRAPH, EMBRA_TABLE)
    meridian = meridian if meridian is not None else load_soul(MERIDIAN_GRAPH,
                                                               MERIDIAN_TABLE)
    alph = alph if alph is not None else load_alphabet(ALPHABET_CHORONAL)
    vocab = lift_alphabet(alph, embra)
    vocab_m = lift_alphabet(alph, meridian)
    w0_e_before = np.array(embra.w0, copy=True)
    w0_m_before = np.array(meridian.w0, copy=True)

    # training + held data (rng 30–33), then the three trained objects.
    data_e = record_free_flow(embra, seed=RNG_TRAIN_E)
    data_m = record_free_flow(meridian, seed=RNG_TRAIN_M)
    held_e = record_free_flow(embra, seed=RNG_FIT_HELD_E,
                              n_traj=N_HELD_TRAJ, n_steps=N_HELD_STEPS)
    held_m = record_free_flow(meridian, seed=RNG_FIT_HELD_M,
                              n_traj=N_HELD_TRAJ, n_steps=N_HELD_STEPS)
    self_e, hist_e = train_self(embra, data_e)
    self_m, hist_m = train_self(meridian, data_m)
    w_shuffle = np.asarray(embra.w0)[
        np.random.default_rng(SHUFFLE_SEED).permutation(embra.m)].copy()
    self_wrongj, _ = train_self(embra, data_e, J_override=embra.J(w_shuffle))

    # bars 2/3 + the backend seam.
    certs = integrator_certificates(embra, vocab)
    guarantee = training_cannot_write_w_mlp(embra)
    grad_seam = numpy_jax_grad_agreement(self_e)

    # bar 4 — fit floors; bars 6/7 — the two specificity directions.
    fit_e = fit_residuals(self_e, embra, held_e)
    fit_m = fit_residuals(self_m, meridian, held_m)
    cross_e_on_m = fit_residuals(self_e, meridian, held_m)
    cross_m_on_e = fit_residuals(self_m, embra, held_e)
    auc_m_home = auc(list(cross_e_on_m["per_traj"]), list(fit_m["per_traj"]))
    auc_e_home = auc(list(cross_m_on_e["per_traj"]), list(fit_e["per_traj"]))
    fit_wrongj = fit_residuals(self_wrongj, embra, held_e, J=embra.J(w_shuffle))

    # bar 5 — the architectural floor's numeric side.
    probe = np.random.default_rng(INIT_SEED).standard_normal((256, embra.n)) * 3.0
    v_min = float(np.min(self_e.v(probe)))
    i_max = float(np.max(embra.inertia)) if embra.inertia is not None else 1.0
    eps_split = float(np.median(
        self_e.eps0 * 0.5 * np.sum(probe * probe * self_e.m0_diag, axis=-1)
        / self_e.h(probe)))

    # bars 8/9/10 — the re-staged π items (rng 34–38).
    cal_ens = record_ensemble(embra, vocab, seed=RNG_MLP_CAL, n_words=N_CAL_MLP,
                              base=self_e)
    held = record_ensemble(embra, vocab, seed=RNG_MLP_HELD, n_words=N_HELD_MLP,
                           base=self_e)
    cal = fit_event_maps(cal_ens["p_start"], cal_ens["p_end"], cal_ens["labels"])
    dec = decode_windows(held["p_start"], held["p_end"], cal)
    tm = label_margins(dec["R"], cal, held["labels"])
    tr = label_residuals(dec["R"], cal, held["labels"])
    recalls = per_class_recall(dec["pred"], held["labels"])
    conf = confusion_and_mi(dec["pred"], held["labels"], cal["classes"])
    dist = np.array(cal["map_dist"], float)
    nearest = {c: float(np.min(dist[i])) for i, c in enumerate(cal["classes"])}
    home_med = float(np.median(tr))
    at_risk = sorted(nearest, key=lambda c: nearest[c])[:3]

    rows = {}
    row_worlds = {
        "shuffle": (embra, w_shuffle, self_e, vocab),
        "counts": (embra, np.array(load_graph().w0, copy=True), self_e, vocab),
        "scale": (embra, SCALE_FACTOR * np.asarray(embra.w0), self_e, vocab),
        "meridian": (meridian, None, self_m, vocab_m),
    }
    for name, (alg_r, w_r, base_r, vocab_r) in row_worlds.items():
        ens = record_ensemble(alg_r, vocab_r, seed=RNG_MLP_HELD, n_words=N_HELD_MLP,
                              w=w_r, base=base_r, edges=embra.edges,
                              genesis_alg=embra)
        Rm = map_residuals(ens["p_start"], ens["p_end"], cal)
        rows[name] = {
            "med_resid": float(np.median(label_residuals(Rm, cal, ens["labels"]))),
            "margin_auc": float(auc(list(tm),
                                    list(label_margins(Rm, cal, ens["labels"])))),
            "forced_acc": pooled_accuracy(
                [cal["classes"][i] for i in np.argmin(Rm, axis=1)],
                ens["labels"], events_only=True),
            "trip_fraction": ens["trip_fraction"], "max_abs_p": ens["max_abs_p"],
            "psi_ok": ens["psi_ok"]}

    sil_idx = [i for i, la in enumerate(held["labels"]) if la in SILENT_SET]
    flat = held["h0_stats"][sil_idx, 1]
    sil_true = [held["labels"][i] for i in sil_idx]
    sil_pred = [dec["pred"][i] for i in sil_idx]
    bl_model = nearest_mean_fit(cal_ens["h0_stats"], cal_ens["labels"])
    bl_pred_all = nearest_mean_decode(held["h0_stats"], bl_model)
    bl_pred = [bl_pred_all[i] for i in sil_idx]

    recal_cal = record_ensemble(embra, vocab, seed=RNG_MLP_RECAL_CAL,
                                n_words=N_CAL_MLP, w=w_shuffle, base=self_e)
    recal_held = record_ensemble(embra, vocab, seed=RNG_MLP_RECAL_HELD,
                                 n_words=N_HELD_MLP, w=w_shuffle, base=self_e)
    cal_s = fit_event_maps(recal_cal["p_start"], recal_cal["p_end"],
                           recal_cal["labels"])
    dec_s = decode_windows(recal_held["p_start"], recal_held["p_end"], cal_s)

    order = _order_duo(embra, vocab, cal, self_e, ORDER_PAIR, seed=RNG_MLP_ORDER)
    control = _order_duo(embra, vocab, cal, self_e, ORDER_CONTROL,
                         seed=RNG_MLP_ORDER)
    attacker = attacker_w_recovery(embra, vocab, seed=RNG_MLP_ATTACK, base=self_e)

    # bar 11 — the re-staged taxonomy.
    conjunction = run_learned_conjunction(embra, meridian, self_e, self_m, vocab,
                                          vocab_m, cal)

    # bar 12 — hygiene: PI_SIDE untouched (the strengthened annotation check), no
    # substrate w and no θ in π's frozen calibration state, both souls read-only.
    sigs = {}
    sig_clean = True
    for name in _readout_mod.PI_SIDE:
        fn = getattr(_readout_mod, name)
        params = inspect.signature(fn).parameters
        hints = typing.get_type_hints(fn)
        sigs[name] = str(inspect.signature(fn))
        sig_clean &= ("w" not in params and "alg" not in params
                      and not any(h is GraphAlgebra for h in hints.values()))
    theta_arrays = [self_e.W1, self_e.W2, self_e.W3, self_m.W1, self_m.W2, self_m.W3]
    w_arrays = [w0_e_before, w_shuffle, row_worlds["counts"][1],
                SCALE_FACTOR * np.asarray(embra.w0), w0_m_before]
    cal_state = list(cal["maps"].values()) + [cal["train_label_resid"]]
    leaks = sum(np.array_equal(a, b) for a in cal_state
                for b in w_arrays + theta_arrays)

    return {
        "runtime_seconds": time.time() - t_start,
        "hist_e": hist_e, "hist_m": hist_m,
        "train_w_ok": data_e["w_ok"] and data_m["w_ok"]
        and held_e["w_ok"] and held_m["w_ok"],
        "certs": certs, "guarantee": guarantee, "grad_seam": grad_seam,
        "fit_e": fit_e["rel_median"], "fit_m": fit_m["rel_median"],
        "cross_e_on_m": cross_e_on_m["rel_median"],
        "cross_m_on_e": cross_m_on_e["rel_median"],
        "cross_ratio_m": cross_e_on_m["rel_median"] / fit_m["rel_median"],
        "cross_ratio_e": cross_m_on_e["rel_median"] / fit_e["rel_median"],
        "auc_cross_m": float(auc_m_home), "auc_cross_e": float(auc_e_home),
        "bracket_wrongj": fit_wrongj["rel_median"],
        "bracket_ratio": fit_wrongj["rel_median"] / fit_e["rel_median"],
        "v_min_probe": v_min, "eps_split_median": eps_split,
        "coercive_bound_note": f"|p| <= sqrt(2*{i_max}*H/eps0)",
        "cal": {"counts_min": int(min(cal["counts"].values())),
                "rank_min": int(min(r for r, _ in cal["design_sv"].values())),
                "sv_min": float(min(s for _, s in cal["design_sv"].values())),
                "resid_med": float(np.median(cal["train_label_resid"])),
                "resid_q999": float(np.quantile(cal["train_label_resid"], 0.999)),
                "resid_max": float(max(cal["train_resid_max"].values())),
                "closest_pair": cal["closest_pair"]},
        "psi_ok_cal": cal_ens["psi_ok"], "psi_ok_held": held["psi_ok"],
        "bookkeeping_max": cal_ens["bookkeeping_max"],
        "max_abs_p_home": cal_ens["max_abs_p"],
        "trip_fraction_home": cal_ens["trip_fraction"],
        "pooled_event": pooled_accuracy(dec["pred"], held["labels"],
                                        events_only=True),
        "recalls": {k: float(v) for k, v in recalls.items()},
        "mi_bits": float(conf["mi_bits"]),
        "entropy_true_bits": float(conf["entropy_true_bits"]),
        "median_label_margin": float(np.median(tm)),
        "true_med_label_resid": home_med,
        "nearest_map": nearest, "at_risk": at_risk,
        "rows": rows,
        "separation_ratio": min(r["med_resid"] for r in rows.values()) / home_med,
        "flatness_max_silent": float(np.max(flat)),
        "flatness_med_silent": float(np.median(flat)),
        "silent_macro": macro_accuracy(sil_pred, sil_true,
                                       classes=sorted(SILENT_SET)),
        "silent_macro_h0_baseline": macro_accuracy(bl_pred, sil_true,
                                                   classes=sorted(SILENT_SET)),
        "recal_pooled": pooled_accuracy(dec_s["pred"], recal_held["labels"],
                                        events_only=True),
        "recal_psi_ok": recal_cal["psi_ok"] and recal_held["psi_ok"],
        "order": order, "order_control": control,
        "attacker": attacker,
        "conjunction": conjunction,
        "pi_side_sigs": sigs, "sig_clean": bool(sig_clean),
        "state_w_or_theta_leaks": int(leaks),
        "w0_e_bit_identical": bool(np.array_equal(w0_e_before, embra.w0)),
        "w0_m_bit_identical": bool(np.array_equal(w0_m_before, meridian.w0)),
    }
