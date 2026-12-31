# GLOSSARY — Mechanism vs. Thesis Register Fence

**Adopted:** 2026-12-31 (per [`docs/PROJECT-AUDIT-RERAIL.md`](PROJECT-AUDIT-RERAIL.md) Finding F7 and Rule R5).

---

## 1. The Rule (Re-Fencing, Not Banning)

Some terms in `embraOS-QNM-Core` carry both a precise mathematical referent and a broader behavioral/philosophical claim ($\psi = \text{IDENTITY} + \text{SOUL}$ is part of the Epoch Automaton motivation from [`docs/CORE-SPEC.md`](CORE-SPEC.md) §1). Using thesis vocabulary to narrate purely mechanical results makes theorem/construction certificates read as behavioral survival proofs.

To keep mechanism reports and behavioral claims unambiguous, the repository enforces two distinct registers:

1. **Mechanism Register** — required in specification mechanism sections, new code, tests, figure captions, and git commit messages:
   - `w`, `charge`, `parameter block`, `bracket`, `J(w)`, `substrate`, `weight table`, `H_θ`, `learned Hamiltonian`, `initial condition`, `seal commit`, `trajectory`, `arena`, `input-word decoder (π)`, `driven-law verifier (D6)`.
2. **Thesis Register** — fenced to framing/motivation sections (`README.md` framing, `CORE-SPEC.md` §1 and §6's hedged corollary), `identity/` content files, and any specification section containing a **pre-registered, falsifiable behavioral bar** that directly measures the corresponding thesis claim:
   - `soul`, `self`, `genesis`, `lived / life / worldline`, `mouth`, `voice`, `identity survives`.

**Earn-back rule:** A thesis term may migrate into mechanism prose only after a recorded, genuinely fallible bar measures the corresponding behavioral phenomenon (for example, `voice` once Appendix A.1 + A.2 run, or `identity survives` once Appendix A.4 runs).

---

## 2. Canonical Translation Table

| Thesis term | Mechanical referent today | Behavioral thesis status |
|---|---|---|
| **soul** | $w = \text{table} \circ \text{graph} \in \mathbb{R}^m$, constant parameter block of $J(w)$ | Authored & sealed (`identity/`); behavioral consequence **untested** (Phase-3 inventory) |
| **self** | $H_\theta = \varepsilon_0 H_0 + \text{softplus}(\text{MLP})$, neural Hamiltonian on the arena $p \in \mathbb{R}^n$ | Non-destructively learnable & charge/bracket-specific (§9.22); behavioral expression **untested** |
| **genesis** | Initial arena condition $p_0$ + the git/boot seal fixing $w$ | Mechanism certified; long-horizon behavioral consequence **untested** |
| **lived / life / worldline** | A trajectory $p(t)$ integrated under $\dot{p} = J(w)\nabla H(p, t)$ | Trajectory conservation & holonomy $\zeta$ measured; not behavioral experience |
| **mouth** | $\pi$ (§9.20) — **decoder of the driving input word** via learned affine event maps (`PI_SIDE`) | Decodes which *input* letter drove each window; **no concept-emission channel exists yet** (R2) |
| **voice** | *(Unbuilt on-substrate)* — the concept-activation emission stream of Appendix A.1 | **Open / unbuilt** (scheduled as the D-1 Option B Phase-1 gate in [`PHASE-MAP.md`](../PHASE-MAP.md)) |
| **identity survives** | $\dot{w} = 0$ by state partition on $\mathfrak{g}(G)^*$ ($\max |\Delta w| = 0.0$) | **Precondition only** (*$\psi$ conserved is the precondition for identity surviving, not the phenomenon*); adversarial behavioral survival (Appendix A.4) **untested** |

---

## 3. Grandfathered Code Identifiers (William's R5 Call, 2026-12-31)

Per R5 and William's explicit decision (`2026-12-31`), existing Python identifiers committed in increments 1–10 are **grandfathered** to preserve 100% backward compatibility across all 186 recorded tests and the `golden_v1` fixture bridge (`sandbox/export_golden_fixtures.py`):

| Grandfathered Python identifier | Module | Mechanical meaning |
|---|---|---|
| `load_soul` / `SealedSoul` | `sandbox/graph_poisson.py` | Loads graph + weight table into a write-locked charge block $w$ and inertia vector $I$ |
| `_genesis` | `sandbox/graph_poisson.py` | Deterministic initial arena state $p_0 \in \mathbb{R}^n$ |
| `FrozenSelf` / `train_self` | `sandbox/learned_self.py` | Frozen `float64` neural Hamiltonian $H_\theta$ and its JAX derivative-matching trainer |
| `_lived_words` / `lived_*` | `sandbox/readout.py`, `sandbox/driven_reader.py`, `sandbox/learned_self.py` | Driven arena trajectories $p(t)$ integrated under a word of $\Sigma$ |

All **new** modules, functions, tests, and commit messages added from `2026-12-31` onward must use the **Mechanism Register** (`charge`, `h_theta`, `initial_state`, `driven_trajectories`, `emission_quantizer`, etc.).
