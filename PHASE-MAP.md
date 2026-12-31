# PHASE-MAP — Governing Roadmap for `embraOS-QNM-Core`

**Status:** Adopted 2026-12-31 (per [`docs/PROJECT-AUDIT-RERAIL.md`](docs/PROJECT-AUDIT-RERAIL.md) R1, R6, R7, and William's D-1 = Option B decision).

**Authority rule (R1).** This phase map governs all roadmap sequencing across `embraOS-QNM-Core`. No session handoff or agent-written numbered queue supersedes it. Every proposed increment must diff its scope against this document; any off-map work or phase change requires explicit adoption **in a quotable written message from William** — a plan-approval click does not adopt a phase change.

---

## Architecture Target

Three co-resident components (never external prompt-only filters):

```
Input → [non-LLM Core] → [GNN Fabric] → [World-State] → [non-LLM Core] → Output
              ↑            │              │              │
              └────────────┴──────────────┴──────────────┘
```

1. **Non-LLM Core (`embraOS-QNM-Core`):** Lie–Poisson Epoch Automaton on the dual of the Dani–Mainkar graph algebra $\mathfrak{g}(G)^*$, where the parameter block $w = \text{table} \circ \text{graph}$ is conserved by state partition ($\dot{w} = 0$) and $H_\theta = \varepsilon_0 H_0 + \text{softplus}(\text{MLP})$ is learned on the arena leaf without writing $w$.
2. **GNN Fabric & World-State (`embraOS` `crates/embra-qnm` + `crates/embra-qnmd`):** 3-stratum temporal multigraph, generator cross-attention, Graph-JEPA shadow learner, and counterfactual pre-flight safety evaluator coupled to the core.
3. **Behavioral Thesis Verification:** Falsifiable tests of whether conserved $w$ and learned $H_\theta$ measurably shape emission/action statistics and resist adversarial driving under pressure (*$w$ conserved is the precondition for identity surviving, not the phenomenon*).

---

## Phase Definitions & Exit Gates

### Phase 1 — Conserved-Charge Substrate, Instruments & On-Substrate Behavioral Gate (`embraOS-QNM-Core`)

**Banked mechanism (CORE-SPEC §1–§9.22):**
- [x] **Substrate & Partition (§1–§9.18):** Dani–Mainkar graph Poisson bracket $J(w)$ on $\mathfrak{g}(G)^*$; $w$ conserved by construction under arbitrary Hamiltonian driving; exact-affine quadratic stepper.
- [x] **Verification Instruments (§9.19–§9.21):** $\pi$ input-word event-map decoder (`PI_SIDE`, $w$-free) and `D6` three-arm driven-law history verifier (law = event, memory = manner, value = charge).
- [x] **Non-Destructive Learnability & Specificity (§9.22):** Implicit-midpoint Poisson integrator on the leaf; coercive $H_\theta$ learned from free-flow trajectories with $w$ bit-identical throughout, specific to both its charge ($43\times / 22\times$) and its bracket ($18\times$).

**Phase-1 Finish-Line Conjuncts ("satisfied with the core", R7 + D-1 Option B):**
1. [x] Input-word decoder $\pi$ on $\mathfrak{g}(G)^*$ (§9.20 — *note: decodes input letters only; emission channel remains open per R2*).
2. [x] Driven-law history verifier `D6` under driving (§9.21).
3. [x] Learned $H_\theta$ at MLP scope with cross-charge and cross-bracket specificity (§9.22; driven-state coverage floor recorded).
4. [ ] **On-Substrate Behavioral Go/No-Go Gate (D-1 = Option B, decided by William 2026-12-31):**
   - **A.1 (Emission channel):** Fixed, $w$-free arena quantizer producing free-flow and driven concept-activation streams (existence/instrument).
   - **A.2 ("The charge/topology shapes the emission stream" bar):** Under matched initial conditions and identical driving words, Embra's vs. Meridian's brackets yield measurably distinct emission transition/n-gram statistics beyond a spectrum-matched label-permutation null — the first pre-registered bar capable of failing if authored topology/weights are dynamically inert in behavior.
5. [ ] **`n + m` Graph-Substrate Alphabet Act (gated by R6):** Deferred until a pre-registered behavioral consumer bar requires graph-native driving beyond the lifted 22-symbol instrument.

---

### Phase 2 — GNN-Fabric & World-State Co-Processor Integration (`embraOS` `phase2-qnm`)

- **Scope:** Pure-Rust port of the Phase-1 Lie–Poisson algebra and implicit-midpoint integrator (`crates/embra-qnm`), 3-stratum temporal relational GNN + generator cross-attention + Graph-JEPA shadow learner, loopback TLS 1.3 `embra-qnmd` co-processor (`127.0.0.1:50004`), and `embrad` / `embra-swarmd` / `embra-brain` Simplex integration.
- **Current status on `phase2-qnm`:** Experimental prototype implemented and Buildroot-packaged (`M0`–`M5` in `QNM-BRIDGE-SPEC.md`); behavioral thesis bars remain governed by Phase 1's D-1 Option B gate and Phase 3 below.

---

### Phase 3 — Behavioral Character Consequence & Adversarial Survival Under Pressure

- **Scope:** Consumes the premature Phase-3 inventory (`identity/*.graph.json`, `identity/*.table.json`, `docs/alphabet_choronal.json`) against falsifiable behavioral bars across both the substrate and the integrated Phase-2 co-processor:
  - **Character consequence (`A.3`):** Pre-registered predictions from the authoring rationale (`related_to = 0.4` background-transport bound, `contradicts = -0.6` co-activation repulsion vs. `+0.6` control, `soul_line = 3.0` inertia persistence) against spectrum-matched scrambled controls.
  - **Adversarial survival (`A.4`):** Worst-case bounded driving optimizing an input word to push Embra's emission/readout trajectory toward Meridian's; tests whether behavioral divergence retains a floor traceable to $w$ rather than collapsing while $w$ sits conserved.
  - **Blind attribution (`A.5`):** Matching behavioral statistics to graph JSONs without access to $w$.

---

## Standing Constraints (R5, R6, R8)

- **No asset without a bar (R6):** No new content authoring (symbols, graphs, weight tables, readings) is scheduled until a consumer with a pre-registered falsifiable bar exists for it.
- **Register fence (R5):** Mechanism prose, code, tests, and commit messages use the mechanism register defined in [`docs/GLOSSARY.md`](docs/GLOSSARY.md); thesis terms earn migration into mechanism prose only when a recorded bar measures the corresponding behavioral claim.
- **Session-boundary promises ledger (R8):** Every session handoff must restate any unbuilt framing from its opening or record it explicitly deferred/dropped with a reason.
