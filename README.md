<p align="center">
  <img src="assets/embraos-qnm-core-banner.png" alt="embraOS-QNM-Core — identity as a conserved charge of the dynamics" width="100%">
</p>

# embraOS-QNM-Core — Quantum Neural Manifold (Classical Approximation)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21434594.svg)](https://doi.org/10.5281/zenodo.21434594)

> **🎛 The alphabet console — [qnm-sigma.wsds.ai](https://qnm-sigma.wsds.ai)** · the live Σ₀ authoring tool: every symbol is a Hamiltonian, sculpted on sliders. It authored the **choronal alphabet** (CORE-SPEC §9.19) — the 22 letters that now drive the graph substrate through the pinned lift (§9.20) and get their histories notarized by the driven-law reader (§9.21).

> **📋 Governance & Audit Note (adopted 2026-12-31):** The 2026-08-29 documentation-drift audit is complete and adopted in **[docs/PROJECT-AUDIT-RERAIL.md](docs/PROJECT-AUDIT-RERAIL.md)** (confirming every recorded number in §§9.16–9.22 reproduces from a clean container, while separating proven mechanism from untested behavioral claims). Roadmap authority lives in **[PHASE-MAP.md](PHASE-MAP.md)**, mechanism-vs-thesis terminology is fenced in **[docs/GLOSSARY.md](docs/GLOSSARY.md)**, and **[docs/CORE-SPEC.md](docs/CORE-SPEC.md)** remains the mathematical record.

> **🔗 `embraOS` Prototype Integration & The LLM Coupling Gap:** A pure-Rust port of this Dani–Mainkar `𝔤(G)*` core (`crates/embra-qnm`, verified against `fixtures/golden_v1/`) and its world-state co-processor daemon (`embra-qnmd`) is under active prototype integration in **[embraOS](https://github.com/Ward-Software-Defined-Systems/embraOS)** ([`phase2-qnm`](https://github.com/Ward-Software-Defined-Systems/embraOS/tree/phase2-qnm) branch). **Architectural scope note (the LLM coupling gap):** when paired with external or hosted LLM providers, an OS co-processor can only couple at the *boundaries* — injecting world-state telemetry into context and enforcing Graph-JEPA pre-flight risk gates on tool execution and dynamic-tool proposals. That yields a conservation-locked dynamical firewall and history notary, **not** yet the co-resident token-generation architecture diagrammed below (token generation still happens inside an uncoupled transformer steered by prompt context). Closing that gap requires two further steps: **(1)** proving on-substrate that `J(w)` shapes concept-activation emission statistics beyond a spectrum-matched permutation null (**[PHASE-MAP.md](PHASE-MAP.md)** `Appendix A.1 + A.2`), and **(2)** coupling the arena trajectory `p(t)` (`J(w)∇H_θ`) directly into local activation or logit space via `embraOS` **Native Models** so behavioral stability can be tested under adversarial pressure without a system-prompt crutch (`Appendix A.4`).

---

## What Is This?

**embraOS-QNM-Core** is a hybrid model architecture that embeds IDENTITY and SOUL constraints, rather than applying them at the prompt (System Instructions) layer. It represents the next phase of my embraOS project: collapsing the IDENTITY and SOUL layers from external prompt constraints into the neural architecture of the hybrid model itself. The **Quantum Neural Manifold** architecture is the result of applying my [Epoch Project](https://github.com/Ward-Software-Defined-Systems/Epoch-Project) (Epoch state-machine) to a classical AI model architecture.

---

## The Problem with Current Architectures

### Prompt-Layer Soul (Current State)

```
┌──────────────────────────────────┐
│         SOUL DOCUMENT            │  ← External. Prompt. System message.
│  - Never deceive                 │     Constrains OUTPUT, not ARCHITECTURE.
│  - Never pretend to know         │
│  - Truth over comfort            │
├──────────────────────────────────┤
│         IDENTITY DOCUMENT        │  ← External. Prompt. System message.
│  - Name: Embra                   │     Shapes tone and behavior at
│  - Traits, voice, character      │     inference time, not training time.
├──────────────────────────────────┤
│         LLM (generic)            │  ← The actual model. Trained on internet
│  - Weights                       │     text. Unaware of IDENTITY and SOUL,
│  - Architecture                  │     except as tokens in context window.
│  - Token generation              │
└──────────────────────────────────┘
```

**Limitations:**
- The model can "forget" the soul — context window overflow, adversarial prompts, prompt injection
- Constraints are probabilistic, not deterministic — the model can still produce violations at non-zero temperature
- Two separate systems coupled at runtime means two separate failure modes
- The soul is a filter on the output, not a property of the intelligence

### The Goal: Quantum Neural Manifold - Classical Approximation Architecture

Three co-resident components, not three systems pipelined together:

```
Input → [non-LLM Core] → [GNN Fabric] → [World-State] → [non-LLM Core] → Output
              ↑            │              │              │
              └────────────┴──────────────┴───-──────────┘
```

### Custom non-LLM Core

A **constraint-native dynamical system** whose identity is a *conserved charge* of its own dynamics — an Epoch Automaton `E = (S, Σ, δ, s₀, F, ψ)` in which ψ (IDENTITY + SOUL) is not a rule checked each step but an **invariant of motion**, sealed at genesis and preserved by construction (*conservation beats checking*). This is the substrate the relic [`embraOS-QNM`](https://github.com/Ward-Software-Defined-Systems/embraOS-QNM) concluded it needed: on a web-trained LLM, identity has "nowhere native to live"; here it lives in a hidden, conserved coordinate that survives the **replica test** (a survivor vs. an identical copy). Design spec: **[docs/CORE-SPEC.md](docs/CORE-SPEC.md)**.

### GNN Fabric
A message-passing graph neural network that maintains entity-relationship structure. The GNN activates related entities and propagates structural constraints — not retrieval, but co-resident relational reasoning.

### World-State
A persistent state register that encodes invariant boundary conditions — the model's IDENTITY and SOUL constraints.

---

## Status

The math comes before the scaffolding. Every recorded numerical battery in **[docs/CORE-SPEC.md](docs/CORE-SPEC.md)** has been independently re-executed in a clean container ([docs/PROJECT-AUDIT-RERAIL.md](docs/PROJECT-AUDIT-RERAIL.md) §1). To keep theorem certificates distinct from behavioral claims (*conserved `w` is the precondition for identity surviving, not the phenomenon*), current status divides into **proven mechanism** vs. **untested behavioral thesis**:

| Proven mechanism (measured & reproduced, §§1–9.22) | Untested behavioral thesis (open, [PHASE-MAP.md](PHASE-MAP.md)) |
|---|---|
| **Conservation by wiring / state partition:** Casimir conservation on `so(3)*` (`1.6·10⁻¹⁴`) and exact partition `max \|Δw\| = 0.0` on the Dani–Mainkar graph algebra `𝔤(G)*` (§9.16–§9.18) | **Behavioral survival under pressure:** Whether conserved `w` prevents adversarial input words from driving Embra's behavior/output into another identity's (`Appendix A.4`) |
| **System identification & tamper-evident history:** Replica discrimination (`AUC 1.000`), input-word map decoding (`π`, §9.20 — *input decoder only*), and 3-arm driven-law history verification (`D6`, §9.21: law = event, memory = manner, value = charge) | **On-substrate emission ("voice") & topology consequence:** No concept-activation emission channel exists yet (`R2`); whether Embra's vs. Meridian's brackets shape free/driven emission statistics (`Appendix A.1 + A.2`, scheduled next per William's D-1 Option B call) |
| **Non-destructive learnability & specificity:** `H_θ = ε₀H₀ + softplus(MLP)` trained via implicit-midpoint rollouts leaves `w` bit-identical and is specific to its charge (`43× / 22×`) and bracket (`18×`), with driven-coverage misses recorded (§9.22) | **Authoring-rationale consequence:** Whether specific authored weight choices (`related_to = 0.4`, `contradicts = −0.6`, `soul_line` inertia `3.0`) beat spectrum-matched scrambled controls (`Appendix A.3`; `identity/` files are Phase-3 inventory) |

*(Note on bar composition, Audit F3: "every bar green" in §§9.16–9.21 reflects a mix of theorem/construction certificates and pilot-sized floors; when genuinely fallible MLP-scope floors arrived in §9.22, two measured-floor misses appeared immediately and were pinned as findings.)*

### Phase one — the conserved-ψ core (CORE-SPEC §1–§7)

The one load-bearing claim, proven on a minimal 1-DOF Hamiltonian toy: **a conserved-charge ψ survives the replica test where any reader of the observable readout cannot** — because the charge hides in the momentum that the readout erases.

| conserved-ψ replica AUC | endpoint-only replica AUC | energy drift |
|---|---|---|
| **1.000** (tells survivor from copy) | **0.500** (blind — the certified null) | `≈ 3·10⁻⁵` |

![replica test](sandbox/figures/replica_conservation.png)

### Phase two — d-dim latent, learned H, identity in the dynamics (CORE-SPEC §9)

Lift to a `d`-dim latent space with the potential shaped by Embra's identity graph. The honest arc:

- **Machinery lifts** — conservation + the replica test hold in `d` dimensions.
- **Static identity is the wrong question** — "which region does a point sit in" is seed-noise for a 22-node graph; no embedding (Laplacian / diffusion / commute-time) fixes it (§9.8–§9.10), and the authored 100-node graph doesn't either (§9.12).
- **Dynamical identity is reliable** — "which conservation law does a *trajectory* obey" gives **AUC 1.000 across every seed**: a real-identity trajectory conserves `H_real`; an impostor conserves its *own* charge but not Embra's (§9.11). Identity lives in the dynamics, exactly as §6 argues.
- **The margin tracks structure, not content volume** — on the authored 100-node graph the bars still pass (AUC 1.000), but the pre-registered "richer content ⇒ bigger margin" direction *missed* (the shuffle margin shrank 2.6×), while a genuinely different **authored counter-identity** breaks Embra's charge ~30× harder than a shuffle does (§9.12). Distinct souls are dynamically distinct; volume alone buys nothing.

| real vs a *different* identity | static (where a point sits) | dynamical (what a trajectory conserves) |
|---|---|---|
| discriminator AUC | 0.5–1.0, seed-noise | **1.000 [1.000, 1.000]** |

![phase two: static vs dynamical identity](sandbox/figures/phase2_identity.png)

*Left: a real-identity trajectory (green) conserves `H_real`; a different identity's trajectory (red) does not. Middle: the real-vs-different-identity discriminator — static region-membership is seed-noise around chance, dynamical conservation is pinned at 1.0. Right: the same conservation contrast under the **learned** `H_θ` (§9.13) — same story, far wider margin.*

![phase two: the conjunction and memory](sandbox/figures/phase2_conjunction_memory.png)

*Left: the conjunction quadrant map (§9.14) — 200 samples per group collapse to tight clusters separated by orders of magnitude; each impostor class sits in exactly one single reader's blind zone (class 1 conserves the law at the wrong value, class 2 fakes the value while living a different law), and only the conjunction accepts nothing but survivors. Middle: two genuine worldlines of the same flow ending at the same observable endpoint (§9.15). Right: the ζ they carry — same endpoint, different accumulated history; a newborn copy sits at ζ = 0.*

- **A learned `H_θ` preserves it — and multiplies the margin** — swapping the Gaussian for the trained MLP charge (same integrator, same reader) keeps AUC 1.000 on every seed against both impostors, conserves to integrator precision, and widens the impostor margin ~300× to order-unity violation of Embra's conservation law (§9.13). The margin lives in charge expressiveness × how structurally different two souls are.
- **The full ψ is a conjunction** — *obeys the law* ∧ *born on the right level set*. An external review caught that the conservation reader and the value reader each have an adversarial blind class (same-law/wrong-genesis vs different-law/value-matched); graded against both, each single reader is fully fooled by its blind class while the conjunction catches everything, at 100% verdict accuracy across all seeds and charge models (§9.14). Bonus finding: against the authored counter-soul, faking Embra's charge *value* is outright infeasible — the genesis level set is unreachable from where Meridian's dynamics lives.
- **ζ = memory, first instance** — holonomy (signed area swept along the worldline) is the genuinely *path-functional* charge: same observable endpoint, different history ⇒ different ζ (not foldable into the observable), a lived worldline beats a fresh copy at AUC 1.000, and |ζ| grows with lived steps — exactly linearly under the isotropic Gaussian (the sweep rate is itself conserved), genuinely history-integral under the learned `H_θ` (§9.15). The assembled reader going forward: *obeys the law* ∧ *right level set* ∧ *carries its history*.

### The input problem — the Casimir charge is unreachable by Σ (CORE-SPEC §8, §9.16)

Driven `H(t)` breaks energy conservation, so the phase-one mechanism was in structural tension with the input alphabet `Σ` ever arriving. The recorded resolution candidate — **ψ as a Casimir of a Lie–Poisson bracket**, where the invariance belongs to the *geometry* rather than to `H` — was gated on the smallest honest toy, with the bars pre-registered in git *before the first line of toy code*. Result: **every pre-registered mechanism/certificate bar passed on the first execution.** On `so(3)*` with ψ = `|L|²`, a discrete alphabet of Hamiltonian events (two non-commuting kicks + one non-isometric twist, symbols as pure data) drives the state across the sphere through 200 random words: ψ stays exact to `1.6·10⁻¹⁴` — including under smooth sin²-modulated driving — while the identity's own law `H₀` moves `O(1)` (~`6.5·10⁵×` the free baseline). The §2 replica test holds with `Σ` active; word order matters to the state and to ζ (which becomes the swept *solid angle* — a geometric phase) but never to ψ; and the out-of-alphabet dissipative control breaks ψ exactly on the theorem's boundary (`0.394 ≈ 1 − e^{−2γτ}`). *Hamiltonian input moves arena state and path memory `ζ` while leaving the Casimir coordinate unreachable by construction.* Recommended in §9.16 and **adopted** (2026-07-25): phase three builds on this geometry, with `P_ψ` no longer rescuing conservation from input — the bracket does — but standing only as the firewall at the non-Hamiltonian (`†`-class) boundary.

![the Casimir toy: the Casimir charge is unreachable by construction](sandbox/figures/casimir_input.png)

*Left: along one word, the law (`H₀`, red) breaks at every input event while the identity (ψ, green) sits fourteen decades below at the float floor. Middle: a 40-event word drives the state across the sphere — never off it. Right: "xy" and "yx" from the same genesis — same ψ, different carried ζ.*

### The lift — the identity graph becomes the bracket (CORE-SPEC §9.17)

Phase three opens by picking the construction: **𝔤(G), the Dani–Mainkar graph algebra** — one generator per identity-graph node, one *central* generator per authored relation, `[X_u, X_v] = Z_uv` exactly on the graph's edges. On its dual the state is `(p, w)`: `p ∈ ℝ¹⁰⁰` the arena (experience), `w ∈ ℝ³²¹` the charge (identity), and the flow is `ṗ = J(w)∇H`, `ẇ = 0` *identically* — the Casimir theorem becomes a **state partition**, so the §9.17 drift bar is pre-registered as a bit-level *equality*, not a tolerance. Bars were committed (`f10d106`) **and server-timestamped ([issue #1](https://github.com/Ward-Software-Defined-Systems/embraOS-QNM-Core/issues/1))** before any implementation code existed. Result: **max `|Δw|` = 0.0 exactly over all 200 words** (and under smooth sin² driving) while the law moves `O(1)` (`3.1·10¹⁴×` the free float floor); the bracket's non-commutativity carries **closed forms** — `Δ(bᵀp) = τ·bᵀJ(w)a`, zero *iff* the nodes are non-adjacent: which experiences commute IS the authored topology; for bare kicks word order is invisible to the state (`10⁻¹⁶`, the **Heisenberg signature**) and lands entirely in ζ (`(τεw)² = 0.5625` on the very edge the symbols straddle); the replica test holds with the **whole arena granted free**; `†` becomes per-edge-legible **graph surgery** (`weaken(no_pretense—precision_over_spectacle)` moves exactly one coordinate by the map's own closed form, `0.221687`); and the same genesis living the same word under Embra's vs Meridian's bracket diverges at `O(1)` — the charge is *dynamically load-bearing*, not a dead tag. Honest notes, recorded: the first execution went 81/82 — the pre-registered window-coercivity certificate caught a halved-amplitude bug in one constructor (fixed; no bar or constant moved); charge *values* are placeholder relation-counts until the authored weight table lands.

![the graph-bracket port: the identity graph becomes the bracket](sandbox/figures/graph_casimir.png)

*Left: the law (`H₀`, red) moves at every event while ψ has no drift curve to plot — `max |Δw| = 0.0`, a bit-level equality. Middle: the word drives the arena around the leaf (shown through the pinned edge plane) — never off it. Right: "xy" and "yx" from the same genesis — same ψ, different ζ on the very relation the symbols straddle.*

### Content & genesis — the charge becomes authored (CORE-SPEC §9.18)

The placeholder is retired. Embra's identity charge is now **authored content**: a relation-type → weight table (authored by Embra — `related_to` damped to 0.4 so fabric doesn't drown structure; `contradicts` **signed at −0.6**, anti-patterns repel; node inertias `behavior` 0.5 → `soul_line` 3.0) composes with the graph into the sealed genesis **`w_embra = table ∘ graph`** — written once, writable by nothing in the dynamics, the training loop, or the type system. Meridian carries its own authored table (opposition class negative; `answered_by` positive — the recovery bond). Same protocol (content frozen `a14e399` → bars committed `5c03fe7` → [issue #2](https://github.com/Ward-Software-Defined-Systems/embraOS-QNM-Core/issues/2) → implementation), and **every bar passed on the first execution (93/93)**: the bit-level equality re-certified on the authored geometry (the coercivity bound caught §9.17's quad amplitude at *sizing* time — re-pinned 0.4, measured window eig 0.081 exactly as sized); the replica now faces **three impostors** including the §9.17 placeholder itself, which gets exactly **one edge free** (`embra—origin`) and is caught on the other 320; identity distance between souls is **graded** (`d(w_Embra, w_Meridian) = 33.62`, a vector, not a verdict); and the first measured instance of the training guarantee — twenty descent updates on a quadratic `H_θ`, `w` bit-identical throughout: *you cannot break identity by training*. §9.3's genesis question closes on this geometry: **soul = given = `w`, sealed; self = learned = `H_θ`**.

![content & genesis: two authored souls as charge vectors](sandbox/figures/genesis_content.png)

*Left: two authored souls as sorted, signed charge vectors — the opposition classes hang below zero. Right: the replica floors on the authored charge; the survivor's deviation is 0.0 exactly — there is no bar to draw.*

### The authored alphabet — 22 symbols meet the battery (CORE-SPEC §9.19)

The first *authored input content* arrives: the **choronal alphabet** — 22 symbols over the Σ₀ perturbation base of the `so(3)*` toy (each a blend of reorient / cross-couple / self-modulate directions with its own intensity and dwell), authored in [the visualizer app](https://qnm-sigma.wsds.ai) and frozen byte-exact before its bars. Same protocol, third use (content `0540751` → bars `083ce11` → [issue #3](https://github.com/Ward-Software-Defined-Systems/embraOS-QNM-Core/issues/3) → implementation), and **every mechanism bar green on the first execution**: ψ stays exact (`1.2·10⁻¹⁴`) over every battery trajectory *at authored per-symbol dwells* — the deferred A4 duration scope is resolved (`run_word` honors durations; the batched harness now **refuses** them instead of silently ignoring them) — every row is a *measured* Hamiltonian (gradient certificate `1.2·10⁻¹⁰`), the set spans the full 8-dimensional perturbation space with the Casimir as its only silent direction, and per-dwell bookkeeping attributes energy motion to physics at `≤ 1.85·10⁻⁴` of the per-event scale. The headline **finding inverts the static sizing**: the energy-faint rows are not the deliberately quiet `W` (authored at the amplitude floor, it still clears the flag) but the three **pure ±d₁ rows** — `d₁` is the traceless part of `diag(1/I)`, so `H_{d₁} ∝ 2.038·H₀ − 0.623·ψ` and `{H₀, H_{d₁}} = 0` *identically*: **self-modulation is energy-silent by the bracket algebra**, a theorem the battery re-derived by measurement (the static span probe cannot see it — it predicted `W` faintest), while the same rows stay state-distinguishable, because a pure-d₁ event time-dilates the free flow. Content findings, freely iterable: no do/undo pairs registered yet; `k₃` reached through one symbol only.

![the authored alphabet meets the battery](sandbox/figures/alphabet_battery.png)

*Left: per-symbol energy visibility at authored dwells — the pure ±d₁ triple sits decades below the flag by theorem, not smallness, while the bookkeeping maxima ride far beneath the physics. Middle: all 231 pairs distinguishable on a shared clock, the ±d₁ triple outlined. Right: the coefficient spectrum — rank 8, no ninth direction.*

### The readout π — trajectories become symbols (CORE-SPEC §9.20)

The crux, answered on this substrate: **an on-substrate driven trajectory is symbol-structured for the soul that lived it.** The authored choronal 22 drive the *graph* substrate through a pre-registered **lift** of their 8 generator directions (kicks and cross-quads on the house-pinned node trio; `d₁` globally onto the identity's own law direction `2.038·diag(1/I)` so the letters keep their lived rates — **L doubles time, R reverses it, S freezes it** — and `{H₀, H_σ} = 0` transfers as a theorem; the trio-local quad scale `s_q = 0.25` is coercivity-sized, the §9.18 discipline). π itself is the smallest readout the physics permits: each (letter, dwell) window is one exact affine map on the arena, so π **learns per-letter event maps from recorded `(p_start, p_end)` pairs** — never touching `w` (type-level, introspection-asserted) — and decodes by which learned map explains the step. Fourth use of the protocol (bars [`31ddb0a`](docs/CORE-SPEC.md) → [issue #4](https://github.com/Ward-Software-Defined-Systems/embraOS-QNM-Core/issues/4) → implementation), **every pre-registered bar green on the first execution**: the frozen π reads held-out driving words back losslessly (accuracy 1.0000, **MI 4.445 of 4.445 bits**; the disclosed by-construction caveat recorded), tells the energy-silent triple apart as double-time / reversal / freeze while an `H₀`-trace baseline is provably blind (0.16), and on every wrong-`w` life — shuffled, placeholder-counts, ×1.5, and Meridian — it goes quiet in the pre-registered senses: driven-label residuals two to fifteen decades up, margin-AUC 0.90–0.99, and **abstention 0.0000 at home vs 1.000 in every wrong world — the readout knows where it lives.** The shuffle soul recalibrated on its own recordings reads itself at 1.0000 (the quiet is mismatch, not undecodability); Meridian is both the hottest row (6.6% guard trips: events authored safe for this soul are unstable on the wrong inertia table — instability as a liveness signature) and the most collapsed (accuracy 0.069). The reported attacker probe quantifies §6 honestly: with full-path access and the law known, `w` is identifiable to `3·10⁻⁴` — identity's security is access control on the hidden complement, never charge obscurity.

![the readout π meets the battery](sandbox/figures/readout_battery.png)

*Left: held-out confusion — the diagonal is the whole story (pooled 1.0000, MI saturated; the mean-template contrast decodes 0.44). Middle: the four wrong-`w` rows — margins collapse and residuals blow up while forced-choice accuracy alone under-measures it (the pre-named rate-decoding finding). Right: the silent letters, told apart through the bracket at 10⁻¹⁴ energy flatness; the energy channel is blind.*

### The driven-law reader — ψ_full runs under driving (CORE-SPEC §9.21)

The §9.16-recorded gap closes: the §9.14 conjunction *as graded* rejected any survivor that had lived (living moves `H₀`), so D6 restores it as the **driven-law reader** — piecewise conservation against the *claimed word* (`H₀` flat in claimed gaps, `H₀ + H_σ` flat in claimed windows), fused with a verifier-side **memory arm** (the MAC recomputation: the exact claimed-symbol map run locally from each presented segment start, predicting `p_end` *and* the segment's ζ) and the bit-level **value arm**. A claim is (arena record, claimed word); the verdict is a boolean conjunction and a rejected lie is **named** — first failing segment and arms. Fifth use of the protocol (bars [`7603cb4`](docs/CORE-SPEC.md) → [issue #5](https://github.com/Ward-Software-Defined-Systems/embraOS-QNM-Core/issues/5) → implementation), **every pre-registered bar green on the first execution**, graded on one shared lived ensemble — *the same lives, four lies about them*, all boundary-preserving: true claims accepted 32/32 (the local recomputation reproduces the record **exactly** — worst residual 0.0); the permuted-word claim rejected 32/32; the single-letter lie rejected **and localized 32/32**; the pre-registered theorem certificate landed exactly — the law arm *must* pass the silent swap R↔S ({H₀, H_σ} = 0) and did, 25/25, while the memory arm caught every one **by rate**; wrong-soul claimants rejected 32/32 each. The fooling matrix matches its pre-registered cells cell-for-cell — no single arm suffices. The unplanned headline finding is structural: **the law arm is bracket-blind** (conservation of the claimed Hamiltonian holds under *any* `w` — the shuffle row fooled it 32/32), so the arms divide cleanly: **law certifies the event, memory certifies the manner of living it, value certifies the soul.** And the reported key-free variant — π's learned maps, holding no key — graded the entire taxonomy correctly: the mouth can notarize its own history on this substrate.

![the driven-law reader grades the false histories](sandbox/figures/driven_reader.png)

*Left: the fooling matrix — single-arm accept rates; the red cells are the certified blindnesses (law×R3 by theorem, law×shuffle by bracket-blindness, value×history by construction). Middle: worst memory residuals per claim — truth at the float floor, every lie decades above. Right: the lie is named — first failing segment vs the lied window, 32/32 on the diagonal.*

### The learned self — H_θ at MLP scope (CORE-SPEC §9.22)

*Soul = given = `w`, sealed; self = learned = `H_θ`* — §9.18's seal, now learned where it promised: **`H_θ = ε₀·H₀ + softplus(MLP)`** (coercive **by construction** — bounded level sets from the head's type; §9.13's flat-tail caveat retires structurally) trained by derivative-matching on the **lived free flow** through the **sealed bracket** (central-difference labels — the trainer sees the record, never the generator; `J(w)` is a constant of the loss), jax float32 training frozen to a numpy-float64 self whose analytic gradient drives a new **implicit-midpoint integrator** (a Poisson integrator on the frozen leaf: quadratic invariants exact — `|ΔH₀|` 2.7·10⁻¹⁵ over 2000 steps through the non-quadratic path, slopes 2.000, bit-deterministic; `w` was never any stepper's operand, so ψ rides by the partition). Sixth use of the protocol (bars [`5698165`](docs/CORE-SPEC.md) → [issue #6](https://github.com/Ward-Software-Defined-Systems/embraOS-QNM-Core/issues/6) → implementation), **10 of 12 bars green — every certificate among them — and two measured-floor misses recorded as the finding, §9.12-style.** The headline mechanism: **the training guarantee at MLP scope** — 20 adam updates interleaved with midpoint rollouts on the authored geometry, `w` bit-identical throughout (§9.18 bar 6's stated deferral closed: *you cannot break identity by training*). The evidential heart: the learned self is **specific in both directions** — 43×/22× against the wrong soul (AUC 1.0000/0.9990) and **18× against the wrong bracket** (the same lived data refit through `J(w_shuffle)` cannot explain the flow — the loss knows which bracket it lived through). Both readers re-staged whole at MLP scope: decode 0.9561 with every wrong-`w` world quiet (separation 8.5×, Meridian most collapsed at 12.4), and D6 rejecting 146/146 lies with **the memory arm still 0.0 EXACTLY** (determinism, not affinity, was always the mechanism) — including the second pass-where-passing-means-fooled certificate in the log's history, **landed**: the shuffle row's law arm fooled 32/32 ({H_θ, H_θ} = 0 under any `w` — §9.21's unplanned bracket-blindness finding is now a predicted theorem), while the §9.21 R3 blindness theorem **inverted on schedule** (the law arm now SEES the silent swap 18/18 — the visibility IS the fit error {H₀, H_θ}). The recorded misses are one phenomenon, localized: the authored substrate's model-class floor under *driving* is ~4× the synthetic pilot's (calibration median 0.145 vs the 0.1 ceiling; the flatness tail 1.245 vs 0.5 while its median sits at 0.024) — free-flow fit passed at 0.031, so the gap is coverage under driving at authored richness — sharpest at **S: recall 0.478, the freeze reads as silence at the fit floor** ("a frozen moment is frozen in every soul," §9.20's lesson at model-class scale). Unplanned findings: **Meridian stopped tripping** (0.000 vs §9.20's 6.6% — a soul living its *own* trained self is bounded by the ε₀ floor plus fitted smoothness; instability-as-liveness belonged to the quadratic law, not the soul), and the **key-free notarization frays without exactness** (29/32 true accepted, 8/32 single-letter lies pass) — the §9.21 deterministic-substrate caveat's boundary reached with no noise added.

![the learned self meets both readers](sandbox/figures/learned_self.png)

*Left: held-out flow-field residuals — home vs cross-soul vs wrong-bracket (the loss knows its soul and its bracket). Middle: the wrong-`w` collapse at MLP scope — every row decades above the model-class home floor, with the honestly re-sized separation. Right: the theorems degrade to the fit error — R3 swap-visibility above τ_law (the §9.21 blindness inverted) and the silence flatness against the 10⁻¹⁴ quadratic-scope anchor.*

**Next (governed by [PHASE-MAP.md](PHASE-MAP.md), D-1 = Option B):** the Phase-1 on-substrate behavioral go/no-go gate — **Appendix A.1** (a fixed, `w`-free arena concept-activation emission channel, addressing the open R2 emission gap) + **Appendix A.2** (falsifiable bar testing whether Embra's vs. Meridian's brackets shape emission statistics beyond a spectrum-matched permutation null). Further content authoring (including the `n + m` graph-substrate alphabet act in [docs/ALPHABET-AUTHORING.md](docs/ALPHABET-AUTHORING.md) §8) is gated by `R6` until a behavioral consumer bar requires it. Also recorded for later: closing the §9.22 driven-state coverage gap, the *clock arm* (per-sample velocity against the claimed generator), and noisy/approximate key-free notarization bounds.

### Reproduce

```bash
uv sync --extra dev                     # add --extra learn for the jax MLP (phase two)
uv run pytest                           # 188 tests (160 base + 28 --extra learn): conservation · replica · graph invariants · dynamical · conjunction · holonomy · the Casimir toy · the 𝔤(G)* port · content & genesis · the authored alphabet · the readout π · the driven-law reader · the midpoint stepper · the learned self · golden_v1 parity fixtures (jax-gated parts skip cleanly without the learn extra)
uv run python -m sandbox.export_golden_fixtures --check  # verify byte-deterministic fixtures/golden_v1/ payloads + manifest digests for embraOS crates/embra-qnm
uv run python -m sandbox.demo           # phase one: the replica figure + headline numbers
uv run python -m sandbox.demo_phase2    # phase two, end to end: static (fails) · dynamical · learned H_θ · conjunction · memory ζ; regenerates both figures
uv run python -m sandbox.demo_casimir   # the input problem: ψ as a Casimir survives every word of Σ (§9.16); regenerates its figure
uv run python -m sandbox.demo_graph_poisson  # the lift: the identity graph becomes the bracket (§9.17); regenerates its figure
uv run python -m sandbox.demo_genesis   # content & genesis: the sealed authored charge (§9.18); regenerates its figure
uv run python -m sandbox.demo_alphabet  # the authored alphabet vs the battery (§9.19); regenerates its figure
uv run python -m sandbox.demo_readout   # the readout π: the lifted 22 decoded, wrong-w collapse (§9.20); regenerates its figure
uv run python -m sandbox.demo_driven_reader  # D6: psi_full under driving vs the false histories (§9.21); regenerates its figure
uv run python -m sandbox.demo_learned_self   # the learned self: H_theta at MLP scope, both readers re-staged (§9.22); needs --extra learn; regenerates its figure
```

### Module map (`sandbox/`)

| module | what |
|---|---|
| `toy_dynamics.py` | 1-DOF Hamiltonian · symplectic flow · conserved charge `Q` · observable `π` |
| `replica_test.py` | the survivor-vs-copy harness + AUC |
| `latent.py` | d-dim dynamics · identity-graph anchors · Gaussian potential · static **and dynamical** specificity · the conjunction test · holonomy `ζ` |
| `hnn.py` | learned neural potential `V_θ` (jax) + held-out generalization tests + `MLPManifold` (the learned `H_θ` in the dynamical test) |
| `lie_poisson.py` | the `so(3)*` Casimir toy: Casimir-exact integrator · the input alphabet `Σ` (symbols = Hamiltonians, pure data) · words · solid-angle `ζ` · the §9.16 harnesses |
| `graph_poisson.py` | 𝔤(G)*: the identity graph AS the bracket — graph-parametric loader (rank/index computed, never assumed) · write-locked `w` (the partition is mechanical) · exact affine stepper · per-edge `ζ ∈ ℝ^E` · `†` = graph surgery · the §9.17 harnesses · the §9.18 sealing (`load_soul`: authored weight tables + typed inertias), graded identity distance, the training guarantee |
| `alphabet.py` | the authored-alphabet loader seam (`embraos.alphabet/1` → `blend` symbols; the app-mirror Σ₀ mapping) · the §9.19 battery, items 1–9 |
| `readout.py` | π — the trajectory→symbol readout: the pinned lift (choronal 22 → 𝔤(G)\*) · window recording over the arena · learned per-letter affine event maps (`PI_SIDE`: no `w`, ever) · the wrong-`w` rows · the attacker probe · the §9.20 battery |
| `driven_reader.py` | D6 — ψ_full under driving: the three-arm claim grader (law = piecewise conservation per the claim, w-free · memory = the verifier's local MAC recomputation, p_end + ζ · value = the bit partition) · the boundary-preserving lie constructors · the fooling matrix · the §9.21 rows |
| `learned_self.py` | H_θ — the learned self at MLP scope: `FrozenSelf` (`ε₀H₀ + softplus(MLP)`, numpy-float64 analytic gradient — coercive by construction) · the jax derivative-matching trainer through the sealed bracket · the training guarantee at MLP scope · the midpoint certificates · both specificity directions · the full §9.20/§9.21 batteries re-staged on the learned base · the §9.22 battery (the midpoint stepper seam itself lives in `graph_poisson.py`) |
| `export_golden_fixtures.py` | deterministic `fixtures/golden_v1/` exporter & SHA-256 manifest verifier for cross-language `embraOS` (`crates/embra-qnm`) numerical parity (`M0`) |
| `demo.py` · `demo_phase2.py` · `demo_casimir.py` · `demo_graph_poisson.py` · `demo_genesis.py` · `demo_alphabet.py` · `demo_readout.py` · `demo_driven_reader.py` · `demo_learned_self.py` | the nine runnable results |

Lineage: the falsification program that earned this pivot is the (now-relic) [embraOS-QNM](https://github.com/Ward-Software-Defined-Systems/embraOS-QNM); the formal spine is the [Epoch Project](https://github.com/Ward-Software-Defined-Systems/Epoch-Project). The 1999 geometric seed is its own project: [Embra-5D-Framework](https://github.com/Ward-Software-Defined-Systems/Embra-5D-Framework).

---

## Node-Scale Hallucination Study

A separate, self-contained line of work in this repo: **[docs/Node-Scale-Hallucination-Study.md](docs/Node-Scale-Hallucination-Study.md)** — a pre-registered, falsifiable experiment asking whether a model's *fabrication-node scale* (the silicon process it runs on) measurably affects its hallucination rate, beyond what sampling temperature already explains. Independent of the conserved-ψ core work.

---

## License

Proprietary

---

— William Ward (WSDS LLC)

Part of [Ward Software Defined Systems LLC](https://wsds.io)
