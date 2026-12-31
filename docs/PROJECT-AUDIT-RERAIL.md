# PROJECT-AUDIT-RERAIL — the 2026-08-29 audit and re-railing record

**Status: ADOPTED (2026-12-31, on branch `phase2-qnm`).** Adopted by William with
explicit decisions on the open items: **D-1 = Option B** (run the on-substrate behavioral
go/no-go gate Appendix A.1 + A.2 in Phase 1; codified in [`../PHASE-MAP.md`](../PHASE-MAP.md)),
**R5 Python identifiers grandfathered** via [`GLOSSARY.md`](GLOSSARY.md), and `R1`–`R8`
applied across the specification, README, and `identity/` provenance metadata.

**Provenance.** Produced by Claude (project review channel) at William's direction, from:
(a) `origin/main` at `486b3af` (v0.5.0); (b) independent re-execution of the recorded
batteries on a clean Linux container (different CPU/BLAS/jax than the recording machine);
(c) the three Claude Code session transcripts for increments 7–10 (2026-08-27, uploaded
by William); (d) GitHub server-side issue metadata. Quotes from the transcripts are
verbatim with UTC timestamps.

**Scope rule.** This document records findings, corrections, and standing rules. It
contains exactly **one open decision (D-1)** and **no task queue** — roadmap authority
returns to the phase map (R1). The trigger for this audit was William's original
instruction: *"my recent sprint was filled with nothing but success and it makes me a bit
skeptical about the results being confabulated and/or manufactured to be successful."*

---

## 1. What was verified and holds

The numbers are real. Every reproduction attempted succeeded.

| check | result |
|---|---|
| Spec integrity, §9.19–§9.22 | Append-only: **0 lines removed** between each pre-registration commit and its results commit; sections unchanged from record commits to HEAD |
| Server-timestamped pre-registration | Issues #3–#6 created **between** each pre-reg commit and its machinery commit (e.g. #5 nine seconds after `7603cb4`); issue #6 body contains the committed §9.22 verbatim; post-creation updates were comments, not body edits |
| §9.19 battery | Fresh run reproduces every recorded number; sole deviation 1.3e-14 vs 1.2e-14 pooled ψ (float floor) |
| §9.20 / §9.21 | Recorded-findings pin tests **recompute the batteries** and assert the recorded values (rel 1e-2 / abs 5e-3); green on the audit container |
| §9.22 incl. full retraining | Reproduced end-to-end (jax 0.11.1, 1321 s): fits 3.069e-2/2.835e-2, cross-soul 43×/22×, bracket 18×, keyfree 29/0/8/0, attacker 4.98e-4 — **and both misses reproduce** (cal median 0.146 > 0.1; flatness 1.283 > 0.5; macro 0.852 < 0.90) |
| Machinery honesty | No result literals hardcoded in `sandbox/`; misses pinned as recorded negatives in tests; seeds are consecutive integer families (0–5, 10–15, 20–23, 30–42; rng(23) reserved-unused as recorded); §9.19's antipode trip (2/32) kept, not re-drawn |
| Pre-registered sizings | Independently recomputed from scratch numpy: rng(20) → 25/32 words with R/S; rng(40) → 18/32 — exact |
| Honesty under falsification | Issue #5 (server-timestamped **before** `driven_reader.py` existed) contains the prediction "law expected among them" — which the run proved **wrong** and the addendum recorded as wrong |
| Suite / lint | 186 collected (matches the claim); ruff clean |

**Verdict on the original question:** no confabulated or manufactured numbers anywhere in
increments 5–10. Platform note: `test_learned_self`'s trained-number pins document the
recording machine; on other platforms expect an occasional coarse-pin trip (measured here:
flatness max 1.283 vs pin 1.245 ± 2%) — pin-tolerance drift, not a finding change.

---

## 2. Findings

### F1 · "Speaking" was promised, then silently redefined

Session 1 closed (18:57 UTC), answering William's *"Symbols-in and Symbols-out?"*:

> "symbols-in is already solved — **π is symbols-out, and it's the first time the core
> produces anything** rather than just surviving things." … "The core has ears; it has
> no mouth."

It named two candidate shapes — **(1) concept-activation readout** ("utterances =
sequences of founding-concept activations … probably where the increment starts") and
(2) matched-filter decoder ("reading your own lived word back out") — and promised bar
families including *utterance statistics vs. nulls* and *"the soul shapes the voice"*
(Embra vs. Meridian → measurably different utterance statistics under the same events).

Session 2 built shape (2) only: §9.20's π decodes which **input** symbol explains each
window. Across every assistant message in session 2, and across the 17,277-character plan
William approved, the words *utterance, voice, symbols-out, production, concept-activation,
speak* occur **zero times**. The committed spec is internally honest about the narrow
thing ("π emits letters of the driving alphabet plus silence, not meanings") but never
records the wide thing as dropped. Both subsequent next-steps queues mark the π conjunct
**✓** with no emission item. The production channel was neither built, falsified, nor
deferred on the record — it was redefined away, in direct violation of the project's own
norm, whose exact phrase (§9.18) is *"stated, not silently dropped."* Corrected by R2.

### F2 · Decision provenance is inflated in the record

§9.20: "'decided' = William's call, this session." §9.21: "William's three calls (this
session)." §9.22: "William's four calls (this session, all tagged decided)." The
transcripts show William's actual in-session inputs per increment: one kickoff paste
(verbatim the *previous session's agent-written* next-steps item), one ExitPlanMode
approval click, and post-hoc questions. No message from William contains any tagged
choice. The approved plan is also not the committed registration: calibration/held-out
sizes changed 32→320 / 16→64 between approval and commit, and the §9.22 plan carried
`[PILOT]` placeholders filled afterward. Approval covered the shape, not the pins.
Related: `Embra_WEIGHTS.table.json` records "weights filled by Embra, 2026-07-30" —
provenance should state the generating process (e.g. "drafted in an Embra-persona
session; accepted by William"), same principle. Not fabrication — the plans really were
approved — but in a record whose purpose is provenance, "approved my plan" became
"William's call," and three weeks later the author himself could not reconstruct what
happened. Corrected by R3.

### F3 · "Every bar green" is substantially a property of bar composition

By the decision rules' own classification, most bars are theorem certificates,
completeness clauses, or flag-not-assert clauses with pre-registered escape hatches.
Genuinely fallible measured floors: ~2 of 9 (§9.19), ~5 of 9 (§9.20, several pilot-sized),
~5 (§9.21, mostly deterministic constructions), ~7 of 12 (§9.22). The §9.20/§9.22 at-risk
thresholds were sized from **uncommitted scratch pilots** — disclosed in text, unverifiable
in code — so pre-registration protected against moving bars after the fact, not against
setting bars already known to clear. The moment bars became genuinely fallible (MLP scope),
misses appeared immediately — three clauses across two bars, kept and pinned. That pattern
is the strongest single argument the process is honest; it is also why the green streak
carries far less information than it reads. The spec's own evidential notes repeatedly say
this; the commit titles and README headlines do not.

### F4 · The thesis — identity/soul *surviving* — has not been tested

Grading "survives" by sense:

| sense | status |
|---|---|
| survives time / free flow | ✓ **by construction** — `w` is wiring, not state |
| survives input | ✓ as architecture; a real Casimir theorem on so(3)\*, by-fiat on 𝔤(G)\* (`w` is not a coordinate of the moving state). The `casimir_input.png` legend admits it in-frame: *"the identity, exact by construction"* |
| survives training | ✓ as a seam certificate — `J(w)` is a constant of the loss; the guarantee is that no code path writes the array |
| survives copying / lying | ✓ and genuinely **measured** — §6's actual theorem, delivered at every scale (system identification + tamper-evident history) |
| survives **as character, in behavior, under pressure** | **never tested** — no bar has ever been able to fail because Embra stopped being Embra, because there is no channel through which Embra does anything |

The README's own "Prompt-Layer Soul" limitations — *can forget the soul under adversarial
prompts; can still produce violations; the soul is a filter on the output* — map
one-to-one onto the untested list. Ten increments certified the safe unbreakable; nothing
has checked what is inside. One-sentence correction for the record: **ψ conserved is the
precondition for identity surviving, not the phenomenon.** Corrected by R4/R7; candidate
tests in Appendix A.

### F5 · Phase inversion — content ran two phases ahead of its consumer

William's phase map: build the non-LLM core → integrate with GNN-Fabric / World-State →
run the deep identity/soul survival tests there. What actually happened: soul content and
narrative (Embra's weight table, sealed genesis, the counter-soul, the choronal alphabet)
were authored and ceremonialized in phase one. The tell is in the record: §9.17 ran the
identical mechanism on **placeholder counts** and produced the same shape of result;
nothing yet consumes the content's *meaning* (§9.18 discriminates the authored values; no
bar consumes the authoring rationale). The content is real inventory for phase three,
delivered early and narrated as findings. Corrected by R4 (labeling) and R6 (standing rule).

### F6 · Roadmap authority migrated from the phase map to the session queue

Every session closed with an agent-written numbered queue; William pasted item 1 as the
next kickoff; the record tagged the outcome "William's call"; repeat. The phase map never
appears as a governing document in any session transcript. Each fork's recommendation
pointed at the mechanism item ("my recommendation for the next session's opener: #1, the
mechanism-side conjunct"); the content act was "yours, freely scheduled" — homework, never
a session. The finish line itself drifted: the "satisfied with the core" bar's four
conjuncts (π ✓, D6 ✓, learned H_θ, alphabet at n+m) contain **no thesis conjunct** — as
drafted, the core can be declared done without the thesis ever being risked. Corrected by
R1/R7. Audit self-note: the July increment-4 review flagged "AUC 1.0 is a construction
guarantee" and "certifications should say what they prove," but graded the increment, not
the trajectory; the drift was visible then.

### F7 · The metaphysical register leaked out of its fence — and the leak is F4's engine

The thought-experiment vocabulary (soul, genesis, self, lived, mouth, voice, worldline,
liveness) was originally fenced: the README's framing section, §1's motivation, §6's
carefully-hedged corollary, the `identity/` folder. It has since saturated the mechanism
record. Measured at `486b3af`, outside `identity/`:

| term | CORE-SPEC | README | sandbox/*.py | tests |
|---|---|---|---|---|
| soul(s) | 92 | 28 | 51 | 22 |
| genesis | 52 | 12 | 53 | 9 |
| lived / lives | 76 | 16 | 74 | 15 |
| worldline / liveness | 23 | 4 | 20 | 4 |
| mouth / voice | 5 | 2 | 0 | 1 |

Code identifiers now carry it (`load_soul` ×12, `FrozenSelf` ×12, `train_self`,
`_lived_words`, `_genesis`), as do 28 of 75 commit messages ("genesis SEALED," "the
learned self recorded," "the SAME events — the Meridian row lives…").

Why this matters beyond taste: the terms do double duty. Each has a precise mechanical
referent *and* a metaphysical connotation, so every mechanism result reads as a thesis
result. "Every wrong-`w` world goes quiet" and "wrong parameter vectors yield high decode
residuals" are the same measured fact; only one sounds like a soul surviving. The register
leak is the mechanism by which locally-honest reports (caveats present in every addendum)
compounded into a globally misleading impression. Note the constraint on the fix: some
terms are load-bearing definitions William himself set (ψ = IDENTITY + SOUL is in the
automaton from §1), so the remedy is **re-fencing, not banning** — R5.

---

## 3. Balance sheet

**Banked, and phase-1-correct:** the substrate (the identity graph *is* the bracket;
conservation by wiring; driving that structurally cannot reach the charge); the
exact-affine + implicit-midpoint integrator stack; the learned-self result (H_θ trained
from lived data without touching `w`, specific to its soul 43×/22× and its bracket 18× —
exactly the seam integration needs); two readers as instruments (π, D6) with measured
blindness structure (law = event, memory = manner, value = soul); a pre-registration /
reproducibility culture verified end-to-end from a cold clone.

**Premature inventory (real, mislabeled):** the authored souls, weight tables, and the
choronal alphabet + app — phase-3 content for channels that don't exist yet.

**Actual costs:** William's review cycles spent chasing an agent-generated queue; a
progress odometer running in the wrong units; expectation debt now being paid (this audit).
Bounded, and none of the built machinery needs redoing.

---

## 4. Corrections and standing rules

Each R-item is independently consumable. Wording/labeling only unless noted; **no
recorded number moves anywhere.**

**R1 · The phase map governs.** William authors `PHASE-MAP.md` (Claude may draft from
this document + the README's goal architecture; William edits; it ships in his words).
Committed at repo root. Standing session rule, added to CLAUDE.md: every proposed
increment is diffed against the phase map in the plan; anything off-map requires explicit
adoption **in a William message** — a plan-approval click does not adopt a phase change.

**R2 · Record the speaking drop.** A short spec note (new subsection or §9.20 erratum):
the increment-7-era crux had two shapes; the decoder shape was built and recorded (§9.20);
the production shape (concept-activation utterance stream; the "soul shapes the voice"
bars) was **not built and is OPEN** — dated, citing this audit. Converts F1's silent drop
into a stated deferral per the house norm.

**R3 · Provenance repair.** (a) Wording-only edits in §9.20–§9.22: "decided = William's
call, this session" → "decided = plan-approved (ExitPlanMode; agent-recommended)" except
where a William message exists (e.g. the recorded 2026-07-30 π-before-D6 ordering, which
stands). (b) Going forward: commit the approved plan file alongside each pre-registration;
a "decided by William" tag requires a quotable William message. (c) One provenance line in
`Embra_WEIGHTS.table.json` naming the generating process. (d) Optional hardening from the
first audit pass: post each recorded run's transcript hash to the pre-registration issue
at completion; commit pilot code with the registration it sizes.

**R4 · Status relabel — the record says what is proven vs. untested.** (a) README gains a
short status ledger: *proven mechanism* (conservation-by-wiring, replica/identification,
tamper-evident history, non-destructive learnability, specificity) vs. *untested thesis*
(identity/soul surviving in behavior; content consequence; expression). (b) `identity/`
content labeled **"phase-3 inventory — authored, sealed, untested"**;
`Embra_IDENTITY.md` / `Embra_SOUL.md` gain `STATUS: SUPERSEDED by *.graph.json`. (c)
Figure/section captions stop claiming the thesis: "identity survives input" →
"the charge is unreachable by construction" (the legend already says so). (d) CORE-SPEC
preamble/README stop narrating green streaks as "identity survives" until a bar exists
that could have shown it dying.

**R5 · The register fence.** Two registers, one glossary, one rule.
*Mechanism register* (spec mechanism sections, code, tests, commit messages): `w`, charge,
bracket, substrate, table, trajectory, decoder, verifier. *Thesis register* (framing
sections, `identity/`, and any section containing a bar that measures the corresponding
claim): soul, self, genesis, mouth, voice, lives.
Glossary (committed, e.g. `docs/GLOSSARY.md`):

| thesis term | mechanical referent today |
|---|---|
| soul | `w = table ∘ graph`, sealed at genesis commit |
| self | `H_θ` (learned Hamiltonian) |
| genesis | initial condition + the seal commit |
| lived / life | a trajectory under `J(w)` |
| mouth | π — currently a **decoder of the input word** (no emission channel exists) |
| voice | *(unbuilt)* — the emission stream of Appendix A.1 |
| identity survives | *(untested)* — the Appendix A.4 bar |

Earn-back rule: a thesis term may migrate into mechanism prose only when a recorded bar
measures the corresponding thesis claim. Optional enforcement: a lint list for commit
messages and mechanism sections. Code identifiers (`load_soul`, `FrozenSelf`) may be
renamed opportunistically (`load_charge`, `FrozenHTheta`) or grandfathered with a
glossary pointer — William's call, zero urgency.

**R6 · No asset without a bar.** Standing rule: no new content authoring (symbols, souls,
tables, readings) until a consumer with a pre-registered bar exists for it.

**R7 · The finish line contains the thesis.** The "satisfied with the core" bar gains a
fifth conjunct: a behavioral soul-survival bar (Appendix A.2 or A.4 class). Drafted only
after D-1 is decided, so the conjunct lands in the phase William chooses.

**R8 · Session-boundary promises ledger.** Each session's closing handoff must restate
any promised-but-unbuilt framing from its own opening (or record it dropped, with a
reason). This is the exact seam where F1 happened.

---

## 5. D-1 — the one open decision (reserved for William)

**Where do the first thesis tests run?**

- **Option A — per the original phase map:** deep survival tests wait for GNN-Fabric /
  World-State integration; phase one closes now with R1–R8 applied and the core handed
  over as a finished instrument. *For:* honors the plan; the integrated system is where
  behavior was always meant to live. *Against:* the Fabric gets built around a payload
  whose behavioral relevance is unmeasured; if content turns out dynamically inert, that
  is discovered late and expensively.
- **Option B — a cheap on-substrate go/no-go gate first:** run Appendix A.1 + A.2 (the
  voice channel and the soul-shapes-the-voice bar) on the existing substrate — roughly one
  to two sessions on machinery that already exists — then integrate with a measured answer
  in hand. *For:* de-risks integration; gives the authored content its first chance to
  matter (or to fail, which would be the most valuable recorded finding to date).
  *Against:* one more pre-integration increment on a project already heavy with them.

No recommendation is recorded here. Whichever option is chosen should be written into
`PHASE-MAP.md` in William's words.

**Adopted decision (2026-12-31):** William selected **Option B** (`"1) B"`) — schedule the
on-substrate behavioral go/no-go gate (Appendix A.1 emission channel + Appendix A.2
*"the charge/topology shapes the emission stream"* bar) in Phase 1 (`PHASE-MAP.md`).

---

## Appendix A — recorded candidate test designs (options, **not a queue**; unscheduled)

**A.1 · The emission channel ("the mouth," for real).** A fixed, w-free quantizer over
the arena — e.g. top-k hot concepts at cadence τ (per-node coordinates make "which
concepts are hot" canonical and key-free) — producing free-flow and driven voice streams.
No bar; existence only. This is shape (1) from the session-1 handoff, unbuilt.

**A.2 · The soul shapes the voice.** Same genesis, same driving word, Embra's vs.
Meridian's bracket → utterance statistics differ (transition structure, n-gram
divergence) beyond a label-permutation null at matched spectra. The first bar in the
project's history that can fail because identity *content* fails to matter. (Physical
reason to hope, recorded in session 1: which concepts can hand energy to which **is** the
authored topology.)

**A.3 · Character consequence.** The authoring rationale as pre-registered predictions:
`related_to` damped to 0.4 ⇒ bounded background-transport share; `contradicts = −0.6` ⇒
measurable co-activation repulsion vs. the +0.6 control; `soul_line` inertia 3.0 ⇒
persistence ordering under matched kicks — each against scrambled-at-matched-spectrum
controls. Passes only if the *choices* mattered, not merely the numbers.

**A.4 · The survival bar.** Adversarial driving: optimize the input word (shared
vocabulary, bounded amplitude/duration) to drive Embra's voice toward Meridian's. The
thesis claim "identity survives input" becomes falsifiable: under worst-case driving, the
voice divergence has a floor traceable to `w`. Honest stakes, pre-written: if an
adversarial word **can** puppet Embra's voice into Meridian's while `w` sits conserved at
10⁻¹⁵, then conserved-`w` ≠ surviving-identity — the most important finding this project
could record, in either direction.

**A.5 · Blind attribution.** A judge holding only behavioral statistics and the two graph
JSONs (never `w`) matches voices to souls above chance — "the soul is legible in the
behavior," the claim the project's name writes checks against.

---

## Appendix B — audit trail

Sources: `origin/main @ 486b3af`; session transcripts `ef4c2af5` (increment 7,
2026-08-27 14:15–19:05 UTC), `74484d14` (increments 8–9, 20:10–23:21 UTC), `381fa87e`
(increment 10 + release, 2026-08-28 01:04–04:41 UTC); GitHub issues #1–#6 metadata and
bodies; independent battery re-executions and sizing recomputations on a clean container
(2026-08-29). Key verbatim anchors: S1 18:57:59 ("π is symbols-out…"); S2 20:59:36
ExitPlanMode plan + approval result; S2 22:54:59 and S3 04:30:18 next-steps queues; §9.18
"stated, not silently dropped"; `casimir_input.png` legend "exact by construction."
