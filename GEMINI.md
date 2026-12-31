# Standing Session & Governance Rules (`embraOS-QNM-Core`)

These standing rules were adopted on `2026-12-31` from [`docs/PROJECT-AUDIT-RERAIL.md`](docs/PROJECT-AUDIT-RERAIL.md) (`R1`–`R8`) and apply without exception to every research, specification, and coding session in this repository (mirroring [`CLAUDE.md`](CLAUDE.md)).

## 1. Phase-Map Authority (`R1`)
- [`PHASE-MAP.md`](PHASE-MAP.md) is the sole roadmap authority for `embraOS-QNM-Core`.
- Every proposed plan or increment **must include an explicit diff against `PHASE-MAP.md`**.
- Agent-written "next steps" queues carry zero roadmap authority. Anything off-map or any phase-boundary change requires **explicit adoption in a quotable written message from William** — a plan-approval action approves execution shape only and never adopts a phase change.

## 2. Provenance Truth & Pre-Registration (`R3`)
- Never tag a design choice `"decided by William"` or `"William's call"` unless a quotable message written by William states that choice. Choices recommended by an agent and accepted via plan approval must be labeled `"plan-approved (agent-recommended)"`.
- When pre-registering an increment:
  1. Commit the approved plan file alongside the pre-registration commit.
  2. If scratch pilot code sizes any threshold or constant, commit the pilot script with the pre-registration that cites it.
  3. Distinguished bar classes must be labeled honestly upfront: *theorem/construction certificates* vs. *genuinely fallible measured floors*.
- **Zero silent modifications to recorded numbers:** Recorded pre-registrations and results in [`docs/CORE-SPEC.md`](docs/CORE-SPEC.md) are append-only; corrections or deferrals land as dated errata/addenda.

## 3. Mechanism vs. Thesis Register Fence (`R5`)
- Follow [`docs/GLOSSARY.md`](docs/GLOSSARY.md) strictly:
  - Use the **Mechanism Register** (`w`, `charge`, `bracket`, `substrate`, `weight table`, `H_θ`, `trajectory`, `input-word decoder`, `history verifier`) in mechanism sections, new code identifiers, test names, figure captions, and commit messages.
  - Keep the **Thesis Register** (`soul`, `self`, `genesis`, `lived`, `mouth`, `voice`, `identity survives`) fenced to motivation/framing prose, `identity/`, and sections containing a recorded behavioral bar measuring that exact thesis claim.
- Existing Python symbols listed in [`docs/GLOSSARY.md`](docs/GLOSSARY.md) §3 (`load_soul`, `FrozenSelf`, `train_self`, `_genesis`, `_lived_words`) are grandfathered; do not introduce new thesis-register code identifiers.

## 4. No Asset Without a Bar (`R6`)
- Do not author or schedule new content assets (alphabets, symbols, identity graphs, weight tables, readings) until an implemented consumer **with a pre-registered, falsifiable bar** exists to consume their meaning.

## 5. Session-Boundary Promises Ledger (`R8`)
- Every session's closing summary / handoff must explicitly check the session's opening prompt and plan: any promised or discussed scope that was narrowed or left unbuilt **must be restated as OPEN / DEFERRED with a reason** (*"stated, not silently dropped"*).

## 6. Toolchain & Verification Commands
- Python `3.14.4` managed via `uv` (`.python-version`, `pyproject.toml`, `uv.lock`).
- Run core suite: `uv run pytest`
- Refresh deterministic Rust-bridge golden fixtures (`fixtures/golden_v1/`): `uv run python -m sandbox.export_golden_fixtures`
- Note: `docs/alphabet_choronal.json` is byte-frozen (`ALPHABET_SHA256` in `tests/test_alphabet.py`); never modify its bytes.
