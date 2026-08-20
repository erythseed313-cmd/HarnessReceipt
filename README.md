# HarnessReceipt

<p align="center">
  <img src="assets/harnessreceipt-mark-1024.png" width="160" alt="HarnessReceipt interlocking HR logo">
</p>

HarnessReceipt compares what an agent appears to have done with what its ledgers and independent receipts can actually support.

HarnessReceipt is a local, read-only evidence lens for agent harness ledgers.
It turns supported session artifacts into content-free structural cards: model-call lower bounds, tool-action chains, permission outcomes, bounded effect fingerprints, and explicit unknowns.

**Research preview.** HarnessReceipt is not a sandbox, policy engine, billing meter, or security certification.

Created by **Eryth & MLQ**.

## Why it exists

Agent interfaces often flatten several different facts into one friendly timeline:

- a visible user turn;
- one or more model requests;
- a tool proposal;
- a permission decision;
- a tool result;
- an external effect;
- a durable record that can survive interruption.

Those layers are related, but they are not interchangeable. HarnessReceipt keeps them separate and refuses to promote missing evidence into success.

## Current adapters

- Claude Code JSONL plus optional content-free CLI receipts
- Codex CLI `exec --json` streams plus an optional bound effect receipt
- OpenClaw visible-session JSONL plus bound CLI, trajectory, and effect receipts
- Hermes content-free observations
- Pi content-free observations
- DeepSeek Harness session history
- WorkBuddy JSONL

Adapter support means “the recorded fields can be interpreted within documented limits.” It does not certify the underlying harness.

A small predeclared assertion bridge is also included for comparing one bounded claim with one bounded fact; it is not an eighth harness adapter.

## Quick start

HarnessReceipt currently uses only the Python standard library.

```bash
python3 src/harness_receipt.py workbuddy \
  --input examples/workbuddy.synthetic.jsonl \
  --output /tmp/harnessreceipt-card.json

python3 -m unittest discover -s tests -v
```

The fixture deliberately contains fake sensitive-looking text. The generated card should contain counts, bounded labels, sizes, and hashes—but none of that text.

Every supported adapter projects upstream event, tool, model, status, receipt, and error labels into a closed vocabulary before output. Unknown labels collapse to `other` or `unknown`; input privacy flags never authorize arbitrary strings or objects to pass through.

## Claude Code example

```bash
python3 src/harness_receipt.py claude-code \
  --transcript examples/claude-code.synthetic.jsonl \
  --cli-result examples/claude-code.synthetic.cli.json \
  --workspace-root examples/cc-workspace \
  --effect-file probe.txt \
  --output /tmp/claude-code.card.json
```

Claude Code may split one assistant response across multiple JSONL rows. HarnessReceipt deduplicates by assistant `message.id`; conflicting duplicate usage is excluded rather than guessed. An optional CLI receipt affects turns, cost, model usage, or permission outcomes only when its `transcript_sha256` binds it to the analyzed transcript. Exact or semantically equivalent copies of one bound receipt count once; conflicting bound receipts contribute no aggregate fact. A denial must also identify the same proposed tool and must not contradict a successful transcript result; otherwise the action stays unknown. Plan-mode self-restraint is not called a permission denial unless a tool attempt and a bound denial receipt are both observed.

Across WorkBuddy, DSH, Claude Code, Codex CLI, and OpenClaw, byte-equivalent duplicate proposals and terminal/result evidence are tolerated. Conflicting proposals, conflicting results, or a result observed before its proposal keep the action `unknown_conflicting_results`; HarnessReceipt does not choose the more convenient row or reuse one result for multiple conflicting actions.

## Codex CLI and OpenClaw

The following commands are templates. Replace the uppercase placeholder file names with your own synthetic, content-free observations and receipts.

```bash
python3 src/harness_receipt.py codex-cli \
  --transcript SYNTHETIC_CODEX_EXEC.jsonl \
  --receipt CONTENT_FREE_CODEX_RECEIPT.json \
  --output /tmp/codex-cli.card.json

python3 src/harness_receipt.py openclaw \
  --transcript SYNTHETIC_OPENCLAW_SESSION.jsonl \
  --receipt CONTENT_FREE_OPENCLAW_RECEIPT.json \
  --cli-result CONTENT_FREE_OPENCLAW_CLI_RESULT.json \
  --trajectory SYNTHETIC_OPENCLAW_TRAJECTORY.jsonl \
  --output /tmp/openclaw.card.json
```

Codex CLI exposes aggregate turn usage, not an exact per-request ledger; a sandbox rejection found only in agent-message text stays a candidate rather than a permission receipt. When a completed `file_change` row omits `changes`, its count stays `null` rather than being reported as observed zero. OpenClaw keeps visible session, run-level trajectory, and CLI delivery as distinct ledgers. HarnessReceipt preserves that separation and treats usage-bearing assistant messages only as a visible request lower bound. OpenClaw transcript receipt rows should carry `role: "visible_transcript"` or `role: "trajectory"`; legacy hash-only rows remain readable but role binding is reported as false rather than inferred.

## Evidence rules

- A completed tool result is not proof that the intended external effect occurred.
- An effect fingerprint proves only the bounded artifact that was independently read.
- A title event is an auxiliary-call candidate, not automatic billing proof.
- Usage fields from different harnesses are not assumed comparable.
- Missing, ambiguous, conflicting, or unsupported evidence stays unknown.
- Negative, fractional, boolean, or non-finite token counts are not promoted into usage totals.
- Cards never intentionally emit prompt text, tool input/output bodies, absolute paths, credential values, file names, or session/request identifiers.
- The low-level `evidence_core` builders validate envelope structure, scope binding, hashes, status vocabularies, RFC 8259 values, and numeric evidence invariants. They still accept already bounded, content-free labels rather than redacting arbitrary source content; direct callers remain responsible for that projection.

See [PRIVACY.md](PRIVACY.md) for the privacy model and [ROADMAP.md](ROADMAP.md) for the deliberately narrow next steps.

## Status and feedback

This is an alpha research preview. The useful feedback is concrete:

- a synthetic fixture that produces a wrong structural card;
- a ledger field that changes the evidence boundary;
- a privacy leak in generated output;
- an adapter request with a redacted schema and documented provenance.

Please do not upload real prompts, tool results, credentials, private paths, or full production session logs.

## License

HarnessReceipt is licensed under the [Apache License 2.0](LICENSE).
