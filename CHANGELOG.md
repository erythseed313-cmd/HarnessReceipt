# Changelog

## 0.1.0-alpha.2 - 2026-08-20

- Made duplicate action handling fail closed across WorkBuddy, DSH, Claude Code, Codex CLI, and OpenClaw: equivalent proposals and results are deduplicated, while conflicting proposals, conflicting results, and result-before-proposal lifecycles stay unknown.
- Rejected negative, fractional, boolean, and non-finite usage and reconciliation values instead of truncating or aggregating them; OpenClaw effect bytes now remain unknown unless a present effect has a valid non-negative count.
- Bound optional Claude Code CLI receipts to the analyzed transcript before accepting turns, cost, model usage, or permission-denial evidence.
- Added full invariant validation before evidence-envelope reconciliation, preventing malformed status, schema, scope, hash, JSON, or numeric fields from being promoted.
- Made DSH live reads use a fresh branded request identifier, require a matching response envelope, and reject non-positive history limits.
- Bound result tool identities to their proposals, made DSH lifecycle order depend on validated sequence evidence, and rejected malformed DSH result/error shapes.
- Bound subset-relation proofs to the complete evidence envelopes and refused unknown or incompatible token-usage semantics.
- Deduplicated exact and semantically equivalent Claude Code CLI receipts; conflicting bound receipts no longer contribute aggregate turns, cost, usage, or permission facts.
- Reordered the adapter overview to lead with Claude Code, Codex CLI, and OpenClaw; no adapter support claim was added.
- Added adversarial regression coverage for conflicting and equivalent duplicate proposals/results, lifecycle inversion, unbound receipts, malformed evidence envelopes, and invalid numeric inputs.
- Required DSH marker types to match exactly and made unkeyed fallback pairing bidirectionally unique, so one ambiguous result cannot be assigned by iteration order.
- Made Claude Code permission denials compare an exact private tool-identity fingerprint before public class projection; mismatched or malformed identities, disagreeing duplicate rows, and successful bound transcript results now conflict rather than override.
- Kept Codex `file_change` counts unknown when a terminal event omits `changes`, while preserving explicit empty lists as observed zero.

## 0.1.0-alpha.1 - 2026-08-20

- Renamed the project from HarnessScope to HarnessReceipt after discovering a prior, closely related public project using the original name.
- Renamed the command module, test module, public assets, documentation references, and schema namespace to `harnessreceipt`.
- Replaced the original HS mark with an interlocking HR mark while retaining the navy and teal visual system.
- No adapter behavior or evidence claim was intentionally expanded in this naming migration.

## 0.1.0-alpha - 2026-08-20 (superseded)

- Initial research-preview candidate.
- Content-free adapters for WorkBuddy, DSH, Hermes, Pi, Claude Code, Codex CLI, and OpenClaw.
- Evidence reconciliation and predeclared assertion bridge.
- Fifty-six standard-library unit tests.
- Apache-2.0 license and public authorship attribution to Eryth & MLQ.
- Fail-closed field projection, label bounding, and hash validation across every supported adapter.
- Role-aware OpenClaw transcript bindings; legacy hash-only receipts stay readable without claiming role binding.
- Original HarnessScope HS mark in SVG plus metadata-free 1024 px and 32 px PNG assets.
- Superseded before external adoption because the project name collided with an earlier, closely related public project.
