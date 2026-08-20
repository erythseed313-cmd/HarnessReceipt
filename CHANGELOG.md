# Changelog

## 0.1.0-alpha.2 - 2026-08-20

- Made duplicate terminal and tool-result handling fail closed across WorkBuddy, DSH, Claude Code, Codex CLI, and OpenClaw: equivalent duplicates are tolerated, while conflicting evidence stays unknown.
- Rejected negative, fractional, boolean, and non-finite usage values instead of truncating or aggregating them; negative OpenClaw effect byte counts now remain unknown.
- Removed the last active `harness-scope-readonly` request identifier from the DSH live-read path.
- Reordered the adapter overview to lead with Claude Code, Codex CLI, and OpenClaw; no adapter support claim was added.
- Added adversarial regression coverage for conflicting and equivalent duplicate results, invalid numeric evidence, and the renamed DSH request identifier.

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
