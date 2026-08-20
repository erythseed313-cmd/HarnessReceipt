# Privacy model

HarnessReceipt is designed to run locally and emit a reduced structural card. It has no telemetry, account system, cloud backend, or update checker.

## What cards are designed not to contain

- prompt or response text;
- tool input or result bodies;
- absolute paths and source file names;
- credentials, tokens, cookies, or account values;
- session, request, trace, or tool-call identifiers in plaintext.

Where correlation is necessary, the current adapters use counts, bounded classifications, sizes, or SHA-256 anchors.

Adapters may compute internal-only fingerprints to compare duplicate proposal and result evidence. Those comparison fingerprints are not emitted in cards.

Adapter input is treated as untrusted even when it self-reports a safe privacy shape. Supported adapters reconstruct their output field by field: unknown labels become `other` or `unknown`, hashes must match canonical SHA-256 form, and arbitrary nested objects are not copied into cards.

## Important limits

- A hash is not anonymization. Low-entropy values can be guessed, and matching hashes can link two observations.
- Source logs may still be highly sensitive even when the output card is reduced. Keep sources local and apply normal access controls.
- A new provider field can create a new leak. Every adapter change needs a negative privacy test.
- The low-level `evidence_core` API validates envelope invariants but remains a construction primitive, not a redactor. Direct callers must supply already bounded, content-free scope and label values.
- DSH live reads are restricted to plain HTTP loopback, disable proxy use, and refuse redirects. Other adapters read local files only.
- Codex and OpenClaw receipt fields expose only bounded runtime facts in cards; proxy coordinates, credentials, local paths, process identifiers, and message bodies are not emitted.
- OpenClaw transcript roles are trusted only when the receipt binds an explicit bounded role to the matching hash; legacy hash-only rows do not produce a positive role-binding claim.
- Claude Code CLI receipts contribute turns, cost, model usage, and permission outcomes only when their `transcript_sha256` matches the analyzed transcript.
- Assertion-bridge scope values are replaced by per-field SHA-256 anchors before entering evidence envelopes; those hashes retain the guessability and linkage limits described above.
- HarnessReceipt does not inspect operating-system side effects, network traffic, or hidden provider calls unless a bounded receipt is supplied.

## Safe issue reports

Use synthetic fixtures whenever possible. Replace any real content with invented markers and verify that names, paths, identifiers, credentials, and account details are absent before sharing.
