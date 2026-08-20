# Contributing

HarnessReceipt welcomes small, evidence-backed changes.

Before proposing a change:

1. explain which ledger layer is missing or misclassified;
2. add a synthetic fixture or unit test that fails before the change;
3. keep prompts, tool bodies, paths, identifiers, and credentials out of expected cards;
4. state what the new evidence proves and what it still does not prove;
5. run `python3 -m unittest discover -s tests -v`.

Adapter requests should include a link to the public schema or documentation when available. A screenshot or a single real session is not enough to establish a stable adapter contract.

Large rewrites, network services, telemetry, raw-content storage, and execution features are out of scope for the alpha preview unless first discussed as a design proposal.

Unless explicitly stated otherwise, contributions intentionally submitted for inclusion in HarnessReceipt are licensed under Apache-2.0, as described by the repository's `LICENSE` file.
