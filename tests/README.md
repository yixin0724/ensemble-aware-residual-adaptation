# Correctness checks

Run from the repository root in the installed environment:

~~~sh
python -B scripts/run_checks.py
~~~

The tests use artificial inputs to check:

- Residual reconstruction, nonnegative decoding, and output-coordinate equivalence.
- Analytic ensemble-risk gradients, isolated-control curvature, and member-change identities.
- FiLM conditioning and CMAL density/mean consistency.
- Historical preprocessing restricted to allowed training information.
- Lead-specific issue times, observation maturity, and feedback behavior.
- Fixed-recipe path, byte-range, ZIP, and checksum handling without contacting providers.
- Detection of hardcoded filesystem paths while accepting web addresses, Git ignore rules, and relative path construction.
- GEFS tool discovery, a missing tool, bounded range responses, and cached responses without contacting a provider.

Some tests share artificial fixtures from other test modules. Keep those modules together when running individual tests. Small optimizer updates check the implementation; forecast accuracy is reported in [the results guide](../docs/results.md).
