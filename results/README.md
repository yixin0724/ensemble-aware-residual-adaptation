# Saved results

| Location | Contents |
| --- | --- |
| [reference/scientific-report.json](reference/scientific-report.json) | Main scientific synthesis: 58 systems, 116 full-period summaries, four primary comparisons, uncertainty, and partitions |
| [same-pool/](same-pool) | Later development sensitivity with frozen convex weights and solver checks |
| [saved-risk/design-evidence.json](saved-risk/design-evidence.json) | Existing risk identities and penalty history |
| [reproduction-summary.json](reproduction-summary.json) | Concise provenance for the completed original same-machine full replay |

The scientific JSON files contain the original results. Embedded paths identify the source artifacts, which are stored separately. The replay summary extracts the main checks from the full report and records its source hashes.

Use [the results guide](../docs/results.md) to interpret the comparisons, or run `python -I -B scripts/summarize_results.py`. No raw time series, neural checkpoints, or prediction arrays are included.

The later partner diagnostic has an independent [aggregate audit](../audit/README.md)
and [analysis sources](../experiments/partner_exchange/README.md). Those aggregate
scores are exploratory on the same evaluation panel. No new cohort or independent
training result is claimed.
