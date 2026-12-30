# Source provenance

[runtime-sources.json](runtime-sources.json) records the **240 runtime Python files**, their repository paths, generated run paths, sizes, and SHA-256 hashes. Of these, 237 match the completed experiment byte for byte. The GEFS range helper now discovers `curl` through `PATH` and reports a missing tool before reserving a transfer. Two TiDE-related modules have attribution comments added, with identical parsed Python definitions. The records retain the original identities and describe these changes. Model, training, scoring, and fixed data-recipe definitions are unchanged.

In each runtime record, `path` locates the file in this repository and `runtime_path` locates it in a generated experiment. For example, `experiments/drivers/` maps to `code/research/`. This mapping preserves the existing driver imports while grouping the distributed experiment materials together.

[reference-sources.json](reference-sources.json) maps retained code, data recipes, reports, tests, and PDFs to the reviewed inputs from which they were copied. The original review-package manifest hash is preserved. This file describes copied source material; newly written repository helpers and documentation are covered by [repository-manifest.json](../repository-manifest.json).

The manuscript entries identify their later document build separately. Other copied scientific materials retain their original review-package source, so a manuscript update does not imply that the experiments were rerun.

Saved scientific reports retain original relative research identifiers. They are provenance records, not assumptions that an unpublished local workspace is available on a reader's machine. The run initializer uses explicit local data and new output paths.

The two extra research sources support the same-pool sensitivity and its recorded dependency. They do not add stages to the primary 245-stage programme.

Run `python -I -B scripts/verify_repository.py` to verify identities, saved-result consistency, local links, and text portability. Add `--pdf` to inspect the accompanying PDF files with Poppler. These checks do not reproduce missing prediction arrays or retrain the experiment. The file manifest describes this paper snapshot; a mismatch after a local edit identifies changed content.

[Validation scope](validation.json) records the checked dependency set, installed-source count, artificial tests, and relocated plan. It does not assert a new full training replay or a fresh live data download.

Files that differ from their copied source are marked with a transformation. For those records, `source_bytes` and `source_sha256` identify the original file; `bytes` and `sha256` identify this repository version.

The later `experiments/partner_exchange/` sources add explicit full-run and
locked-input roots, separate outputs and an import-safe table entry point.
The original scientific settings are unchanged. Their binding and import
checks do not constitute a complete diagnostic replay. `audit/` contains the
forecast-free aggregate exchange recomputation, and `paper/` contains the v49
manuscript snapshot.
