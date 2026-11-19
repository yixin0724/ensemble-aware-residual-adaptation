# Paper experiment

This directory groups the fixed experiment's drivers and input recipe.

| Directory | Contents | Entry point |
| --- | --- | --- |
| [drivers](drivers/README.md) | Experiment orchestration, model selection, refit, feedback, scoring, and sensitivity drivers | `python -B scripts/prepare_run.py` from the repository root |
| [recipe](recipe/README.md) | Basin selection, data identities, metadata, scientific settings, and timing reference | `python -B scripts/prepare_data.py describe` from the repository root |

The [reproduction guide](../docs/reproduction.md) supplies the complete commands. The initializer copies the recorded drivers into a new run's `code/research/` directory. That runtime layout preserves the experiment's established imports and source checks. The distribution-to-run mapping is recorded in [runtime-sources.json](../provenance/runtime-sources.json).

The recipe contains metadata and source identities. Downloaded time series and generated experiment outputs belong in the separate directories supplied to the commands.
