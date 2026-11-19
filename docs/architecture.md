# Repository structure

The repository separates reusable Python code, the fixed paper experiment, reader commands, and supporting evidence.

~~~text
ensemble-aware-residual-adaptation/
├── src/runoff_response/       Python package
├── experiments/
│   ├── drivers/               Fixed experiment and sensitivity drivers
│   └── recipe/                Data recipe and scientific settings
├── scripts/                   Reader-facing repository commands
├── tests/                     Correctness checks with artificial inputs
├── docs/                      Installation, methods, and reproduction guides
├── results/                   Saved paper scores and supporting analyses
├── paper/                     Manuscript and supplement PDFs
├── provenance/                Source identities and validation scope
├── third_party/               Attribution, source assessment, and license texts
├── LICENSE                    Apache-2.0 license
├── NOTICE                     Attribution and separate-material notices
└── pyproject.toml             Build, dependency, CLI, and license metadata
~~~

The root also contains the README, citation and data notices, dependency locks, and the snapshot manifest.

## Find a package component

| Responsibility | Main modules |
| --- | --- |
| Residual components and point decoding | [conditional](../src/runoff_response/conditional.py), [scaled_components](../src/runoff_response/scaled_components.py), [output_aligned_components](../src/runoff_response/output_aligned_components.py) |
| Ensemble-aware adaptation | [fixed_background_continuation](../src/runoff_response/fixed_background_continuation.py), [fixed_background_training](../src/runoff_response/fixed_background_training.py) |
| Backgrounds and representative baselines | [entity_sharing](../src/runoff_response/entity_sharing.py), [mean_distribution](../src/runoff_response/mean_distribution.py), [tide_endpoint](../src/runoff_response/tide_endpoint.py), [forecast_lstm_endpoint](../src/runoff_response/forecast_lstm_endpoint.py) |
| Data and historical preprocessing | [raw_inputs](../src/runoff_response/raw_inputs.py), [historical_preprocessing](../src/runoff_response/historical_preprocessing.py), [cohort_weather](../src/runoff_response/cohort_weather.py) |
| Observation availability and feedback | [forecast_arrivals](../src/runoff_response/forecast_arrivals.py), [independent_feedback](../src/runoff_response/independent_feedback.py), [scaled_nonlinear_readout](../src/runoff_response/scaled_nonlinear_readout.py) |
| Evaluation and execution support | [evaluation](../src/runoff_response/evaluation.py), [paper_statistics](../src/runoff_response/paper_statistics.py), [execution](../src/runoff_response/execution.py), [io](../src/runoff_response/io.py) |

The package retains the established `runoff_response.<module>` imports. Several drivers compose earlier implementations, so versioned filenames can remain active dependencies. [The method map](method-code.md) identifies the files most relevant to the paper.

## Repository paths and generated run paths

| Distribution location | Generated location |
| --- | --- |
| `src/runoff_response/` | `code/src/runoff_response/` |
| `experiments/drivers/` | `code/research/` |
| `experiments/recipe/provenance/` | `provenance/` |
| Fixed recipe settings and supplied data paths | New `manifests/` and programme configuration |

`scripts/prepare_run.py` performs this mapping and verifies copied file identities. Run its public entry point from the repository root. The command and data interfaces are listed in [scripts/README.md](../scripts/README.md).

Raw data, fitted weights, prediction arrays, environments, and generated runs remain outside the source snapshot. Saved `results/` files support inspection of the paper's existing evidence; a new experiment writes to its own run directory.
