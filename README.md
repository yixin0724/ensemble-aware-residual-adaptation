# Ensemble-aware residual adaptation for daily streamflow forecasting

Research code and reproduction materials for **Ensemble-Aware Residual Adaptation for Daily Streamflow Forecasting**.
Read the [manuscript](paper/manuscript.pdf), [supplement](paper/supplement.pdf), or [method-to-code guide](docs/method-code.md).

The accompanying manuscript draft was updated on **19 November 2026**. This revision clarifies the ensemble-adaptation problem and historical evaluation periods, and adds two recent streamflow studies. The reported experiments and results are unchanged.

Repository: [github.com/yixin0724/ensemble-aware-residual-adaptation](https://github.com/yixin0724/ensemble-aware-residual-adaptation).

The method adapts a residual model to the ensemble in which its predictions are used. Three component-supervised residual networks, three FiLM-Huber networks, and three CMAL networks form the prediction system. After initial training, the ensemble-risk stage updates only 1,188 residual output-layer parameters, while keeping the encoders and background networks fixed. The issued system then applies the selected member-level feedback rules using observations that have already arrived.

The study predicts daily streamflow at D+1 and D+7 for 60 CAMELS-US basins. It uses 128 days of history ending at D−2 and the retrospectively corrected CHIRPS-GEFS mean product from Caravan MultiMet v1.1. The results describe forecasting conditional on this archive; historical operational delivery was not reconstructed.

## Reported results

Positive percentages indicate lower basin-macro NMSE for the complete proposed system.

| Reference | D+1 reduction | D+7 reduction |
| --- | ---: | ---: |
| Historical baseline B | 35.91% | 15.12% |
| Selected strong conventional system | 3.21% | 0.76% |
| Matched isolated adaptation | 1.98% | 0.72% |

The first comparison measures the complete system, including weather information, model learning, combination, and feedback. The other comparisons assess additional gains over strong or matched alternatives. All four multiplicity-adjusted primary intervals include zero. Full-period MAE is slightly higher than the selected conventional system, while high-flow MAE is lower. See [results and uncertainty](docs/results.md) for the intervals, metric tradeoffs, and ordinary Z control.

## Inspect the results without installing numerical libraries

Clone the repository and enter its directory:

~~~sh
git clone https://github.com/yixin0724/ensemble-aware-residual-adaptation.git
cd ensemble-aware-residual-adaptation
~~~

Run these commands from that directory with Python 3.10 or later:

~~~sh
python -I -B scripts/verify_repository.py
python -I -B scripts/summarize_results.py
python -I -B scripts/prepare_data.py describe
~~~

The first command verifies file identities, saved evidence, local links, and the absence of hardcoded filesystem paths in distributed text. The second reconstructs the table above from saved scores. The third lists the required public data and expected transfer size. These commands do not train models or fetch data. Use `python -I -B scripts/verify_repository.py --pdf` to inspect PDF content as well; this additional check requires [Poppler tools](docs/installation.md#check-the-repository-pdfs).

## Install the experiment environment

The recorded environment is Python 3.12.10 on macOS arm64. The complete pinned dependency set is in [requirements-lock.txt](requirements-lock.txt). Availability and numerical behavior on other platforms require checking.

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install --no-build-isolation --no-deps .
python -B scripts/run_checks.py
~~~

The checks exercise gradients, decoding, training-only preprocessing, label timing, and bounded data acquisition on artificial inputs. See [installation](docs/installation.md) for dependency and packaging details, and [results](docs/results.md) for forecast performance.

## Reproduce the fixed experiment

Prepare the data in a sibling directory. The explicit `fetch` action retrieves the 130 external files and copies seven supplied metadata files. Existing matching files are reused. A server that ignores a CAMELS byte-range request causes an error; the tool does not download the full archive as a fallback.

~~~sh
python -B scripts/prepare_data.py fetch --raw-root ../runoff-data
python -B scripts/prepare_data.py verify --raw-root ../runoff-data
python -B scripts/prepare_run.py --raw-root ../runoff-data --output ../runoff-plan
~~~

The last command verifies all 137 inputs and creates the complete 245-stage plan. It does not start numerical work. To run the experiment, use a separate new run directory and declare a whole-run resource allocation as described in the [reproduction guide](docs/reproduction.md).

A prior complete same-machine replay took **14.4510 hours** and matched the original scientific arrays, checkpoints, predictions, and statistics at zero numerical tolerance. This is a reference for the measured host, not a runtime guarantee or cross-platform replication.

## Repository layout

| Location | Contents |
| --- | --- |
| [src/runoff_response/](src/runoff_response) | Model, preprocessing, feedback, and evaluation library |
| [experiments/](experiments/README.md) | Fixed experiment drivers, data recipe, calendars, and scientific settings |
| [scripts/](scripts/README.md) | Verification, data preparation, planning, and saved-result commands |
| [results/](results/README.md) | Original saved scores, sensitivity records, and replay summary |
| [tests/](tests/README.md) | Artificial-data correctness checks |
| [docs/](docs/README.md) | Installation, data, reproduction, methods, and result interpretation |
| [paper/](paper/README.md) | Accompanying manuscript and supplement |
| [provenance/](provenance/README.md) | File identities and mapping to the sources used in the experiment |
| [third_party/](third_party/README.md) | Method attribution, source assessment, and reference-code license notices |

Raw time series, neural checkpoints, prediction arrays, virtual environments, and temporary files are excluded. Reproduction creates new outputs outside the source tree.

The [architecture guide](docs/architecture.md) maps package responsibilities and explains how repository paths become generated run paths.

## License and citation

The original project code and documentation use the **[Apache License 2.0](LICENSE)**. Preserve [NOTICE](NOTICE) and applicable third-party notices when distributing the code. Provider metadata, external datasets, and manuscript PDFs have separate terms; see [licensing](docs/licensing.md) and [data attribution](DATA-ATTRIBUTION.md).

The manuscript is in preparation. The final author list and paper citation remain pending in [CITATION.md](CITATION.md).
