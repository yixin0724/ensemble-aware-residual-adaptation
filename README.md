# Partner dependence in neural streamflow ensembles

Research code and reproduction materials for **Diagnosing Partner Dependence in Neural Residual Corrections for Streamflow Ensembles**.
Read the [manuscript](paper/manuscript.pdf), [supplement](paper/supplement.pdf), [partner-exchange guide](docs/partner-exchange.md), or [method-to-code guide](docs/method-code.md).

The manuscript snapshot was updated on **30 December 2026**. It separates the
complete-system forecast result from the incremental readout result and adds
the self-copy, partner-exchange and shared-adaptation analyses. The earlier
245-stage system experiment is unchanged; the partner analysis is exploratory
on the same evaluation panel.

Repository: [github.com/yixin0724/ensemble-aware-residual-adaptation](https://github.com/yixin0724/ensemble-aware-residual-adaptation).

The method adapts a residual model to the ensemble in which its predictions are used. Three component-supervised residual networks, three FiLM-Huber networks, and three CMAL networks form the prediction system. After initial training, the ensemble-risk stage updates only 1,188 residual output-layer parameters, while keeping the encoders and background networks fixed. The issued system then applies the selected member-level feedback rules using observations that have already arrived.

The study predicts daily streamflow at D+1 and D+7 for 60 CAMELS-US basins. It uses 128 days of history ending at D−2 and the retrospectively corrected CHIRPS-GEFS mean product from Caravan MultiMet v1.1. The results describe forecasting conditional on this archive; historical operational delivery was not reconstructed. The partner exchange uses six neural families and 15 pairs; its 225 cells share data and models and are not independent replications.

## Reported results

The first table reports macro MSE for the complete system relative to the
frozen historical anchor. It includes weather inputs, learning, combination
and feedback; it is not the isolated contribution of residual adaptation.

| Metric and reference | D+1 | D+7 |
| --- | ---: | ---: |
| Complete-system MSE vs frozen historical anchor | 41.75% lower | 15.41% lower |
| Complete-system NMSE vs selected conventional system | 3.21% lower | 0.76% lower |
| Complete-system MSE vs selected conventional system | 6.10% lower | 1.93% lower |
| Complete-system MAE vs selected conventional system | 0.14% higher | 1.89% higher |
| Readout NMSE vs individual adaptation, same update budget | 1.98% lower | 0.72% lower |

All four multiplicity-adjusted primary NMSE intervals include zero. High-flow
NMSE improves, while ordinary-date NMSE and MAE worsen. The affine control is
competitive; exact partner matching explains only a small part of the
separate-fit gain. See [results and uncertainty](docs/results.md) for the
full trade-offs, or run the [forecast-free exchange audit](audit/README.md).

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
| [experiments/partner_exchange/](experiments/partner_exchange/README.md) | Fixed partner-dependence analysis and input preflight |
| [audit/](audit/README.md) | Standard-library exchange-matrix recomputation |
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
