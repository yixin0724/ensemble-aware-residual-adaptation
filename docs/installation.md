# Install the experiment environment

Use Python **3.12.10** to match the recorded experiment. The package requires Python 3.10 or later; the full dependency lock has been checked on macOS arm64 with Python 3.12.10. Reproduction on Linux, Windows, other Python versions, or GPUs requires validation.

From the repository root:

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install --no-build-isolation --no-deps .
python -m pip check
~~~

The lock includes setuptools 84.0.0, so the project can build without an isolated build environment. The build requires setuptools 77 or later for its SPDX license metadata. [pyproject.toml](../pyproject.toml) declares the package, optional dependency groups, and license files included in the wheel. [requirements-tested.txt](../requirements-tested.txt) lists the direct numerical requirements; the full lock also pins transitive dependencies.

Installing the wheel installs `runoff_response` and its low-level `runoff-response` CLI. Keep this repository alongside the installation: the paper's recipe, experiment drivers, and planning scripts are repository files, not package data.

## Check the installation

~~~sh
python -c "import runoff_response; import torch; import numpy; print(torch.__version__, numpy.__version__)"
python -B scripts/run_checks.py
python -B scripts/prepare_run.py --help
~~~

The checks use artificial inputs to exercise the residual objective, equivalent decoding, conditional means, information availability, feedback timing, and download boundaries. They run small tensor operations and temporary-file checks.

The `runoff-response fit` and `runoff-response predict` commands run individual jobs. Follow [the reproduction guide](reproduction.md) to include the paper's model selection, refit, feedback, and statistical analysis.

The main data preparation command uses Python's standard library. The separate GEFS range helper requires `curl` on `PATH` and reports a missing executable before reserving a transfer.

## Check the repository PDFs

The standard-library repository check scans source, documentation, configuration, and saved text records for hardcoded filesystem paths. Paths are supplied relative to the repository or derived at runtime from the executing script. Git ignore patterns that start with a slash are anchored to the repository root.

For PDF text, metadata, links, and attachments, install [Poppler](https://poppler.freedesktop.org/) with your platform's package manager and make `pdftotext`, `pdfinfo`, and `pdfdetach` available on `PATH`. Then run:

~~~sh
python -I -B scripts/verify_repository.py --pdf
~~~

The result must report `"absolute_path_findings": 0` and `"pdf_files_checked": 2`. The PDF check is separate from model execution and does not add a numerical dependency.

## Compute and storage

The original study ran on CPU with two numerical threads and one statistics thread. A completed same-machine full replay took 14.4510 hours. The 20.66-second number in the paper concerns one selected adaptation invocation, not end-to-end training.

The public raw files total about 305 MiB after CAMELS member extraction. Generated arrays and training artifacts require substantially more space. The example full-run declaration reserves 32 GiB for artifacts plus 20 GiB of disk headroom. The planning-only command does not allocate or train those artifacts.

The numerical implementation uses CPU tensors in several paths, so CUDA execution requires code changes and validation. If dependency pins are unavailable on another platform, record the changed environment and validate the reproduction results.
