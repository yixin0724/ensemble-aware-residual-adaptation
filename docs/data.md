# Prepare the public data

The fixed [file manifest](../experiments/recipe/file-manifest.json) identifies **60 CAMELS-US basins**, **130 external files**, and **seven bundled metadata files**. The 130 external files total 319,435,036 bytes in their required stored form. The files comprise 120 individual CAMELS text files, six weather coordinate objects, and four compressed weather blocks.

The source URLs, sizes, SHA-256 values, and CAMELS ZIP member identities are part of the manifest. Data attribution and provider terms are in [DATA-ATTRIBUTION.md](../DATA-ATTRIBUTION.md).

## Inspect the transfer before fetching

~~~sh
python -I -B scripts/prepare_data.py describe
~~~

The output lists the exact required file counts and expected transfer bytes. CAMELS members arrive compressed, so transfer size differs from the extracted input-file size.

## Fetch the fixed inputs

Use a raw directory separate from the repository and future run directory:

~~~sh
python -B scripts/prepare_data.py fetch --raw-root ../runoff-data
python -B scripts/prepare_data.py verify --raw-root ../runoff-data
~~~

Fetching is explicit and serial. The default transfer allowance is 384 MiB. Matching local files are reused. A changed existing file is reported rather than replaced. A partial failed download must be investigated before retrying. Each completed file must pass its expected size and SHA-256.

For CAMELS, the tool requests only the recorded ZIP member range and requires HTTP 206 with the exact Content-Range. It checks the local header, member name, decompressed size, CRC32, and SHA-256. It refuses a server response containing the whole 3.4 GB archive. If the provider changes its range behavior, retain the manifest and obtain the named members with another range-capable client or an existing local archive.

Weather coordinates and blocks are retrieved from their exact Caravan MultiMet v1.1 object URLs. They remain compressed on disk. No full Zarr store is requested.

Download handling is tested with artificial HTTP responses, and existing local inputs have been verified separately. Provider availability has not been rechecked through a complete live download.

## Use files you already have

Place the external files at the manifest's relative paths under your raw directory, then copy only the supplied metadata:

~~~sh
python -B scripts/prepare_data.py copy-metadata --raw-root ../runoff-data
python -B scripts/prepare_data.py verify --raw-root ../runoff-data
~~~

A complete check returns `"verified_files": 137`, with empty missing and changed lists. This checks bytes; numerical decoding occurs in the experiment's input-preparation stages.

## Input meaning

| Input | Role |
| --- | --- |
| CAMELS streamflow | Daily target and observed history, converted to mm/day |
| CAMELS Daymet forcing | Historical precipitation and temperature |
| Basin attributes | Fixed known-basin covariates and HUC grouping |
| CHIRPS-GEFS mean | Retrospectively corrected weather input, origin D−1 |

For virtual issue day D, observed history ends at D−2. The model uses the first 4 or 10 weather positions for the respective D+1 or D+7 daily target. Labels mature two days after their target date. The 128-day historical window, units, and delay are recorded in [input-contract.json](../experiments/recipe/input-contract.json).

The provider's correction uses 2000–2019 climatology and the complete 16-day precipitation total. Historical operational delivery and exact precipitation/flow-day alignment were not reconstructed. The experiment therefore evaluates forecasts conditional on this archive, not a verified real-time replay.

The fixed cohort has HUC groups 02, 03, 10, and 17 with 14, 30, 4, and 12 basins. Every evaluation basin contributes its own earlier training data. This is forecasting for observed basins, not ungauged-basin transfer.
