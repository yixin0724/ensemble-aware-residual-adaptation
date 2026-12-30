# Partner-dependence experiment protocol

This is the protocol for the later 60-basin partner exchange in the v49
manuscript. It extends, rather than replaces, the original 245-stage system
reproduction. The experiment uses saved regional and issued forecasts from a
completed full run, and it does not read a new evaluation cohort.

## Inputs and information boundary

- `inputs/early-bundle.json` and `inputs/later-bundle.json` are the prepared
  input descriptions in a completed full run.
- `programme/configuration/mixed.json` defines the frozen C model.
- `programme/background/prepared/refit.json` identifies the three C origins.
- `programme/neural/joint-freeze.json` identifies frozen partner checkpoints
  and their regional predictions.
- `programme/background/selection/report.json` fixes the C update rule.
- `programme/background/refits/C_full/report.json` checks exact recovery of
  the original FiLM/CMAL pair endpoint.
- `programme/background/evaluation/report.json` supplies the issued forecast
  reference used for that endpoint.
- `results/affine-flow-slices-v1/analysis-lock.json` binds the grid, frozen
  prediction arrays, affine predictions and 60-basin cohort by SHA-256.

The original protocol names are retained in the documents and code. They are
converted to explicit input arguments or paths beneath a supplied completed-run
root before running. No private absolute path is required.

## Frozen comparison

For all 15 unordered pairs among FiLM, CMAL, scale-aware Huber, residual MSE,
TiDE and forecast-LSTM, adapt C for one epoch with the original member-anchor
penalty and 1,188 trainable readout parameters. Do not select epochs, partners,
basins, evaluation metrics or feedback rules from the later partner-exchange
outcomes. Cross all 15 adapted readouts with all 15 real forecast pairs.

The separate fit, frozen self-copy, average-target shared fit, prediction
average, original FiLM/CMAL readout and affine controls use the same later
scoring dates and partner forecasts. The shared affine fit uses common partner
coefficients. The shared neural target is exact for uniform average squared
pair risk, not a claim of equality to 15 independently optimized fits.

## Uncertainty and interpretation

Scores are basin-macro NMSE, MSE and MAE at D+1 and D+7. Exploratory exchange
intervals use common HUC and circular 90-day target-date blocks, retaining
basin/date pairing. They condition on the saved forecasts. The exchange is
post-study evidence on an already examined 60-basin panel, not an independent
external validation. Do not present the 225 shared-data cells as independent
replications, or attribute complete-system gains to the readout alone.

## Lightweight audit

`audit/reproduce.py` requires only Python 3.10 and the accompanying aggregate
`audit/summary.json`. It independently reconstructs the mismatch cost, worst
fixed assignment and ordered decomposition from forecast-free aggregate
matrices. It cannot recreate model training, input preparation, predictions or
bootstrap draws. The raw-data preparation guide describes how to generate the
full-run inputs required by the analysis drivers.
