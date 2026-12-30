# Partner-dependence diagnostic

The later diagnostic asks whether a residual readout depends on the identities
of its ensemble partners. It is an exploratory analysis on the already
examined 60-basin panel, not new external validation.

## Recompute the saved exchange contrasts now

From the repository root, use Python 3.10 or later:

~~~sh
python -I -B audit/reproduce.py
~~~

Only the standard library is needed. The script checks the 15-by-15 exchange
identities, uniform mismatch cost, worst fixed assignment and ordered
individual → self-copy → mismatch → matched decomposition. The accompanying
JSON contains aggregate scores, not raw observations, forecasts or models.

This validates aggregate arithmetic, not training, preprocessing, prediction
generation or bootstrap draws. It does not cover every supplemental table.

## Prepare the full diagnostic analysis

First obtain the public data and complete the original 245-stage run as
described in [reproduction](reproduction.md). The partner analysis additionally
requires the locked later controls and grid used by the original experiment.
Its drivers validate these inputs before any training.

Set three explicit locations:

- `RUNOFF_RUN_ROOT`: completed full-run root, containing `programme/` and
  `inputs/`.
- `RUNOFF_EXPERIMENT_ROOT`: root of the externally locked grid, affine control
  predictions, cohort and the analysis lock.
- `RUNOFF_ANALYSIS_LOCK`: path of that lock relative to the previous root.

The preserved lock contains original relative directory names. The thin
binding removes the known original full-run prefix and resolves the result
within the caller's root; absolute paths and `..` are rejected.

Check all required manifests, C origins and regional partner predictions
without loading arrays or starting training:

~~~sh
python -B experiments/partner_exchange/check_inputs.py \
  --run-root ../completed-run \
  --workspace ../locked-data-root \
  --lock ../locked-data-root/analysis-lock.json
~~~

Then run the analysis in a separate output directory:

~~~sh
export PYTHONPATH="$PWD/src:$PWD/experiments/drivers:$PWD/experiments/partner_exchange"
export RUNOFF_RUN_ROOT=../completed-run
export RUNOFF_EXPERIMENT_ROOT=../locked-data-root
export RUNOFF_ANALYSIS_LOCK=analysis-lock.json
export RUNOFF_OUTPUT=../new-partner-output
python -B experiments/partner_exchange/refit.py
python -B experiments/partner_exchange/decode.py
python -B experiments/partner_exchange/shared.py
python -B experiments/partner_exchange/self_control.py
python -B experiments/partner_exchange/order_check.py
python -B experiments/partner_exchange/cross.py
python -B experiments/partner_exchange/compare.py
python -B experiments/partner_exchange/controls.py
python -B experiments/partner_exchange/contrasts.py
python -B experiments/partner_exchange/exchange_bound.py
~~~

The drivers preserve the original fixed configurations and numerical logic.
They add explicit input/output binding and defer table generation until its
entry point is called. They do not perform a new independent evaluation.

## Validation boundary

The source audit validated 49 manifests/checkpoints/prediction files by hash,
loaded the frozen 60-basin archive, created the prepared runtime and imported
the 12 core modules without starting training. An independent reproduction of
the entire partner diagnostic has not yet been run from these relocated
drivers. Do not interpret import and input checks as a successful end-to-end
replay. The saved scientific results and the aggregate exchange audit are the
evidence for the current manuscript.
