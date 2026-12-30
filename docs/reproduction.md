# Reproduce the paper experiment

Use `scripts/prepare_run.py` to create a fresh run of the paper's **245-stage experiment**, including model selection, comparisons, refit, feedback, and statistical analysis. The run uses the fixed data recipe and recorded runtime sources. [Source provenance](../provenance/README.md) documents their versions and distribution changes.

## 1. Verify source and data

Install the [recorded environment](installation.md) and prepare the [public data](data.md), then run:

~~~sh
python -I -B scripts/verify_repository.py
python -B scripts/prepare_data.py verify --raw-root ../runoff-data
~~~

Keep the source repository, raw data, and generated run in separate directories. All subsequent paths are relative to the repository root.

## 2. Inspect a plan without training

~~~sh
python -B scripts/prepare_run.py --raw-root ../runoff-data --output ../runoff-plan
~~~

The output directory must be new and its parent must exist. Preparation checks 137 input identities, copies the recorded runtime, and creates:

| File | Meaning |
| --- | --- |
| `../runoff-plan/preparation/report.json` | Input checks, copied sources, and explicit execution state |
| `../runoff-plan/manifests/scientific-design.json` | Fixed scientific fields with paths bound to the new run |
| `../runoff-plan/manifests/resources.json` | Resource declaration with execution disabled |
| `../runoff-plan/programme/plan.json` | The 245-stage experiment graph |

The report must state `"numerical_execution_started": false` and `"scientific_stages": 245`. Stage 188 is the common seal before later evaluation. Planning does not decode the raw arrays, create the prepared numerical inputs, or fit a model.

## 3. Run the experiment with a declared allocation

Use a different new directory for execution. The following example uses the earlier 17.7-hour estimate and a 24-hour allocation:

~~~sh
python -B scripts/prepare_run.py --raw-root ../runoff-data --output ../runoff-run --admit --estimated-hours 17.7 --round-hours 24 --artifact-gib 32 --memory-policy observe_only
python -B ../runoff-run/code/research/reproduce_background_risk_v1.py execute --source-root ../runoff-run --plan programme/plan.json
~~~

Set the estimate for your machine. The initializer requires the allocation to exceed the estimate and checks disk space for the declared artifacts plus 20 GiB of headroom. The completed reference replay took 14.4510 hours on its measured CPU host; it is not a prediction for a new host.

The example's `observe_only` policy records memory without using it as a launch/stop threshold. The alternative `enforce` policy applies the recorded per-worker memory limits. Both retain source-identity, stage-order, time, and disk checks.

Execution is serial. Use one executor per run. After an interruption, inspect the execution record and failure before restarting the same command. The driver checks source identities and stage records before reusing completed work. Use a new run when changing the method or experiment configuration.

## 4. Understand the calendar

| Stage family | Scientific role |
| --- | --- |
| Historical reconstruction | Rebuild baseline B, raw predictors, scales, and availability masks |
| Regional fitting | Train candidate neural families and trees on 2000–2007 targets |
| Early selection | Select recipes, checkpoints, feedback, and adaptation epochs on 2008 |
| Refit | Refit the selected programme on 2000–2008 targets |
| Later forecast replay | Issue forecasts from 2009-01-02 through 2014-12-31, using only mature labels |
| Evaluation | Score targets before 2015-01-01 and perform the 10,000 joint block resamples |

[input-settings.example.json](../experiments/recipe/input-settings.example.json) initializes historical baseline reconstruction. Its early phases are not the regional neural training calendar. The latter is in [scientific-design.json](../experiments/recipe/provenance/scientific-design.json).

Three seeds are ensemble members. They do not constitute three independent repetitions of the entire study. The preserved refit repetitions and completed full replay check computational repeatability.

## 5. Inspect completed outputs

~~~sh
python -B ../runoff-run/code/research/reproduce_background_risk_v1.py inspect --source-root ../runoff-run --plan programme/plan.json
~~~

The generated `programme/analysis/report.json` contains the original programme's statistical outputs; stage receipts and fitted artifacts are under the generated run. [results/reference/scientific-report.json](../results/reference/scientific-report.json) is the subsequent saved-score synthesis used for the paper, including descriptive partitions and costs. It is not expected to be byte-identical to the lower-level programme report.

The repository provides the original saved scores and a [summary of the completed full replay](../results/reproduction-summary.json). It excludes the large original checkpoints and prediction arrays. Comparing a new run against those omitted per-file payloads requires the original payloads; file hashes alone cannot reconstruct them.

For a lightweight check of the reported numbers:

~~~sh
python -I -B scripts/summarize_results.py --format json
~~~

This command reads the saved results without running the experiment. The [same-pool weighting sensitivity](same-pool.md) is a separate post-study analysis beyond the 245-stage primary programme.

For the later self-copy, shared-fit and 15-by-15 partner-exchange analysis, see
[partner exchange](partner-exchange.md). Its immediate aggregate audit uses only
the Python standard library; a full diagnostic replay additionally needs the
completed-run predictions and locked control inputs.
