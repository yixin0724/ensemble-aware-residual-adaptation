# Experiment drivers

The current paper is reproduced through [scripts/prepare_run.py](../../scripts/prepare_run.py), which places these sources in a fresh run and generates the complete programme.

| Entry | Role |
| --- | --- |
| [reproduce_background_risk_v1.py](reproduce_background_risk_v1.py) | Plan, inspect, execute, and resume the fixed 245-stage study |
| [background_risk_reproduction_inputs_v1.py](background_risk_reproduction_inputs_v1.py) | Reconstruct inputs with explicit raw-root paths |
| [background_risk_confirmation_program_v3.py](background_risk_confirmation_program_v3.py) | Current ensemble graph and strong conventional selection menu |
| [background_risk_confirmation_metric_v1.py](background_risk_confirmation_metric_v1.py) | Paper-specific historical-scale NMSE selection |
| [background_risk_confirmation_statistics_v2.py](background_risk_confirmation_statistics_v2.py) | Statistical support and comparisons |
| [same_pool_weighting_sensitivity_v1.py](same_pool_weighting_sensitivity_v1.py) | Additional same-pool weighting sensitivity |

The remaining files are runtime or analysis dependencies. Some modules import and extend earlier numbered implementations, so an old suffix does not mean a file is unused. [Source provenance](../../provenance/README.md) maps the files to the original experiment and documents distribution changes.

Use the [reproduction guide](../../docs/reproduction.md). Standalone historical helper entry points can assume the generated run layout; they are not interchangeable top-level reproduction commands.
