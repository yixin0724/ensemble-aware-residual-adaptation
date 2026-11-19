# Map the method to the code

The main system identifier in the result files is **BR_C_full_S**. The adaptation is applied to three existing C networks within a nine-network ensemble.

1. Train component-supervised residual networks C and the FiLM-Huber and CMAL backgrounds.
2. Freeze the C encoders and both backgrounds. Update the 1,188 C output-layer parameters against the complete ensemble risk, with a penalty on member prediction changes.
3. Select the adaptation epoch on 2008 and repeat that selected procedure after refit. For issued S, use C without local updates, locally adapt FiLM with mature labels, and average the frozen and calibrated CMAL predictions before the final ensemble mean.

## Implementation map

| Paper concept | Source |
| --- | --- |
| Center and signed large-residual components | [conditional.py](../src/runoff_response/conditional.py), [scaled_components.py](../src/runoff_response/scaled_components.py) |
| Complete nonnegative Q decoding and matched point coordinates | [output_aligned_components.py](../src/runoff_response/output_aligned_components.py) |
| Frozen-background objective, member-change penalty, and trainable layers | [fixed_background_continuation.py](../src/runoff_response/fixed_background_continuation.py) |
| FiLM basin conditioning | [entity_sharing.py](../src/runoff_response/entity_sharing.py) |
| CMAL and its component-mean parameterization | [distribution.py](../src/runoff_response/distribution.py), [mean_distribution.py](../src/runoff_response/mean_distribution.py) |
| TiDE and forecast-aware LSTM controls | [tide_endpoint.py](../src/runoff_response/tide_endpoint.py), [forecast_lstm_endpoint.py](../src/runoff_response/forecast_lstm_endpoint.py) |
| Issue grid and observation arrival | [forecast_arrivals.py](../src/runoff_response/forecast_arrivals.py) |
| Independent lead-specific feedback | [independent_feedback.py](../src/runoff_response/independent_feedback.py), [scaled_nonlinear_readout.py](../src/runoff_response/scaled_nonlinear_readout.py) |
| Current ordinary-system composition and selection menu | [background_risk_confirmation_program_v3.py](../experiments/drivers/background_risk_confirmation_program_v3.py) |
| Complete experiment driver | [reproduce_background_risk_v1.py](../experiments/drivers/reproduce_background_risk_v1.py) |
| Paper's fixed-scale NMSE override | [background_risk_confirmation_metric_v1.py](../experiments/drivers/background_risk_confirmation_metric_v1.py) |
| Primary uncertainty and statistical support | [background_risk_confirmation_statistics_v2.py](../experiments/drivers/background_risk_confirmation_statistics_v2.py) |

## Distinguish F from S

Regional F averages three C predictions, three FiLM predictions, and three CMAL predictions within their families, then averages the three family means. The second-stage objective directly optimizes this regional F.

Issued S first applies each family's selected feedback policy at the member level and then follows the same averaging order. The paper evaluates whether the regional adaptation's benefit remains after that transformation. F and S are different calculations.

In `fixed_background_continuation.risk_terms`, `objective="full"` uses the full ensemble's historical-scale squared error. The matched `objective="isolated"` control uses C's family-mean risk with a 1/9 factor matching its curvature. Both can use the same member-change penalty.

## Experiment settings

The scientific recipe retains 19 adaptation trajectories and their controls. The selected main C programme adds one adaptation epoch. Baseline endpoints and feedback rules are selected on 2008; later outcomes do not select the reported primary endpoint.

Some modules import earlier numbered implementations, so version suffixes do not indicate whether a file is still used. The [source provenance guide](../provenance/README.md) records the runtime files, distribution changes, and two additional dependencies for the same-pool analysis.

The [manuscript](../paper/manuscript.pdf) gives the mathematical definitions. [Third-party attribution](../third_party/README.md) records the borrowed methods and reference implementations.
