# Interpret the reported results

The complete [saved scientific report](../results/reference/scientific-report.json) contains 58 systems, 116 system/lead summaries, four primary comparisons, and descriptive spatial and flow-conditioned analyses.

The primary metric is **basin-macro NMSE using a fixed historical scale**. It is not 1−NSE computed with test-period variance. Positive relative reduction means lower error:

~~~text
relative reduction (%) = 100 × (1 − proposed error / reference error)
~~~

## Complete-system and adaptation comparisons

| Reference for BR_C_full_S | D+1 NMSE reduction | D+7 NMSE reduction |
| --- | ---: | ---: |
| Historical baseline B | 35.91% | 15.12% |
| Selected strong conventional system | 3.21% | 0.76% |
| Matched isolated adaptation | 1.98% | 0.72% |

The complete system's reduction in macro MSE relative to B is 41.75% / 15.41%. These large historical-baseline comparisons include the value of weather inputs, model fitting, combination, and feedback. They are not attributed solely to ensemble-risk adaptation.

Against the selected strong conventional system, macro MSE falls by 6.10% / 1.93%. High-flow MAE falls by 3.01% / 3.16%, while full-period MAE increases by 0.14% / 1.89%. The flow-conditioned analysis uses early-training Q90 only for reporting; realized future flow never chooses a prediction.

Ordinary adapted Z is marginally better on D+1 NMSE: 0.830997 versus the main system's 0.831084. Z also has lower MAE at both leads. The proposed system has the lowest macro MSE at both leads among the main comparison table's 15 systems; this is not a claim that it wins every metric or every ablation.

## Primary uncertainty

| Reference | Lead | Basin wins/ties/losses | ΔNMSE | Single-comparison 95% interval |
| --- | --- | --- | ---: | --- |
| Strong conventional | D+1 | 40/0/20 | −0.02753 | [−0.05110, +0.00079] |
| Strong conventional | D+7 | 42/0/18 | −0.00935 | [−0.02375, +0.00536] |
| Matched isolated | D+1 | 46/0/14 | −0.01683 | [−0.03538, −0.00148] |
| Matched isolated | D+7 | 49/0/11 | −0.00888 | [−0.02073, +0.00099] |

ΔNMSE is proposed minus reference, so negative favors the proposed method. **All four Bonferroni-adjusted intervals include zero.** The intervals use 10,000 joint resamples of HUC groups and common 90-day circular time blocks. They condition on the fitted models; four HUC groups limit spatial precision.

The complete result JSON retains the adjusted intervals and unfavorable cases. Favorable means and basin coverage support the observed improvement direction, without establishing conclusive statistical superiority over all strong alternatives.

## Additional weighting sensitivity

A separate early-fitted, nonnegative same-pool weighting control yields an additional comparison: the main S has 3.90% / 0.93% lower NMSE and 5.09% / 1.47% lower macro MSE, with higher MAE. This analysis took place after the main later-period results were inspected. It retains its **post-study development sensitivity** role.

Read the [weighting protocol and commands](same-pool.md) and the [original results](../results/same-pool/report.json). Do not merge this sensitivity into the four originally specified primary tests.

## Regenerate a score summary

~~~sh
python -I -B scripts/summarize_results.py
python -I -B scripts/summarize_results.py --format json
~~~

The commands recompute percentages from saved aggregate scores, without training or a new bootstrap. The [completed same-machine replay](../results/reproduction-summary.json) separately checked the original numerical artifacts at zero tolerance.

## Partner-dependence diagnostic

The v49 manuscript adds self-copy, all-pairs exchange and shared-fit controls.
The complete-system MSE reductions above are not attributed to this diagnostic.
The readout comparison uses a fixed remaining system and matched update budget.
High-flow NMSE improves, whereas ordinary-date NMSE and MAE worsen; full-period
MAE is higher than the selected conventional system at both leads.

Run `python -I -B audit/reproduce.py` to verify the saved aggregate exchange
contrasts with the standard library. See [partner exchange](partner-exchange.md)
for its scope and the full-run analysis requirements. The exchange is
exploratory on the same 60-basin panel and does not supply independent
external validation.
