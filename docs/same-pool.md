# Reproduce the same-pool weighting sensitivity

This analysis fits three global nonnegative weights summing to one to the unadapted C, FiLM-Huber, and CMAL family predictions. It fits F and S separately at each lead using 2008 basin-macro NMSE, then applies the four fixed vectors to later predictions.

The main later results had already been inspected when this analysis was designed. It is a post-study development sensitivity, not another independent confirmation or nested out-of-fold stacking.

## Read the saved analysis

- [Original protocol text](../results/same-pool/protocol-original.txt)
- [Bound input and source identities](../results/same-pool/protocol-lock.json)
- [Frozen weights](../results/same-pool/weights-frozen.json)
- [Scores and solver checks](../results/same-pool/report.json)

The saved protocol and input paths document the original analysis. Use the commands below to bind them to a new run.

## Run it after a complete fresh experiment

After following [the reproduction guide](reproduction.md), copy the protocol into the new run and execute the three actions in order:

~~~sh
cp results/same-pool/protocol-original.txt ../runoff-run/analysis-protocol.md
python -B ../runoff-run/code/research/same_pool_weighting_sensitivity_v1.py --source-root ../runoff-run --study . --output analyses/same-pool --protocol analysis-protocol.md --action prepare
python -B ../runoff-run/code/research/same_pool_weighting_sensitivity_v1.py --source-root ../runoff-run --study . --output analyses/same-pool --protocol analysis-protocol.md --action fit
python -B ../runoff-run/code/research/same_pool_weighting_sensitivity_v1.py --source-root ../runoff-run --study . --output analyses/same-pool --protocol analysis-protocol.md --action evaluate
~~~

Use a new analysis output path. Preparation checks identities without fitting; fitting must finish and record weights before evaluation. SLSQP solutions are checked against all seven nonempty active faces of the three-weight simplex.

These commands use the original analysis code. A second end-to-end sensitivity run has not been performed during packaging.
