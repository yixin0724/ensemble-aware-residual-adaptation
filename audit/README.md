# Recomputing the exchange contrasts

Run `python3 reproduce.py` (Python 3.10 or later, standard library only). The script reads `summary.json` next to it. The summary contains aggregate scores only; it is not a set of forecasts or a training dataset.

For each lead, rows are the two partner families used at issuance; columns are the two used for adapting the neural readout. Order is given in the file: U = FiLM-Huber, K = CMAL, H = scale-aware Huber, M = residual MSE, T = TiDE, L = forecast-LSTM. All measurements use the 60-basin later panel with the selected feedback rules.

- `loss` is the 15-by-15 basin-macro NMSE matrix. `isolated`, `self`, and `shared` are row references for independent adaptation, the frozen self-copy control, and one average-risk fit.
- `interaction` is the weighted mean of 2(G_p − mean G)(c_q − mean c)/(9s²). The two means here are across pairs for the same observation. Centering changes neither the cost of a permutation relative to the diagonal nor the mean mismatch difference. This term requires no target flow, unlike the loss matrix.
- Subset dynamic programming finds the maximum weight assignment separately in the interaction and loss matrices. It checks that the excess over the diagonal agrees, and also checks the off-diagonal mean excess and centered cell contrasts. I, A and U denote isolated, diagonal and off-diagonal average loss. The control order is I → self → U → A. Shares use I − A as denominator, not I. The fixed reassignment must use each column exactly once.

This package lets a reader verify the aggregate arithmetic and the worst **fixed** assignment. It cannot recover the changing per-observation assignment, bootstrap intervals, model fitting or input processing. The data analysis is exploratory on a previously examined panel.
