# Shared adaptation

For all six partner families, the average pair sum is two times the unweighted
mean family forecast. The two shared partners in `FCH`, `MTL`, and `FCHMTL`
therefore give exact uniform average squared-risk targets for their declared
subsets. The FCH and MTL fits provide the disjoint-family comparisons; the
FCHMTL fit is the main shared readout.

Use one common epoch, optimizer rule and basin weighting as the pair-specific
fits. Evaluate every readout with the real forecast partners at issuance, not
the averaged partner vector used only during fitting.
