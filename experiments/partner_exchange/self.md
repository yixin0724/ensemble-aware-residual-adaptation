# Frozen self-copy control

The self-copy target replaces both external partners with the frozen pretrained
C mean. At initialization its residual is three times the isolated residual,
while preserving the ensemble-risk curvature and member-change penalty. It is
not a claim that AdamW multiplies every parameter step by three.

The control fits the three original seeds under a common fixed initialization
and three batch-order seeds. Its evaluation restores real partners. Any gain
from real partners beyond this control is reported separately from exact
partner matching; neither is a causal physical attribution.
