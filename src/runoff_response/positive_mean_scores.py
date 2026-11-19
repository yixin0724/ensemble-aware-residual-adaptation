"""Mean-consistent scores for a nonnegative event magnitude.

The shifted Gamma score is a Bregman score, not a distributional assumption:
Gneiting (2011), Theorem 3.1 and Eq. (20), doi:10.1198/jasa.2011.r10138.
Choosing its shift and deciding whether to use it belong to a study protocol.
"""
import math

import torch
from torch.nn import functional as F


def shifted_gamma_deviance(logits, target, active, *, shift):
    """Return 2(1+d)^2[(A+d)/(mu+d)-log((A+d)/(mu+d))-1].

    mu is softplus(logits). Its derivative with respect to mu is
    2(1+d)^2(mu-A)/(mu+d)^2, preserving the conditional arithmetic mean.
    Inactive arguments are sanitized before logs/division, and their scores
    and logit derivatives are zero. The caller retains all-date reduction.

    Evaluation uses float64 and returns the input dtype. A log1p expression
    near equality avoids subtraction of two unit-sized quantities. Outside
    that neighborhood, direct log differences avoid rounding a relative
    difference to -1. No score, magnitude or gradient is clipped.
    """
    if isinstance(shift, bool) or not isinstance(shift, (float, int)) or not math.isfinite(shift) or shift <= 0:
        raise ValueError("The common shift must be a finite positive scalar")
    try:
        factor = 2*(1+shift)**2
    except OverflowError as error:
        raise ValueError("The alignment factor is outside finite float64 range") from error
    if not math.isfinite(factor):
        raise ValueError("The alignment factor is outside finite float64 range")
    if logits.shape != target.shape or active.shape != target.shape or active.dtype != torch.bool:
        raise ValueError("Logits, targets and Boolean event masks must have the same shape")
    if not logits.is_floating_point() or not target.is_floating_point():
        raise TypeError("The score requires real floating logits and targets")
    safe_logits = torch.where(active, logits, torch.zeros_like(logits)).to(torch.float64)
    a = torch.where(active, target, torch.zeros_like(target)).to(torch.float64)
    if not bool(torch.isfinite(safe_logits).all()) or not bool(torch.isfinite(a).all()) or not bool((a >= 0).all()):
        raise ValueError("Active logits must be finite and active magnitudes finite and nonnegative")
    mu = F.softplus(safe_logits)
    relative = (a-mu)/(mu+shift)
    near = relative.abs() <= .5
    safe_relative = torch.where(near, relative, torch.zeros_like(relative))
    local = safe_relative-torch.log1p(safe_relative)
    remote = (a+shift)/(mu+shift)-torch.log(a+shift)+torch.log(mu+shift)-1.
    value = factor*torch.where(near, local, remote)
    return torch.where(active, value, torch.zeros_like(value)).to(logits.dtype)
