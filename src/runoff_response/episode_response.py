"""Training and value prediction for reset, mature-support response adaptation."""
import time

import numpy as np
import torch

from . import conditional
from .batched_response_adaptation import adapt_response_batch


def train_epoch(model, optimizer, archive, rng, guard, *, step_size, steps=2,
                batch_size=64, ordinary=False, query_order=None, progress=None):
    """One pass over explicit query rows; both leads share an outer update.

    Ordinary continuation sees the same query order and eval-mode forwards,
    but minimizes query risk without a support update. Its deployment rule is
    selected separately. The caller must disclose differing support exposure.
    """
    model.eval()
    order = rng.permutation(len(archive)) if query_order is None else np.asarray(query_order)
    if order.ndim != 1 or not len(order) or order.dtype.kind not in "iu" or (order < 0).any() or (order >= len(archive)).any():
        raise ValueError("Invalid outer query order")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("Use a positive integer batch size")
    ds = archive.ds
    total, batches, clipped, maximum_norm = 0., 0, 0, 0.
    support_uses = [0, 0]
    last_message = time.monotonic()
    for start in range(0, len(order), batch_size):
        rows = order[start:start+batch_size]
        optimizer.zero_grad(set_to_none=True)
        target = torch.from_numpy(((ds["y"][rows]-ds["base"][rows])/ds["scale"][rows]).astype(np.float32))
        weight = torch.from_numpy(ds["weight"][rows].astype(np.float32))
        if ordinary or steps == 0 or step_size == 0:
            raw = model(*[x[rows] for x in archive.inputs])
            loss = (conditional.model_loss(model, raw, target)*weight[:, None]).mean()
        else:
            risks = []
            for j, lead in enumerate((1, 7)):
                episode = archive.batch(rows, lead=lead)
                prediction = adapt_response_batch(model, episode.support_inputs, episode.support_residual,
                    episode.support_mask, episode.query_inputs, lead=lead, step_size=step_size,
                    steps=steps, maximum_gradient_norm=1., differentiable=True)
                risks.append(conditional.model_loss(model, prediction.raw, target[:, j]))
                support_uses[j] += int(episode.support_mask.sum())*steps
            loss = (torch.stack(risks, dim=1)*weight[:, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite outer query objective")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite outer gradient")
        optimizer.step()
        maximum_norm = max(maximum_norm, norm)
        clipped += int(norm > 1.)
        total += float(loss.detach())*len(rows)
        batches += 1
        if start % 512 == 0:
            guard.check()
        if progress is not None and time.monotonic()-last_message >= 30:
            progress(dict(queries_done=start+len(rows), queries_total=len(order), batches=batches,
                          resources=guard.check()))
            last_message = time.monotonic()
    return dict(loss=total/len(order), queries=len(order), lead_queries=2*len(order),
                support_example_step_uses=support_uses, batches=batches, clipped_batches=clipped,
                maximum_gradient_norm=maximum_norm, mode="ordinary" if ordinary else "adapted",
                evaluation_mode_forwards=True)


def predict(model, archive, *, step_size, steps=2, batch_size=128, guard=None):
    """Cold-start per query; no query label is accessed by this prediction path."""
    model.eval()
    residual = np.empty((len(archive), 2), dtype=np.float64)
    for start in range(0, len(archive), batch_size):
        rows = np.arange(start, min(start+batch_size, len(archive)))
        if steps == 0 or step_size == 0:
            with torch.no_grad():
                raw = model(*[x[rows] for x in archive.inputs])
                residual[rows] = conditional.components(model, raw).sum(-1).numpy().astype(np.float64)
        else:
            for j, lead in enumerate((1, 7)):
                episode = archive.batch(rows, lead=lead)
                result = adapt_response_batch(model, episode.support_inputs, episode.support_residual,
                    episode.support_mask, episode.query_inputs, lead=lead, step_size=step_size,
                    steps=steps, maximum_gradient_norm=1., differentiable=False)
                residual[rows, j] = result.response.numpy().astype(np.float64)
        if guard is not None:
            guard.check()
    prediction = np.maximum(0., archive.ds["base"]+archive.ds["scale"]*residual)
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite episode prediction")
    return prediction
