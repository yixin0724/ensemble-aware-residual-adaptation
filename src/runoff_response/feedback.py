"""Component targets with explicit feedback from the final standardized point error."""
import numpy as np
import torch
from torch.nn import functional as F

from . import conditional
from .conditional import predict, training_targets, verify_inference_contract


class FeedbackResponseModel(conditional.ConditionalResponseModel):
    def __init__(self, base_kind, feedback, coefficient=1., widths=(96, 32)):
        if base_kind not in ('conditional', 'product_split'):
            raise ValueError(base_kind)
        if feedback not in ('mse', 'huber') or not np.isfinite(coefficient) or coefficient < 0:
            raise ValueError((feedback, coefficient))
        super().__init__(base_kind, widths)
        self.feedback, self.coefficient = feedback, float(coefficient)

    def specification(self):
        return dict(family='feedback', base_kind=self.kind, feedback=self.feedback,
                    coefficient=self.coefficient, widths=list(self.widths))


def build_model(specification):
    spec = dict(specification)
    if spec.get('family') == 'feedback':
        spec.pop('family')
        return FeedbackResponseModel(**spec)
    return conditional.build_model(spec)


def loss_elements(output, residual, base_kind, feedback, coefficient=1.):
    component_loss = conditional.loss_elements(output, residual, base_kind)
    center, _, _, tail = conditional.decode(output)
    if feedback == 'mse':
        final_loss = (center + tail - residual).square()
    elif feedback == 'huber':
        final_loss = F.smooth_l1_loss(center + tail, residual, beta=1., reduction='none')
    else:
        raise ValueError(feedback)
    return component_loss + coefficient * final_loss


def model_loss(model, output, target):
    if isinstance(model, FeedbackResponseModel):
        return loss_elements(output, target, model.kind, model.feedback, model.coefficient)
    return conditional.model_loss(model, output, target)


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    model.train()
    order = rng.permutation(len(target))
    total, clipped, batches, maximum_norm = 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start+128])
        optimizer.zero_grad(set_to_none=True)
        output = model(*[x[take] for x in inputs])
        loss = (model_loss(model, output, target[take]) * weight[take, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite loss')
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError('Nonfinite gradient')
        clipped += int(norm > 1.)
        maximum_norm = max(maximum_norm, norm)
        optimizer.step()
        total += float(loss.detach()) * len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total/len(target), clipped_batches=clipped, batches=batches, maximum_gradient_norm=maximum_norm)
