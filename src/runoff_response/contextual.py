"""Serialize and enforce context length without changing model arithmetic."""
from . import amplitude, conditional
from .amplitude import predict, train_epoch, training_targets
from .models import ResponseModel


class ContextInputs:
    def __init__(self,*args,context_length=64,**kwargs):
        if not isinstance(context_length,int) or isinstance(context_length,bool) or context_length<1:
            raise ValueError('context_length must be a positive integer')
        self.context_length=context_length
        super().__init__(*args,**kwargs)

    def forward(self,sequence,*other_inputs):
        if sequence.shape[1]!=self.context_length:
            raise ValueError(f'Expected {self.context_length} historical days, got {sequence.shape[1]}')
        return super().forward(sequence,*other_inputs)

    def specification(self):
        return {**super().specification(),'context_length':self.context_length}


class ContextConditional(ContextInputs,conditional.ConditionalResponseModel):
    pass


class ContextAmplitude(ContextInputs,amplitude.AmplitudeResponse):
    pass


class ContextResponse(ContextInputs,ResponseModel):
    pass


def build_model(specification):
    spec=dict(specification)
    information=spec.pop('information','forecast')
    if information!='forecast':
        raise ValueError('This context runner supports the forecast information condition')
    family=spec.pop('family','response')
    classes=dict(conditional=ContextConditional,amplitude=ContextAmplitude,response=ContextResponse)
    if family not in classes:raise ValueError(family)
    return classes[family](**spec)


def verify_inference_contract(model,inputs,ds):
    checks=amplitude.verify_inference_contract(model,inputs,ds)
    return {**checks,'context_length':model.context_length}
