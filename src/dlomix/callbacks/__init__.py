from ..config import _BACKEND, PYTORCH_BACKEND, TENSORFLOW_BACKEND

__all__ = []

if _BACKEND in TENSORFLOW_BACKEND:
    from .cyclic_lr import CyclicLR

    __all__.append("CyclicLR")

elif _BACKEND in PYTORCH_BACKEND:
    from .cyclic_lr_torch import CyclicLR
    from .early_stopping_torch import EarlyStopping

    __all__.append("CyclicLR")
    # PyTorch only: on TensorFlow this is keras.callbacks.EarlyStopping, which
    # model.fit already accepts
    __all__.append("EarlyStopping")
