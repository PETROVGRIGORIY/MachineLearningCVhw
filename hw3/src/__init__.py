from .data import load_and_split, load_full_train, load_dataset, create_augmentation
from .model import (
    create_simpliest_cnn,
    create_6layers_cnn,
    create_6layers_cnn_dropout,
    create_6layers_cnn_dropout_batch_norm,
    create_best_model
)

# Lazy imports keep the existing package API without preloading CLI modules.
def __getattr__(name):
    if name in ("train_model", "train_final_model", "train_epoch", "validate"):
        from . import train
        return getattr(train, name)
    if name == "evaluate_model":
        from .evaluate import evaluate_model
        return evaluate_model
    if name == "predictions_on_test":
        from .predict import predictions_on_test
        return predictions_on_test
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
