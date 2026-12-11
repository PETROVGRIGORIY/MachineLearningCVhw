from pathlib import Path

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score
)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device
) -> float:
    model.train()
    total_loss = 0.0

    for images, labels in loader:
        optimizer.zero_grad(set_to_none=True)
        images, labels = images.to(device), labels.to(device)

        if device.type == "xpu":
            torch.xpu.synchronize()

        logits = model(images)
        loss = criterion(logits, labels)

        if device.type == "xpu":
            torch.xpu.synchronize()

        loss.backward()

        if device.type == "xpu":
            torch.xpu.synchronize()

        optimizer.step()

        if device.type == "xpu":
            torch.xpu.synchronize()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> tuple[float, float, float, float]:
    model.eval()

    total_loss = 0.0
    y_true = []
    y_pred = []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)

        y_true.extend(labels.cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())

    val_loss = total_loss / len(loader.dataset)
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    balanced_accuracy = balanced_accuracy_score(y_true, y_pred)

    return val_loss, accuracy, macro_f1, balanced_accuracy


def train_model(
    model: nn.Module,
    train_data_loader: DataLoader,
    val_data_loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    number_of_epochs: int = 10
) -> None:

    for epoch in range(number_of_epochs):
        train_loss = train_epoch(
            model, train_data_loader, optimizer, criterion, device
        )

        val_loss, accuracy, macro_f1, balanced_accuracy = validate(
            model, val_data_loader, criterion, device
        )

        print(
            f"Epoch {epoch + 1:02d} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Accuracy: {accuracy:.2%} | "
            f"Macro-F1: {macro_f1:.2%} | "
            f"Balanced accuracy: {balanced_accuracy:.2%}"
        )


def train_final_model(
    model: nn.Module,
    train_data_loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    best_epoch: int,
    save_path: str | Path
) -> nn.Module:

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    loss_history = []
    class_names = train_data_loader.dataset.classes

    if save_path.exists():
        saved_model_data = torch.load(save_path, map_location="cpu", weights_only=True)
        if saved_model_data["classes"] != class_names:
            raise ValueError("Class names do not match")
        model.load_state_dict(saved_model_data["model_state_dict"])
        optimizer.load_state_dict(saved_model_data["optimizer_state_dict"])
        start_epoch = saved_model_data["epochs"]
        loss_history = saved_model_data["loss_history"]
        if start_epoch > best_epoch:
            raise ValueError("Saved model has more epochs than the requested total")
        if start_epoch < best_epoch:
            print(f"Resuming training from epoch {start_epoch + 1}")
        else:
            print(f"Training already completed: {start_epoch} epochs")

    for epoch in range(start_epoch, best_epoch):
        train_loss = train_epoch(
            model, train_data_loader, optimizer, criterion, device
        )
        loss_history.append(train_loss)

        temporary_path = save_path.with_suffix(".tmp")
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "classes": class_names,
            "epochs": epoch + 1,
            "loss_history": loss_history
        }, temporary_path)
        temporary_path.replace(save_path)

        print(
            f"Epoch {epoch + 1:02d}/{best_epoch} | "
            f"Train loss: {train_loss:.4f} | Model saved",
            flush=True
        )

    model.eval()
    print(f"Model saved to {save_path}")
    return model


def main() -> None:
    from ..configs.config import create_parser, load_config, get_data_root, get_device, project_path
    from .data import load_full_train
    from .model import create_best_model

    parser = create_parser("Train the final model on the full training dataset")
    args = parser.parse_args()
    config = load_config(args.config)
    settings = config["training"]
    model_settings = config["model"]
    data = config["data"]

    torch.manual_seed(config["seed"])
    device = get_device(args.device or settings["device"])
    data_root = get_data_root(config, args.data)
    save_path = args.weights or project_path(settings["weights"])

    augmentation_options = dict(data["augmentation"])
    augmentation = augmentation_options.pop("enabled")

    train_loader = load_full_train(
        data_root / data["train"],
        augmentation=augmentation,
        batch_size=settings["batch_size"],
        image_size=tuple(data["image_size"]),
        augmentation_options=augmentation_options
    )
    num_classes = len(train_loader.dataset.classes)
    if num_classes != model_settings["num_classes"]:
        raise ValueError("Number of classes does not match the configuration")

    model = create_best_model(num_classes, dropout=model_settings["dropout"]).to(device)

    optimizers = {"Adam": torch.optim.Adam}
    losses = {"CrossEntropyLoss": nn.CrossEntropyLoss}
    optimizer = optimizers[settings["optimizer"]](model.parameters(), lr=settings["learning_rate"])
    criterion = losses[settings["loss"]]()

    print(f"Device: {device}")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Number of classes: {num_classes}")

    train_final_model(
        model=model,
        train_data_loader=train_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        best_epoch=settings["epochs"],
        save_path=save_path
    )


if __name__ == "__main__":
    main()
