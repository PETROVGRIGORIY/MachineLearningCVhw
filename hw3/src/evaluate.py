from pathlib import Path

import torch
import matplotlib.pyplot as plt

from torch import nn
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from .model import create_best_model


def save_confusion_matrix(
    true_labels: list[int],
    predicted_labels: list[int],
    class_names: list[str],
    figures_path: Path
) -> None:

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=list(range(len(class_names))),
        normalize="true"
    )

    figure, axes = plt.subplots(figsize=(16, 16))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names
    )

    display.plot(
        ax=axes,
        cmap="Blues",
        xticks_rotation="vertical",
        include_values=False
    )

    axes.set_title("Normalized confusion matrix")

    figure.tight_layout()
    figure.savefig(
        figures_path / "confusion_matrix.png",
        dpi=200
    )

    plt.close(figure)


def save_classification_errors(
    incorrect_predictions: list,
    class_names: list[str],
    figures_path: Path
) -> None:

    if not incorrect_predictions:
        return

    figure, axes = plt.subplots(
        3, 3,
        figsize=(12, 12)
    )

    for axis in axes.flat:
        axis.axis("off")

    for axis, prediction in zip(
        axes.flat,
        incorrect_predictions
    ):
        image, true_label, predicted_label = prediction

        axis.imshow(
            image.permute(1, 2, 0).clamp(0, 1)
        )

        axis.set_title(
            f"True: {class_names[true_label]}\n"
            f"Predicted: {class_names[predicted_label]}"
        )

    figure.tight_layout()
    figure.savefig(
        figures_path / "classification_errors.png",
        dpi=200
    )

    plt.close(figure)


@torch.inference_mode()
def evaluate_model(
    model_path: str | Path,
    val_data_loader: DataLoader,
    device: torch.device,
    figures_path: str | Path,
    dropout: float = 0.3
) -> dict:

    figures_path = Path(figures_path)
    figures_path.mkdir(parents=True, exist_ok=True)

    saved_model_data = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    class_names = saved_model_data["classes"]

    if class_names != val_data_loader.dataset.dataset.classes:
        raise ValueError("Class names do not match")

    model = create_best_model(len(class_names), dropout=dropout).to(device)
    model.load_state_dict(saved_model_data["model_state_dict"])
    model.eval()

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0

    true_labels = []
    predicted_labels = []
    incorrect_predictions = []

    for images, labels in val_data_loader:

        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        predictions = logits.argmax(dim=1)

        total_loss += loss.item() * images.size(0)

        true_labels.extend(labels.cpu().tolist())
        predicted_labels.extend(predictions.cpu().tolist())

        #Сохранить 9 неправильно классифицрованных фотографий
        if len(incorrect_predictions) < 9:

            incorrect_indices = (
                predictions != labels
            ).nonzero(as_tuple=True)[0]

            for index in incorrect_indices.tolist():

                incorrect_predictions.append((
                    images[index].cpu(),
                    labels[index].item(),
                    predictions[index].item()
                ))

                if len(incorrect_predictions) == 9:
                    break

    metrics = {
        "val_loss": total_loss / len(val_data_loader.dataset),
        "accuracy": accuracy_score(
            true_labels,
            predicted_labels
        ),
        "macro_f1": f1_score(
            true_labels,
            predicted_labels,
            average="macro",
            zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(
            true_labels,
            predicted_labels
        )
    }

    print(
        f"Val loss: {metrics['val_loss']:.4f}\n"
        f"Accuracy: {metrics['accuracy']:.2%}\n"
        f"Macro-F1: {metrics['macro_f1']:.2%}\n"
        f"Balanced accuracy: {metrics['balanced_accuracy']:.2%}"
    )

    save_confusion_matrix(
        true_labels,
        predicted_labels,
        class_names,
        figures_path
    )

    save_classification_errors(
        incorrect_predictions,
        class_names,
        figures_path
    )

    return metrics


def main() -> None:
    from ..configs.config import create_parser, load_config, get_data_root, get_device, project_path
    from .data import load_and_split

    parser = create_parser("Evaluate the saved validation model")
    parser.add_argument("--figures", type=Path, help="Override the figures directory")
    args = parser.parse_args()
    config = load_config(args.config)
    settings = config["validation"]
    data = config["data"]
    torch.manual_seed(config["seed"])

    data_root = get_data_root(config, args.data)
    _, val_loader = load_and_split(
        data_root / data["train"],
        seed=config["seed"],
        augmentation=False,
        image_size=tuple(settings["image_size"]),
        batch_size=settings["batch_size"],
        split=tuple(settings["split"])
    )
    if len(val_loader.dataset.dataset.classes) != config["model"]["num_classes"]:
        raise ValueError("Number of classes does not match the configuration")

    evaluate_model(
        model_path=args.weights or project_path(settings["weights"]),
        val_data_loader=val_loader,
        device=get_device(args.device or settings["device"]),
        figures_path=args.figures or project_path(settings["figures"]),
        dropout=config["model"]["dropout"]
    )


if __name__ == "__main__":
    main()
