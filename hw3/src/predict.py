import torch
import pandas as pd

from pathlib import Path
from PIL import Image
from .data import create_image_transform

from .model import create_best_model


@torch.inference_mode()
def predictions_on_test(
    model_path: str | Path,
    test_path: str | Path,
    sample_submission_path: str | Path,
    output_path: str | Path,
    device: torch.device,
    image_size: tuple[int, int],
    dropout: float = 0.3
) -> pd.DataFrame:

    test_path = Path(test_path)
    output_path = Path(output_path)

    saved_model_data = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    class_names = saved_model_data["classes"]

    model = create_best_model(len(class_names), dropout=dropout).to(device)
    model.load_state_dict(saved_model_data["model_state_dict"])
    model.eval()

    image_transform = create_image_transform(image_size)

    predictions_df = pd.read_csv(sample_submission_path)

    predicted_class_names = []

    for image_filename in predictions_df["Id"]:
        image_path = test_path / image_filename

        with Image.open(image_path) as image:
            image_tensor = image_transform(image.convert("RGB"))

        image_tensor = image_tensor.unsqueeze(0).to(device)

        logits = model(image_tensor)
        predicted_class_index = logits.argmax(dim=1).item()

        predicted_class_name = class_names[predicted_class_index]
        predicted_class_names.append(predicted_class_name)

    predictions_df["Expected"] = predicted_class_names

    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(output_path, index=False)

    print(f"Number of predictions: {len(predictions_df)}")
    print(f"Predictions saved to: {output_path}")

    return predictions_df


def main() -> None:
    from ..configs.config import create_parser, load_config, get_data_root, get_device, project_path

    parser = create_parser("Generate the Kaggle submission CSV")
    parser.add_argument("--output", type=Path, help="Override the output CSV path")
    args = parser.parse_args()
    config = load_config(args.config)
    data = config["data"]
    settings = config["prediction"]
    data_root = get_data_root(config, args.data)

    predictions_on_test(
        model_path=args.weights or project_path(config["training"]["weights"]),
        test_path=data_root / data["test"],
        sample_submission_path=data_root / data["sample_submission"],
        output_path=args.output or project_path(settings["output"]),
        device=get_device(args.device or settings["device"]),
        image_size=tuple(data["image_size"]),
        dropout=config["model"]["dropout"]
    )


if __name__ == "__main__":
    main()
