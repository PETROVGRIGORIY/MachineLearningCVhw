import torch
from torch.utils.data import random_split, DataLoader, Subset
from torchvision.datasets import ImageFolder
from torchvision.transforms import v2


def create_augmentation(
    image_size: tuple[int, int] = (256, 256),
    crop_scale=(0.8, 1.0),
    crop_ratio=(0.9, 1.1),
    flip_probability=0.5,
    affine_probability=0.5,
    degrees=15,
    translate=(0.1, 0.1),
    affine_scale=(0.9, 1.1),
    shear=5,
    color_probability=0.5,
    brightness=0.2,
    contrast=0.2,
    saturation=0.15,
    hue=0.02,
    quality_probability=0.2,
    blur_kernel_size=3,
    noise_sigma=0.03,
    sharpness_factor=2.0,
    erasing_probability=0.2,
    erasing_scale=(0.02, 0.1)
) -> v2.Compose:
    return v2.Compose([
        v2.ToImage(),
        v2.RandomResizedCrop(size=image_size, scale=crop_scale, ratio=crop_ratio),
        v2.RandomHorizontalFlip(p=flip_probability),
        v2.RandomApply([
            v2.RandomAffine(degrees=degrees, translate=translate,
                            scale=affine_scale, shear=shear)
        ], p=affine_probability),
        v2.RandomApply([
            v2.ColorJitter(brightness=brightness, contrast=contrast,
                           saturation=saturation, hue=hue)
        ], p=color_probability),
        v2.RandomApply([
            v2.RandomChoice([
                v2.GaussianBlur(kernel_size=blur_kernel_size),
                v2.GaussianNoise(sigma=noise_sigma),
                v2.RandomAdjustSharpness(sharpness_factor, p=1.0)
            ])
        ], p=quality_probability),
        v2.ToDtype(torch.float32, scale=True),
        v2.RandomErasing(p=erasing_probability, scale=erasing_scale)
    ])


def create_image_transform(image_size: tuple[int, int]) -> v2.Compose:
    return v2.Compose([
        v2.Resize(image_size),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True)
    ])


def load_dataset(
    path,
    augmentation: bool = False,
    image_size: tuple[int, int] = (256, 256),
    augmentation_options: dict | None = None
) -> ImageFolder:
    transform = (
        create_augmentation(image_size, **(augmentation_options or {}))
        if augmentation else create_image_transform(image_size)
    )
    return ImageFolder(root=path, transform=transform)


def load_and_split(
    path_to_train,
    seed: int,
    augmentation: bool = False,
    image_size: tuple[int, int] = (256, 256),
    batch_size: int = 64,
    split: tuple[float, float] = (0.8, 0.2),
    augmentation_options: dict | None = None
) -> tuple[DataLoader, DataLoader]:
    dataset = load_dataset(path_to_train, image_size=image_size)

    train_dataset, val_dataset = random_split(
        dataset, split, generator=torch.Generator().manual_seed(seed)
    )

    if augmentation:
        train_dataset = Subset(
            load_dataset(path_to_train, augmentation=True, image_size=image_size,
                         augmentation_options=augmentation_options),
            train_dataset.indices
        )

    train_data_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_data_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_data_loader, val_data_loader


def load_full_train(
    path_to_train,
    augmentation: bool = False,
    batch_size: int = 64,
    image_size: tuple[int, int] = (256, 256),
    augmentation_options: dict | None = None
) -> DataLoader:
    dataset = load_dataset(path_to_train, augmentation=augmentation,
                           image_size=image_size,
                           augmentation_options=augmentation_options)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)
