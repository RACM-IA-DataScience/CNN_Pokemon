"""
Contains functionality for creating PyTorch DataLoaders for
Pokemon image classification with support for separate train/val/test transforms
and asymmetric data augmentation pipelines matching the Colab experiment.
"""

import os
from typing import Tuple, List, Optional
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

NUM_WORKERS = os.cpu_count() or 2


def get_base_transforms(img_size: int = 64) -> Tuple[transforms.Compose, transforms.Compose]:
    """Genera transformaciones básicas (TinyVGG base 64x64)."""
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    return train_transform, test_transform


def get_augmented_transforms(img_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    """Genera pipeline asimétrico de Data Augmentation alineado con la ejecución en Colab:
    - Train: Resize(224), Rot ±18°, Shift ±10%, Zoom ±12%, Brillo ±12%, HorizontalFlip(0.5), ImageNet Norm.
    - Val/Test: Determinista (Resize + ToTensor + ImageNet Norm).
    """
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomRotation(degrees=18),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.10, 0.10),
            scale=(0.88, 1.12)
        ),
        transforms.ColorJitter(brightness=0.12),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    return train_transform, test_transform


def create_dataloaders(
    train_dir: str,
    test_dir: str,
    train_transform: transforms.Compose,
    test_transform: Optional[transforms.Compose] = None,
    batch_size: int = 32,
    num_workers: int = NUM_WORKERS
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """Crea DataLoaders para entrenamiento y prueba (MRDBourke Going Modular)."""
    if test_transform is None:
        test_transform = train_transform

    train_data = datasets.ImageFolder(train_dir, transform=train_transform)
    test_data = datasets.ImageFolder(test_dir, transform=test_transform)

    class_names = train_data.classes

    train_dataloader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    test_dataloader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_dataloader, test_dataloader, class_names


def create_train_val_test_dataloaders(
    train_dir: str,
    val_dir: str,
    test_dir: str,
    train_transform: transforms.Compose,
    eval_transform: transforms.Compose,
    batch_size: int = 32,
    num_workers: int = NUM_WORKERS
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """Crea DataLoaders estrictos para partición 70/15/15 (Zero-Leakage): train, val y test."""
    train_data = datasets.ImageFolder(train_dir, transform=train_transform)
    val_data = datasets.ImageFolder(val_dir, transform=eval_transform)
    test_data = datasets.ImageFolder(test_dir, transform=eval_transform)

    class_names = train_data.classes

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader, class_names
