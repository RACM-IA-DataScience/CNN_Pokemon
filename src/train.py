"""
Script base original (Going Modular — MRDBourke) para entrenar TinyVGG a 64x64.
Para el sistema optimizado en 2 fases (MobileNetV2, ConvNeXtTiny y Ensamble 50/50),
utilizar `src/train_experiments.py`.
"""

import sys
from pathlib import Path

import torch
from torchvision import transforms

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import data_setup
import engine
import model_builder
import utils


def main() -> None:
    """Entrena el modelo base TinyVGG de referencia sobre imágenes 64x64."""
    num_epochs = 20
    batch_size = 32
    hidden_units = 64
    learning_rate = 0.001

    train_dir = str(ROOT_DIR / "data" / "pokemon_dataset_split" / "train")
    test_dir = str(ROOT_DIR / "data" / "pokemon_dataset_split" / "test")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[INFO] Dispositivo seleccionado: {device}")

    data_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(25),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    train_dataloader, test_dataloader, class_names = data_setup.create_dataloaders(
        train_dir=train_dir,
        test_dir=test_dir,
        train_transform=data_transform,
        test_transform=eval_transform,
        batch_size=batch_size,
    )

    model = model_builder.TinyVGG(
        input_shape=3,
        hidden_units=hidden_units,
        output_shape=len(class_names),
    ).to(device)

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    engine.train(
        model=model,
        train_dataloader=train_dataloader,
        test_dataloader=test_dataloader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        epochs=num_epochs,
        device=device,
    )

    utils.save_model(
        model=model,
        target_dir=str(ROOT_DIR / "models"),
        model_name="pokemon_tinyvgg_v0.pth",
    )


if __name__ == "__main__":
    main()
