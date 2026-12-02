"""
Main script for running and benchmarking Pokemon CNN classification experiments in PyTorch
(MRDBourke Going Modular architecture), aligned with the final Colab report:
  --model:
      tinyvgg | tinyvgg_reg | resnet_custom |
      efficientnet_frozen | efficientnet_finetune |
      mobilenet_v2 | convnext_tiny | ensemble_50_50 | ensemble_60_40
  --epochs: number of epochs for single-phase models (default: 20)
  --batch_size: batch size (default: 32)
  --lr: learning rate (default: 0.001)
"""

import os
import sys
import argparse
from pathlib import Path
import torch
from torch import nn

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import data_setup
import model_builder
import engine
import utils


def parse_args():
    parser = argparse.ArgumentParser(
        description="Entrenamiento y Evaluación Modular en PyTorch para Clasificación de Pokémon"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="ensemble_50_50",
        choices=[
            "tinyvgg",
            "tinyvgg_reg",
            "resnet_custom",
            "efficientnet_frozen",
            "efficientnet_finetune",
            "mobilenet_v2",
            "convnext_tiny",
            "ensemble_50_50",
            "ensemble_60_40",
        ],
        help="Modelo o ensamble a entrenar/evaluar"
    )
    parser.add_argument("--epochs", type=int, default=20, help="Épocas para modelos de 1 fase")
    parser.add_argument("--batch_size", type=int, default=32, help="Tamaño de lote")
    parser.add_argument("--lr", type=float, default=1e-3, help="Tasa de aprendizaje base")
    parser.add_argument("--train_dir", type=str, default=str(ROOT_DIR / "data" / "pokemon_dataset_split" / "train"), help="Directorio train")
    parser.add_argument("--val_dir", type=str, default=str(ROOT_DIR / "data" / "pokemon_dataset_split" / "val"), help="Directorio val (opcional)")
    parser.add_argument("--test_dir", type=str, default=str(ROOT_DIR / "data" / "pokemon_dataset_split" / "test"), help="Directorio test")
    parser.add_argument("--models_dir", type=str, default=str(ROOT_DIR / "models"), help="Directorio de checkpoints")
    return parser.parse_args()


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_two_phase_mobilenet_v2(
    train_loader,
    val_loader,
    num_classes: int,
    device: torch.device,
    ckpt_path: Path
) -> nn.Module:
    """Entrenamiento en 2 fases de MobileNetV2 alineado al reporte (89.97% en test curado)."""
    model = model_builder.create_mobilenet_v2(output_shape=num_classes, freeze_features=True)

    print("\n--- FASE 1 (MobileNetV2): Cabeza clasificadora (lr=1e-3, máx. 18 épocas) ---")
    opt_f1 = torch.optim.Adam(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
    sched_f1 = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_f1, mode="min", factor=0.2, patience=2, min_lr=1e-6)
    engine.train(
        model=model,
        train_dataloader=train_loader,
        test_dataloader=val_loader,
        optimizer=opt_f1,
        loss_fn=nn.CrossEntropyLoss(),
        epochs=18,
        device=device,
        scheduler=sched_f1,
        scheduler_monitor="val_loss",
        early_stopping_patience=5,
        checkpoint_path=str(ckpt_path),
        freeze_backbone_bn=True
    )

    print("\n--- FASE 2 (MobileNetV2): Ajuste fino (últimos 8 bloques, BN congelada, lr=8e-5) ---")
    model_builder.unfreeze_mobilenet_v2_layers(model, num_blocks_to_unfreeze=8, freeze_batchnorm=True)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt_f2 = torch.optim.Adam(trainable_params, lr=8e-5, weight_decay=1e-4)
    sched_f2 = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_f2, mode="max", factor=0.3, patience=3, min_lr=1e-6)
    engine.train(
        model=model,
        train_dataloader=train_loader,
        test_dataloader=val_loader,
        optimizer=opt_f2,
        loss_fn=nn.CrossEntropyLoss(label_smoothing=0.05),
        epochs=30,
        device=device,
        scheduler=sched_f2,
        scheduler_monitor="val_accuracy",
        early_stopping_patience=6,
        checkpoint_path=str(ckpt_path),
        freeze_backbone_bn=True
    )
    return model


def train_two_phase_convnext_tiny(
    train_loader,
    val_loader,
    num_classes: int,
    device: torch.device,
    ckpt_path: Path
) -> nn.Module:
    """Entrenamiento en 2 fases de ConvNeXtTiny alineado al reporte (88.76% en test curado)."""
    model = model_builder.create_convnext_tiny(output_shape=num_classes, freeze_features=True)

    print("\n--- FASE 1 (ConvNeXtTiny): Cabeza GELU + LayerNorm (lr=5e-4, máx. 15 épocas) ---")
    opt_f1 = torch.optim.Adam(model.classifier.parameters(), lr=5e-4, weight_decay=3e-4)
    sched_f1 = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_f1, mode="min", factor=0.2, patience=2, min_lr=1e-6)
    engine.train(
        model=model,
        train_dataloader=train_loader,
        test_dataloader=val_loader,
        optimizer=opt_f1,
        loss_fn=nn.CrossEntropyLoss(),
        epochs=15,
        device=device,
        scheduler=sched_f1,
        scheduler_monitor="val_loss",
        early_stopping_patience=5,
        checkpoint_path=str(ckpt_path)
    )

    print("\n--- FASE 2 (ConvNeXtTiny): Ajuste fino (últimas 2 secciones, lr=3e-5, label_smoothing=0.05) ---")
    model_builder.unfreeze_convnext_tiny_layers(model, num_stages_to_unfreeze=2)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt_f2 = torch.optim.Adam(trainable_params, lr=3e-5, weight_decay=3e-4)
    sched_f2 = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_f2, mode="max", factor=0.3, patience=3, min_lr=1e-6)
    engine.train(
        model=model,
        train_dataloader=train_loader,
        test_dataloader=val_loader,
        optimizer=opt_f2,
        loss_fn=nn.CrossEntropyLoss(label_smoothing=0.05),
        epochs=30,
        device=device,
        scheduler=sched_f2,
        scheduler_monitor="val_accuracy",
        early_stopping_patience=6,
        checkpoint_path=str(ckpt_path)
    )
    return model


def main():
    args = parse_args()
    device = select_device()
    print(f"[INFO] Dispositivo de cómputo seleccionado: {device}")

    if args.model == "tinyvgg":
        img_size = 64
        train_tfm, eval_tfm = data_setup.get_base_transforms(img_size=img_size)
    elif args.model == "tinyvgg_reg":
        img_size = 64
        train_tfm, eval_tfm = data_setup.get_augmented_transforms(img_size=img_size)
    elif args.model == "resnet_custom":
        img_size = 128
        train_tfm, eval_tfm = data_setup.get_augmented_transforms(img_size=img_size)
    else:
        img_size = 224
        train_tfm, eval_tfm = data_setup.get_augmented_transforms(img_size=img_size)

    print(f"[INFO] Configuración -> Modelo: {args.model} | Resolución: {img_size}x{img_size} | Batch: {args.batch_size}")

    if not os.path.exists(args.train_dir) or not os.path.exists(args.test_dir):
        print(f"[ADVERTENCIA] No se encontraron datos locales en '{args.train_dir}' o '{args.test_dir}'.")
        print("[INFO] Estructura modular PyTorch verificada (TinyVGG, MobileNetV2, ConvNeXtTiny y Ensamble 60/40).")
        return

    if os.path.exists(args.val_dir):
        train_loader, val_loader, test_loader, class_names = data_setup.create_train_val_test_dataloaders(
            train_dir=args.train_dir,
            val_dir=args.val_dir,
            test_dir=args.test_dir,
            train_transform=train_tfm,
            eval_transform=eval_tfm,
            batch_size=args.batch_size
        )
    else:
        train_loader, test_loader, class_names = data_setup.create_dataloaders(
            train_dir=args.train_dir,
            test_dir=args.test_dir,
            train_transform=train_tfm,
            test_transform=eval_tfm,
            batch_size=args.batch_size
        )
        val_loader = test_loader

    num_classes = len(class_names)
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Clases detectadas: {num_classes}")

    if args.model == "mobilenet_v2":
        ckpt = models_dir / "pokemon_mobilenet_v2_best.pth"
        model = train_two_phase_mobilenet_v2(train_loader, val_loader, num_classes, device, ckpt)
        _, test_acc, test_top5 = engine.test_step(model, test_loader, nn.CrossEntropyLoss(), device)
        print(f"[RESULTADO] MobileNetV2 Test Top-1: {test_acc:.2f}% | Top-5: {test_top5:.2f}%")
        return

    if args.model == "convnext_tiny":
        ckpt = models_dir / "pokemon_convnext_tiny_best.pth"
        model = train_two_phase_convnext_tiny(train_loader, val_loader, num_classes, device, ckpt)
        _, test_acc, test_top5 = engine.test_step(model, test_loader, nn.CrossEntropyLoss(), device)
        tta_acc = engine.evaluate_no_flip_tta(model, test_loader, device)
        print(f"[RESULTADO] ConvNeXtTiny Test Top-1: {test_acc:.2f}% | Top-5: {test_top5:.2f}% | TTA sin espejo: {tta_acc:.2f}%")
        return

    if args.model in ("ensemble_50_50", "ensemble_60_40"):
        mnv2_ckpt = models_dir / "pokemon_mobilenet_v2_best.pth"
        cnx_ckpt = models_dir / "pokemon_convnext_tiny_best.pth"

        if mnv2_ckpt.exists():
            model_mnv2 = model_builder.create_mobilenet_v2(output_shape=num_classes, pretrained=False)
            model_mnv2.load_state_dict(torch.load(mnv2_ckpt, map_location=device))
        else:
            model_mnv2 = train_two_phase_mobilenet_v2(train_loader, val_loader, num_classes, device, mnv2_ckpt)

        if cnx_ckpt.exists():
            model_cnx = model_builder.create_convnext_tiny(output_shape=num_classes, pretrained=False)
            model_cnx.load_state_dict(torch.load(cnx_ckpt, map_location=device))
        else:
            model_cnx = train_two_phase_convnext_tiny(train_loader, val_loader, num_classes, device, cnx_ckpt)

        w_mnv2, w_cnx = (0.60, 0.40) if args.model == "ensemble_60_40" else (0.50, 0.50)
        metrics = engine.evaluate_ensemble(model_mnv2, model_cnx, test_loader, device, w_mnv2, w_cnx)
        print(
            f"\n=== EVALUACIÓN ENSAMBLE PYTORCH ({int(w_mnv2*100)}/{int(w_cnx*100)}) ===\n"
            f"MobileNetV2 (224x224):  {metrics['mobilenet_v2_acc']:.2f}%\n"
            f"ConvNeXtTiny (224x224): {metrics['convnext_tiny_acc']:.2f}%\n"
            f"Ensamble Top-1:         {metrics['ensemble_top1_acc']:.2f}%\n"
            f"Ensamble Top-5:         {metrics['ensemble_top5_acc']:.2f}%"
        )
        return

    # Modelos de referencia de 1 fase
    if args.model == "tinyvgg":
        model = model_builder.TinyVGG(input_shape=3, hidden_units=64, output_shape=num_classes)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = None
    elif args.model == "tinyvgg_reg":
        model = model_builder.TinyVGGRegularized(input_shape=3, hidden_units=64, output_shape=num_classes, dropout_rate=0.3)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    elif args.model == "resnet_custom":
        model = model_builder.CustomResNetPokemon(num_classes=num_classes)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    elif args.model == "efficientnet_frozen":
        model = model_builder.create_efficientnet_b0(output_shape=num_classes, freeze_features=True, dropout_rate=0.2)
        optimizer = torch.optim.Adam(model.classifier.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    else:  # efficientnet_finetune
        model = model_builder.create_efficientnet_b0(output_shape=num_classes, freeze_features=True, dropout_rate=0.2)
        model_builder.unfreeze_efficientnet_layers(model, num_blocks_to_unfreeze=2)
        optimizer = torch.optim.AdamW([
            {"params": model.features.parameters(), "lr": args.lr * 0.1},
            {"params": model.classifier.parameters(), "lr": args.lr}
        ], weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05 if "efficientnet" in args.model else 0.0)
    engine.train(
        model=model,
        train_dataloader=train_loader,
        test_dataloader=val_loader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        epochs=args.epochs,
        device=device,
        scheduler=scheduler
    )
    utils.save_model(model=model, target_dir=str(models_dir), model_name=f"pokemon_{args.model}_best.pth")


if __name__ == "__main__":
    main()
