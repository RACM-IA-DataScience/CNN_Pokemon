"""
Script de verificación reproducible en un comando.

Carga los checkpoints entrenados en PyTorch (`models/*.pth`) y evalúa sobre el
conjunto de prueba curado (1,157 imágenes · 150 especies):
  - MobileNetV2 (224x224)                -> 91.96% Top-1 / 98.62% Top-5
  - ConvNeXtTiny (224x224)               -> 91.44% Top-1 / 98.01% Top-5
  - ConvNeXtTiny + TTA sin espejo        -> 92.31% Top-1 / 98.53% Top-5
  - Ensamble 50/50 (Óptimo Global)       -> 93.86% Top-1 / 99.22% Top-5
  - Ensamble 60/40 y 40/60               -> 93.60% y 93.52% Top-1

Uso:
  python src/evaluate_saved_models.py
  python src/evaluate_saved_models.py --test_dir data/pokemon_dataset_split/test --models_dir models
"""

import argparse
import sys
import warnings
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets

warnings.filterwarnings("ignore", category=UserWarning, module="PIL")

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import data_setup
import engine
import model_builder


def parse_args() -> argparse.Namespace:
    """Analiza los argumentos de línea de comandos para evaluación reproducible."""
    parser = argparse.ArgumentParser(
        description="Reproduce la evaluación exacta de los modelos PyTorch entrenados sobre el test curado."
    )
    parser.add_argument(
        "--test_dir",
        type=str,
        default=None,
        help="Ruta al directorio test/ (por defecto busca en data/pokemon_dataset_split/test).",
    )
    parser.add_argument(
        "--models_dir",
        type=str,
        default=str(ROOT_DIR / "models"),
        help="Carpeta que contiene pokemon_mobilenet_v2_best.pth y pokemon_convnext_tiny_best.pth.",
    )
    parser.add_argument("--batch_size", type=int, default=32, help="Tamaño de lote para inferencia.")
    parser.add_argument("--num_workers", type=int, default=0, help="Hilos de carga (0 recomendado en Windows).")
    return parser.parse_args()


def ensure_test_dir(explicit_test_dir: Optional[str]) -> Path:
    """Localiza el directorio `test/` del dataset curado (o lo extrae desde un ZIP en `data/` si existe)."""
    if explicit_test_dir is not None:
        p = Path(explicit_test_dir)
        if not p.exists():
            raise FileNotFoundError(f"No existe el directorio test especificado: {p}")
        return p

    data_dir = ROOT_DIR / "data"
    for candidate in (data_dir / "pokemon_dataset_split" / "test", data_dir / "test"):
        if candidate.exists() and any(candidate.iterdir()):
            return candidate

    zip_path = data_dir / "pokemon_dataset_split_curado.zip"
    if zip_path.exists():
        print(f"[INFO] Extrayendo split de prueba desde {zip_path.name} (solo primera vez)...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            test_members = [m for m in zf.namelist() if "/test/" in m or m.startswith("test/")]
            zf.extractall(path=data_dir, members=test_members)

        for p in data_dir.rglob("test"):
            if p.is_dir() and sum(1 for c in p.iterdir() if c.is_dir()) >= 100:
                return p

    raise FileNotFoundError(
        "No se encontró el split de prueba en 'data/pokemon_dataset_split/test'. "
        "Ejecuta notebooks/CNN_Pokemon_PyTorch_Colab.ipynb o pasa --test_dir /ruta/a/test."
    )


def topk_acc_np(probs: np.ndarray, y_true: np.ndarray, k: int = 1) -> float:
    """Calcula la precisión Top-k (%) a partir de probabilidades Softmax en NumPy."""
    topk = np.argsort(probs, axis=1)[:, -k:]
    return float(np.mean([y in row for y, row in zip(y_true, topk)])) * 100.0


def main() -> None:
    """Punto de entrada principal de verificación de checkpoints."""
    args = parse_args()
    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    print(f"[INFO] Dispositivo de inferencia: {device}")

    test_dir = ensure_test_dir(args.test_dir)
    _, eval_tfm = data_setup.get_augmented_transforms(img_size=224)
    test_data = datasets.ImageFolder(str(test_dir), transform=eval_tfm)
    test_loader = DataLoader(
        test_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    class_names = test_data.classes
    num_classes = len(class_names)
    print(f"[INFO] Test curado cargado: {len(test_data)} imágenes | {num_classes} clases | Ruta: {test_dir}")

    models_dir = Path(args.models_dir)
    mnv2_ckpt = models_dir / "pokemon_mobilenet_v2_best.pth"
    cnx_ckpt = models_dir / "pokemon_convnext_tiny_best.pth"

    for ckpt in (mnv2_ckpt, cnx_ckpt):
        if not ckpt.exists():
            raise FileNotFoundError(
                f"No se encontró el checkpoint: {ckpt}. Descárgalo desde Releases/Drive o reentrénalo."
            )

    model_mnv2 = model_builder.create_mobilenet_v2(output_shape=num_classes, freeze_features=False, pretrained=False)
    model_mnv2.load_state_dict(torch.load(mnv2_ckpt, map_location=device, weights_only=True))

    model_cnx = model_builder.create_convnext_tiny(output_shape=num_classes, freeze_features=False, pretrained=False)
    model_cnx.load_state_dict(torch.load(cnx_ckpt, map_location=device, weights_only=True))

    print("[INFO] Ejecutando inferencia de MobileNetV2, ConvNeXtTiny y TTA sin espejo...")
    probs_mnv2, y_true = engine.predict_probs(model_mnv2, test_loader, device)
    probs_cnx, _ = engine.predict_probs(model_cnx, test_loader, device)
    probs_cnx_tta, _ = engine.predict_probs_no_flip_tta(model_cnx, test_loader, device)

    resultados = {
        "MobileNetV2 (PyTorch 224x224)": probs_mnv2,
        "ConvNeXtTiny (PyTorch 224x224)": probs_cnx,
        "ConvNeXtTiny + TTA sin espejo": probs_cnx_tta,
        "Ensamble 50/50 (PyTorch)": 0.50 * probs_mnv2 + 0.50 * probs_cnx,
        "Ensamble 60/40 (MNV2 / ConvNeXt)": 0.60 * probs_mnv2 + 0.40 * probs_cnx,
        "Ensamble 40/60 (MNV2 / ConvNeXt)": 0.40 * probs_mnv2 + 0.60 * probs_cnx,
    }

    total = len(y_true)
    print(f"\n=== RESULTADOS REPRODUCIDOS EN TEST CURADO ({total} imágenes · {num_classes} clases) ===")
    for name, probs in resultados.items():
        top1 = topk_acc_np(probs, y_true, k=1)
        top5 = topk_acc_np(probs, y_true, k=5)
        hits = int(np.sum(np.argmax(probs, axis=1) == y_true))
        print(f"{name:34s} | Top-1: {top1:6.2f}% ({hits:4d}/{total}) | Top-5: {top5:6.2f}%")

    y_pred_best = np.argmax(resultados["Ensamble 50/50 (PyTorch)"], axis=1)
    report = classification_report(y_true, y_pred_best, target_names=class_names, output_dict=True, zero_division=0)
    peores = sorted(
        ((c, report[c]["precision"], report[c]["recall"], int(report[c]["support"])) for c in class_names),
        key=lambda x: (x[1], x[2]),
    )
    print("\nTop 5 clases con menor precisión (Ensamble 50/50):")
    for c, prec, rec, sup in peores[:5]:
        print(f"  {c:16s} | prec: {prec:.3f} | rec: {rec:.3f} | soporte: {sup}")

    cm = confusion_matrix(y_true, y_pred_best)
    np.fill_diagonal(cm, 0)
    top_pairs = np.dstack(np.unravel_index(np.argsort(cm.ravel())[::-1], cm.shape))[0]
    print("\nTop 5 confusiones (Real -> Predicha):")
    for r, c in top_pairs[:5]:
        cnt = int(cm[r, c])
        if cnt == 0:
            break
        print(f"  {class_names[r]:16s} -> {class_names[c]:16s} : {cnt} veces")


if __name__ == "__main__":
    main()
