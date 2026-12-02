"""
Motor modular de entrenamiento, inferencia y evaluación en PyTorch para clasificación de Pokémon.

Incluye soporte para:
- Precisión Top-1 y Top-5 por lote (`calculate_topk_accuracy`).
- Entrenamiento con precisión mixta automática AMP (`FP16` en CUDA).
- Congelamiento de estadísticas `BatchNorm2d` del backbone durante fine-tuning (`keep_backbone_bn_eval`).
- `EarlyStopping`, `ModelCheckpoint` y `ReduceLROnPlateau` (monitoreo por pérdida o precisión).
- Inferencia de probabilidades Softmax estándar y TTA sin espejo (`predict_probs`, `predict_probs_no_flip_tta`).
- Evaluación directa de ensambles ponderados y TTA (`evaluate_ensemble`, `evaluate_no_flip_tta`).
"""

import copy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from tqdm.auto import tqdm


def calculate_topk_accuracy(
    output: torch.Tensor,
    target: torch.Tensor,
    topk: Tuple[int, ...] = (1, 5),
) -> List[float]:
    """Calcula la precisión Top-k (%) sobre logits o log-probabilidades del modelo."""
    with torch.no_grad():
        maxk = min(max(topk), output.size(1))
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res: List[float] = []
        for k in topk:
            k_eff = min(k, maxk)
            correct_k = correct[:k_eff].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size).item())
        return res


def keep_backbone_bn_eval(model: nn.Module) -> None:
    """Mantiene en modo `eval()` las capas `BatchNorm2d` de `model.features` durante `train()`."""
    backbone = getattr(model, "features", None)
    if backbone is None:
        return
    for module in backbone.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def train_step(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
    freeze_backbone_bn: bool = False,
) -> Tuple[float, float]:
    """Ejecuta una época de entrenamiento con soporte opcional de AMP (FP16) y BN congelada."""
    model.train()
    if freeze_backbone_bn:
        keep_backbone_bn_eval(model)

    use_amp = (device.type == "cuda") and (scaler is not None)
    train_loss, train_acc = 0.0, 0.0

    for X, y in dataloader:
        X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            y_pred = model(X)
            loss = loss_fn(y_pred, y)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        train_loss += loss.item()
        train_acc += calculate_topk_accuracy(y_pred, y, topk=(1,))[0]

    train_loss /= len(dataloader)
    train_acc /= len(dataloader)
    return train_loss, train_acc


def test_step(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Evalúa el modelo sobre validación o prueba retornando `(loss, top1_acc, top5_acc)`."""
    model.eval()
    test_loss, test_acc, test_top5 = 0.0, 0.0, 0.0
    use_amp = device.type == "cuda"

    with torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                test_pred_logits = model(X)
                loss = loss_fn(test_pred_logits, y)

            test_loss += loss.item()
            top1, top5 = calculate_topk_accuracy(test_pred_logits, y, topk=(1, 5))
            test_acc += top1
            test_top5 += top5

    n = len(dataloader)
    return test_loss / n, test_acc / n, test_top5 / n


def train(
    model: nn.Module,
    train_dataloader: torch.utils.data.DataLoader,
    test_dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    epochs: int,
    device: torch.device,
    scheduler: Optional[object] = None,
    scheduler_monitor: str = "val_loss",
    early_stopping_patience: Optional[int] = None,
    restore_best_weights: bool = True,
    checkpoint_path: Optional[str] = None,
    freeze_backbone_bn: bool = False,
    use_amp: bool = True,
) -> Dict[str, List[float]]:
    """Bucle completo de entrenamiento con AMP, EarlyStopping, ReduceLROnPlateau y ModelCheckpoint."""
    results: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
        "test_top5_acc": [],
        "lr": [],
    }

    model.to(device)
    scaler = torch.amp.GradScaler("cuda") if (use_amp and device.type == "cuda") else None
    best_acc = -1.0
    best_state = None
    epochs_no_improve = 0

    for epoch in tqdm(range(epochs), desc="Progreso de Épocas"):
        current_lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = train_step(
            model=model,
            dataloader=train_dataloader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            freeze_backbone_bn=freeze_backbone_bn,
        )
        test_loss, test_acc, test_top5 = test_step(
            model=model,
            dataloader=test_dataloader,
            loss_fn=loss_fn,
            device=device,
        )

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                metric = test_acc if scheduler_monitor == "val_accuracy" else test_loss
                scheduler.step(metric)
            else:
                scheduler.step()

        print(
            f"Época: {epoch + 1:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val/Test Loss: {test_loss:.4f} | Top-1: {test_acc:.2f}% | "
            f"Top-5: {test_top5:.2f}% | LR: {current_lr:.6f}"
        )

        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["test_loss"].append(test_loss)
        results["test_acc"].append(test_acc)
        results["test_top5_acc"].append(test_top5)
        results["lr"].append(current_lr)

        if test_acc > best_acc:
            best_acc = test_acc
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            if checkpoint_path is not None:
                ckpt = Path(checkpoint_path)
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save(best_state, ckpt)
        else:
            epochs_no_improve += 1

        if early_stopping_patience is not None and epochs_no_improve >= early_stopping_patience:
            print(f"[INFO] EarlyStopping activado en época {epoch + 1} (mejor Top-1: {best_acc:.2f}%).")
            break

    if restore_best_weights and best_state is not None:
        model.load_state_dict(best_state)

    return results


def predict_probs(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Ejecuta inferencia y retorna `(probabilidades_softmax, etiquetas_reales)` como arreglos NumPy."""
    model.to(device).eval()
    all_probs, all_y = [], []
    use_amp = device.type == "cuda"

    with torch.inference_mode():
        for X, y in dataloader:
            X = X.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                probs = torch.softmax(model(X), dim=1)
            all_probs.append(probs.float().cpu().numpy())
            all_y.append(y.numpy())

    return np.concatenate(all_probs, axis=0), np.concatenate(all_y, axis=0)


def predict_probs_no_flip_tta(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    zoom_crop_ratio: float = 0.92,
) -> Tuple[np.ndarray, np.ndarray]:
    """Ejecuta inferencia TTA sin espejo (vista original + zoom central) y retorna `(probs, y_true)`."""
    model.to(device).eval()
    all_probs, all_y = [], []
    use_amp = device.type == "cuda"

    with torch.inference_mode():
        for X, y in dataloader:
            X = X.to(device, non_blocking=True)
            _, _, h, w = X.shape
            ch, cw = int(h * zoom_crop_ratio), int(w * zoom_crop_ratio)
            top, left = (h - ch) // 2, (w - cw) // 2
            X_zoom = F.interpolate(
                X[:, :, top:top + ch, left:left + cw],
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
            with torch.amp.autocast("cuda", enabled=use_amp):
                p1 = torch.softmax(model(X), dim=1)
                p2 = torch.softmax(model(X_zoom), dim=1)
                probs = 0.5 * (p1 + p2)
            all_probs.append(probs.float().cpu().numpy())
            all_y.append(y.numpy())

    return np.concatenate(all_probs, axis=0), np.concatenate(all_y, axis=0)


def evaluate_ensemble(
    model_mnv2: nn.Module,
    model_convnext: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    weight_mnv2: float = 0.50,
    weight_convnext: float = 0.50,
) -> Dict[str, float]:
    """Evalúa MobileNetV2, ConvNeXtTiny y su ensamble ponderado (50/50, 60/40 o 40/60)."""
    model_mnv2.to(device).eval()
    model_convnext.to(device).eval()

    total = 0
    correct_mnv2 = 0
    correct_cnx = 0
    correct_ens = 0
    correct_ens_top5 = 0
    use_amp = device.type == "cuda"

    with torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                probs_mnv2 = torch.softmax(model_mnv2(X), dim=1)
                probs_cnx = torch.softmax(model_convnext(X), dim=1)
                probs_ens = weight_mnv2 * probs_mnv2 + weight_convnext * probs_cnx

            total += y.size(0)
            correct_mnv2 += (probs_mnv2.argmax(dim=1) == y).sum().item()
            correct_cnx += (probs_cnx.argmax(dim=1) == y).sum().item()
            correct_ens += (probs_ens.argmax(dim=1) == y).sum().item()

            maxk = min(5, probs_ens.size(1))
            top5_preds = probs_ens.topk(maxk, dim=1).indices
            correct_ens_top5 += top5_preds.eq(y.unsqueeze(1)).any(dim=1).sum().item()

    return {
        "total_samples": total,
        "mobilenet_v2_acc": 100.0 * correct_mnv2 / max(total, 1),
        "convnext_tiny_acc": 100.0 * correct_cnx / max(total, 1),
        "ensemble_top1_acc": 100.0 * correct_ens / max(total, 1),
        "ensemble_top5_acc": 100.0 * correct_ens_top5 / max(total, 1),
    }


def evaluate_no_flip_tta(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    zoom_crop_ratio: float = 0.92,
) -> float:
    """Evalúa la precisión Top-1 (%) usando TTA sin espejo (original + zoom central ~8%)."""
    probs_tta, y_true = predict_probs_no_flip_tta(
        model=model,
        dataloader=dataloader,
        device=device,
        zoom_crop_ratio=zoom_crop_ratio,
    )
    return float(np.mean(np.argmax(probs_tta, axis=1) == y_true)) * 100.0
