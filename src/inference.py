"""Motor de inferencia para los modelos PyTorch entrenados en CNN_Pokemon."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from PIL import Image

from data_setup import get_augmented_transforms
from model_builder import create_convnext_tiny, create_mobilenet_v2
from pokemon_data import CLASS_NAMES, PokemonInfo, get_pokemon_info

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
MNV2_CKPT = MODELS_DIR / "pokemon_mobilenet_v2_best.pth"
CNX_CKPT = MODELS_DIR / "pokemon_convnext_tiny_best.pth"

MODEL_OPTIONS: dict[str, dict[str, str]] = {
    "ensemble_50_50": {
        "label": "Ensamble 50/50 (Óptimo Global)",
        "metrics": "93.86% Top-1 · 99.22% Top-5",
        "description": "Promedio Softmax 50% MobileNetV2 + 50% ConvNeXtTiny.",
    },
    "ensemble_60_40": {
        "label": "Ensamble 60/40 (MNV2 / ConvNeXt)",
        "metrics": "93.60% Top-1 · 99.31% Top-5",
        "description": "Promedio Softmax 60% MobileNetV2 + 40% ConvNeXtTiny.",
    },
    "mobilenet_v2": {
        "label": "MobileNetV2 (224×224)",
        "metrics": "91.96% Top-1 · 98.62% Top-5",
        "description": "Modelo ligero (10.6 MB) entrenado en 2 fases con BN congelada.",
    },
    "convnext_tiny": {
        "label": "ConvNeXtTiny (224×224)",
        "metrics": "91.44% Top-1 (92.31% con TTA)",
        "description": "Backbone ConvNeXtTiny (112.8 MB) con cabeza GELU + LayerNorm.",
    },
}


@dataclass(frozen=True)
class Prediction:
    raw_label: str
    info: PokemonInfo
    confidence: float


@dataclass(frozen=True)
class InferenceResult:
    predictions: list[Prediction]
    elapsed_ms: float
    mnv2_top1: Optional[Prediction] = None
    cnx_top1: Optional[Prediction] = None


class PokemonCNNPredictor:
    """Carga los checkpoints .pth propios del proyecto y ejecuta inferencia Top-K."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        self.class_names: tuple[str, ...] = CLASS_NAMES
        self.num_classes: int = len(self.class_names)
        _, self.eval_transform = get_augmented_transforms(img_size=224)

        self.mnv2_path = self.models_dir / "pokemon_mobilenet_v2_best.pth"
        self.cnx_path = self.models_dir / "pokemon_convnext_tiny_best.pth"

        self.model_mnv2: Optional[torch.nn.Module] = None
        self.model_cnx: Optional[torch.nn.Module] = None

        if self.mnv2_path.exists():
            model = create_mobilenet_v2(
                output_shape=self.num_classes,
                freeze_features=False,
                pretrained=False,
            )
            state_dict = torch.load(
                self.mnv2_path, map_location=self.device, weights_only=True
            )
            model.load_state_dict(state_dict)
            model.to(self.device).eval()
            self.model_mnv2 = model

        if self.cnx_path.exists():
            model = create_convnext_tiny(
                output_shape=self.num_classes,
                freeze_features=False,
                pretrained=False,
            )
            state_dict = torch.load(
                self.cnx_path, map_location=self.device, weights_only=True
            )
            model.load_state_dict(state_dict)
            model.to(self.device).eval()
            self.model_cnx = model

        if self.model_mnv2 is None and self.model_cnx is None:
            raise FileNotFoundError(
                f"No se encontraron checkpoints .pth en '{self.models_dir}'. "
                "Coloca 'pokemon_mobilenet_v2_best.pth' y/o 'pokemon_convnext_tiny_best.pth' en models/."
            )

    @property
    def available_modes(self) -> list[str]:
        modes: list[str] = []
        if self.model_mnv2 is not None and self.model_cnx is not None:
            modes.extend(["ensemble_50_50", "ensemble_60_40"])
        if self.model_mnv2 is not None:
            modes.append("mobilenet_v2")
        if self.model_cnx is not None:
            modes.append("convnext_tiny")
        return modes

    def _forward_probs(
        self,
        model: torch.nn.Module,
        tensor: torch.Tensor,
        use_tta: bool = False,
        zoom_crop_ratio: float = 0.92,
    ) -> torch.Tensor:
        """Retorna vector Softmax [150]; con TTA promedia original + recorte central 92%."""
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)

        if use_tta:
            _, _, h, w = tensor.shape
            ch, cw = int(h * zoom_crop_ratio), int(w * zoom_crop_ratio)
            top, left = (h - ch) // 2, (w - cw) // 2
            x_zoom = F.interpolate(
                tensor[:, :, top : top + ch, left : left + cw],
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
            probs_zoom = torch.softmax(model(x_zoom), dim=1)
            probs = 0.5 * (probs + probs_zoom)

        return probs[0]

    def _top_prediction(self, probs: torch.Tensor) -> Prediction:
        score, idx = torch.max(probs, dim=0)
        raw_label = self.class_names[int(idx.item())]
        return Prediction(
            raw_label=raw_label,
            info=get_pokemon_info(raw_label),
            confidence=float(score.item()),
        )

    def predict(
        self,
        image: Image.Image,
        mode: str = "ensemble_50_50",
        top_k: int = 5,
        use_tta: bool = False,
    ) -> InferenceResult:
        if mode not in self.available_modes:
            raise ValueError(
                f"Modo '{mode}' no disponible con los checkpoints cargados ({self.available_modes})."
            )

        rgb = image.convert("RGB")
        tensor = self.eval_transform(rgb).unsqueeze(0).to(self.device)

        t0 = time.perf_counter()
        mnv2_top1: Optional[Prediction] = None
        cnx_top1: Optional[Prediction] = None

        with torch.inference_mode():
            if mode == "mobilenet_v2":
                assert self.model_mnv2 is not None
                probs = self._forward_probs(self.model_mnv2, tensor, use_tta=use_tta)
            elif mode == "convnext_tiny":
                assert self.model_cnx is not None
                probs = self._forward_probs(self.model_cnx, tensor, use_tta=use_tta)
            else:
                assert self.model_mnv2 is not None and self.model_cnx is not None
                probs_mnv2 = self._forward_probs(self.model_mnv2, tensor, use_tta=use_tta)
                probs_cnx = self._forward_probs(self.model_cnx, tensor, use_tta=use_tta)
                mnv2_top1 = self._top_prediction(probs_mnv2)
                cnx_top1 = self._top_prediction(probs_cnx)
                w_mnv2, w_cnx = (0.60, 0.40) if mode == "ensemble_60_40" else (0.50, 0.50)
                probs = w_mnv2 * probs_mnv2 + w_cnx * probs_cnx

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        k = max(1, min(top_k, self.num_classes))
        top_probs, top_indices = torch.topk(probs, k=k)

        predictions = [
            Prediction(
                raw_label=self.class_names[idx],
                info=get_pokemon_info(self.class_names[idx]),
                confidence=float(score),
            )
            for score, idx in zip(top_probs.tolist(), top_indices.tolist())
        ]

        return InferenceResult(
            predictions=predictions,
            elapsed_ms=elapsed_ms,
            mnv2_top1=mnv2_top1,
            cnx_top1=cnx_top1,
        )
