# Diccionario de Funciones y Clases — CNN Pokémon (PyTorch)

Referencia técnica exhaustiva de todos los módulos, clases, métodos y funciones del repositorio (`src/` y `scripts/`), incluyendo firmas exactas, tipos de datos, parámetros por defecto, valores de retorno y propósito.

---

## Índice Maestro de Símbolos

| Módulo | Símbolo | Tipo | Resumen |
| :--- | :--- | :---: | :--- |
| [`src/data_setup.py`](../src/data_setup.py) | `NUM_WORKERS` | Constante | Número de hilos de carga detectados (`os.cpu_count() or 2`) |
| `src/data_setup.py` | `get_base_transforms` | Función | Transformaciones básicas a `64×64` (TinyVGG) |
| `src/data_setup.py` | `get_augmented_transforms` | Función | Data Augmentation asimétrico `224×224` + normalización ImageNet |
| `src/data_setup.py` | `create_dataloaders` | Función | Crea `DataLoader` de `train` y `test` |
| `src/data_setup.py` | `create_train_val_test_dataloaders` | Función | Crea `DataLoader` disjuntos `train`, `val` y `test` (70/15/15) |
| [`src/model_builder.py`](../src/model_builder.py) | `TinyVGG` | Clase (`nn.Module`) | CNN base educativa (`64×64`, `Flatten → Linear`) |
| `src/model_builder.py` | `TinyVGGRegularized` | Clase (`nn.Module`) | TinyVGG mejorada con `BatchNorm2d`, `GAP` y `Dropout` |
| `src/model_builder.py` | `ResidualBlock` | Clase (`nn.Module`) | Bloque residual con conexión *shortcut* 1×1 opcional |
| `src/model_builder.py` | `CustomResNetPokemon` | Clase (`nn.Module`) | ResNet personalizada para `128×128` |
| `src/model_builder.py` | `create_efficientnet_b0` | Función | Instancia EfficientNet-B0 preentrenada con cabeza adaptada |
| `src/model_builder.py` | `unfreeze_efficientnet_layers` | Función | Descongela últimos bloques MBConv de EfficientNet-B0 |
| `src/model_builder.py` | `create_mobilenet_v2` | Función | Instancia MobileNetV2 con cabeza `Dropout + BN1d` (Rama A) |
| `src/model_builder.py` | `unfreeze_mobilenet_v2_layers` | Función | Descongela bloques finales de MobileNetV2 preservando `BN2d` fija |
| `src/model_builder.py` | `create_convnext_tiny` | Función | Instancia ConvNeXtTiny con cabeza `GELU + LayerNorm` (Rama B) |
| `src/model_builder.py` | `unfreeze_convnext_tiny_layers` | Función | Descongela últimas secciones de ConvNeXtTiny |
| `src/model_builder.py` | `PokemonWeightedEnsemble` | Clase (`nn.Module`) | Ensamble convexo sobre probabilidades Softmax (`50/50`, `60/40`) |
| [`src/engine.py`](../src/engine.py) | `calculate_topk_accuracy` | Función | Calcula precisión Top-$k$ (%) por lote |
| `src/engine.py` | `keep_backbone_bn_eval` | Función | Fuerza `eval()` en `BatchNorm2d` del backbone durante `train()` |
| `src/engine.py` | `train_step` | Función | Ejecuta una época de entrenamiento con AMP (`FP16`) opcional |
| `src/engine.py` | `test_step` | Función | Evalúa pérdida, Top-1 y Top-5 sin gradientes |
| `src/engine.py` | `train` | Función | Bucle multi-época con AMP, `EarlyStopping`, scheduler y checkpointing |
| `src/engine.py` | `predict_probs` | Función | Inferencia completa retornando `(probs_softmax, y_true)` en NumPy |
| `src/engine.py` | `predict_probs_no_flip_tta` | Función | Inferencia TTA sin espejo (original + zoom central) |
| `src/engine.py` | `evaluate_ensemble` | Función | Evalúa ambos modelos y su ensamble ponderado en un solo pase |
| `src/engine.py` | `evaluate_no_flip_tta` | Función | Evalúa precisión Top-1 (%) con TTA sin espejo |
| [`src/train_experiments.py`](../src/train_experiments.py) | `parse_args` | Función | Parser CLI de experimentos (`--model`, `--epochs`, `--batch_size`, etc.) |
| `src/train_experiments.py` | `select_device` | Función | Selección agnóstica de acelerador (`cuda` → `mps` → `cpu`) |
| `src/train_experiments.py` | `train_two_phase_mobilenet_v2` | Función | Orquesta Fase 1 + Fase 2 de MobileNetV2 |
| `src/train_experiments.py` | `train_two_phase_convnext_tiny` | Función | Orquesta Fase 1 + Fase 2 de ConvNeXtTiny |
| `src/train_experiments.py` | `main` | Función | Punto de entrada CLI para entrenamiento y benchmarking |
| [`src/evaluate_saved_models.py`](../src/evaluate_saved_models.py) | `parse_args` | Función | Parser CLI del verificador reproducible |
| `src/evaluate_saved_models.py` | `ensure_test_dir` | Función | Localiza o extrae el directorio `test/` curado |
| `src/evaluate_saved_models.py` | `topk_acc_np` | Función | Calcula precisión Top-$k$ (%) en NumPy |
| `src/evaluate_saved_models.py` | `main` | Función | Reproduce métricas, peores clases y confusiones desde `.pth` |
| [`src/train.py`](../src/train.py) | `main` | Función | Script base MRDBourke para entrenar `TinyVGG` |
| [`src/get_data.py`](../src/get_data.py) | `prep_test_data` | Función *(histórica)* | Script heredado original (documentado por fuga con `shutil.copy`) |
| [`src/utils.py`](../src/utils.py) | `save_model` | Función | Persiste el `state_dict()` de un modelo en `.pth`/`.pt` |
| [`scripts/generate_report_visuals.py`](../scripts/generate_report_visuals.py) | `save_multiformat` + 5 `plot_*` | Funciones | Generación de las 5 figuras académicas (`.svg` y `.png` 300 DPI) |
| [`scripts/build_styled_report.py`](../scripts/build_styled_report.py) | `get_base64_img`, `build_html` | Funciones | Compilador HTML/PDF estilizado de 9 páginas |

---

## 1. Módulo `src/data_setup.py`

Encargado de construir pipelines de transformación `torchvision.transforms` y `DataLoader` de PyTorch con soporte para particiones `train/val/test`.

### `get_base_transforms(img_size: int = 64) -> Tuple[transforms.Compose, transforms.Compose]`
Genera transformaciones simétricas mínimas para el experimento base `TinyVGG`.
* **Parámetros:**
  * `img_size` (`int`, default `64`): Resolución cuadrada destino `(img_size, img_size)`.
* **Retorna:** Tupla `(train_transform, test_transform)` con `Resize`, `ToTensor` y `Normalize([0.5]*3, [0.5]*3)`.

### `get_augmented_transforms(img_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]`
Construye el pipeline asimétrico de Data Augmentation empleado en Google Colab y en los experimentos optimizados.
* **Parámetros:**
  * `img_size` (`int`, default `224`): Resolución de entrada (`224` para Transfer Learning, `128` para `CustomResNetPokemon`, `64` para `TinyVGGRegularized`).
* **Retorna:** Tupla `(train_transform, test_transform)`:
  * `train_transform`: `Resize` → `RandomRotation(18)` → `RandomAffine(translate=(0.10, 0.10), scale=(0.88, 1.12))` → `ColorJitter(brightness=0.12)` → `RandomHorizontalFlip(0.5)` → `ToTensor` → `Normalize(ImageNet)`.
  * `test_transform`: `Resize` → `ToTensor` → `Normalize(ImageNet)` (estrictamente determinista).

### `create_dataloaders(train_dir, test_dir, train_transform, test_transform=None, batch_size=32, num_workers=NUM_WORKERS)`
Crea `DataLoader` de entrenamiento y evaluación para particiones binarias (`train`/`test`).
* **Parámetros:**
  * `train_dir` (`str`): Carpeta raíz de imágenes de entrenamiento en formato `ImageFolder`.
  * `test_dir` (`str`): Carpeta raíz de imágenes de prueba.
  * `train_transform` (`transforms.Compose`): Transformaciones para entrenamiento.
  * `test_transform` (`Optional[transforms.Compose]`, default `None`): Si es `None`, reutiliza `train_transform`.
  * `batch_size` (`int`, default `32`): Tamaño del lote.
  * `num_workers` (`int`, default `NUM_WORKERS`): Subprocesos de carga.
* **Retorna:** `(train_dataloader, test_dataloader, class_names)` donde `train_dataloader` utiliza `shuffle=True, pin_memory=True, drop_last=True`.

### `create_train_val_test_dataloaders(train_dir, val_dir, test_dir, train_transform, eval_transform, batch_size=32, num_workers=NUM_WORKERS)`
Crea `DataLoader` estrictamente separados para la partición **70/15/15 (*Zero-Leakage*)**.
* **Parámetros:** Rutas `train_dir`, `val_dir`, `test_dir` (`str`), `train_transform`, `eval_transform` (`transforms.Compose`), `batch_size` (`int`, default `32`), `num_workers` (`int`).
* **Retorna:** `(train_loader, val_loader, test_loader, class_names)`.

---

## 2. Módulo `src/model_builder.py`

Define las arquitecturas CNN desde cero, fábricas de Transfer Learning, funciones de descongelamiento selectivo para Fase 2 y la clase de ensamble.

### `class TinyVGG(nn.Module)`
Replica la arquitectura educativa de *CNN Explainer* y *PyTorch Going Modular*.
* **`__init__(self, input_shape: int, hidden_units: int, output_shape: int)`**: Construye `conv_block_1`, `conv_block_2` (2× `Conv2d(k=3, p=0) + ReLU + MaxPool2d(2)`) y `classifier` (`Flatten` → `Linear(hidden_units * 13 * 13, output_shape)` para entrada `64×64`).
* **`forward(self, x: torch.Tensor) -> torch.Tensor`**: Propaga un lote `[B, C, 64, 64]` y retorna logits `[B, output_shape]`.

### `class TinyVGGRegularized(nn.Module)`
Extensión regularizada de `TinyVGG` que reemplaza el cuello de botella `Flatten` por `AdaptiveAvgPool2d((1, 1))`.
* **`__init__(self, input_shape: int = 3, hidden_units: int = 64, output_shape: int = 150, dropout_rate: float = 0.3)`**: 3 bloques convolucionales progresivos (`hidden_units → 2× → 4×`) con `padding=1` y `BatchNorm2d`, seguidos de GAP + MLP con `Dropout`.
* **`forward(self, x: torch.Tensor) -> torch.Tensor`**: Retorna logits `[B, output_shape]`.

### `class ResidualBlock(nn.Module)`
Bloque residual básico de dos convoluciones `3×3` con conexión identidad o proyección `1×1` cuando cambia el número de canales o `stride != 1`.
* **`__init__(self, in_channels: int, out_channels: int, stride: int = 1)`**
* **`forward(self, x: torch.Tensor) -> torch.Tensor`**: Calcula $\text{ReLU}(\text{BN}_2(\text{Conv}_2(\text{ReLU}(\text{BN}_1(\text{Conv}_1(x))))) + \text{shortcut}(x))$.

### `class CustomResNetPokemon(nn.Module)`
Red residual profunda diseñada para resolución `128×128`.
* **`__init__(self, num_classes: int = 150)`**: Stem `Conv2d(3→32, k=7, s=2) + BN + ReLU + MaxPool`, 4 etapas residuales (`32, 64, 128, 256` con 2 bloques cada una) y cabeza `GAP → Dropout(0.4) → Linear(256, num_classes)`.
* **`_make_layer(self, out_channels: int, num_blocks: int, stride: int) -> nn.Sequential`**: Helper interno que encadena bloques `ResidualBlock`.
* **`forward(self, x: torch.Tensor) -> torch.Tensor`**: Retorna logits `[B, num_classes]`.

### `create_efficientnet_b0(output_shape: int = 150, freeze_features: bool = True, dropout_rate: float = 0.2, pretrained: bool = True) -> nn.Module`
Instancia `torchvision.models.efficientnet_b0` con pesos `EfficientNet_B0_Weights.DEFAULT` (si `pretrained=True`), congela `model.features` si `freeze_features=True` y reemplaza `model.classifier` por `Dropout → Linear(1280, output_shape)`.

### `unfreeze_efficientnet_layers(model: nn.Module, num_blocks_to_unfreeze: int = 2) -> None`
Habilita `requires_grad = True` en los últimos `num_blocks_to_unfreeze` bloques de `model.features`.

### `create_mobilenet_v2(output_shape: int = 150, freeze_features: bool = True, pretrained: bool = True) -> nn.Module`
Construye la **Rama A** del sistema final (`MobileNet_V2_Weights.DEFAULT`) con cabeza regularizada:
`Dropout(0.35) → Linear(1280, 256) → ReLU → BatchNorm1d(256) → Dropout(0.25) → Linear(256, output_shape)`.

### `unfreeze_mobilenet_v2_layers(model: nn.Module, num_blocks_to_unfreeze: int = 8, freeze_batchnorm: bool = True) -> None`
Prepara `MobileNetV2` para **Fase 2 (Fine-Tuning)**:
* Descongela los últimos `num_blocks_to_unfreeze` bloques de los 19 disponibles (por defecto, bloques `11..18`).
* Si `freeze_batchnorm=True`, coloca cada `nn.BatchNorm2d` de `model.features` en modo `eval()` y fija sus parámetros (`requires_grad=False`) para estabilidad en lotes de 32 imágenes.

### `create_convnext_tiny(output_shape: int = 150, freeze_features: bool = True, pretrained: bool = True) -> nn.Module`
Construye la **Rama B** del sistema final (`ConvNeXt_Tiny_Weights.DEFAULT`) con cabeza moderna:
`Flatten(1) → Dropout(0.40) → Linear(768, 384) → GELU → LayerNorm(384) → Dropout(0.30) → Linear(384, output_shape)`.

### `unfreeze_convnext_tiny_layers(model: nn.Module, num_stages_to_unfreeze: int = 2) -> None`
Descongela las últimas `num_stages_to_unfreeze` secciones de las 8 que componen `model.features` (por defecto, secciones `6..7`).

### `class PokemonWeightedEnsemble(nn.Module)`
Ensamble heterogéneo ponderado sobre probabilidades Softmax de `MobileNetV2` y `ConvNeXtTiny`.
* **`__init__(self, mobilenet_model, convnext_model, weight_mnv2: float = 0.50, weight_convnext: float = 0.50)`**: Valida que `weight_mnv2 + weight_convnext == 1.0` (tolerancia `1e-6`).
* **`predict_proba(self, x: torch.Tensor) -> torch.Tensor`**: Retorna `weight_mnv2 * softmax(mnv2(x)) + weight_convnext * softmax(cnx(x))`.
* **`forward(self, x: torch.Tensor) -> torch.Tensor`**: Retorna `log(clamp(predict_proba(x), min=1e-12))` para compatibilidad con métricas Top-$k$ y `NLLLoss`.

---

## 3. Módulo `src/engine.py`

Motor reutilizable de entrenamiento, inferencia y evaluación con soporte de precisión mixta automática (**AMP FP16**).

### `calculate_topk_accuracy(output: torch.Tensor, target: torch.Tensor, topk: Tuple[int, ...] = (1, 5)) -> List[float]`
Calcula el porcentaje de acierto Top-$k$ sobre un lote. Protege `k_eff = min(k, output.size(1))` para evitar errores si existen menos de 5 clases.

### `keep_backbone_bn_eval(model: nn.Module) -> None`
Recorre `model.features.modules()` y ejecuta `.eval()` en cada `nn.BatchNorm2d`. Se invoca tras `model.train()` al inicio de `train_step` cuando `freeze_backbone_bn=True`.

### `train_step(model, dataloader, loss_fn, optimizer, device, scaler=None, freeze_backbone_bn=False) -> Tuple[float, float]`
Ejecuta una época de entrenamiento completa:
* Usa `optimizer.zero_grad(set_to_none=True)` y transferencia `non_blocking=True`.
* Si `device.type == "cuda"` y `scaler is not None`, ejecuta forward bajo `torch.amp.autocast("cuda")` y actualiza pesos con `GradScaler`.
* **Retorna:** `(train_loss_promedio, train_top1_acc_promedio)`.

### `test_step(model, dataloader, loss_fn, device) -> Tuple[float, float, float]`
Evalúa el modelo bajo `model.eval()` y `torch.inference_mode()` (con AMP en CUDA).
* **Retorna:** `(test_loss, test_top1_acc, test_top5_acc)`.

### `train(model, train_dataloader, test_dataloader, optimizer, loss_fn, epochs, device, scheduler=None, scheduler_monitor="val_loss", early_stopping_patience=None, restore_best_weights=True, checkpoint_path=None, freeze_backbone_bn=False, use_amp=True) -> Dict[str, List[float]]`
Bucle principal de entrenamiento multi-época:
* Registra historial completo: `train_loss`, `train_acc`, `test_loss`, `test_acc`, `test_top5_acc`, `lr`.
* Soporta `ReduceLROnPlateau` (monitoreando `val_loss` o `val_accuracy`) y schedulers estándar (`CosineAnnealingLR`, `StepLR`).
* Guarda el mejor `state_dict` en `checkpoint_path` cuando mejora `test_acc` y detiene automáticamente al alcanzar `early_stopping_patience`.
* Restaura en memoria los mejores pesos al finalizar si `restore_best_weights=True`.

### `predict_probs(model, dataloader, device) -> Tuple[np.ndarray, np.ndarray]`
Ejecuta inferencia en lote y retorna `(probabilidades_softmax [N, C], etiquetas_reales [N])` en `float32` NumPy.

### `predict_probs_no_flip_tta(model, dataloader, device, zoom_crop_ratio: float = 0.92) -> Tuple[np.ndarray, np.ndarray]`
Ejecuta *Test-Time Augmentation* sin espejo horizontal promediando las probabilidades Softmax de:
1. Imagen original `X`.
2. Recorte central de proporción `zoom_crop_ratio` (92%) interpolado bilinealmente al tamaño original.
* **Retorna:** `(probs_tta [N, C], y_true [N])`.

### `evaluate_ensemble(model_mnv2, model_convnext, dataloader, device, weight_mnv2=0.50, weight_convnext=0.50) -> Dict[str, float]`
Evalúa simultáneamente ambas ramas y su ensamble convexo en una sola pasada del `DataLoader`.
* **Retorna:** Diccionario con claves `total_samples`, `mobilenet_v2_acc`, `convnext_tiny_acc`, `ensemble_top1_acc`, `ensemble_top5_acc`.

### `evaluate_no_flip_tta(model, dataloader, device, zoom_crop_ratio: float = 0.92) -> float`
Envoltorio de conveniencia sobre `predict_probs_no_flip_tta` que retorna directamente la precisión Top-1 (%) como `float`.

---

## 4. Scripts CLI y Utilidades (`src/`)

### `src/train_experiments.py`
Interfaz CLI unificada para entrenar o evaluar cualquiera de las 9 configuraciones del estudio.
* **`parse_args()`**: Define flags `--model` (`tinyvgg`, `tinyvgg_reg`, `resnet_custom`, `efficientnet_frozen`, `efficientnet_finetune`, `mobilenet_v2`, `convnext_tiny`, `ensemble_50_50`, `ensemble_60_40`), `--epochs`, `--batch_size`, `--lr`, `--train_dir`, `--val_dir`, `--test_dir`, `--models_dir`.
* **`select_device() -> torch.device`**: Prioridad `cuda` → `mps` → `cpu`.
* **`train_two_phase_mobilenet_v2(train_loader, val_loader, num_classes, device, ckpt_path) -> nn.Module`**: Ejecuta Fase 1 (18 ép. máx., `lr=1e-3`, `BN` congelada) y Fase 2 (30 ép. máx., `lr=8e-5`, últimos 8 bloques, `label_smoothing=0.05`).
* **`train_two_phase_convnext_tiny(train_loader, val_loader, num_classes, device, ckpt_path) -> nn.Module`**: Ejecuta Fase 1 (15 ép. máx., `lr=5e-4`) y Fase 2 (30 ép. máx., `lr=3e-5`, últimas 2 secciones, `label_smoothing=0.05`).
* **`main()`**: Selecciona resolución y transformaciones por modelo, carga `DataLoader` (con o sin `val_dir`), entrena o carga checkpoints existentes y reporta métricas.

### `src/evaluate_saved_models.py`
Verificador reproducible en un comando para evaluar los pesos `.pth` sobre el conjunto `test/` curado.
* **`parse_args()`**: Acepta `--test_dir`, `--models_dir`, `--batch_size`, `--num_workers`.
* **`ensure_test_dir(explicit_test_dir: Optional[str]) -> Path`**: Busca `data/pokemon_dataset_split/test`, `data/test` o extrae automáticamente `test/` desde `data/pokemon_dataset_split_curado.zip` si estuviera disponible.
* **`topk_acc_np(probs: np.ndarray, y_true: np.ndarray, k: int = 1) -> float`**: Precisión Top-$k$ (%) en NumPy.
* **`main()`**: Carga `pokemon_mobilenet_v2_best.pth` y `pokemon_convnext_tiny_best.pth` con `weights_only=True`, evalúa los 6 esquemas (individuales, TTA y ensambles `50/50`, `60/40`, `40/60`) e imprime Top-5 peores clases y Top-5 confusiones.

### `src/train.py`
* **`main()`**: Script de referencia base MRDBourke para entrenar `TinyVGG` a `64×64` durante 20 épocas y guardar `models/pokemon_tinyvgg_v0.pth`.

### `src/utils.py`
* **`save_model(model: torch.nn.Module, target_dir: str, model_name: str)`**: Crea `target_dir` si no existe, valida extensión `.pth` o `.pt` y guarda `model.state_dict()`.

### `src/get_data.py` *(Referencia histórica)*
* **`prep_test_data(pokemon, train_dir, test_dir)`**: Script original del repositorio plantilla que utilizaba `shutil.copy()`. Se conserva únicamente como evidencia documental del diagnóstico de fuga de datos; **no debe ejecutarse** para particionar el dataset (usar `splitfolders.ratio` como en `notebooks/CNN_Pokemon_PyTorch_Colab.ipynb`).

---

## 5. Scripts de Visualización y Reporte (`scripts/`)

### `scripts/generate_report_visuals.py`
Lee [`results/pytorch_colab_results.json`](../results/pytorch_colab_results.json) y genera las 5 figuras del estudio en `.svg` y `.png` (300 DPI) dentro de [`figures/`](../figures/):
* `save_multiformat(fig, base_name)`: Exporta simultáneamente `.svg` y `.png` a 300 DPI.
* `plot_architectures()`: Genera `fig1_arquitectura_tinyvgg_vs_optimizada`.
* `plot_learning_curves()`: Genera `fig2_curvas_entrenamiento_comparativa` con historial real época por época.
* `plot_confusion_matrix()`: Genera `fig3_matriz_confusion_destacada` (Top-10 clases y confusiones).
* `plot_metric_comparisons()`: Genera `fig4_comparativa_experimentos`.
* `plot_data_augmentation_pipeline()`: Genera `fig5_data_augmentation_pipeline`.

### `scripts/build_styled_report.py`
* `get_base64_img(filename, from_assets=False)`: Codifica figuras `.svg`/`.png` o assets de portada (`figures/assets/`) en Base64 para incrustación autónoma.
* `build_html()`: Compila [`docs/report_styled.html`](../docs/report_styled.html) (ignorado por git) listo para impresión a PDF de 9 páginas tamaño Letter (`docs/REPORTE_CLASIFICACION_POKEMON_CNN.pdf`).
