# Optimización de Redes Neuronales Convolucionales en PyTorch para la Clasificación de Especies de Pokémon (Gen 1)

**Institución:** Universidad de Guadalajara | Centro Universitario de Guadalajara (CUGDL)  
**Licenciatura:** Lic. en Inteligencia Artificial y Ciencia de los Datos  
**Materia:** Deep Learning para Visión de Computadoras (5to Semestre)  
**Profesor:** Mtro. Iván Toledano  
**Autor:** Roberto Alejandro Chagra Martínez (Código: 208447128)  
**Base Metodológica:** PyTorch Going Modular (Daniel Bourke / MRDBourke) — Ejecución Real en Google Colab (`PyTorch 2.14.1+cu130`, GPU NVIDIA Tesla T4)  
**Notebook PyTorch Ejecutado:** [`notebooks/CNN_Pokemon_PyTorch_Colab.ipynb`](../notebooks/CNN_Pokemon_PyTorch_Colab.ipynb)  
**Resultados JSON y Checkpoints:** [`results/pytorch_colab_results.json`](../results/pytorch_colab_results.json) | [`models/`](../models/)  
**Módulos PyTorch:** [`src/`](../src/)

---

## 1. Resumen Ejecutivo

El presente estudio documenta el diseño, auditoría de integridad de datos, entrenamiento y optimización de **Redes Neuronales Convolucionales (CNN) en PyTorch** aplicadas a la clasificación multiclase de especies de Pokémon de Primera Generación utilizando el dataset de Kaggle curado por Lance Zhang (`lantian773030/pokemonclassification`, compuesto por **150 especies efectivas**). Partiendo del diagnóstico estructural de la arquitectura educativa base **TinyVGG** (MRDBourke / CNN Explainer) —donde la capa `Flatten` genera un cuello de botella de $1,622,550$ parámetros (~93.6% de la red) y sobreajuste severo (~21.80% de referencia a $64 \times 64$)—, se implementó y ejecutó en **Google Colab (GPU Tesla T4, PyTorch `2.14.1+cu130`, Torchvision `0.29.1+cu130`)** un pipeline modular completo:

1. Partición estricta sin fuga de datos **70/15/15 (`seed=42`)**: **4,716 imágenes de entrenamiento**, **958 de validación** y **1,157 de prueba evaluadas** en 150 clases.
2. Auditoría perceptual (`dhash ≤ 4`, 32 coincidencias cercanas detectadas en origen), verificación MD5 y **curación manual de 10 etiquetas erróneas** preservando *Zero-Leakage*.
3. Pipeline de **Data Augmentation asimétrico** en `torchvision.transforms` a $224 \times 224 \times 3$.
4. **Transfer Learning + Fine-Tuning en dos fases** con precisión mixta AMP (`FP16`), `Global Average Pooling`, `label_smoothing=0.05`, `EarlyStopping`, `ReduceLROnPlateau` y congelamiento de `BatchNorm2d` en **MobileNetV2** y **ConvNeXtTiny**.
5. **Ensamble heterogéneo 50/50** (`PokemonWeightedEnsemble`).

Sobre el conjunto de prueba curado ($N = 1,157$), **MobileNetV2** obtuvo **91.96% Top-1 / 98.62% Top-5** (1,063/1,157), **ConvNeXtTiny** obtuvo **91.44% Top-1 / 98.01% Top-5** (y **92.31% Top-1 / 98.53% Top-5** con TTA sin espejo), y el **Ensamble 50/50 en PyTorch** alcanzó **93.86% Top-1 (1,086/1,157 aciertos, solo 71 errores)** y **99.22% Top-5**, superando en **+13.86 pp** la meta del 80% y en **+1.21 pp** al prototipo previo en Keras (92.65%).

---

## 2. Fundamentación Teórica de las CNN y Objetivo

Las Redes Neuronales Convolucionales preservan la estructura espacial 2D mediante **campos receptivos locales**, **pesos compartidos** y **submuestreo jerárquico**. La convolución discreta 2D, la proyección Softmax ($C = 150$) y la pérdida con *Label Smoothing* ($\epsilon = 0.05$) empleada en Fase 2 son:

$$S(i, j) = (X * W)(i, j) + b = \sum_{m} \sum_{n} X(i - m, j - n) W(m, n) + b$$

$$\hat{y}_c = \frac{e^{z_c}}{\sum_{j=1}^C e^{z_j}}, \qquad \mathcal{L}_{\text{LS}}(\mathbf{y}, \hat{\mathbf{y}}) = - \sum_{c=1}^C \left[(1 - \epsilon) y_c + \frac{\epsilon}{C}\right] \log(\hat{y}_c)$$

**Objetivo Específico:** Modificar, regularizar y optimizar un esquema modular en PyTorch basado en MRDBourke para maximizar la precisión real sobre imágenes no vistas de los Pokémon de Primera Generación y superar ampliamente el umbral del 80% sin fuga de datos.

---

## 3. Auditoría del Dataset, Control de Fuga y Curación

* **Corrección de fuga heredada:** El script inicial `get_data.py` y el notebook de referencia `7000_Labeled_Pokemon.ipynb` empleaban `shutil.copy()`, duplicando imágenes de `train` en `test`. Se sustituyó por `splitfolders.ratio(..., seed=42, ratio=(0.70, 0.15, 0.15))`, obteniendo **4,716 train / 958 val / 1,157 test** disjuntos (generados de forma reproducible desde el notebook en `data/pokemon_dataset_split/`).
* **Auditoría perceptual y MD5:** 32 coincidencias cercanas (`dhash <= 4`) documentadas en el dataset original de Kaggle; 0 duplicados exactos en los errores de alta confianza y 0 archivos corruptos.
* **Curación manual:** 10 imágenes mal etiquetadas en origen fueron reubicadas a su especie real dentro de su mismo split: **Alakazam (3)**, **Pidgeotto (2)**, **Ivysaur (1)**, **Kadabra (1)**, **Dewgong (1)**, **Cubone (1)** y **Poliwrath (1)**.

---

## 4. Preprocesamiento y Data Augmentation Asimétrico (`src/data_setup.py`)

* **Entrenamiento (`train_loader`, 147 lotes, `drop_last=True`):** `Resize((224, 224))`, `RandomRotation(18)`, `RandomAffine(translate=(0.10, 0.10), scale=(0.88, 1.12))`, `ColorJitter(brightness=0.12)`, `RandomHorizontalFlip(0.5)`, `ToTensor()` y normalización ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
* **Validación (30 lotes) y Prueba (37 lotes, `shuffle=False`):** Estrictamente deterministas (`Resize(224) + ToTensor + Normalize`).
* **TTA sin espejo (`predict_probs_no_flip_tta`):** Promedio de la imagen original y zoom central al 92% sin volteo horizontal, aportando **+0.87 pp (+11 aciertos)** en ConvNeXtTiny (`91.44% -> 92.31%`).

![Pipeline de Transformaciones y Data Augmentation (Vectorial SVG)](../figures/fig5_data_augmentation_pipeline.svg)

---

## 5. Arquitecturas y Entrenamiento Real en Dos Fases (`PyTorch 2.14.1+cu130`)

* **TinyVGG Base (`64×64`):** 2 bloques Conv2D + MaxPool2D $\to$ `Flatten(10,816)` $\to$ `Linear(10,816 -> 150)`. Concentra ~93.6% de los parámetros en la capa lineal.
* **Rama A — MobileNetV2 (`pokemon_mobilenet_v2_best.pth`, 10.6 MB):**
  * Cabeza: `Dropout(0.35) -> Linear(1280, 256) -> ReLU -> BatchNorm1d(256) -> Dropout(0.25) -> Linear(256, 150)`.
  * **Fase 1 (13 épocas reales, EarlyStop):** `Adam(lr=1e-3, wd=1e-4)` $\to$ `val_acc` pico **77.05%**.
  * **Fase 2 (27 épocas reales, bloques 11..18, `BatchNorm2d` congelada en `eval()`):** `Adam(lr: 8e-5 -> 2.4e-5 -> 7.2e-6)`, `label_smoothing=0.05` $\to$ `val_acc` pico **93.96%** (Top-5: **98.44%**), `val_loss` mínimo **0.8443** (26.05 min en T4).
* **Rama B — ConvNeXtTiny (`pokemon_convnext_tiny_best.pth`, 112.8 MB):**
  * Cabeza: `Flatten -> Dropout(0.40) -> Linear(768, 384) -> GELU -> LayerNorm(384) -> Dropout(0.30) -> Linear(384, 150)`.
  * **Fase 1 (15 épocas reales):** `Adam(lr=5e-4, wd=3e-4)` $\to$ `val_acc` pico **84.45%** (Top-5: **96.98%**).
  * **Fase 2 (30 épocas reales, secciones 6..7 de 8):** `Adam(lr=3e-5)`, `label_smoothing=0.05` $\to$ `val_acc` pico **90.89%** (Top-5: **98.23%**), `val_loss` final **0.9004** (29.24 min en T4).

![Comparativa de Arquitecturas PyTorch (Vectorial SVG)](../figures/fig1_arquitectura_tinyvgg_vs_optimizada.svg)

![Curvas Reales de Entrenamiento en PyTorch (Vectorial SVG)](../figures/fig2_curvas_entrenamiento_comparativa.svg)

---

## 6. Resultados Experimentales Reales en Test Curado ($N = 1,157$)

| Modelo / Configuración | Framework | Resolución | **Test Top-1** | **Test Top-5** | Aciertos (/ 1,157) | Errores | Diagnóstico vs. Meta (>80%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **TinyVGG Base (Ref.)** | PyTorch | $64 \times 64$ | **~21.80%** | ~48.20% | — (Ref.) | — | Sobreajuste severo |
| **Prototipo Keras 60/40 (Ref.)** | TF/Keras | $224 \times 224$ | **92.65%** | — | ~1,072 / 1,157 | ~85 | Supera (+12.65 pp) |
| **ConvNeXtTiny (2 Fases)** | **PyTorch** | $224 \times 224$ | **91.44%** | 98.01% | 1,057 / 1,157 | 100 | Supera (+11.44 pp) |
| **MobileNetV2 (2 Fases)** | **PyTorch** | $224 \times 224$ | **91.96%** | 98.62% | 1,063 / 1,157 | 94 | Supera (+11.96 pp) |
| **ConvNeXtTiny + TTA sin espejo** | **PyTorch** | $224 \times 224$ | **92.31%** | 98.53% | 1,068 / 1,157 | 89 | Supera (+12.31 pp) |
| **Ensamble 40/60 (MNV2/CNX)** | **PyTorch** | $224 \times 224$ | **93.52%** | **99.31%** | 1,082 / 1,157 | 75 | Excelente (+13.52 pp) |
| **Ensamble 60/40 (MNV2/CNX)** | **PyTorch** | $224 \times 224$ | **93.60%** | **99.31%** | 1,083 / 1,157 | 74 | Excelente (+13.60 pp) |
| **Ensamble 50/50 (Final)** | **PyTorch** | $224 \times 224$ | **93.86%** | **99.22%** | **1,086 / 1,157** | **71** | **Óptimo global (+13.86 pp)** |

![Comparativa de Rendimiento Real en PyTorch (Vectorial SVG)](../figures/fig4_comparativa_experimentos.svg)

---

## 7. Análisis Real de Errores y Confusiones (`Ensamble 50/50 PyTorch`)

### 7.1 Top 10 Clases con Menor Precisión
| Especie | Precisión | Recall | Soporte (Test) |
| :--- | :---: | :---: | :---: |
| **Marowak** | 0.625 | 1.000 | 5 |
| **Krabby** | 0.700 | 0.875 | 8 |
| **Poliwhirl** | 0.700 | 0.875 | 8 |
| **Primeape** | 0.727 | 0.889 | 9 |
| **Muk** | 0.750 | 0.857 | 7 |
| **Omastar** | 0.750 | 0.857 | 7 |
| **Pidgeot** | 0.750 | 0.857 | 7 |
| **Horsea** | 0.750 | 1.000 | 9 |
| **Dragonair** | 0.778 | 1.000 | 7 |
| **Magneton** | 0.778 | 1.000 | 7 |

### 7.2 Top 10 Confusiones Reales (Real $\to$ Predicha)
* **3 ocurrencias:** `Poliwrath -> Poliwhirl` (evolutiva).
* **2 ocurrencias:** `Cubone -> Marowak`, `Grimer -> Muk`, `Slowpoke -> Slowbro` (todas evolutivas).
* **1 ocurrencia:** `Rhyhorn -> Rhydon`, `Kingler -> Krabby` (evolutivas); `Growlithe -> Ninetales` (tipo/color); `Seel -> Dragonair`, `Rhyhorn -> Marowak`, `Rhydon -> Magneton` (fondo/forma).

![Análisis Real de Errores PyTorch (Vectorial SVG)](../figures/fig3_matriz_confusion_destacada.svg)

---

## 8. Conclusiones, Limitaciones y Trabajo Futuro

* **Estrategias más efectivas:** (1) Partición disjunta 70/15/15 + curación de 10 etiquetas corruptas; (2) Transfer Learning en PyTorch a $224 \times 224$ con GAP, entrenamiento en 2 fases + `label_smoothing=0.05` + congelamiento de `BatchNorm2d` en MobileNetV2; y (3) Ensamble heterogéneo 50/50 alcanzando **93.86% Top-1** y **99.22% Top-5** (solo 71 errores en 1,157 imágenes).
* **Limitaciones:** 32 pares visualmente cercanos (`dhash <= 4`) en el dataset original de Kaggle, soporte pequeño en test (5–9 muestras/especie) y 150 clases efectivas con estilos heterogéneos.
* **Mejoras futuras:** Aplicar TTA sin espejo a ambas ramas del ensamble, deduplicación agrupada previa al split con K-Fold estratificado, *MixUp*/*CutMix* y un tercer miembro basado en atención (`Swin-Tiny` / `EVA-02`).

---

## 9. Referencias

1. **Bourke, Daniel.** (2022). *PyTorch Deep Learning & Computer Vision Notes* (Capítulos 04 y 05). [GitHub](https://github.com/mrdbourke/pytorch-deep-learning).
2. **Wang, Z. J., et al.** (2020). *CNN Explainer: Understanding Convolutional Neural Networks with Interactive Visualization*. IEEE TVCG.
3. **Zhang, Lance.** (2020). *Pokemon Classification Dataset* (`lantian773030/pokemonclassification`). [Kaggle](https://www.kaggle.com/datasets/lantian773030/pokemonclassification).
4. **Sandler, M., et al.** (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. IEEE/CVF CVPR.
5. **Liu, Z., et al.** (2022). *A ConvNet for the 2020s (ConvNeXt)*. IEEE/CVF CVPR.
6. **He, K., et al.** (2016). *Deep Residual Learning for Image Recognition*. IEEE CVPR.
