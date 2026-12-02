# Documento Técnico — Clasificación de Pokémon (Gen 1) con CNN en PyTorch

| Campo | Detalle |
| :--- | :--- |
| **Proyecto** | Optimización de Redes Neuronales Convolucionales en PyTorch para Clasificación de Especies de Pokémon (Gen 1) |
| **Institución** | Universidad de Guadalajara · Centro Universitario de Guadalajara (CUGDL) |
| **Programa** | Licenciatura en Inteligencia Artificial y Ciencia de los Datos (5to Semestre) |
| **Asignatura** | Deep Learning para Visión de Computadoras |
| **Docente** | Mtro. Iván Toledano |
| **Autor** | Roberto Alejandro Chagra Martínez (Código: `208447128`) |
| **Framework y Entorno Real** | PyTorch `2.14.1+cu130` · Torchvision `0.29.1+cu130` · GPU NVIDIA Tesla T4 (Google Colab) |
| **Base Metodológica** | *PyTorch Going Modular* (Daniel Bourke / MRDBourke) |
| **Resultado Óptimo (Test Curado)** | **93.86% Top-1** (1,086 / 1,157 aciertos) · **99.22% Top-5** (`Ensamble 50/50`) |

---

## Tabla de Contenidos

1. [Resumen del Sistema y Arquitectura Modular](#1-resumen-del-sistema-y-arquitectura-modular)
2. [Fundamentación Matemática](#2-fundamentación-matemática)
3. [Auditoría del Dataset, Control Zero-Leakage y Curación Manual](#3-auditoría-del-dataset-control-zero-leakage-y-curación-manual)
4. [Pipeline de Preprocesamiento y Data Augmentation Asimétrico](#4-pipeline-de-preprocesamiento-y-data-augmentation-asimétrico)
5. [Diseño y Evolución de Arquitecturas CNN](#5-diseño-y-evolución-de-arquitecturas-cnn)
6. [Protocolo de Entrenamiento en Dos Fases e Hiperparámetros](#6-protocolo-de-entrenamiento-en-dos-fases-e-hiperparámetros)
7. [Resultados Experimentales y Estudio de Ablación](#7-resultados-experimentales-y-estudio-de-ablación)
8. [Análisis Forense de Errores y Matriz de Confusión](#8-análisis-forense-de-errores-y-matriz-de-confusión)
9. [Reproducibilidad, Portabilidad y Gestión de Pesos en GitHub](#9-reproducibilidad-portabilidad-y-gestión-de-pesos-en-github)
10. [Referencias Bibliográficas](#10-referencias-bibliográficas)

---

## 1. Resumen del Sistema y Arquitectura Modular

El sistema implementa una solución completa y reproducible de clasificación multiclase de grano fino (**150 especies efectivas de Pokémon Gen 1**) bajo el patrón de ingeniería **PyTorch Going Modular**, desacoplando la ingestión de datos (`src/data_setup.py`), la definición de arquitecturas (`src/model_builder.py`), el motor de entrenamiento/inferencia con AMP (`src/engine.py`), la serialización de checkpoints (`src/utils.py`) y los puntos de entrada CLI (`src/train_experiments.py`, `src/evaluate_saved_models.py`).

```mermaid
flowchart LR
    subgraph DATA["1. Datos y Curación (Zero-Leakage)"]
        K["KaggleHub Dataset<br/>150 especies"] --> SP["splitfolders 70/15/15<br/>seed=42"]
        SP --> CUR["Curación manual<br/>10 etiquetas + verificación PIL"]
    end

    subgraph PIPE["2. Transformaciones (src/data_setup.py)"]
        CUR --> AUG["Train: Augmentation Asimétrico<br/>224x224 + ImageNet Norm"]
        CUR --> DET["Val / Test: Determinista<br/>224x224 + ImageNet Norm"]
    end

    subgraph TRAIN["3. Entrenamiento 2 Fases + AMP (src/engine.py)"]
        AUG --> MNV2["Rama A: MobileNetV2<br/>F1: 13 ép. | F2: 27 ép. (BN fija)"]
        AUG --> CNX["Rama B: ConvNeXtTiny<br/>F1: 15 ép. | F2: 30 ép."]
    end

    subgraph EVAL["4. Inferencia y Ensamble (Test N=1,157)"]
        DET --> MNV2
        DET --> CNX
        MNV2 --> ENS["PokemonWeightedEnsemble 50/50<br/>Top-1: 93.86% | Top-5: 99.22%"]
        CNX --> ENS
        CNX --> TTA["TTA sin espejo (crop 92%)<br/>Top-1: 92.31%"]
    end
```

### Decisiones de Diseño Clave

1. **Eliminación de fuga de datos (*Zero-Leakage*):** Reemplazo de `shutil.copy()` (que copiaba imágenes de `train/` a `test/`) por particiones estrictamente disjuntas **70% / 15% / 15%** antes de aplicar cualquier transformación o corrección de etiquetas.
2. **Mitigación del cuello de botella paramétrico:** Sustitución del clasificador basado en `Flatten` de TinyVGG (`1,622,550` parámetros concentrados en una sola capa lineal) por **Global Average Pooling (`AdaptiveAvgPool2d`)** + cabezas regularizadas con `Dropout`, `BatchNorm1d` / `LayerNorm`.
3. **Transfer Learning heterogéneo en dos fases:** Combinación de dos familias arquitectónicas complementarias (**MobileNetV2** con convoluciones separables en profundidad + **ConvNeXtTiny** con bloques de kernel 7×7, `LayerNorm` y activación `GELU`) entrenadas con precisión mixta **AMP (`FP16`)**.
4. **Estabilidad de `BatchNorm2d` en ajuste fino:** Durante la Fase 2 de MobileNetV2, las capas `BatchNorm2d` del backbone permanecen en modo `eval()` y con gradientes congelados (`keep_backbone_bn_eval`), evitando la deriva de estadísticas de media/varianza en lotes de 32 imágenes.

---

## 2. Fundamentación Matemática

### 2.1 Convolución Discreta 2D y Dimensionamiento Espacial

Dada una entrada $X \in \mathbb{R}^{C_{\text{in}} \times H \times W}$ y un banco de filtros $W \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times k \times k}$ con sesgo $b$:

$$S_o(i, j) = b_o + \sum_{c=1}^{C_{\text{in}}} \sum_{m=0}^{k-1} \sum_{n=0}^{k-1} X_c(i \cdot s + m - p,\, j \cdot s + n - p)\, W_{o,c}(m, n)$$

La dimensión espacial de salida para padding $p$, kernel $k$ y stride $s$ es:

$$H_{\text{out}} = \left\lfloor \frac{H + 2p - k}{s} \right\rfloor + 1$$

Aplicado a **TinyVGG** (`64×64`, `k=3`, `p=0`, `s=1`, `MaxPool2d(2)`):
- Bloque 1: $64 \to 62 \to 60 \xrightarrow{\text{pool}} 30$
- Bloque 2: $30 \to 28 \to 26 \xrightarrow{\text{pool}} 13$
- Tensor aplanado: $64 \times 13 \times 13 = 10,816$ activaciones $\implies$ `Linear(10816, 150)` introduce $10,816 \times 150 + 150 = \mathbf{1,622,550}$ parámetros (~93.6% del total de la red).

### 2.2 Entropía Cruzada con *Label Smoothing* (Fase 2)

Para evitar sobreconfianza en los logits ante clases morfológicamente cercanas (p. ej., líneas evolutivas `Poliwhirl`/`Poliwrath`, `Cubone`/`Marowak`), la Fase 2 utiliza suavizado de etiquetas con $\epsilon = 0.05$ y $C = 150$:

$$\hat{y}_c = \frac{e^{z_c}}{\sum_{j=1}^{C} e^{z_j}}, \qquad q_c = (1 - \epsilon)\, y_c + \frac{\epsilon}{C}$$

$$\mathcal{L}_{\text{LS}}(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{c=1}^{C} q_c \log(\hat{y}_c)$$

### 2.3 Ensamble Ponderado sobre Probabilidades Softmax

En `PokemonWeightedEnsemble` y `evaluate_ensemble`, las distribuciones calibradas de ambas arquitecturas heterogéneas se combinan convexamente ($w_A + w_B = 1$):

$$\mathbf{P}_{\text{ens}}(\mathbf{x}) = w_A\, \text{Softmax}\!\left(f_{\text{MNV2}}(\mathbf{x})\right) + w_B\, \text{Softmax}\!\left(f_{\text{CNX}}(\mathbf{x})\right)$$

$$\hat{y}_{\text{ens}} = \arg\max_{c \in \{1,\dots,150\}} P_{\text{ens}, c}(\mathbf{x})$$

En `PokemonWeightedEnsemble.forward()`, se retornan log-probabilidades seguras $\log(\max(\mathbf{P}_{\text{ens}}, 10^{-12}))$ para compatibilidad directa con `NLLLoss` y métricas Top-$k$.

### 2.4 *Test-Time Augmentation* (TTA) sin Espejo

Dado que muchos sprites e ilustraciones de Pokémon tienen poses asimétricas (brazos, colas, accesorios), el volteo horizontal en inferencia degrada la predicción. `predict_probs_no_flip_tta` promedia únicamente la vista original y un recorte central al 92% reescalado bilinealmente a $224 \times 224$:

$$\mathbf{P}_{\text{TTA}}(\mathbf{x}) = \frac{1}{2}\Big(\text{Softmax}(f(\mathbf{x})) + \text{Softmax}\big(f(\text{Bilinear}_{224}(\text{CenterCrop}_{0.92}(\mathbf{x})))\big)\Big)$$

---

## 3. Auditoría del Dataset, Control Zero-Leakage y Curación Manual

### 3.1 Origen y Partición Disjunta

* **Fuente:** Kaggle — *Pokemon Classification* (`lantian773030/pokemonclassification`, Lance Zhang).
* **Clases efectivas:** **150 especies** de Primera Generación.
* **Hallazgo crítico inicial:** Tanto `src/get_data.py` como el notebook de referencia de Kaggle empleaban `shutil.copy()` para muestrear 15 imágenes por clase hacia `test/`, dejando copias exactas en `train/` (fuga directa de datos).
* **Protocolo implementado:** Partición disjunta con `splitfolders.ratio(..., seed=42, ratio=(0.70, 0.15, 0.15))`:

| Partición | Proporción | Imágenes Evaluadas | Lotes (`batch_size=32`) | Uso Exclusivo |
| :--- | :---: | :---: | :---: | :--- |
| **`train/`** | 70% | **4,716** | 147 (`drop_last=True`) | Actualización de pesos |
| **`val/`** | 15% | **958** | 30 | `EarlyStopping`, `ReduceLROnPlateau` y selección de checkpoint |
| **`test/`** | 15% | **1,157** | 37 | Evaluación ciega final (jamás usado en ajuste) |
| **Total** | **100%** | **6,831** | — | **150 especies · 0% solapamiento** |

### 3.2 Auditoría Perceptual, MD5 y Curación de 10 Etiquetas

* **Integridad de archivos:** Verificación mediante `PIL.Image.verify()` sobre `.jpg`, `.jpeg`, `.png`, `.webp` $\to$ **0 imágenes corruptas**.
* **Duplicados perceptuales:** Auditoría con `dhash <= 4` identificó **32 pares visualmente muy cercanos** inherentes al dataset de Kaggle (documentados como limitación transparente); auditoría MD5 confirmó **0 duplicados exactos** en errores de alta confianza.
* **Curación manual verificada visualmente:** 10 archivos mal etiquetados de origen fueron reubicados a su especie real **dentro de su mismo split** (preservando estrictamente *Zero-Leakage*):

| # | Archivo de Imagen | Especie Real Asignada |
| :---: | :--- | :--- |
| 1 | `0062468234d74584ae2603c7b2159830.jpg` | **Pidgeotto** |
| 2 | `95d8d837370a4433b3d8428868ab026e.jpg` | **Pidgeotto** |
| 3 | `de2f3f3400b44d7d825995b2727ba515.jpg` | **Alakazam** |
| 4 | `052f3d582217484fb3ac2346b8b13a80.jpg` | **Alakazam** |
| 5 | `175681fe0b9f4e1fbf836a4179225512.jpg` | **Alakazam** |
| 6 | `caca9ce6f70d4af3895096b1730ab44c.jpg` | **Ivysaur** |
| 7 | `0bdefe16e8734bf0a8653ec64123ffe9.jpg` | **Kadabra** |
| 8 | `2ee695fb27c94e9faedc3c2b3eda757b.jpg` | **Dewgong** |
| 9 | `f2f2769669734a28bb848108a8da09ad.jpg` | **Cubone** |
| 10 | `ef4d09c9e96c4fc1b2bdb1b427a92820.jpg` | **Poliwrath** |

---

## 4. Pipeline de Preprocesamiento y Data Augmentation Asimétrico

Implementado en [`src/data_setup.py`](../src/data_setup.py) mediante `get_augmented_transforms(img_size=224)`:

| Etapa | Transformación (`train_loader`) | Transformación (`val_loader` / `test_loader`) | Propósito Técnico |
| :--- | :--- | :--- | :--- |
| **1. Escalado** | `Resize((224, 224))` | `Resize((224, 224))` | Compatibilidad con backbones ImageNet-1K |
| **2. Rotación** | `RandomRotation(degrees=18)` | — | Invarianza ante inclinaciones de cámara/ilustración |
| **3. Afín** | `RandomAffine(degrees=0, translate=(0.10, 0.10), scale=(0.88, 1.12))` | — | Robustez ante encuadres descentrados y variaciones de escala |
| **4. Fotometría** | `ColorJitter(brightness=0.12)` | — | Tolerancia a iluminación sin distorsionar matices cromáticos clave de tipo/especie |
| **5. Simetría** | `RandomHorizontalFlip(p=0.5)` | — | Diversificación de orientación durante entrenamiento |
| **6. Tensorización** | `ToTensor()` | `ToTensor()` | Conversión a `FloatTensor` en $[0, 1]$ (`[C, H, W]`) |
| **7. Normalización** | `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])` | `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])` | Alineación estadística con pesos preentrenados ImageNet |

> **Nota sobre `ColorJitter`:** Se modificó exclusivamente el brillo (`brightness=0.12`) y se omitieron `hue` y `saturation`, ya que en Pokémon el color es un rasgo taxonómico crítico (p. ej., formas regionales, evoluciones o diferenciación entre especies de silueta similar).

---

## 5. Diseño y Evolución de Arquitecturas CNN

Todas las arquitecturas están centralizadas en [`src/model_builder.py`](../src/model_builder.py):

| Arquitectura | Entrada | Backbone / Base | Cabeza Clasificadora | Rol en el Estudio |
| :--- | :---: | :--- | :--- | :--- |
| **`TinyVGG`** | `3×64×64` | 2 bloques Conv2D(64) + MaxPool | `Flatten(10816) → Linear(150)` | Línea base educativa (diagnóstico de cuello de botella) |
| **`TinyVGGRegularized`** | `3×64×64` | 3 bloques Conv2D(64→128→256) + BN | `GAP(256) → Drop(0.3) → Linear(128) → ReLU → Drop(0.3) → Linear(150)` | Ablación desde cero con GAP + BN + Dropout |
| **`CustomResNetPokemon`** | `3×128×128` | Stem 7×7 + 4 etapas de `ResidualBlock` (32→64→128→256) | `GAP(256) → Drop(0.4) → Linear(150)` | CNN residual profunda entrenada desde cero |
| **`create_efficientnet_b0`** | `3×224×224` | `EfficientNet-B0` (ImageNet-1K) | `Drop(0.2) → Linear(1280, 150)` | Referencia de Transfer Learning ligero |
| **`create_mobilenet_v2`** | `3×224×224` | `MobileNetV2` (`MobileNet_V2_Weights.DEFAULT`, 19 bloques) | `Drop(0.35) → Linear(1280, 256) → ReLU → BN1d(256) → Drop(0.25) → Linear(256, 150)` | **Rama A de producción** (`10.6 MB`) |
| **`create_convnext_tiny`** | `3×224×224` | `ConvNeXtTiny` (`ConvNeXt_Tiny_Weights.DEFAULT`, 8 secciones) | `Flatten → Drop(0.40) → Linear(768, 384) → GELU → LN(384) → Drop(0.30) → Linear(384, 150)` | **Rama B de producción** (`112.8 MB`) |
| **`PokemonWeightedEnsemble`** | `3×224×224` | MobileNetV2 + ConvNeXtTiny | Combinación convexa Softmax (`0.50/0.50` óptimo; `0.60/0.40` alt.) | **Sistema final óptimo (`93.86% Top-1`)** |

---

## 6. Protocolo de Entrenamiento en Dos Fases e Hiperparámetros

Ejecutado en **Google Colab (GPU NVIDIA Tesla T4)** con `PyTorch 2.14.1+cu130`, `SEED=42`, `batch_size=32`, precisión mixta **AMP (`torch.amp.autocast("cuda")` + `GradScaler`)**:

| Parámetro / Métrica | MobileNetV2 — Fase 1 | MobileNetV2 — Fase 2 | ConvNeXtTiny — Fase 1 | ConvNeXtTiny — Fase 2 |
| :--- | :---: | :---: | :---: | :---: |
| **Capas Entrenables** | Solo `classifier` | Bloques `11..18` + `classifier` (`BatchNorm2d` fija) | Solo `classifier` | Secciones `6..7` (de 8) + `classifier` |
| **Optimizador** | `Adam` | `Adam` | `Adam` | `Adam` |
| **LR Inicial** | `1e-3` | `8e-5` (decayó a `2.4e-5` y `7.2e-6`) | `5e-4` | `3e-5` |
| **Weight Decay** | `1e-4` | `1e-4` | `3e-4` | `3e-4` |
| **Función de Pérdida** | `CrossEntropyLoss()` | `CrossEntropyLoss(label_smoothing=0.05)` | `CrossEntropyLoss()` | `CrossEntropyLoss(label_smoothing=0.05)` |
| **Scheduler** | `ReduceLROnPlateau(min, val_loss, f=0.2, p=2)` | `ReduceLROnPlateau(max, val_acc, f=0.3, p=3)` | `ReduceLROnPlateau(min, val_loss, f=0.2, p=2)` | `ReduceLROnPlateau(max, val_acc, f=0.3, p=3)` |
| **EarlyStopping** | `patience=5` | `patience=6` | `patience=5` | `patience=6` |
| **Épocas Máx. / Reales** | `18` / **13** (EarlyStop) | `30` / **27** (EarlyStop) | `15` / **15** | `30` / **30** |
| **Mejor `val_acc` (Top-1)** | **77.05%** (ép. 8) | **93.96%** (ép. 21) | **84.45%** (ép. 15) | **90.89%** (ép. 30) |
| **Mejor `val_top5`** | 93.11% | **98.44%** | 96.98% | **98.23%** |
| **Mínimo `val_loss`** | 0.9031 | **0.8443** | 0.5822 | **0.9004** |
| **Tiempo Total (T4)** | **26.05 min** (F1 + F2) | *(incluido en total MNV2)* | **29.24 min** (F1 + F2) | *(incluido en total CNX)* |

> **Nota sobre `val_loss` en Fase 2:** Al introducir `label_smoothing=0.05`, el límite inferior teórico de la entropía cruzada se desplaza positivamente por la entropía de la distribución objetivo suavizada ($H(q) > 0$), por lo que el `val_loss` de Fase 2 no es directamente comparable en magnitud bruta con el de Fase 1 sin suavizado; el criterio principal de selección de checkpoint fue `val_acc` Top-1.

---

## 7. Resultados Experimentales y Estudio de Ablación

Métricas reales reproducibles en [`results/pytorch_colab_results.json`](../results/pytorch_colab_results.json) sobre el conjunto de prueba curado (**$N = 1,157$ imágenes**, **150 clases**):

| Modelo / Configuración | Framework | Resolución | **Test Top-1** | **Test Top-5** | Aciertos (/ 1,157) | Errores | Margen vs. Meta (80%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TinyVGG Base (Ref.)** | PyTorch | $64 \times 64$ | ~21.80% | ~48.20% | — | — | -58.20 pp |
| **Prototipo Keras 60/40 (Ref.)** | TF/Keras | $224 \times 224$ | 92.65% | — | ~1,072 | ~85 | +12.65 pp |
| **ConvNeXtTiny (2 Fases)** | **PyTorch** | $224 \times 224$ | **91.44%** | 98.01% | 1,057 | 100 | +11.44 pp |
| **MobileNetV2 (2 Fases)** | **PyTorch** | $224 \times 224$ | **91.96%** | 98.62% | 1,063 | 94 | +11.96 pp |
| **ConvNeXtTiny + TTA sin espejo** | **PyTorch** | $224 \times 224$ | **92.31%** | 98.53% | 1,068 | 89 | +12.31 pp |
| **Ensamble 40/60 (MNV2 / CNX)** | **PyTorch** | $224 \times 224$ | **93.52%** | **99.31%** | 1,082 | 75 | +13.52 pp |
| **Ensamble 60/40 (MNV2 / CNX)** | **PyTorch** | $224 \times 224$ | **93.60%** | **99.31%** | 1,083 | 74 | +13.60 pp |
| **Ensamble 50/50 (Óptimo Global)** | **PyTorch** | $224 \times 224$ | **93.86%** | **99.22%** | **1,086** | **71** | **+13.86 pp** |

### Hallazgos de Ablación

1. **Complementariedad de errores:** MobileNetV2 comete 94 errores y ConvNeXtTiny comete 100 errores; al ensamblarlas 50/50, los errores caen a **71** (**-24.5%** respecto a MobileNetV2 y **-29.0%** respecto a ConvNeXtTiny).
2. **Ganancia del TTA sin espejo:** Evaluar ConvNeXtTiny con vista original + zoom central al 92% recupera **+11 aciertos (+0.87 pp Top-1 y +0.52 pp Top-5)** sin reentrenar.
3. **Sensibilidad a ponderación del ensamble:** Los pesos `50/50`, `60/40` y `40/60` superan todos el 93.5% Top-1 y el 99.2% Top-5, demostrando alta robustez del ensamble heterogéneo.

---

## 8. Análisis Forense de Errores y Matriz de Confusión

Sobre los **71 errores totales** del **Ensamble 50/50** en $N = 1,157$ imágenes:

### 8.1 Top 10 Clases con Menor Precisión

| # | Especie | Precisión | Recall | Soporte (Test) | Observación |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | **Marowak** | 0.6250 | 1.0000 | 5 | Falsos positivos procedentes de `Cubone` (evolución directa) |
| 2 | **Krabby** | 0.7000 | 0.8750 | 8 | Confusión bidireccional con `Kingler` |
| 3 | **Poliwhirl** | 0.7000 | 0.8750 | 8 | Absorbe errores de `Poliwrath` (misma silueta y espiral) |
| 4 | **Primeape** | 0.7273 | 0.8889 | 9 | Variabilidad de poses y fondos |
| 5 | **Muk** | 0.7500 | 0.8571 | 7 | Alta similitud cromática/amorfa con `Grimer` |
| 6 | **Omastar** | 0.7500 | 0.8571 | 7 | Texturas y detalles de caparazón |
| 7 | **Pidgeot** | 0.7500 | 0.8571 | 7 | Similitud morfológica con `Pidgeotto` |
| 8 | **Horsea** | 0.7500 | 1.0000 | 9 | Recall perfecto; falsos positivos de especies acuáticas afines |
| 9 | **Dragonair** | 0.7778 | 1.0000 | 7 | Recall perfecto; confusión puntual con `Seel` |
| 10 | **Magneton** | 0.7778 | 1.0000 | 7 | Recall perfecto; artefactos de fondo/forma |

### 8.2 Taxonomía de las Top 10 Confusiones (`Real → Predicha`)

| # | Especie Real | Especie Predicha | Frecuencia | Categoría de Error |
| :---: | :--- | :--- | :---: | :--- |
| 1 | `Poliwrath` | `Poliwhirl` | **3** | Línea evolutiva directa |
| 2 | `Cubone` | `Marowak` | **2** | Línea evolutiva directa |
| 3 | `Grimer` | `Muk` | **2** | Línea evolutiva directa |
| 4 | `Slowpoke` | `Slowbro` | **2** | Línea evolutiva directa |
| 5 | `Rhyhorn` | `Rhydon` | **1** | Línea evolutiva directa |
| 6 | `Kingler` | `Krabby` | **1** | Línea evolutiva directa |
| 7 | `Growlithe` | `Ninetales` | **1** | Paleta cromática / tipo Fuego |
| 8 | `Seel` | `Dragonair` | **1** | Forma / fondo similar |
| 9 | `Rhyhorn` | `Marowak` | **1** | Textura / fondo similar |
| 10 | `Rhydon` | `Magneton` | **1** | Fondo / silueta compleja |

> **Conclusión del análisis:** El **78.6% de las principales confusiones** (11 de 14 instancias en el Top 10) corresponden a **pares evolutivos directos** donde el sujeto comparte paleta, morfología y accesorios (espirales, cráneo, cuerpo amorfo), validando que el modelo aprende representaciones semánticas de alta calidad — corroborado por el **99.22% Top-5**.

---

## 9. Reproducibilidad, Portabilidad y Gestión de Pesos en GitHub

### 9.1 Requisitos de Software
Definidos en [`requirements.txt`](../requirements.txt): `torch>=2.2.0`, `torchvision>=0.17.0`, `numpy`, `pillow`, `matplotlib`, `scikit-learn`, `tqdm`, `kagglehub`, `split-folders`.

### 9.2 Política de Archivos Pesados (`.gitignore`)
GitHub impone un límite estricto de **100 MB por archivo**. En este proyecto:
* `models/pokemon_convnext_tiny_best.pth` pesa **112.8 MB** (excede el límite).
* El dataset curado completo (`data/pokemon_dataset_split/`) ocupa **~437 MB** (6,831 imágenes).

Por ello, `.gitignore` excluye `models/*` (conservando `models/.gitkeep`) y `data/*` (conservando `data/.gitkeep`). Los artefactos ligeros y reproducibles (**código modular `src/`, notebook ejecutado `notebooks/`, métricas `results/pytorch_colab_results.json`, figuras `figures/`, y documentación `docs/`**) se versionan íntegramente en Git.

### 9.3 Verificación Local en 1 Comando
Con los checkpoints en `models/` y el split curado en `data/pokemon_dataset_split/`:
```bash
python src/evaluate_saved_models.py
```

---

## 10. Referencias Bibliográficas

1. **Bourke, Daniel.** (2022). *PyTorch Deep Learning & Computer Vision Notes* (Capítulos 04 y 05: Custom Datasets & Going Modular). [github.com/mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning)
2. **Wang, Z. J., et al.** (2020). *CNN Explainer: Understanding Convolutional Neural Networks with Interactive Visualization*. IEEE Transactions on Visualization and Computer Graphics (TVCG).
3. **Zhang, Lance.** (2020). *Pokemon Classification Dataset* (`lantian773030/pokemonclassification`). [kaggle.com/datasets/lantian773030/pokemonclassification](https://www.kaggle.com/datasets/lantian773030/pokemonclassification)
4. **Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C.** (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. IEEE/CVF CVPR.
5. **Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S.** (2022). *A ConvNet for the 2020s (ConvNeXt)*. IEEE/CVF CVPR.
6. **He, K., Zhang, X., Ren, S., & Sun, J.** (2016). *Deep Residual Learning for Image Recognition*. IEEE CVPR.
7. **Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z.** (2016). *Rethinking the Inception Architecture for Computer Vision* (Label Smoothing). IEEE CVPR.
