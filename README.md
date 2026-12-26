<p align="center">
  <img src="assets/banner.png" alt="RACM — Clasificación Pokémon: CNN & Transfer Learning en PyTorch" width="100%" />
</p>

# Clasificación de Pokémon (Gen 1) con CNN en PyTorch

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1%2Bcu130-EE4C2C?logo=pytorch&logoColor=white)
![Test Top-1](https://img.shields.io/badge/Test%20Top--1-93.86%25-16A34A)
![Test Top-5](https://img.shields.io/badge/Test%20Top--5-99.22%25-2563EB)
![Dataset](https://img.shields.io/badge/Clases-150%20Especies%20(Zero--Leakage)-7C3AED)
![License](https://img.shields.io/badge/License-MIT-slate)

**Universidad de Guadalajara · Centro Universitario de Guadalajara (CUGDL)**  
**Licenciatura en Inteligencia Artificial y Ciencia de los Datos · 5to Semestre**  
**Materia:** Deep Learning para Visión de Computadoras · **Profesor:** Mtro. Iván Toledano  
**Autor:** Roberto Alejandro Chagra Martínez (Código: `208447128`)

---

## Descripción General

Proyecto modular en **PyTorch** (*Going Modular* — Daniel Bourke / MRDBourke) para la clasificación multiclase de **150 especies de Pokémon de Primera Generación**. Partiendo del diagnóstico del sobreajuste severo y cuello de botella de `TinyVGG` (~21.80% de referencia a 64×64), se construyó un pipeline reproducible con:

* **Auditoría y curación *Zero-Leakage*:** Partición estrictamente disjunta **70/15/15 (`seed=42`)** con **4,716 train / 958 val / 1,157 test**, verificación de integridad PIL, auditoría perceptual (`dhash <= 4`) y corrección manual de **10 etiquetas erróneas** de origen.
* **Data Augmentation asimétrico (`224×224`):** Rotación ±18°, traslación ±10%, escala 0.88–1.12, brillo ±12%, volteo horizontal (`p=0.5`) y normalización ImageNet únicamente en entrenamiento; validación y prueba estrictamente deterministas.
* **Transfer Learning + Fine-Tuning en 2 Fases con AMP (`FP16`):** Entrenamiento real en **Google Colab (GPU Tesla T4)** de **MobileNetV2** (con `BatchNorm2d` del backbone congelada) y **ConvNeXtTiny** (cabeza `GELU + LayerNorm`), ambos con `label_smoothing=0.05`, `ReduceLROnPlateau` y `EarlyStopping`.
* **Ensamble heterogéneo Softmax 50/50 + TTA sin espejo:** Alcanza **93.86% Top-1** (**1,086 / 1,157 aciertos**, solo 71 errores) y **99.22% Top-5**, superando en **+13.86 puntos porcentuales** la meta del 80%.

---

## Resultados Reales en Test Curado ($N = 1,157$ · 150 Clases)

Evaluados con `PyTorch 2.14.1+cu130` y `Torchvision 0.29.1+cu130` sobre el split de prueba independiente:

| Modelo / Configuración | Framework | Resolución | **Test Top-1** | **Test Top-5** | Aciertos (/ 1,157) | Errores |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TinyVGG Base (Ref.)** | PyTorch | 64 × 64 | ~21.80% | ~48.20% | — | — |
| **Prototipo Keras 60/40 (Ref.)** | TF/Keras | 224 × 224 | 92.65% | — | ~1,072 / 1,157 | ~85 |
| **ConvNeXtTiny (2 Fases)** | **PyTorch** | 224 × 224 | **91.44%** | 98.01% | 1,057 / 1,157 | 100 |
| **MobileNetV2 (2 Fases)** | **PyTorch** | 224 × 224 | **91.96%** | 98.62% | 1,063 / 1,157 | 94 |
| **ConvNeXtTiny + TTA sin espejo** | **PyTorch** | 224 × 224 | **92.31%** | 98.53% | 1,068 / 1,157 | 89 |
| **Ensamble 40/60 (MNV2 / CNX)** | **PyTorch** | 224 × 224 | **93.52%** | **99.31%** | 1,082 / 1,157 | 75 |
| **Ensamble 60/40 (MNV2 / CNX)** | **PyTorch** | 224 × 224 | **93.60%** | **99.31%** | 1,083 / 1,157 | 74 |
| **Ensamble 50/50 (Óptimo Global)** | **PyTorch** | 224 × 224 | **93.86%** | **99.22%** | **1,086 / 1,157** | **71** |

<p align="center">
  <img src="figures/fig4_comparativa_experimentos.png" alt="Comparativa de rendimiento real en PyTorch" width="90%">
</p>

<details>
<summary><strong>Ver Curvas Reales de Entrenamiento y Diagrama de Arquitecturas</strong></summary>

<p align="center">
  <img src="figures/fig1_arquitectura_tinyvgg_vs_optimizada.png" alt="Arquitectura TinyVGG vs Ensamble PyTorch 50/50" width="95%">
</p>
<p align="center">
  <img src="figures/fig2_curvas_entrenamiento_comparativa.png" alt="Curvas reales de entrenamiento en PyTorch" width="95%">
</p>

</details>

---

## Arquitectura General del Pipeline

```mermaid
flowchart LR
    A["KaggleHub<br/>150 especies"] --> B["Split 70/15/15<br/>Zero-Leakage + Curación"]
    B --> C["Data Augmentation<br/>Asimétrico 224x224"]
    C --> D["MobileNetV2 (2 Fases)<br/>91.96% Top-1"]
    C --> E["ConvNeXtTiny (2 Fases)<br/>91.44% | TTA 92.31%"]
    D --> F["Ensamble Softmax 50/50<br/>93.86% Top-1 | 99.22% Top-5"]
    E --> F
```

Para ver los **7 diagramas detallados** (flujo completo, máquina de estados de 2 fases, inferencia TTA, secuencia entre módulos y diagrama de clases), consulta [`docs/DIAGRAMAS.md`](docs/DIAGRAMAS.md).

---

## Estructura del Repositorio

```text
CNN_Pokemon/
├── README.md                                  # Guía principal del repositorio
├── LICENSE                                    # Licencia MIT
├── requirements.txt                           # Dependencias Python/PyTorch
├── .gitignore                                 # Excluye datasets, checkpoints >100 MB y cachés
├── .gitattributes                             # Normalización LF y archivos binarios
├── src/                                       # Código fuente modular PyTorch (Going Modular)
│   ├── __init__.py
│   ├── data_setup.py                          # Transformaciones y DataLoaders 70/15/15
│   ├── model_builder.py                       # TinyVGG, ResNet, EfficientNet, MobileNetV2, ConvNeXtTiny, Ensemble
│   ├── engine.py                              # Entrenamiento 2 fases con AMP, EarlyStopping, BN fija, TTA y Ensamble
│   ├── train_experiments.py                   # CLI principal para entrenar/evaluar los 9 modelos
│   ├── evaluate_saved_models.py               # Verificación reproducible en 1 comando con checkpoints .pth
│   ├── train.py                               # Script base MRDBourke (TinyVGG 64x64)
│   ├── get_data.py                            # Script histórico de referencia (documentado en auditoría)
│   └── utils.py                               # Guardado de checkpoints PyTorch
├── notebooks/
│   └── CNN_Pokemon_PyTorch_Colab.ipynb        # Notebook ejecutado en Google Colab (GPU T4)
├── scripts/
│   ├── generate_report_visuals.py             # Genera las 5 figuras (.svg y .png @ 300 DPI) desde results/
│   └── build_styled_report.py                 # Compila el reporte estilizado de 9 páginas
├── docs/
│   ├── DOCUMENTO_TECNICO.md                   # Documento técnico completo (matemáticas, auditoría, hiperparámetros)
│   ├── DICCIONARIO_DE_FUNCIONES.md            # Referencia detallada de todas las clases y funciones
│   ├── DIAGRAMAS.md                           # 7 diagramas Mermaid + índice de figuras vectoriales
│   ├── REPORTE_CLASIFICACION_POKEMON_CNN.md   # Reporte académico en Markdown
│   └── REPORTE_CLASIFICACION_POKEMON_CNN.pdf  # Reporte oficial en PDF (9 páginas)
├── results/
│   ├── pytorch_colab_results.json             # Métricas completas e historial época por época
│   └── pytorch_curvas_reales.svg              # Curvas exportadas desde Colab
├── figures/                                   # Figuras de publicación (.svg y .png @ 300 DPI) + assets/
├── models/                                    # Checkpoints .pth locales (ignorados en Git; conserva .gitkeep)
└── data/                                      # Dataset curado local (ignorado en Git; conserva .gitkeep)
```

---

## Documentación del Proyecto

| Documento | Descripción |
| :--- | :--- |
| [**Documento Técnico**](docs/DOCUMENTO_TECNICO.md) | Arquitectura, formulación matemática, auditoría *Zero-Leakage*, curación de las 10 etiquetas, hiperparámetros, ablación y análisis forense de errores. |
| [**Diccionario de Funciones**](docs/DICCIONARIO_DE_FUNCIONES.md) | Catálogo completo de módulos, clases, firmas, tipos, parámetros y retornos en `src/` y `scripts/`. |
| [**Diagramas Mermaid**](docs/DIAGRAMAS.md) | Flujo end-to-end, comparativa CNN, máquina de estados de 2 fases, TTA/ensamble, secuencia de módulos, clases y gráfica de barras. |
| [**Reporte Académico (MD)**](docs/REPORTE_CLASIFICACION_POKEMON_CNN.md) | Versión Markdown del reporte oficial entregado para evaluación. |
| [**Reporte Oficial (PDF)**](docs/REPORTE_CLASIFICACION_POKEMON_CNN.pdf) | Documento final maquetado de 9 páginas con figuras vectoriales embebidas. |

---

## Instalación y Reproducción Rápida

### 1. Clonar e instalar dependencias

```bash
git clone <URL_DE_TU_REPOSITORIO>
cd CNN_Pokemon
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Opción A — Reproducción completa en Google Colab (GPU T4)

1. Abre [`notebooks/CNN_Pokemon_PyTorch_Colab.ipynb`](notebooks/CNN_Pokemon_PyTorch_Colab.ipynb) en **Google Colab**.
2. Selecciona **Entorno de ejecución → Cambiar tipo de entorno → GPU T4** y haz clic en **Ejecutar todo**.
3. El notebook descarga automáticamente `lantian773030/pokemonclassification` desde KaggleHub, crea el split `70/15/15` (`seed=42`), aplica la curación de 10 etiquetas, entrena ambas arquitecturas en 2 fases con AMP y guarda `results/pytorch_colab_results.json` y los checkpoints `.pth`.

### 3. Opción B — Entrenamiento o evaluación modular vía CLI (`src/`)

```bash
# Verificar modelos entrenados sobre data/pokemon_dataset_split/test en 1 comando
python src/evaluate_saved_models.py

# Entrenar o evaluar el ensamble óptimo 50/50 desde CLI
python src/train_experiments.py --model ensemble_50_50

# Entrenar modelos individuales o líneas base
python src/train_experiments.py --model mobilenet_v2
python src/train_experiments.py --model convnext_tiny
python src/train_experiments.py --model tinyvgg --epochs 20
```

### 4. Opción C — Regenerar figuras de publicación

```bash
python scripts/generate_report_visuals.py
```

### 5. Opción D — Interfaz Web Interactiva en Streamlit

Con los checkpoints en `models/` (`pokemon_mobilenet_v2_best.pth` y `pokemon_convnext_tiny_best.pth`):

```bash
streamlit run app.py
```

Permite subir imágenes (`PNG`, `JPG`, `JPEG`, `WEBP`), alternar entre **Ensamble 50/50**, **Ensamble 60/40**, **MobileNetV2** y **ConvNeXtTiny** (con soporte opcional para **TTA sin espejo**), y visualizar las predicciones **Top-K** con barras de confianza y voto individual por arquitectura.

### 6. Opción E — Ejecutar como cuaderno reactivo en Marimo

```bash
pip install marimo
marimo convert notebooks/CNN_Pokemon_PyTorch_Colab.ipynb -o CNN_Pokemon_PyTorch.py
marimo edit CNN_Pokemon_PyTorch.py
```

> **Nota sobre pesos `.pth` y dataset en GitHub:** Debido al límite de **100 MB por archivo** de GitHub, el dataset (`data/pokemon_dataset_split/`, ~437 MB) y el checkpoint `models/pokemon_convnext_tiny_best.pth` (112.8 MB) están excluidos mediante `.gitignore`. Puedes regenerarlos ejecutando el notebook en Colab o alojar los `.pth` en **GitHub Releases**.

---

## Licencia

Distribuido bajo licencia **MIT**. Consulta el archivo [`LICENSE`](LICENSE) para más detalles.
