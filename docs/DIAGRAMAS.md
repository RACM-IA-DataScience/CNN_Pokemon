# Diagramas de Arquitectura y Flujo — CNN Pokémon (PyTorch)

Colección de diagramas técnicos en **Mermaid** renderizados de forma nativa por GitHub, complementados con las figuras vectoriales exportadas desde los resultados reales en [`figures/`](../figures/).

---

## 1. Pipeline End-to-End (Datos → Entrenamiento → Evaluación)

```mermaid
flowchart TD
    A["KaggleHub<br/>lantian773030/pokemonclassification"] --> B["Partición Zero-Leakage 70/15/15<br/>splitfolders (seed=42)"]
    B --> C["Curación Manual (10 etiquetas)<br/>+ Verificación PIL.Image.verify()"]

    C --> D1["Train: 4,716 imgs (150 clases)<br/>147 lotes · drop_last=True"]
    C --> D2["Val: 958 imgs (150 clases)<br/>30 lotes · shuffle=False"]
    C --> D3["Test: 1,157 imgs (150 clases)<br/>37 lotes · shuffle=False"]

    D1 --> T1["Augmentation Asimétrico 224x224<br/>Rot ±18° · Affine · Brightness ±12% · H-Flip · ImageNet Norm"]
    D2 --> T2["Transform Determinista 224x224<br/>Resize + ToTensor + ImageNet Norm"]
    D3 --> T2

    T1 --> M1["Rama A: MobileNetV2<br/>2 Fases · AMP FP16 · BN fija"]
    T1 --> M2["Rama B: ConvNeXtTiny<br/>2 Fases · AMP FP16 · GELU + LN"]
    T2 --> M1
    T2 --> M2

    M1 --> C1["models/pokemon_mobilenet_v2_best.pth<br/>10.6 MB · Test Top-1: 91.96%"]
    M2 --> C2["models/pokemon_convnext_tiny_best.pth<br/>112.8 MB · Test Top-1: 91.44%"]

    C1 --> E["Ensamble Softmax 50/50<br/>PokemonWeightedEnsemble<br/>Test Top-1: 93.86% | Top-5: 99.22%"]
    C2 --> E
    C2 --> TTA["TTA sin espejo (Zoom 92%)<br/>Test Top-1: 92.31% | Top-5: 98.53%"]

    E --> R["results/pytorch_colab_results.json<br/>+ Figuras vectoriales SVG/PNG<br/>+ Reporte PDF"]
```

---

## 2. Comparativa Arquitectónica: TinyVGG Base vs. Ensamble Optimizado

```mermaid
flowchart LR
    subgraph BASE["Arquitectura Base: TinyVGG (64x64)"]
        direction TB
        B_IN["Entrada RGB<br/>3 x 64 x 64"] --> B_C1["ConvBlock 1<br/>2x Conv(64, k=3) + ReLU + MaxPool<br/>64 x 30 x 30"]
        B_C1 --> B_C2["ConvBlock 2<br/>2x Conv(64, k=3) + ReLU + MaxPool<br/>64 x 13 x 13"]
        B_C2 --> B_FL["Flatten<br/>10,816 features"]
        B_FL --> B_FC["Linear(10816 -> 150)<br/>1,622,550 params (~93.6%)"]
        B_FC --> B_OUT["Salida 150 clases<br/>Ref. Top-1 ~21.8%"]
    end

    subgraph OPT["Sistema Optimizado PyTorch (224x224)"]
        direction TB
        O_IN["Entrada RGB Normalizada<br/>3 x 224 x 224"] --> O_A["MobileNetV2 Backbone<br/>19 bloques (Bloques 11..18 F2)<br/>BN2d congelada"]
        O_IN --> O_B["ConvNeXtTiny Backbone<br/>8 secciones (Secciones 6..7 F2)<br/>Kernels 7x7 + LayerNorm"]

        O_A --> H_A["GAP(1280) -> Drop(0.35)<br/>Linear(256) -> ReLU -> BN1d<br/>Drop(0.25) -> Linear(150)"]
        O_B --> H_B["GAP(768) -> Flatten -> Drop(0.40)<br/>Linear(384) -> GELU -> LN<br/>Drop(0.30) -> Linear(150)"]

        H_A --> P_A["Softmax P_MNV2<br/>peso = 0.50"]
        H_B --> P_B["Softmax P_CNX<br/>peso = 0.50"]

        P_A --> SUM["P_ens = 0.50 P_MNV2 + 0.50 P_CNX<br/>Test Top-1: 93.86% | Top-5: 99.22%"]
        P_B --> SUM
    end
```

---

## 3. Máquina de Estados del Entrenamiento en Dos Fases

```mermaid
stateDiagram-v2
    [*] --> Init: Cargar pesos ImageNet-1K\nCongelar model.features

    state "Fase 1: Calentamiento de Cabeza" as F1 {
        [*] --> TrainHead: Adam + CrossEntropyLoss()\nMNV2 lr=1e-3 | CNX lr=5e-4
        TrainHead --> ValF1: Evaluar val_loader (AMP)
        ValF1 --> SaveBestF1: val_acc mejora -> Guardar .pth
        ValF1 --> DecayLR1: ReduceLROnPlateau(val_loss)
        SaveBestF1 --> TrainHead: Siguiente época
        DecayLR1 --> TrainHead: Siguiente época
    }

    Init --> F1
    F1 --> Unfreeze: EarlyStopping (p=5) o fin de épocas\nRestaurar mejor state_dict F1

    state "Transición a Fine-Tuning" as Unfreeze {
        [*] --> Unlock: MNV2: unfreeze bloques 11..18 (BN2d fija)\nCNX: unfreeze secciones 6..7
    }

    state "Fase 2: Ajuste Fino Regularizado" as F2 {
        [*] --> TrainFT: Adam + CrossEntropyLoss(label_smoothing=0.05)\nMNV2 lr=8e-5 | CNX lr=3e-5
        TrainFT --> ValF2: Evaluar val_loader (AMP)
        ValF2 --> SaveBestF2: val_acc mejora -> Sobrescribir .pth
        ValF2 --> DecayLR2: ReduceLROnPlateau(val_acc)
        SaveBestF2 --> TrainFT: Siguiente época
        DecayLR2 --> TrainFT: Siguiente época
    }

    Unfreeze --> F2
    F2 --> FinalEval: EarlyStopping (p=6) o fin de épocas\nCargar mejor checkpoint .pth
    FinalEval --> [*]: Inferencia ciega en test_loader (N=1,157)
```

---

## 4. Flujo de Inferencia: Ensamble 50/50 y TTA sin Espejo

```mermaid
flowchart LR
    X["Lote de Prueba X<br/>[B, 3, 224, 224]"] --> M1["MobileNetV2 (eval)"]
    X --> M2["ConvNeXtTiny (eval)"]
    X --> CROP["CenterCrop 92%<br/>[B, 3, 206, 206]"]

    CROP --> BI["Interpolación Bilineal<br/>[B, 3, 224, 224]"]
    BI --> M2B["ConvNeXtTiny (eval)"]

    M1 --> SM1["Softmax -> P_mnv2<br/>[B, 150]"]
    M2 --> SM2["Softmax -> P_cnx<br/>[B, 150]"]
    M2B --> SM2B["Softmax -> P_cnx_zoom<br/>[B, 150]"]

    SM2 --> AVG_TTA["0.5 * (P_cnx + P_cnx_zoom)<br/>TTA sin espejo: 92.31%"]
    SM2B --> AVG_TTA

    SM1 --> ENS["0.50 * P_mnv2 + 0.50 * P_cnx<br/>Ensamble 50/50: 93.86%"]
    SM2 --> ENS

    ENS --> OUT["argmax -> Predicción Top-1<br/>topk(5) -> Predicción Top-5 (99.22%)"]
```

---

## 5. Diagrama de Secuencia entre Módulos (`src/`)

```mermaid
sequenceDiagram
    actor User as Usuario / CLI
    participant Main as train_experiments.py
    participant Data as data_setup.py
    participant Builder as model_builder.py
    participant Engine as engine.py
    participant Disk as models/*.pth

    User->>Main: python src/train_experiments.py --model ensemble_50_50
    Main->>Data: get_augmented_transforms(img_size=224)
    Data-->>Main: (train_tfm, eval_tfm)
    Main->>Data: create_train_val_test_dataloaders(...)
    Data-->>Main: (train_loader, val_loader, test_loader, class_names)

    alt Checkpoints no existen localmente
        Main->>Builder: create_mobilenet_v2(150, freeze_features=True)
        Builder-->>Main: model_mnv2
        Main->>Engine: train(model_mnv2, ..., epochs=18) [Fase 1]
        Engine->>Disk: Guardar mejor checkpoint F1
        Main->>Builder: unfreeze_mobilenet_v2_layers(model_mnv2, 8, freeze_batchnorm=True)
        Main->>Engine: train(model_mnv2, ..., epochs=30, freeze_backbone_bn=True) [Fase 2]
        Engine->>Disk: Guardar mejor checkpoint F2
    else Checkpoints disponibles en models/
        Main->>Builder: create_mobilenet_v2(150, pretrained=False)
        Main->>Disk: torch.load(pokemon_mobilenet_v2_best.pth)
        Main->>Builder: create_convnext_tiny(150, pretrained=False)
        Main->>Disk: torch.load(pokemon_convnext_tiny_best.pth)
    end

    Main->>Engine: evaluate_ensemble(model_mnv2, model_cnx, test_loader, 0.50, 0.50)
    Engine-->>Main: {mobilenet_v2_acc, convnext_tiny_acc, ensemble_top1_acc, ensemble_top5_acc}
    Main-->>User: Reporte final en consola (93.86% Top-1 / 99.22% Top-5)
```

---

## 6. Diagrama de Clases (`src/model_builder.py`)

```mermaid
classDiagram
    class Module {
        <<torch.nn.Module>>
        +forward(x: Tensor) Tensor
        +to(device)
        +train()
        +eval()
    }

    class TinyVGG {
        +conv_block_1: Sequential
        +conv_block_2: Sequential
        +classifier: Sequential
        +__init__(input_shape, hidden_units, output_shape)
        +forward(x: Tensor) Tensor
    }

    class TinyVGGRegularized {
        +conv_block_1: Sequential
        +conv_block_2: Sequential
        +conv_block_3: Sequential
        +classifier: Sequential
        +__init__(input_shape, hidden_units, output_shape, dropout_rate)
        +forward(x: Tensor) Tensor
    }

    class ResidualBlock {
        +conv1: Conv2d
        +bn1: BatchNorm2d
        +conv2: Conv2d
        +bn2: BatchNorm2d
        +shortcut: Sequential
        +__init__(in_channels, out_channels, stride)
        +forward(x: Tensor) Tensor
    }

    class CustomResNetPokemon {
        +in_channels: int
        +init_conv: Sequential
        +layer1..layer4: Sequential
        +classifier: Sequential
        +__init__(num_classes)
        -_make_layer(out_channels, num_blocks, stride) Sequential
        +forward(x: Tensor) Tensor
    }

    class PokemonWeightedEnsemble {
        +mobilenet_model: Module
        +convnext_model: Module
        +weight_mnv2: float
        +weight_convnext: float
        +__init__(mobilenet_model, convnext_model, weight_mnv2, weight_convnext)
        +predict_proba(x: Tensor) Tensor
        +forward(x: Tensor) Tensor
    }

    Module <|-- TinyVGG
    Module <|-- TinyVGGRegularized
    Module <|-- ResidualBlock
    Module <|-- CustomResNetPokemon
    Module <|-- PokemonWeightedEnsemble
    CustomResNetPokemon *-- ResidualBlock : compone 8 bloques
    PokemonWeightedEnsemble o-- Module : combina MobileNetV2 + ConvNeXtTiny
```

---

## 7. Comparativa de Precisión Test Top-1 (%)

```mermaid
xychart-beta
    title "Precisión Test Top-1 (%) en Dataset Curado (N = 1,157 · 150 Clases)"
    x-axis ["TinyVGG Ref", "ConvNeXtTiny", "MobileNetV2", "CNX + TTA", "Keras 60/40", "Ens 40/60", "Ens 60/40", "Ens 50/50"]
    y-axis "Test Top-1 (%)" 0 --> 100
    bar [21.80, 91.44, 91.96, 92.31, 92.65, 93.52, 93.60, 93.86]
```

---

## 8. Figuras de Publicación Generadas desde Resultados Reales

Las siguientes figuras se generan automáticamente desde [`results/pytorch_colab_results.json`](../results/pytorch_colab_results.json) mediante [`scripts/generate_report_visuals.py`](../scripts/generate_report_visuals.py):

| Figura | Archivo Vectorial (`.svg`) | Alta Resolución (`.png` 300 DPI) | Contenido |
| :---: | :--- | :--- | :--- |
| **Fig. 1** | [`fig1_arquitectura_tinyvgg_vs_optimizada.svg`](../figures/fig1_arquitectura_tinyvgg_vs_optimizada.svg) | [`fig1_arquitectura_tinyvgg_vs_optimizada.png`](../figures/fig1_arquitectura_tinyvgg_vs_optimizada.png) | Diagrama comparativo TinyVGG vs. Ensamble PyTorch 50/50 |
| **Fig. 2** | [`fig2_curvas_entrenamiento_comparativa.svg`](../figures/fig2_curvas_entrenamiento_comparativa.svg) | [`fig2_curvas_entrenamiento_comparativa.png`](../figures/fig2_curvas_entrenamiento_comparativa.png) | Curvas reales de pérdida y precisión (Fases 1 y 2) |
| **Fig. 3** | [`fig3_matriz_confusion_destacada.svg`](../figures/fig3_matriz_confusion_destacada.svg) | [`fig3_matriz_confusion_destacada.png`](../figures/fig3_matriz_confusion_destacada.png) | Top-10 clases con menor precisión y Top-10 confusiones reales |
| **Fig. 4** | [`fig4_comparativa_experimentos.svg`](../figures/fig4_comparativa_experimentos.svg) | [`fig4_comparativa_experimentos.png`](../figures/fig4_comparativa_experimentos.png) | Comparativa Top-1 / Top-5 entre todos los experimentos |
| **Fig. 5** | [`fig5_data_augmentation_pipeline.svg`](../figures/fig5_data_augmentation_pipeline.svg) | [`fig5_data_augmentation_pipeline.png`](../figures/fig5_data_augmentation_pipeline.png) | Pipeline de transformaciones y Data Augmentation asimétrico |
