"""
Contains PyTorch model architectures for Pokemon image classification:
- TinyVGG (Base Architecture from CNN Explainer / MRDBourke)
- TinyVGGRegularized (Enhanced with BatchNorm2d, Dropout and GAP)
- CustomResNetPokemon (Deep Residual Network designed for 128x128)
- create_efficientnet_b0 (Transfer Learning with ImageNet pretrained weights)
- create_mobilenet_v2 (Colab-parity Transfer Learning + 2-Phase Fine-Tuning, 91.96% Top-1)
- create_convnext_tiny (Colab-parity Transfer Learning + 2-Phase Fine-Tuning, 91.44% / 92.31% TTA)
- PokemonWeightedEnsemble (Heterogeneous 50/50 or 60/40 Softmax Ensemble, 93.86% Top-1)
"""

import torch
from torch import nn
import torchvision


class TinyVGG(nn.Module):
    """Creates the base TinyVGG architecture.
    Replicates the architecture from CNN Explainer and MRDBourke PyTorch course.
    """
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int) -> None:
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(
                in_channels=input_shape,
                out_channels=hidden_units,
                kernel_size=3,
                stride=1,
                padding=0
            ),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=hidden_units,
                out_channels=hidden_units,
                kernel_size=3,
                stride=1,
                padding=0
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            # Shape calculation: 64x64 -> conv1: 62 -> conv2: 60 -> pool: 30
            # -> conv3: 28 -> conv4: 26 -> pool: 13 -> 13*13*hidden_units
            nn.Linear(
                in_features=hidden_units * 13 * 13,
                out_features=output_shape
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.conv_block_2(self.conv_block_1(x)))


class TinyVGGRegularized(nn.Module):
    """Enhanced TinyVGG with Batch Normalization, Dropout and Global Average Pooling.
    Reduces the massive parameter bottleneck in the fully connected layer.
    """
    def __init__(
        self,
        input_shape: int = 3,
        hidden_units: int = 64,
        output_shape: int = 150,
        dropout_rate: float = 0.3
    ) -> None:
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(input_shape, hidden_units, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_units),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_units),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_units * 2),
            nn.ReLU(),
            nn.Conv2d(hidden_units * 2, hidden_units * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_units * 2),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.conv_block_3 = nn.Sequential(
            nn.Conv2d(hidden_units * 2, hidden_units * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_units * 4),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features=hidden_units * 4, out_features=hidden_units * 2),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features=hidden_units * 2, out_features=output_shape)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_block_1(x)
        x = self.conv_block_2(x)
        x = self.conv_block_3(x)
        return self.classifier(x)


class ResidualBlock(nn.Module):
    """Bloque Residual para mitigar el problema de desvanecimiento de gradiente."""
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out


class CustomResNetPokemon(nn.Module):
    """Red Convolucional Residual diseñada específicamente para Pokémon a 128x128."""
    def __init__(self, num_classes: int = 150):
        super().__init__()
        self.in_channels = 32
        self.init_conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        self.layer1 = self._make_layer(32, 2, stride=1)
        self.layer2 = self._make_layer(64, 2, stride=2)
        self.layer3 = self._make_layer(128, 2, stride=2)
        self.layer4 = self._make_layer(256, 2, stride=2)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=0.4),
            nn.Linear(256, num_classes)
        )

    def _make_layer(self, out_channels: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(ResidualBlock(self.in_channels, out_channels, s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.init_conv(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        return self.classifier(out)


def create_efficientnet_b0(
    output_shape: int = 150,
    freeze_features: bool = True,
    dropout_rate: float = 0.2,
    pretrained: bool = True
) -> nn.Module:
    """Instancia EfficientNet-B0 con pesos preentrenados de ImageNet-1k y cabeza adaptada."""
    weights = torchvision.models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = torchvision.models.efficientnet_b0(weights=weights)

    if freeze_features:
        for param in model.features.parameters():
            param.requires_grad = False

    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_rate, inplace=True),
        nn.Linear(in_features=1280, out_features=output_shape, bias=True)
    )
    return model


def unfreeze_efficientnet_layers(model: nn.Module, num_blocks_to_unfreeze: int = 2) -> None:
    """Descongela progresivamente los últimos bloques MBConv para Fine-Tuning."""
    total_blocks = len(model.features)
    unfreeze_from = max(0, total_blocks - num_blocks_to_unfreeze)
    for i in range(unfreeze_from, total_blocks):
        for param in model.features[i].parameters():
            param.requires_grad = True
    print(f"[INFO] Capas de EfficientNet-B0 descongeladas desde bloque {unfreeze_from} hasta {total_blocks-1}.")


# -----------------------------------------------------------------------------
# ARQUITECTURAS FINALES DEL REPORTE (PARIDAD EXACTA CON EJECUCIÓN EN COLAB)
# -----------------------------------------------------------------------------
def create_mobilenet_v2(
    output_shape: int = 150,
    freeze_features: bool = True,
    pretrained: bool = True
) -> nn.Module:
    """Construye MobileNetV2 (224x224) con la cabeza regularizada del reporte:
    GAP -> Dropout(0.35) -> Linear(1280, 256) -> ReLU -> BatchNorm1d -> Dropout(0.25) -> Linear(256, C)
    (Equivalente en PyTorch al modelo que obtuvo 89.97% en test curado).
    """
    weights = torchvision.models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = torchvision.models.mobilenet_v2(weights=weights)

    if freeze_features:
        for param in model.features.parameters():
            param.requires_grad = False

    model.classifier = nn.Sequential(
        nn.Dropout(p=0.35),
        nn.Linear(in_features=1280, out_features=256),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(256),
        nn.Dropout(p=0.25),
        nn.Linear(in_features=256, out_features=output_shape)
    )
    return model


def unfreeze_mobilenet_v2_layers(
    model: nn.Module,
    num_blocks_to_unfreeze: int = 8,
    freeze_batchnorm: bool = True
) -> None:
    """Descongela los bloques finales del backbone de MobileNetV2 para Fase 2 (Fine-Tuning),
    manteniendo opcionalmente las capas BatchNorm2d del backbone congeladas (estabilidad en lotes pequeños).
    En torchvision MobileNetV2, features tiene 19 bloques (0..18); los últimos 8 bloques
    equivalen a ~80 sub-capas convolucionales/BN en Keras.
    """
    total_blocks = len(model.features)
    unfreeze_from = max(0, total_blocks - num_blocks_to_unfreeze)

    for i, block in enumerate(model.features):
        trainable = i >= unfreeze_from
        for param in block.parameters():
            param.requires_grad = trainable

    if freeze_batchnorm:
        for module in model.features.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False

    print(
        f"[INFO] MobileNetV2 Fase 2: descongelados bloques {unfreeze_from}..{total_blocks-1} "
        f"(BatchNorm2d backbone congeladas: {freeze_batchnorm})."
    )


def create_convnext_tiny(
    output_shape: int = 150,
    freeze_features: bool = True,
    pretrained: bool = True
) -> nn.Module:
    """Construye ConvNeXtTiny (224x224) con la cabeza GELU + LayerNorm del reporte:
    GAP -> Flatten -> Dropout(0.40) -> Linear(768, 384) -> GELU -> LayerNorm -> Dropout(0.30) -> Linear(384, C)
    (Equivalente en PyTorch al modelo que obtuvo 88.76% en test curado).
    """
    weights = torchvision.models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
    model = torchvision.models.convnext_tiny(weights=weights)

    if freeze_features:
        for param in model.features.parameters():
            param.requires_grad = False

    model.classifier = nn.Sequential(
        nn.Flatten(start_dim=1),
        nn.Dropout(p=0.40),
        nn.Linear(in_features=768, out_features=384),
        nn.GELU(),
        nn.LayerNorm(384),
        nn.Dropout(p=0.30),
        nn.Linear(in_features=384, out_features=output_shape)
    )
    return model


def unfreeze_convnext_tiny_layers(
    model: nn.Module,
    num_stages_to_unfreeze: int = 2
) -> None:
    """Descongela las últimas etapas de ConvNeXtTiny para Fase 2 (Fine-Tuning) o Ajuste V2.
    En torchvision ConvNeXtTiny, features tiene 8 secciones (0..7); descongelar las últimas 2
    secciones (downsample + último bloque de 3 capas ConvNeXt) equivale a ~35 capas en Keras,
    mientras que 1 sección equivale al ajuste conservador V2 (~20 capas).
    """
    total_stages = len(model.features)
    unfreeze_from = max(0, total_stages - num_stages_to_unfreeze)

    for i, stage in enumerate(model.features):
        trainable = i >= unfreeze_from
        for param in stage.parameters():
            param.requires_grad = trainable

    print(
        f"[INFO] ConvNeXtTiny Fase 2: descongeladas secciones {unfreeze_from}..{total_stages-1} "
        f"de {total_stages}."
    )


class PokemonWeightedEnsemble(nn.Module):
    """Ensamble heterogéneo ponderado sobre probabilidades Softmax de MobileNetV2 y ConvNeXtTiny.
    Configuración óptima global en PyTorch: weight_mnv2=0.50, weight_convnext=0.50 (93.86% Top-1 / 99.22% Top-5).
    Configuración alternativa 60/40:        weight_mnv2=0.60, weight_convnext=0.40 (93.60% Top-1 / 99.31% Top-5).
    """
    def __init__(
        self,
        mobilenet_model: nn.Module,
        convnext_model: nn.Module,
        weight_mnv2: float = 0.50,
        weight_convnext: float = 0.50
    ) -> None:
        super().__init__()
        if abs((weight_mnv2 + weight_convnext) - 1.0) > 1e-6:
            raise ValueError("Los pesos del ensamble deben sumar 1.0.")
        self.mobilenet_model = mobilenet_model
        self.convnext_model = convnext_model
        self.weight_mnv2 = weight_mnv2
        self.weight_convnext = weight_convnext

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Retorna la distribución de probabilidad Softmax ponderada del ensamble."""
        probs_mnv2 = torch.softmax(self.mobilenet_model(x), dim=1)
        probs_cnx = torch.softmax(self.convnext_model(x), dim=1)
        return self.weight_mnv2 * probs_mnv2 + self.weight_convnext * probs_cnx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Retorna log-probabilidades del ensamble para compatibilidad con métricas Top-k / NLLLoss."""
        probs = self.predict_proba(x)
        return torch.log(probs.clamp(min=1e-12))
