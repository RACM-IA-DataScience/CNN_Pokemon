"""
Genera las 5 figuras vectoriales (.svg, .vsg y .png @ 300 DPI) del reporte
leyendo DIRECTAMENTE los datos reales época por época y métricas de test
de POKEMON/pytorch_colab_results.json (PyTorch 2.14.1+cu130, GPU Tesla T4).
"""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT_DIR = Path(__file__).resolve().parent.parent
FIGURES_DIR = ROOT_DIR / "figures"
RESULTS_PATH = ROOT_DIR / "results" / "pytorch_colab_results.json"

# Configuración de estilo global para publicación académica de alta legibilidad
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#334155'
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['grid.alpha'] = 0.32
plt.rcParams['grid.linestyle'] = '--'

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

with open(RESULTS_PATH, 'r', encoding='utf-8') as f:
    RESULTS = json.load(f)


def save_multiformat(fig, base_name):
    """Guarda la figura en .svg (vectorial) y .png (300 DPI) dentro de figures/."""
    svg_path = FIGURES_DIR / f'{base_name}.svg'
    png_path = FIGURES_DIR / f'{base_name}.png'

    fig.savefig(svg_path, format='svg', bbox_inches='tight', transparent=False, facecolor='white')
    fig.savefig(png_path, format='png', dpi=300, bbox_inches='tight', facecolor='white')
    print(f"[OK] Exportada {base_name} en .svg y .png")


# -------------------------------------------------------------------------
# FIGURA 1: DIAGRAMA DE ARQUITECTURAS (TINYVGG BASE VS ENSAMBLE PYTORCH 50/50)
# -------------------------------------------------------------------------
def plot_architectures():
    fig = plt.figure(figsize=(19, 10.4), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.48], wspace=0.08)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # ---- Panel Izquierdo: TinyVGG Base ----
    ax1.set_title(
        "Arquitectura Base: TinyVGG (MRDBourke / PyTorch)\n"
        "(Entrada: 3 × 64 × 64 | ~1.73M Parámetros | Ref. Test ~21.8%)",
        fontsize=13.5, fontweight='bold', color='#0f172a', pad=16
    )
    ax1.set_xlim(0, 10)
    ax1.set_ylim(-0.35, 14.6)
    ax1.axis('off')

    boxes_base = [
        ("Entrada de Imagen\n3 × 64 × 64 (RGB) — Baja Resolución", "#E0F2FE", "#0284C7", 12.8, 1.25),
        ("Bloque Convolucional 1\nConv2D(3→64, k=3, p=0) + ReLU\nConv2D(64→64, k=3, p=0) + ReLU\nMaxPool2D(2×2) → 64 × 30 × 30", "#BAE6FD", "#0284C7", 10.2, 2.0),
        ("Bloque Convolucional 2\nConv2D(64→64, k=3, p=0) + ReLU\nConv2D(64→64, k=3, p=0) + ReLU\nMaxPool2D(2×2) → 64 × 13 × 13", "#7DD3FC", "#0284C7", 7.3, 2.0),
        ("Aplanado (Flatten)\nVector 1D de 10,816 activaciones\n(64 × 13 × 13 = 10,816)", "#FED7AA", "#EA580C", 4.7, 1.35),
        ("Clasificador Lineal (Cuello de Botella)\nLinear(10,816 → 150 clases)\n1,622,550 parámetros (~93.6% de la red)", "#FDBA74", "#EA580C", 2.6, 1.45),
        ("Salida: 150 Logits / Softmax\nSobreajuste severo en ~31 imgs/clase", "#FCA5A5", "#DC2626", 0.75, 1.1)
    ]

    for text, fc, ec, y, h in boxes_base:
        rect = patches.FancyBboxPatch(
            (0.6, y - h / 2), 8.8, h,
            boxstyle="round,pad=0.28", ec=ec, fc=fc, lw=2.0
        )
        ax1.add_patch(rect)
        ax1.text(
            5.0, y, text, ha='center', va='center',
            fontsize=10.5, fontweight='bold' if ("Entrada" in text or "Salida" in text) else 'normal',
            color='#0f172a'
        )

    for i in range(len(boxes_base) - 1):
        y_top = boxes_base[i][3] - boxes_base[i][4] / 2 - 0.12
        y_bot = boxes_base[i + 1][3] + boxes_base[i + 1][4] / 2 + 0.12
        ax1.annotate('', xy=(5.0, y_bot), xytext=(5.0, y_top),
                     arrowprops=dict(arrowstyle="->", color="#1E293B", lw=2.5))

    # ---- Panel Derecho: Sistema Optimizado PyTorch (Ensamble 50/50) ----
    ax2.set_title(
        "Sistema Optimizado en PyTorch (GPU Tesla T4): Ensamble Heterogéneo 50/50\n"
        "(Entrada: 3 × 224 × 224 | 150 Clases Curadas | Test Top-1: 93.86% | Top-5: 99.22%)",
        fontsize=13.2, fontweight='bold', color='#0f172a', pad=16
    )
    ax2.set_xlim(0, 14)
    ax2.set_ylim(-0.35, 14.6)
    ax2.axis('off')

    rect_in = patches.FancyBboxPatch((1.5, 12.2), 11.0, 1.25, boxstyle="round,pad=0.25",
                                     ec="#16A34A", fc="#DCFCE7", lw=2.2)
    ax2.add_patch(rect_in)
    ax2.text(
        7.0, 12.82,
        "Entrada Curada y Aumentada (torchvision.transforms): 3 × 224 × 224 RGB\n"
        "Rot ±18° | Shift ±10% | Zoom 0.88–1.12 | Brillo ±12% | H-Flip | ImageNet Norm",
        ha='center', va='center', fontsize=10.2, fontweight='bold', color='#0f172a'
    )

    rama_mnv2 = [
        ("Rama A: MobileNetV2 (Torchvision)\nPesos ImageNet_V2 + AMP (FP16)\nFase 1: Cabeza 13 ép. (lr=1e-3)\nFase 2: Bloques 11..18 (27 ép., BN fija)", "#DBEAFE", "#2563EB", 9.8, 2.15),
        ("Cabeza MobileNetV2 (nn.Sequential)\nGAP(1280) → Dropout(0.35)\nLinear(1280→256) + ReLU + BatchNorm1d\nDropout(0.25) → Linear(256→150)", "#BFDBFE", "#1D4ED8", 6.65, 2.0),
        ("Probabilidades P_MNV2 (Peso 0.50)\nTest Top-1: 91.96% (1,063/1,157)\nTest Top-5: 98.62%", "#93C5FD", "#1E40AF", 4.15, 1.35),
    ]

    for text, fc, ec, y, h in rama_mnv2:
        rect = patches.FancyBboxPatch((0.35, y - h / 2), 6.1, h, boxstyle="round,pad=0.25",
                                      ec=ec, fc=fc, lw=2.0)
        ax2.add_patch(rect)
        ax2.text(3.4, y, text, ha='center', va='center', fontsize=9.6,
                 fontweight='bold' if "Probabilidades" in text else 'normal', color='#0f172a')

    rama_cnx = [
        ("Rama B: ConvNeXtTiny (Torchvision)\nPesos ImageNet_1K + AMP (FP16)\nFase 1: Cabeza 15 ép. (lr=5e-4)\nFase 2: Secciones 6..7 (30 ép., lr=3e-5)", "#EDE9FE", "#7C3AED", 9.8, 2.15),
        ("Cabeza ConvNeXtTiny (nn.Sequential)\nGAP(768) → Dropout(0.40)\nLinear(768→384) + GELU + LayerNorm\nDropout(0.30) → Linear(384→150)", "#DDD6FE", "#6D28D9", 6.65, 2.0),
        ("Probabilidades P_ConvNeXt (Peso 0.50)\nTest Top-1: 91.44% (TTA: 92.31%)\nTest Top-5: 98.01% (TTA: 98.53%)", "#C4B5FD", "#5B21B6", 4.15, 1.35),
    ]

    for text, fc, ec, y, h in rama_cnx:
        rect = patches.FancyBboxPatch((7.55, y - h / 2), 6.1, h, boxstyle="round,pad=0.25",
                                      ec=ec, fc=fc, lw=2.0)
        ax2.add_patch(rect)
        ax2.text(10.6, y, text, ha='center', va='center', fontsize=9.6,
                 fontweight='bold' if "Probabilidades" in text else 'normal', color='#0f172a')

    rect_ens = patches.FancyBboxPatch((0.55, 1.85), 12.9, 1.15, boxstyle="round,pad=0.25",
                                      ec="#059669", fc="#A7F3D0", lw=2.3)
    ax2.add_patch(rect_ens)
    ax2.text(
        7.0, 2.42,
        "Fusión Heterogénea Softmax (PokemonWeightedEnsemble): P_ens = 0.50 · P_MNV2 + 0.50 · P_ConvNeXt\n"
        "(Label Smoothing ε = 0.05 | EarlyStopping + ReduceLROnPlateau | 100% PyTorch Going Modular)",
        ha='center', va='center', fontsize=9.4, fontweight='bold', color='#064E3B'
    )

    rect_out = patches.FancyBboxPatch((0.55, 0.18), 12.9, 1.08, boxstyle="round,pad=0.25",
                                      ec="#047857", fc="#065F46", lw=2.3)
    ax2.add_patch(rect_out)
    ax2.text(
        7.0, 0.72,
        "Predicción Final (150 Especies) — Test Top-1: 93.86% (1,086 / 1,157) | Top-5: 99.22%\n"
        "(Solo 71 errores totales en 1,157 imágenes independientes)",
        ha='center', va='center', fontsize=10.3, fontweight='bold', color='#FFFFFF'
    )

    ax2.annotate('', xy=(3.4, 11.05), xytext=(5.5, 12.1), arrowprops=dict(arrowstyle="->", color="#1E293B", lw=2.4))
    ax2.annotate('', xy=(10.6, 11.05), xytext=(8.5, 12.1), arrowprops=dict(arrowstyle="->", color="#1E293B", lw=2.4))

    for x_col in (3.4, 10.6):
        ax2.annotate('', xy=(x_col, 7.82), xytext=(x_col, 8.60), arrowprops=dict(arrowstyle="->", color="#1E293B", lw=2.3))
        ax2.annotate('', xy=(x_col, 4.98), xytext=(x_col, 5.52), arrowprops=dict(arrowstyle="->", color="#1E293B", lw=2.3))

    ax2.annotate('', xy=(5.0, 3.15), xytext=(3.4, 3.38), arrowprops=dict(arrowstyle="->", color="#059669", lw=2.6))
    ax2.annotate('', xy=(9.0, 3.15), xytext=(10.6, 3.38), arrowprops=dict(arrowstyle="->", color="#059669", lw=2.6))
    ax2.annotate('', xy=(7.0, 1.38), xytext=(7.0, 1.75), arrowprops=dict(arrowstyle="->", color="#047857", lw=2.8))

    save_multiformat(fig, 'fig1_arquitectura_tinyvgg_vs_optimizada')
    plt.close()


# -------------------------------------------------------------------------
# FIGURA 2: CURVAS DE ENTRENAMIENTO 100% REALES (ÉPOCA POR ÉPOCA — JSON)
# -------------------------------------------------------------------------
def plot_learning_curves():
    """Grafica los historiales REALES de entrenamiento y validación de PyTorch en Colab."""
    h = RESULTS["history"]
    m1, m2 = h["mobilenet_v2_f1"], h["mobilenet_v2_f2"]
    c1, c2 = h["convnext_tiny_f1"], h["convnext_tiny_f2"]

    def merge(a, b):
        return {k: a[k] + b[k] for k in a}

    hm = merge(m1, m2)
    hc = merge(c1, c2)

    em = np.arange(1, len(hm["train_loss"]) + 1)  # 1..40 (13 F1 + 27 F2)
    ec = np.arange(1, len(hc["train_loss"]) + 1)  # 1..45 (15 F1 + 30 F2)
    split_m = len(m1["train_loss"]) + 0.5  # 13.5
    split_c = len(c1["train_loss"]) + 0.5  # 15.5

    fig, axes = plt.subplots(2, 2, figsize=(17.5, 11.8), dpi=300)

    c_mnv = '#2563EB'
    c_cnx = '#7C3AED'
    c_ens = '#059669'

    # (a) Train Loss Real
    ax = axes[0, 0]
    ax.plot(em, hm["train_loss"], label=f'MobileNetV2 ({len(m1["train_loss"])}+{len(m2["train_loss"])} ép.)', color=c_mnv, lw=2.6, marker='o', ms=3.2)
    ax.plot(ec, hc["train_loss"], label=f'ConvNeXtTiny ({len(c1["train_loss"])}+{len(c2["train_loss"])} ép.)', color=c_cnx, lw=2.6, marker='s', ms=3.0)
    ax.axvline(split_m, color=c_mnv, ls=':', lw=1.6, alpha=0.8, label='Inicio Fase 2 MNV2 (ép. 14)')
    ax.axvline(split_c, color=c_cnx, ls=':', lw=1.6, alpha=0.8, label='Inicio Fase 2 ConvNeXt (ép. 16)')
    ax.annotate('Activación Label\nSmoothing (ε=0.05)', xy=(15.8, 0.96), xytext=(21.5, 2.25),
                fontsize=9.2, fontweight='bold', color='#334155',
                arrowprops=dict(arrowstyle='->', color='#475569', lw=1.4))
    ax.set_title('(a) Pérdida de Entrenamiento Real (Train Loss)', fontsize=13.5, fontweight='bold')
    ax.set_xlabel('Épocas Totales (Fase 1 + Fase 2)', fontsize=11)
    ax.set_ylabel('Cross-Entropy Loss', fontsize=11)
    ax.set_ylim(0, 4.7)
    ax.grid(True)
    ax.legend(fontsize=9.2, loc='upper right')

    # (b) Validation Loss Real
    ax = axes[0, 1]
    ax.plot(em, hm["val_loss"], label=f'MobileNetV2 Val Loss (mín: {min(hm["val_loss"]):.3f})', color=c_mnv, lw=2.6, marker='o', ms=3.2)
    ax.plot(ec, hc["val_loss"], label=f'ConvNeXtTiny Val Loss (F1 mín: {min(c1["val_loss"]):.3f})', color=c_cnx, lw=2.6, marker='s', ms=3.0)
    ax.axvline(split_m, color=c_mnv, ls=':', lw=1.6, alpha=0.8)
    ax.axvline(split_c, color=c_cnx, ls=':', lw=1.6, alpha=0.8)
    ax.set_title('(b) Pérdida de Validación Real (Val Loss — N = 958)', fontsize=13.5, fontweight='bold')
    ax.set_xlabel('Épocas Totales (Fase 1 + Fase 2)', fontsize=11)
    ax.set_ylabel('Cross-Entropy Loss', fontsize=11)
    ax.set_ylim(0, 3.3)
    ax.grid(True)
    ax.legend(fontsize=9.5, loc='upper right')

    # (c) Train Accuracy Real
    ax = axes[1, 0]
    ax.plot(em, hm["train_acc"], label=f'MobileNetV2 Train Acc (final: {hm["train_acc"][-1]:.2f}%)', color=c_mnv, lw=2.6, marker='o', ms=3.2)
    ax.plot(ec, hc["train_acc"], label=f'ConvNeXtTiny Train Acc (final: {hc["train_acc"][-1]:.2f}%)', color=c_cnx, lw=2.6, marker='s', ms=3.0)
    ax.axvline(split_m, color=c_mnv, ls=':', lw=1.6, alpha=0.8)
    ax.axvline(split_c, color=c_cnx, ls=':', lw=1.6, alpha=0.8)
    ax.set_title('(c) Precisión de Entrenamiento Real (Train Acc %)', fontsize=13.5, fontweight='bold')
    ax.set_xlabel('Épocas Totales (Fase 1 + Fase 2)', fontsize=11)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_ylim(0, 104)
    ax.grid(True)
    ax.legend(fontsize=9.5, loc='lower right')

    # (d) Validation Top-1 & Top-5 Accuracy Real + Meta Ensamble Test
    ax = axes[1, 1]
    ax.plot(em, hm["val_acc"], label=f'MobileNetV2 Val Top-1 (pico: {max(hm["val_acc"]):.2f}%)', color=c_mnv, lw=2.7, marker='o', ms=3.2)
    ax.plot(ec, hc["val_acc"], label=f'ConvNeXtTiny Val Top-1 (pico: {max(hc["val_acc"]):.2f}%)', color=c_cnx, lw=2.7, marker='s', ms=3.0)
    ax.plot(em, hm["val_top5"], label=f'MobileNetV2 Val Top-5 (pico: {max(hm["val_top5"]):.2f}%)', color=c_mnv, lw=1.7, ls='--', alpha=0.75)
    ax.plot(ec, hc["val_top5"], label=f'ConvNeXtTiny Val Top-5 (pico: {max(hc["val_top5"]):.2f}%)', color=c_cnx, lw=1.7, ls='--', alpha=0.75)
    ax.axhline(93.86, color=c_ens, linestyle='-', lw=2.2, label='Ensamble 50/50 Test Real: 93.86%')
    ax.axhline(80.0, color='#DC2626', linestyle='-.', lw=1.8, label='Meta Benchmark (> 80.0%)')
    ax.axvline(split_m, color=c_mnv, ls=':', lw=1.4, alpha=0.7)
    ax.axvline(split_c, color=c_cnx, ls=':', lw=1.4, alpha=0.7)
    ax.set_title('(d) Precisión de Validación Real (Top-1 y Top-5 %)', fontsize=13.5, fontweight='bold')
    ax.set_xlabel('Épocas Totales (Fase 1 + Fase 2)', fontsize=11)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_ylim(35, 103)
    ax.grid(True)
    ax.legend(fontsize=8.6, loc='lower right')

    plt.suptitle(
        "Curvas de Entrenamiento Reales (Época por Época) — PyTorch 2.14.1+cu130 en GPU Tesla T4 (Colab)",
        fontsize=15.0, fontweight='bold', y=0.995
    )
    plt.tight_layout()
    save_multiformat(fig, 'fig2_curvas_entrenamiento_comparativa')
    plt.close()


# -------------------------------------------------------------------------
# FIGURA 3: ANÁLISIS REAL DE ERRORES DEL ENSAMBLE 50/50 PYTORCH (JSON)
# -------------------------------------------------------------------------
def plot_confusion_matrix():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18.8, 8.4), dpi=300, gridspec_kw={'width_ratios': [1.18, 1.0]})

    # --- Panel (a): Top 10 clases con menor precisión (PyTorch JSON) ---
    worst = RESULTS["worst_10_classes"][::-1]
    clases = [f'{item["class"]} (n={item["support"]})' for item in worst]
    precision = [item["precision"] * 100.0 for item in worst]
    recall = [item["recall"] * 100.0 for item in worst]

    y = np.arange(len(clases))
    h = 0.36
    b_prec = ax1.barh(y + h / 2, precision, h, label='Precisión (%)', color='#2563EB', edgecolor='#1E3A8A', lw=1.2)
    b_rec = ax1.barh(y - h / 2, recall, h, label='Recall (%)', color='#10B981', edgecolor='#047857', lw=1.2)

    ax1.axvline(93.86, color='#DC2626', linestyle='--', lw=1.9, label='Accuracy Global Ensamble 50/50 (93.86%)')
    ax1.set_yticks(y)
    ax1.set_yticklabels(clases, fontsize=11, fontweight='bold', color='#0f172a')
    ax1.set_xlabel('Porcentaje (%)', fontsize=11.5, fontweight='bold')
    ax1.set_xlim(0, 118)
    ax1.set_ylim(-0.6, len(clases) + 0.55)
    ax1.set_title('(a) Top 10 Clases con Menor Precisión\n(Ensamble 50/50 PyTorch — Test Curado N = 1,157)', fontsize=13.2, fontweight='bold', pad=28)
    ax1.grid(True, axis='x')
    ax1.legend(fontsize=9.2, loc='upper center', bbox_to_anchor=(0.5, 1.075), ncol=3, frameon=True)

    for bar in b_prec:
        w = bar.get_width()
        ax1.text(w + 1.2, bar.get_y() + bar.get_height() / 2, f'{w:.1f}%', va='center', fontsize=9.2, fontweight='bold', color='#1E3A8A')
    for bar in b_rec:
        w = bar.get_width()
        ax1.text(w + 1.2, bar.get_y() + bar.get_height() / 2, f'{w:.1f}%', va='center', fontsize=9.2, fontweight='bold', color='#047857')

    # --- Panel (b): Top 10 confusiones reales (PyTorch JSON) ---
    confs = RESULTS["top_10_confusions"][::-1]
    pares = [f'{c["real"]} → {c["pred"]}' for c in confs]
    conteos = [c["count"] for c in confs]

    evol_set = {
        ("Poliwrath", "Poliwhirl"),
        ("Cubone", "Marowak"),
        ("Grimer", "Muk"),
        ("Slowpoke", "Slowbro"),
        ("Rhyhorn", "Rhydon"),
        ("Kingler", "Krabby"),
    }
    tipo_map = []
    for c in confs:
        pair = (c["real"], c["pred"])
        if pair in evol_set:
            tipo_map.append("Evolutiva")
        elif pair == ("Growlithe", "Ninetales"):
            tipo_map.append("Tipo / Color")
        else:
            tipo_map.append("Fondo / Forma")

    colores_tipo = {
        'Evolutiva': '#F59E0B',
        'Tipo / Color': '#EF4444',
        'Fondo / Forma': '#64748B',
    }
    bar_colors = [colores_tipo[t] for t in tipo_map]

    y2 = np.arange(len(pares))
    bars2 = ax2.barh(y2, conteos, height=0.60, color=bar_colors, edgecolor='#1E293B', lw=1.2)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(pares, fontsize=11, fontweight='bold', color='#0f172a')
    ax2.set_xlabel('Número de Confusiones en Test (N = 1,157)', fontsize=11.5, fontweight='bold')
    ax2.set_xlim(0, 4.15)
    ax2.set_xticks([0, 1, 2, 3])
    ax2.set_title('(b) Top 10 Pares Confundidos (Real → Predicha)\n(Solo 71 errores totales en 1,157 imágenes)', fontsize=13.2, fontweight='bold', pad=28)
    ax2.grid(True, axis='x')

    for bar, tipo in zip(bars2, tipo_map):
        w = bar.get_width()
        ax2.text(w + 0.08, bar.get_y() + bar.get_height() / 2, f'{int(w)}x  [{tipo}]',
                 va='center', fontsize=9.8, fontweight='bold', color='#1E293B')

    legend_handles = [
        patches.Patch(facecolor='#F59E0B', edgecolor='#1E293B', label='Línea Evolutiva Directa'),
        patches.Patch(facecolor='#EF4444', edgecolor='#1E293B', label='Afinidad Tipo / Color'),
        patches.Patch(facecolor='#64748B', edgecolor='#1E293B', label='Fondo / Silueta'),
    ]
    ax2.legend(handles=legend_handles, fontsize=9.5, loc='lower right')

    plt.suptitle(
        "Auditoría Real de Errores del Ensamble 50/50 en PyTorch (Top-1: 93.86% · Top-5: 99.22%)",
        fontsize=15.0, fontweight='bold', y=1.01
    )
    plt.tight_layout()
    save_multiformat(fig, 'fig3_matriz_confusion_destacada')
    plt.close()


# -------------------------------------------------------------------------
# FIGURA 4: COMPARATIVA CUANTITATIVA REAL EN TEST CURADO PYTORCH (JSON)
# -------------------------------------------------------------------------
def plot_metric_comparisons():
    m = RESULTS["models"]
    total = RESULTS["total_test"]

    fig, axes = plt.subplots(1, 3, figsize=(20.0, 6.6), dpi=300)

    # ---- Gráfico 1: Top-1 y Top-5 Accuracy Real (%) vs Meta 80% ----
    labels = [
        'ConvNeXt\nTiny',
        'MobileNet\nV2',
        'ConvNeXt\n+ TTA',
        'Ensamble\n40 / 60',
        'Ensamble\n60 / 40',
        'Ensamble\n50 / 50'
    ]
    keys = [
        'ConvNeXtTiny (PyTorch 224x224)',
        'MobileNetV2 (PyTorch 224x224)',
        'ConvNeXtTiny + TTA sin espejo',
        'Ensamble 40/60 (MNV2 / ConvNeXt)',
        'Ensamble 60/40 (MNV2 / ConvNeXt)',
        'Ensamble 50/50 (PyTorch)',
    ]
    top1 = [m[k]["top1"] for k in keys]
    top5 = [m[k]["top5"] for k in keys]

    ax = axes[0]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, top1, w, label='Top-1 Test Acc (%)', color='#2563EB', edgecolor='#1E3A8A', lw=1.3)
    b2 = ax.bar(x + w / 2, top5, w, label='Top-5 Test Acc (%)', color='#38BDF8', edgecolor='#0284C7', lw=1.3)
    ax.axhline(80.0, color='#DC2626', linestyle='--', lw=1.9, label='Meta Benchmark (> 80%)')
    ax.set_title('(a) Precisión Top-1 vs. Top-5 en PyTorch (%)', fontsize=13.0, fontweight='bold', pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=11.5, fontweight='bold')
    ax.set_ylim(75, 104)
    ax.grid(True, axis='y')
    ax.legend(fontsize=9.2, loc='lower right')

    for rect in b1:
        h = rect.get_height()
        ax.annotate(f'{h:.2f}%', xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8.3, fontweight='bold', color='#1E3A8A')
    for rect in b2:
        h = rect.get_height()
        ax.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8.0, fontweight='bold', color='#0369A1')

    # ---- Gráfico 2: Aciertos vs Errores sobre 1,157 imágenes ----
    sel_labels = ['ConvNeXt\nTiny', 'MobileNet\nV2', 'ConvNeXt\n+ TTA', 'Ensamble\n60/40', 'Ensamble\n50/50']
    sel_keys = [
        'ConvNeXtTiny (PyTorch 224x224)',
        'MobileNetV2 (PyTorch 224x224)',
        'ConvNeXtTiny + TTA sin espejo',
        'Ensamble 60/40 (MNV2 / ConvNeXt)',
        'Ensamble 50/50 (PyTorch)',
    ]
    hits = [m[k]["hits"] for k in sel_keys]
    errs = [total - h for h in hits]

    ax = axes[1]
    x2 = np.arange(len(sel_labels))
    b_ok = ax.bar(x2 - w / 2, hits, w, label=f'Aciertos (/ {total})', color='#10B981', edgecolor='#065F46', lw=1.3)
    b_er = ax.bar(x2 + w / 2, errs, w, label=f'Errores (/ {total})', color='#F43F5E', edgecolor='#9F1239', lw=1.3)
    ax.set_title(f'(b) Aciertos vs. Errores Reales (N = {total})', fontsize=13.0, fontweight='bold', pad=10)
    ax.set_xticks(x2)
    ax.set_xticklabels(sel_labels, fontsize=9.8, fontweight='bold')
    ax.set_ylabel('Número de Imágenes', fontsize=11.5, fontweight='bold')
    ax.set_ylim(0, 1265)
    ax.grid(True, axis='y')
    ax.legend(fontsize=9.5, loc='upper right')

    for rect in b_ok:
        h = rect.get_height()
        ax.annotate(f'{int(h)}', xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9.2, fontweight='bold', color='#065F46')
    for rect in b_er:
        h = rect.get_height()
        ax.annotate(f'{int(h)}', xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9.2, fontweight='bold', color='#9F1239')

    # ---- Gráfico 3: Evolución y Ganancia del Ensamble 50/50 PyTorch (+pp) ----
    comp_labels = [
        'vs. Meta\n(80.0%)',
        'vs. Keras\n60/40 (92.65%)',
        'vs. ConvNeXt\nPT (91.44%)',
        'vs. MNV2\nPT (91.96%)',
    ]
    gains = [93.86 - 80.0, 93.86 - 92.65, 93.86 - 91.44, 93.86 - 91.96]
    notes = ['+13.86 pp', '+1.21 pp\n(+14 imgs)', '+2.42 pp\n(+29 imgs)', '+1.90 pp\n(+23 imgs)']
    g_colors = ['#10B981', '#0EA5E9', '#7C3AED', '#2563EB']

    ax = axes[2]
    x3 = np.arange(len(comp_labels))
    bg = ax.bar(x3, gains, width=0.55, color=g_colors, edgecolor='#0F172A', lw=1.3)
    ax.set_title('(c) Ganancia del Ensamble 50/50 PyTorch (93.86%)', fontsize=13.0, fontweight='bold', pad=10)
    ax.set_xticks(x3)
    ax.set_xticklabels(comp_labels, fontsize=9.5, fontweight='bold')
    ax.set_ylabel('Mejora en Puntos Porcentuales (+pp)', fontsize=11.5, fontweight='bold')
    ax.set_ylim(0, 16.8)
    ax.grid(True, axis='y')

    for rect, note in zip(bg, notes):
        h = rect.get_height()
        ax.annotate(note, xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 4), textcoords="offset points", ha='center', va='bottom', fontsize=9.2, fontweight='bold', color='#0F172A')

    plt.suptitle(
        "Evaluación Comparativa Real en PyTorch (GPU Tesla T4) — Test Curado (1,157 Imágenes · 150 Clases)",
        fontsize=15.5, fontweight='bold', y=1.03
    )
    plt.tight_layout()
    save_multiformat(fig, 'fig4_comparativa_experimentos')
    plt.close()


# -------------------------------------------------------------------------
# FIGURA 5: PIPELINE DE DATA AUGMENTATION ASIMÉTRICO (TORCHVISION)
# -------------------------------------------------------------------------
def plot_data_augmentation_pipeline():
    fig, axes = plt.subplots(1, 6, figsize=(19.5, 4.5), dpi=300)

    size = 128
    base_img = np.ones((size, size, 3), dtype=np.float32) * 0.96
    y, x = np.ogrid[:size, :size]
    base_img[((x - 64) ** 2 + (y - 70) ** 2) < 38 ** 2] = [1.0, 0.85, 0.1]
    base_img[((x - 38) ** 2 + (y - 25) ** 2) < 14 ** 2] = [1.0, 0.85, 0.1]
    base_img[((x - 90) ** 2 + (y - 25) ** 2) < 14 ** 2] = [1.0, 0.85, 0.1]
    base_img[((x - 38) ** 2 + (y - 18) ** 2) < 7 ** 2] = [0.1, 0.1, 0.1]
    base_img[((x - 90) ** 2 + (y - 18) ** 2) < 7 ** 2] = [0.1, 0.1, 0.1]
    base_img[((x - 50) ** 2 + (y - 65) ** 2) < 5 ** 2] = [0.1, 0.1, 0.1]
    base_img[((x - 78) ** 2 + (y - 65) ** 2) < 5 ** 2] = [0.1, 0.1, 0.1]
    base_img[((x - 42) ** 2 + (y - 76) ** 2) < 7 ** 2] = [0.95, 0.2, 0.2]
    base_img[((x - 86) ** 2 + (y - 76) ** 2) < 7 ** 2] = [0.95, 0.2, 0.2]

    shifted = np.roll(np.roll(base_img, 10, axis=1), -8, axis=0)
    yy, xx = np.mgrid[:size, :size]
    ang = np.deg2rad(18)
    cx, cy = size / 2, size / 2
    xr = np.clip((np.cos(ang) * (xx - cx) + np.sin(ang) * (yy - cy) + cx).astype(int), 0, size - 1)
    yr = np.clip((-np.sin(ang) * (xx - cx) + np.cos(ang) * (yy - cy) + cy).astype(int), 0, size - 1)
    rotated = base_img[yr, xr]

    stages = [
        ("1. Imagen Original\n(Split Curado)", base_img),
        ("2. Resize\n224 × 224 RGB", base_img),
        ("3. RandomRotation\n(±18°) & H-Flip", np.fliplr(rotated)),
        ("4. RandomAffine\nShift ±10% / Scale ±12%", shifted),
        ("5. ColorJitter\nBrightness ±12%", np.clip(base_img * 1.10, 0, 1)),
        ("6. ToTensor + Norm\n(Media/Std ImageNet)", np.clip((base_img - 0.5) * 0.85 + 0.5, 0, 1))
    ]

    for ax, (title, img) in zip(axes, stages):
        ax.imshow(img)
        ax.set_title(title, fontsize=11.0, fontweight='bold', pad=10, color='#0f172a')
        for spine in ax.spines.values():
            spine.set_edgecolor('#CBD5E1')
            spine.set_linewidth(1.5)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle(
        "Pipeline de Transformaciones y Data Augmentation Asimétrico en PyTorch (torchvision.transforms — Solo Train)",
        fontsize=14.2, fontweight='bold', y=1.06
    )
    plt.tight_layout()
    save_multiformat(fig, 'fig5_data_augmentation_pipeline')
    plt.close()


if __name__ == '__main__':
    plot_architectures()
    plot_learning_curves()
    plot_confusion_matrix()
    plot_metric_comparisons()
    plot_data_augmentation_pipeline()
    print("Todas las figuras actualizadas con datos y curvas 100% REALES de PyTorch en figures/")
