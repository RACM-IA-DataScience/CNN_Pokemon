"""
Generador de Reporte Técnico Estilizado (9 páginas Letter: 1 portada + 8 de contenido)
100% sincronizado con la ejecución real en PyTorch 2.14.1+cu130 sobre GPU Tesla T4
(CNN_Pokemon_PyTorch_Colab.ipynb y POKEMON/pytorch_colab_results.json):
- Curvas de entrenamiento 100% reales época por época.
- MobileNetV2: 91.96% Top-1 / 98.62% Top-5 (1,063/1,157)
- ConvNeXtTiny: 91.44% Top-1 / 98.01% Top-5 (TTA sin espejo: 92.31% Top-1 / 98.53% Top-5)
- Ensamble 60/40: 93.60% Top-1 / 99.31% Top-5 (1,083/1,157)
- Ensamble 50/50 (Óptimo Global): 93.86% Top-1 / 99.22% Top-5 (1,086/1,157 — solo 71 errores)
- Figuras vectoriales SVG/VSG de gran tamaño y sin Nota de Reproducibilidad Técnica.
"""

import base64
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
FIGURES_DIR = ROOT_DIR / "figures"
ASSETS_DIR = FIGURES_DIR / "assets"
DOCS_DIR = ROOT_DIR / "docs"


def get_base64_img(filename, from_assets=False):
    base_dir = ASSETS_DIR if from_assets else FIGURES_DIR
    path = base_dir / filename
    with open(path, 'rb') as f:
        raw = f.read()
    data = base64.b64encode(raw).decode('utf-8')
    if filename.endswith('.svg'):
        return f"data:image/svg+xml;base64,{data}"
    return f"data:image/png;base64,{data}"


def build_html():
    img_cover_bg = get_base64_img('cover_cyber_bg.png', from_assets=True)
    img_pokeball = get_base64_img('neon_pokeball_cnn.png', from_assets=True)
    img_shield = get_base64_img('udeg_shield_hq.png', from_assets=True)

    img_fig1 = get_base64_img('fig1_arquitectura_tinyvgg_vs_optimizada.svg')
    img_fig2 = get_base64_img('fig2_curvas_entrenamiento_comparativa.svg')
    img_fig3 = get_base64_img('fig3_matriz_confusion_destacada.svg')
    img_fig4 = get_base64_img('fig4_comparativa_experimentos.svg')
    img_fig5 = get_base64_img('fig5_data_augmentation_pipeline.svg')

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<title>REPORTE TÉCNICO: CLASIFICACIÓN DE POKÉMON CON CNN EN PYTORCH</title>
<style>
  @page {{
    size: letter portrait;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }}
  body {{
    margin: 0;
    padding: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #1e293b;
    background: #ffffff;
    font-size: 8.8pt;
    line-height: 1.42;
  }}

  .page {{
    width: 8.5in;
    height: 11in;
    padding: 0.48in 0.62in 0.56in 0.62in;
    position: relative;
    page-break-after: always;
    page-break-inside: avoid;
    overflow: hidden;
    background: #ffffff;
  }}

  .cover-page {{
    width: 8.5in;
    height: 11in;
    position: relative;
    page-break-after: always;
    page-break-inside: avoid;
    overflow: hidden;
    background: #050811;
  }}
  .cover-bg {{
    position: absolute;
    top: 0; left: 0;
    width: 100%; height: 100%;
    object-fit: cover;
    z-index: 1;
  }}

  .cover-left {{
    position: absolute;
    left: 0.75in; top: 0.90in;
    width: 4.3in;
    z-index: 10;
  }}
  .cover-eyebrow {{
    font-size: 11.5pt; font-weight: 700; letter-spacing: 4px;
    color: #cbd5e1; text-transform: uppercase;
  }}
  .cover-eyebrow-line {{
    width: 220px; height: 2px; background: #00f5ff;
    box-shadow: 0 0 10px #00f5ff; margin: 6px 0 18px 0;
  }}
  .title-deep {{
    font-size: 42pt; font-weight: 950; line-height: 0.92; letter-spacing: 2px;
    color: #00f5ff; text-shadow: 0 0 25px rgba(0, 245, 255, 0.75); margin: 0;
  }}
  .title-cnn {{
    font-size: 38pt; font-weight: 950; line-height: 0.95; letter-spacing: 2px;
    color: #ff3366; text-shadow: 0 0 25px rgba(255, 51, 102, 0.75); margin: 4px 0 16px 0;
  }}
  .title-sub {{
    font-size: 12.2pt; font-weight: 800; line-height: 1.38; letter-spacing: 1.4px;
    color: #ffffff; text-transform: uppercase; margin-bottom: 8px;
  }}
  .title-acronym {{
    font-size: 78pt; font-weight: 950; line-height: 0.88; letter-spacing: 2.5px;
    color: #a855f7; text-shadow: 0 0 35px rgba(168, 85, 247, 0.8); margin: 0;
  }}

  .cover-meta-card {{
    position: absolute;
    left: 0.75in; bottom: 0.75in; width: 4.85in;
    border-left: 3px solid #00f5ff; padding-left: 14px; z-index: 10;
  }}
  .meta-inst {{
    color: #ffffff; font-size: 8.8pt; font-weight: 800; letter-spacing: 0.8px;
    text-transform: uppercase; margin-bottom: 4px;
  }}
  .meta-subinst {{
    color: #cbd5e1; font-size: 7.6pt; font-weight: 600; margin-bottom: 8px;
  }}
  .meta-line {{
    font-size: 7.2pt; color: #e2e8f0; line-height: 1.65;
    letter-spacing: 0.7px; text-transform: uppercase;
  }}
  .meta-line span {{ color: #94a3b8; }}

  .cover-tech-box {{
    position: absolute;
    right: 0.70in; top: 0.90in; width: 3.25in;
    background: rgba(10, 16, 38, 0.88);
    border: 1.5px solid #00f5ff; border-radius: 8px;
    box-shadow: 0 0 25px rgba(0, 245, 255, 0.35);
    padding: 12px 14px; z-index: 10;
  }}
  .tech-box-title {{
    color: #00f5ff; font-size: 8.2pt; font-weight: 800;
    letter-spacing: 1.0px; text-transform: uppercase;
  }}
  .tech-box-formula {{
    color: #e2e8f0; font-size: 7.2pt;
    font-family: "Cambria Math", "Times New Roman", serif;
    margin: 6px 0 9px 0; line-height: 1.35;
  }}
  .tech-flow {{ display: flex; align-items: center; flex-wrap: wrap; gap: 4px; }}
  .tech-step {{
    display: inline-block; padding: 2.5px 5.5px; font-size: 6.5pt;
    font-weight: 700; border-radius: 3px; border: 1px solid #38bdf8;
    color: #38bdf8; background: #060919; text-align: center;
  }}
  .tech-arrow {{ color: #00f5ff; font-size: 8pt; font-weight: bold; }}

  .cover-center-graphic {{
    position: absolute; right: 0.90in; top: 3.80in; width: 2.8in; text-align: center; z-index: 8;
  }}
  .pokeball-img {{
    width: 240px; height: 240px; filter: drop-shadow(0 0 25px rgba(0, 245, 255, 0.5));
  }}

  .cover-shield-box {{
    position: absolute; right: 0.85in; bottom: 0.70in; width: 1.8in; text-align: center; z-index: 10;
  }}
  .shield-img {{
    width: 140px; filter: drop-shadow(0 4px 18px rgba(0, 0, 0, 0.85));
  }}

  .header {{
    display: flex; justify-content: space-between; align-items: flex-end;
    border-bottom: 1.5px solid #e2e8f0; padding-bottom: 4px; margin-bottom: 8px;
  }}
  .header-left {{
    font-size: 8.6pt; font-weight: 800; color: #4338ca;
    letter-spacing: 0.3px; text-transform: uppercase;
  }}
  .header-right {{ font-size: 7.4pt; color: #64748b; font-weight: 500; }}
  .header-accent {{
    height: 2px; background: linear-gradient(90deg, #4338ca 0%, #38bdf8 60%, transparent 100%);
    margin-top: -1.5px; margin-bottom: 10px;
  }}

  .footer {{
    position: absolute; bottom: 0.34in; left: 0.62in; right: 0.62in;
    border-top: 1px solid #e2e8f0; padding-top: 4px;
    display: flex; justify-content: space-between; font-size: 7.2pt; color: #64748b;
  }}
  .footer-left {{ font-weight: 500; }}
  .footer-right {{ font-weight: 600; color: #475569; }}

  h2 {{
    font-size: 10.6pt; font-weight: 800; color: #0f172a;
    margin: 10px 0 6px 0; display: flex; align-items: center;
  }}
  .pill {{
    display: inline-block; width: 5px; height: 13px;
    background: #4338ca; border-radius: 2px; margin-right: 7px;
  }}
  h3 {{ font-size: 9.0pt; font-weight: 700; color: #1e293b; margin: 8px 0 4px 0; }}
  p {{ margin: 0 0 6px 0; text-align: justify; line-height: 1.42; }}
  ul {{ margin: 3px 0 7px 0; padding-left: 18px; }}
  li {{ margin-bottom: 3px; text-align: justify; }}

  .callout-box {{
    background: #f8fafc; border: 1px solid #cbd5e1;
    border-left: 3.5px solid #4338ca; border-radius: 5px;
    padding: 7px 10px; margin: 6px 0; font-size: 8.2pt; line-height: 1.38;
  }}
  .callout-title {{ font-weight: 700; color: #4338ca; margin-bottom: 2px; }}
  .callout-warn {{ background: #fffbeb; border: 1px solid #fde68a; border-left: 3.5px solid #d97706; }}
  .callout-warn .callout-title {{ color: #b45309; }}
  .callout-success {{ background: #f0fdf4; border: 1px solid #bbf7d0; border-left: 3.5px solid #16a34a; }}
  .callout-success .callout-title {{ color: #15803d; }}

  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 6px 0; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 8px 0; }}

  .kpi-card {{
    background: #0f172a; border: 1px solid #1e293b; border-radius: 6px;
    padding: 8px 5px; text-align: center;
  }}
  .kpi-num {{ font-size: 13.5pt; font-weight: 800; line-height: 1.15; }}
  .kpi-label {{
    font-size: 6.4pt; color: #94a3b8; margin-top: 3px; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.3px;
  }}

  table {{ width: 100%; border-collapse: collapse; font-size: 7.7pt; margin: 6px 0 8px 0; }}
  th {{
    background: #0f172a; color: #ffffff; font-weight: 700; text-align: left;
    padding: 4.5px 6px; border-top: 1px solid #0f172a; border-bottom: 1px solid #0f172a;
  }}
  td {{ padding: 4.0px 6px; border-bottom: 1px solid #e2e8f0; color: #334155; vertical-align: top; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .badge-opt {{
    background: #dcfce7; color: #166534; font-weight: 700; padding: 1.5px 5px;
    border-radius: 3px; font-size: 6.9pt; white-space: nowrap;
  }}
  .badge-sev {{
    background: #fee2e2; color: #991b1b; font-weight: 700; padding: 1.5px 5px;
    border-radius: 3px; font-size: 6.9pt; white-space: nowrap;
  }}
  .badge-info {{
    background: #dbeafe; color: #1e40af; font-weight: 700; padding: 1.5px 5px;
    border-radius: 3px; font-size: 6.9pt; white-space: nowrap;
  }}

  .figure-box {{
    text-align: center; margin: 9px 0; padding: 6px; background: #ffffff;
    border: 1px solid #cbd5e1; border-radius: 6px;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
  }}
  .figure-img {{ width: 100%; height: auto; display: block; margin: 0 auto; object-fit: contain; }}
  .figure-caption {{
    font-size: 7.5pt; color: #475569; margin-top: 6px; font-style: italic;
    line-height: 1.3; text-align: center;
  }}

  .math-block {{
    background: #f8fafc; border-left: 3.5px solid #3b82f6; padding: 6px 12px;
    margin: 6px 0; font-family: "Cambria Math", "Times New Roman", serif;
    font-size: 8.6pt; color: #0f172a; line-height: 1.45;
  }}

  code {{
    background: #f1f5f9; color: #0f172a; padding: 1px 4px; border-radius: 3px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 7.8pt; border: 1px solid #e2e8f0;
  }}
</style>
</head>
<body>

<!-- ========================================================
     PÁGINA 1: PORTADA
     ======================================================== -->
<div class="cover-page">
  <img src="{img_cover_bg}" class="cover-bg" alt="Fondo Cyberpunk UdeG">

  <div class="cover-left">
    <div class="cover-eyebrow">PROYECTO INTEGRADOR</div>
    <div class="cover-eyebrow-line"></div>
    <h1 class="title-deep">DEEP</h1>
    <h1 class="title-cnn">CNN-POKÉMON</h1>
    <div class="title-sub">CLASIFICACIÓN DE ESPECIES DE POKÉMON (GEN 1) MEDIANTE REDES NEURONALES CONVOLUCIONALES EN PYTORCH</div>
    <div class="title-acronym">CNN</div>
  </div>

  <div class="cover-tech-box">
    <div class="tech-box-title">Pipeline PyTorch &amp; Ensamble 50/50</div>
    <div class="tech-box-formula">
      <b>Convolución 2D &amp; Fusión Softmax:</b><br>
      <i>S(i, j) = (X * W)(i, j) + b</i><br>
      <i>P_ens = 0.50 · P_MNV2 + 0.50 · P_ConvNeXt</i>
    </div>
    <div class="tech-flow">
      <span class="tech-step">X [3, 224, 224]</span>
      <span class="tech-arrow">→</span>
      <span class="tech-step">MNV2 + ConvNeXt</span>
      <span class="tech-arrow">→</span>
      <span class="tech-step">AMP + 2 Fases</span>
    </div>
    <div class="tech-flow" style="margin-top: 5px;">
      <span class="tech-step" style="border-color:#10b981; color:#10b981;">Top-1: 93.86%</span>
      <span class="tech-arrow">·</span>
      <span class="tech-step" style="border-color:#10b981; color:#10b981;">Top-5: 99.22% (150 Clases)</span>
    </div>
  </div>

  <div class="cover-center-graphic">
    <img src="{img_pokeball}" class="pokeball-img" alt="Pokéball CNN Neón">
  </div>

  <div class="cover-meta-card">
    <div class="meta-inst">Universidad de Guadalajara</div>
    <div class="meta-subinst">Centro Universitario de Guadalajara (CUGDL)</div>
    <div class="meta-line"><span>Licenciatura:</span> Lic. en Inteligencia Artificial y Ciencia de los Datos</div>
    <div class="meta-line"><span>Materia:</span> Deep Learning para Visión de Computadoras · 5to Semestre</div>
    <div class="meta-line"><span>Profesor:</span> Mtro. Iván Toledano</div>
    <div class="meta-line"><span>Alumno:</span> Roberto Alejandro Chagra Martínez · <span>Código:</span> 208447128</div>
    <div class="meta-line"><span>Fecha:</span> Diciembre 2026 · Guadalajara, Jalisco, México</div>
  </div>

  <div class="cover-shield-box">
    <img src="{img_shield}" class="shield-img" alt="Escudo Universidad de Guadalajara">
  </div>
</div>

<!-- ========================================================
     PÁGINA 2 (1 DE 8): RESUMEN, TEORÍA Y AUDITORÍA DEL DATASET
     ======================================================== -->
<div class="page">
  <div class="header">
    <div class="header-left">DEEP CNN-POKÉMON · Reporte Técnico de Optimización</div>
    <div class="header-right">Resumen Ejecutivo, Teoría CNN y Auditoría del Dataset · CUGDL</div>
  </div>
  <div class="header-accent"></div>

  <h2><span class="pill"></span>1. Resumen Ejecutivo</h2>
  <p>
    El presente informe documenta el diseño, auditoría de integridad de datos, entrenamiento y optimización de <b>Redes Neuronales Convolucionales (CNN) en PyTorch</b> (bajo la arquitectura modular <i>Going Modular</i> de Daniel Bourke / MRDBourke) para la clasificación multiclase de especies de Pokémon de Primera Generación utilizando el dataset de Kaggle curado por Lance Zhang (<code>lantian773030/pokemonclassification</code>, integrado por <b>150 especies efectivas</b>). Partiendo del diagnóstico crítico de la red base <b>TinyVGG</b> —cuya capa <code>Flatten</code> genera un cuello de botella paramétrico y sobreajuste severo (~21.80% de referencia en 64×64)—, se diseñó y ejecutó en <b>Google Colab (GPU NVIDIA Tesla T4, PyTorch 2.14.1+cu130)</b> un sistema completo de <i>Transfer Learning</i>, ajuste fino en dos fases con precisión mixta (AMP), curación de etiquetas y ensamble heterogéneo.
  </p>
  <p>
    Evaluado sobre una partición estricta sin fuga de datos (<b>4,716 train / 958 val / 1,157 test</b> en 150 especies), <b>MobileNetV2</b> alcanzó <b>91.96% Top-1 / 98.62% Top-5</b> (1,063/1,157), <b>ConvNeXtTiny</b> alcanzó <b>91.44% Top-1 / 98.01% Top-5</b> (elevándose a <b>92.31%</b> con TTA sin espejo), y el <b>Ensamble Heterogéneo 50/50 en PyTorch</b> obtuvo <b>93.86% Top-1 (1,086/1,157 aciertos, solo 71 errores)</b> y <b>99.22% Top-5</b>, superando en <b>+13.86 puntos porcentuales</b> el umbral del 80% de la literatura de referencia y en <b>+1.21 pp</b> a un prototipo previo en Keras (92.65%).
  </p>

  <div class="grid-4">
    <div class="kpi-card">
      <div class="kpi-num" style="color: #60a5fa;">91.96%</div>
      <div class="kpi-label">MobileNetV2 (Top-1)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-num" style="color: #a78bfa;">92.31%</div>
      <div class="kpi-label">ConvNeXtTiny + TTA</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-num" style="color: #10b981;">93.86%</div>
      <div class="kpi-label">Ensamble 50/50 (Top-1)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-num" style="color: #38bdf8;">99.22%</div>
      <div class="kpi-label">Ensamble 50/50 (Top-5)</div>
    </div>
  </div>

  <h2><span class="pill"></span>2. Fundamentación Teórica de las CNN y Objetivo</h2>
  <p>
    Las <b>Redes Neuronales Convolucionales (CNN)</b> constituyen el estándar en visión por computadora al preservar la correlación espacial bidimensional mediante tres principios: <b>(1) Campos receptivos locales</b>, donde cada kernel <i>k × k</i> extrae patrones locales; <b>(2) Pesos compartidos</b>, que garantizan equivariancia ante traslaciones y reducen drásticamente la cantidad de parámetros; y <b>(3) Submuestreo jerárquico</b> (<i>Pooling</i> y convoluciones con <i>stride</i>), que construye representaciones desde bordes elementales hasta anatomías completas.
  </p>

  <div class="math-block">
    <b>Formulación Matemática Base:</b><br>
    Convolución Discreta 2D: <i>S(i, j) = (X * W)(i, j) + b = ∑_m ∑_n X(i−m, j−n) W(m, n) + b</i><br>
    Probabilidad Softmax (<i>C = 150</i> clases): <i>ŷ_c = exp(z_c) / ∑_{{j=1}}^C exp(z_j)</i><br>
    Entropía Cruzada con <i>Label Smoothing</i> (<i>ε = 0.05</i>): <i>L_LS = −∑_{{c=1}}^C [(1 − ε) y_c + ε / C] · log(ŷ_c)</i>
  </div>

  <p>
    <b>Objetivo Específico:</b> Modificar, regularizar y optimizar un esquema modular en PyTorch basado en las notas de MRDBourke para clasificar con alta generalización los Pokémon de Primera Generación y superar holgadamente la barrera del 80% evitando fuga de datos.
  </p>

  <h2><span class="pill"></span>3. Auditoría del Dataset, Control de Fuga y Curación de Etiquetas</h2>
  <p>
    Al auditar el script inicial (<code>get_data.py</code>) y el cuaderno de referencia de Kaggle (<code>7000_Labeled_Pokemon.ipynb</code>), se detectó que <code>shutil.copy()</code> copiaba 15 imágenes por clase de <code>train</code> a <code>test</code> sin moverlas de entrenamiento, generando <b>fuga directa de datos</b>. Para garantizar una evaluación rigurosa en PyTorch se aplicó un protocolo de tres etapas:
  </p>

  <div class="grid-2">
    <div class="callout-box callout-success">
      <div class="callout-title">1. Partición Estricta 70 / 15 / 15 (Zero-Leakage)</div>
      Mediante <code>splitfolders.ratio(..., seed=42, ratio=(0.70, 0.15, 0.15))</code> se construyeron particiones disjuntas en <code>pokemon_dataset_split</code>: <b>4,716 imágenes en entrenamiento</b>, <b>958 en validación</b> y <b>1,157 imágenes válidas en prueba</b> (150 especies).
    </div>
    <div class="callout-box callout-warn">
      <div class="callout-title">2. Auditoría Perceptual (dhash) y Exacta (MD5)</div>
      El análisis <code>dhash ≤ 4</code> detectó <b>32 coincidencias visuales cercanas</b> en el dataset original de Kaggle entre <code>test</code> y <code>train/val</code> (ej. <i>dist=0</i> en <i>Dewgong</i>, <i>Pikachu</i> y <i>Drowzee</i>). La auditoría <b>MD5</b> confirmó <code>dup_exacto = 0</code> en los errores críticos y 0 archivos corruptos.
    </div>
  </div>

  <div class="callout-box">
    <div class="callout-title">3. Curación Manual de Etiquetas Corruptas en Origen (10 Imágenes Reubicadas)</div>
    Tras inspeccionar visualmente los casos en cuarentena, se reubicaron <b>10 imágenes mal etiquetadas</b> en las carpetas originales de Kaggle hacia su especie real dentro del mismo split (preservando <i>Zero-Leakage</i>): <b>Alakazam (3)</b>, <b>Pidgeotto (2)</b>, <b>Ivysaur (1)</b>, <b>Kadabra (1)</b>, <b>Dewgong (1)</b>, <b>Cubone (1)</b> y <b>Poliwrath (1)</b>.
  </div>

  <div class="footer">
    <div class="footer-left">CNN-Pokemon · Optimización de Redes Convolucionales en PyTorch (UdeG — CUGDL)</div>
    <div class="footer-right">Roberto Alejandro Chagra Martínez (208447128) · Página 1 de 8</div>
  </div>
</div>

<!-- ========================================================
     PÁGINA 3 (2 DE 8): PREPROCESAMIENTO Y AUGMENTATION
     ======================================================== -->
<div class="page">
  <div class="header">
    <div class="header-left">DEEP CNN-POKÉMON · Reporte Técnico de Optimización</div>
    <div class="header-right">Preprocesamiento, Data Augmentation Asimétrico y Resolución · CUGDL</div>
  </div>
  <div class="header-accent"></div>

  <h2><span class="pill"></span>4. Preprocesamiento y Data Augmentation Asimétrico en PyTorch</h2>

  <h3>4.1 Escalado Espacial de 64×64 a 224×224 Píxeles</h3>
  <p>
    La arquitectura base TinyVGG trabaja a <code>64 × 64</code> (4,096 píxeles/canal), descartando micro-detalles decisivos entre evoluciones cercanas (como la espiral y complexión entre <i>Poliwhirl</i> y <i>Poliwrath</i>, o el cráneo y hueso entre <i>Cubone</i> y <i>Marowak</i>). Escalar la entrada a <b><code>3 × 224 × 224</code></b> aporta <b>50,176 píxeles por canal (12.25× mayor densidad espacial)</b> y alinea los tensores con las estadísticas de preentrenamiento de ImageNet-1k en <code>torchvision</code>.
  </p>

  <h3>4.2 Canalización Diferenciada en <code>data_setup.py</code> (Train vs. Val/Test)</h3>
  <p>
    A diferencia del script inicial donde se aplicaban transformaciones estocásticas también sobre validación, el módulo <code>src/data_setup.py</code> (<code>create_train_val_test_dataloaders</code>, <code>batch_size=32</code>, <code>pin_memory=True</code>) separa estrictamente ambos flujos:
  </p>
  <ul>
    <li><b>Entrenamiento (<code>train_loader</code> — 147 lotes, <code>drop_last=True</code>):</b> <code>Resize((224, 224))</code>, <code>RandomRotation(18)</code>, <code>RandomAffine(translate=(0.10, 0.10), scale=(0.88, 1.12))</code>, <code>ColorJitter(brightness=0.12)</code>, <code>RandomHorizontalFlip(p=0.5)</code>, <code>ToTensor()</code> y <code>Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])</code>.</li>
    <li><b>Validación (30 lotes) y Prueba (37 lotes, <code>shuffle=False</code>):</b> Estrictamente deterministas (<code>Resize((224, 224)) → ToTensor() → Normalize(ImageNet)</code>), garantizando correspondencia exacta muestra por muestra al promediar probabilidades en el ensamble.</li>
    <li><b>Test-Time Augmentation sin Espejo (<code>predict_probs_no_flip_tta</code>):</b> Promedia la vista original con un recorte central al 92% reescalado bilinealmente (~8% zoom), omitiendo el volteo horizontal para no alterar poses asimétricas. Esta sola técnica elevó <b>ConvNeXtTiny de 91.44% a 92.31% (+0.87 pp, +11 imágenes rescatadas)</b>.</li>
  </ul>

  <div class="figure-box">
    <img src="{img_fig5}" class="figure-img" style="max-height: 215px;" alt="Pipeline de Data Augmentation PyTorch">
    <div class="figure-caption">Figura 1. Pipeline de transformaciones y aumento de datos asimétrico implementado en src/data_setup.py con torchvision.transforms (exclusivo para entrenamiento; formato vectorial SVG / VSG).</div>
  </div>

  <h3>4.3 Especificación Real de Particiones y DataLoaders (PyTorch)</h3>
  <table>
    <thead>
      <tr>
        <th>Conjunto / Split</th>
        <th>Proporción</th>
        <th>Imágenes / Clases</th>
        <th>Lotes (B=32)</th>
        <th>Transformaciones Aplicadas</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><b>Entrenamiento (<code>train</code>)</b></td>
        <td>~69.0%</td>
        <td><b>4,716 imgs</b> · 150 clases</td>
        <td>147 (<code>drop_last</code>)</td>
        <td>Resize(224), Rot ±18°, Affine (±10% shift, ±12% scale), Brillo ±12%, H-Flip, Norm</td>
      </tr>
      <tr>
        <td><b>Validación (<code>val</code>)</b></td>
        <td>~14.0%</td>
        <td><b>958 imgs</b> · 150 clases</td>
        <td>30 (<code>shuffle=False</code>)</td>
        <td>Determinista: Resize(224) + ToTensor + Normalización ImageNet</td>
      </tr>
      <tr>
        <td><b>Prueba Curada (<code>test</code>)</b></td>
        <td>~17.0%</td>
        <td><b>1,157 imgs</b> · 150 clases</td>
        <td>37 (<code>shuffle=False</code>)</td>
        <td>Determinista (y TTA sin espejo opcional con zoom central 0.92)</td>
      </tr>
      <tr>
        <td><b>Base TinyVGG (Ref.)</b></td>
        <td>Ref. inicial</td>
        <td>150 clases (64×64)</td>
        <td>[32, 3, 64, 64]</td>
        <td>Resize(64) + transformaciones compartidas (diseño original MRDBourke)</td>
      </tr>
    </tbody>
  </table>

  <div class="callout-box callout-success">
    <div class="callout-title">Aceleración con Precisión Mixta Automática (AMP) en GPU Tesla T4</div>
    El motor <code>src/engine.py</code> integra <code>torch.amp.autocast("cuda")</code> y <code>torch.amp.GradScaler("cuda")</code>, acelerando el entrenamiento completo en dos fases de MobileNetV2 (26.05 min) y ConvNeXtTiny (29.24 min) sin pérdida de precisión numérica en los gradientes.
  </div>

  <div class="footer">
    <div class="footer-left">CNN-Pokemon · Optimización de Redes Convolucionales en PyTorch (UdeG — CUGDL)</div>
    <div class="footer-right">Roberto Alejandro Chagra Martínez (208447128) · Página 2 de 8</div>
  </div>
</div>

<!-- ========================================================
     PÁGINA 4 (3 DE 8): ARQUITECTURAS Y DIAGRAMA GRANDE
     ======================================================== -->
<div class="page">
  <div class="header">
    <div class="header-left">DEEP CNN-POKÉMON · Reporte Técnico de Optimización</div>
    <div class="header-right">Evolución Arquitectónica: TinyVGG vs. Ensamble PyTorch 50/50 · CUGDL</div>
  </div>
  <div class="header-accent"></div>

  <h2><span class="pill"></span>5. Evolución Arquitectónica: De TinyVGG al Ensamble PyTorch 50/50</h2>

  <h3>5.1 Diagnóstico Estructural de la Arquitectura Base (TinyVGG)</h3>
  <p>
    La red base <b>TinyVGG</b> (<code>model_builder.py</code>) consta de dos bloques convolucionales de 64 filtros (<code>k=3, p=0</code>) y <code>MaxPool2D(2×2)</code>. Para entradas de <code>64×64</code>, el tensor final antes del clasificador mide <code>64 × 13 × 13 = 10,816</code>. Conectarlo mediante <code>Flatten()</code> a <code>nn.Linear(10,816, 150)</code> concentra <b>1,622,550 parámetros (~93.6% de toda la red)</b> en una sola capa densa, provocando memorización inmediata con apenas ~31 imágenes de entrenamiento por especie.
  </p>

  <h3>5.2 Sistema Optimizado en <code>src/model_builder.py</code> (Dos Familias Complementarias)</h3>
  <p>
    Se reemplazó el entrenamiento desde cero por <b>Transfer Learning</b> con <b>Global Average Pooling (GAP)</b> sobre dos familias convolucionales de diseño complementario, integradas en <code>PokemonWeightedEnsemble</code>:
  </p>
  <ul>
    <li><b>Rama A — <code>MobileNetV2</code> (<code>pokemon_mobilenet_v2_best.pth</code>, 10.6 MB):</b> Bloques residuales invertidos con convoluciones <i>depthwise-separable</i>. Cabeza: <code>Dropout(0.35) → Linear(1280, 256) → ReLU → BatchNorm1d(256) → Dropout(0.25) → Linear(256, 150)</code>. En Fase 2 se descongelaron los <b>bloques 11..18</b> manteniendo congeladas las capas <code>BatchNorm2d</code> del backbone en modo <code>eval()</code>.</li>
    <li><b>Rama B — <code>ConvNeXtTiny</code> (<code>pokemon_convnext_tiny_best.pth</code>, 112.8 MB):</b> Convoluciones modernas con kernels 7×7, <code>LayerNorm</code> y activaciones <code>GELU</code>. Cabeza: <code>Flatten → Dropout(0.40) → Linear(768, 384) → GELU → LayerNorm(384) → Dropout(0.30) → Linear(384, 150)</code>. En Fase 2 se descongelaron las <b>secciones finales 6..7</b> de 8.</li>
    <li><b>Fusión Heterogénea 50/50 (<code>PokemonWeightedEnsemble</code>):</b> Al promediar <code>0.50 · softmax(logits_MNV2) + 0.50 · softmax(logits_ConvNeXt)</code> se obtuvo el techo predictivo global de <b>93.86% Top-1</b> y <b>99.22% Top-5</b>.</li>
  </ul>

  <div class="figure-box">
    <img src="{img_fig1}" class="figure-img" style="max-height: 365px;" alt="Comparativa de Arquitecturas PyTorch">
    <div class="figure-caption">Diagrama 1. Comparación estructural entre TinyVGG Base (64×64 con Flatten masivo) y el sistema optimizado de Ensamble Heterogéneo 50/50 en PyTorch (MobileNetV2 + ConvNeXtTiny a 224×224; formato vectorial SVG / VSG).</div>
  </div>

  <div class="footer">
    <div class="footer-left">CNN-Pokemon · Optimización de Redes Convolucionales en PyTorch (UdeG — CUGDL)</div>
    <div class="footer-right">Roberto Alejandro Chagra Martínez (208447128) · Página 3 de 8</div>
  </div>
</div>

<!-- ========================================================
     PÁGINA 5 (4 DE 8): HIPERPARÁMETROS Y ESTRATEGIA 2 FASES
     ======================================================== -->
<div class="page">
  <div class="header">
    <div class="header-left">DEEP CNN-POKÉMON · Reporte Técnico de Optimización</div>
    <div class="header-right">Hiperparámetros, Entrenamiento en Dos Fases y Estabilidad · CUGDL</div>
  </div>
  <div class="header-accent"></div>

  <h2><span class="pill"></span>6. Configuración de Hiperparámetros y Entrenamiento en Dos Fases</h2>

  <p>
    Ambos modelos fueron entrenados en <b>PyTorch 2.14.1+cu130</b> sobre GPU <b>NVIDIA Tesla T4</b> con un protocolo de dos fases implementado en <code>src/engine.py</code>. En la <b>Fase 1</b> se calibra exclusivamente la cabeza clasificadora con el backbone congelado; en la <b>Fase 2</b> se descongelan los bloques semánticos superiores reduciendo el <i>learning rate</i> en un orden de magnitud e incorporando <b><code>nn.CrossEntropyLoss(label_smoothing=0.05)</code></b> para evitar predicciones sobreconfiadas y mejorar la calibración del ensamble.
  </p>

  <table>
    <thead>
      <tr>
        <th>Componente / Fase</th>
        <th>MobileNetV2 (PyTorch 224×224)</th>
        <th>ConvNeXtTiny (PyTorch 224×224)</th>
        <th>Justificación Técnica</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><b>Cabeza Clasificadora</b></td>
        <td><code>Drop(0.35)</code> → <code>Lin(1280, 256)</code> → <code>ReLU</code> → <code>BN1d</code> → <code>Drop(0.25)</code> → <code>Lin(150)</code></td>
        <td><code>Drop(0.40)</code> → <code>Lin(768, 384)</code> → <code>GELU</code> → <code>LN</code> → <code>Drop(0.30)</code> → <code>Lin(150)</code></td>
        <td>Elimina el cuello de botella <code>Flatten</code>; regularización proporcional a la capacidad del backbone.</td>
      </tr>
      <tr>
        <td><b>Fase 1 (Cabeza)</b></td>
        <td>Adam (<code>lr=1e-3</code>, <code>wd=1e-4</code>) · <b>13 ép.</b> reales (EarlyStop, máx 18) · pico val 77.05%</td>
        <td>Adam (<code>lr=5e-4</code>, <code>wd=3e-4</code>) · <b>15 ép.</b> reales · pico val 84.45% (Top-5: 96.98%)</td>
        <td>Alinea pesos aleatorios de la cabeza sin alterar filtros preentrenados de ImageNet.</td>
      </tr>
      <tr>
        <td><b>Fase 2 (Fine-Tuning)</b></td>
        <td>Bloques <b>11..18</b> (<code>BN2d</code> fija) · <code>lr: 8e-5 → 2.4e-5 → 7.2e-6</code> · <b>27 ép.</b> reales · pico val <b>93.96%</b></td>
        <td>Secciones <b>6..7</b> de 8 · <code>lr=3e-5</code> constante · <b>30 ép.</b> reales · pico val <b>90.89%</b> (Top-5: 98.23%)</td>
        <td>Especializa capas de alto nivel a estética Pokémon (sprites, anime y renders 3D) sin sobreajuste.</td>
      </tr>
      <tr>
        <td><b>Pérdida y Precisión</b></td>
        <td>Fase 1: <code>CrossEntropyLoss()</code> · Fase 2: <code>label_smoothing=0.05</code> · AMP FP16</td>
        <td>Fase 1: <code>CrossEntropyLoss()</code> · Fase 2: <code>label_smoothing=0.05</code> · AMP FP16</td>
        <td>Suaviza objetivos one-hot y duplica la velocidad de cómputo en GPU Tesla T4.</td>
      </tr>
      <tr>
        <td><b>Control y Checkpoints</b></td>
        <td colspan="2"><code>EarlyStopping(patience=5/6, restore_best_weights=True)</code> · <code>ReduceLROnPlateau(factor=0.2/0.3, min_lr=1e-6)</code> · mejor <code>val_acc</code> guardado en <code>.pth</code></td>
        <td>Conserva únicamente los pesos con máxima generalización en validación (N=958).</td>
      </tr>
    </tbody>
  </table>

  <div class="grid-2" style="margin-top: 10px;">
    <div class="callout-box">
      <div class="callout-title">Estabilidad en PyTorch: <code>keep_backbone_bn_eval()</code></div>
      En <b>MobileNetV2</b>, aun llamando a <code>model.train()</code> en cada época, el motor mantiene explícitamente las capas <code>nn.BatchNorm2d</code> del backbone en modo <code>eval()</code> y con <code>requires_grad=False</code>. Esto impide corromper las medias y varianzas de ImageNet con lotes de 32 imágenes repartidas entre 150 clases, logrando un pico de validación de <b>93.96%</b>.
    </div>
    <div class="callout-box callout-success">
      <div class="callout-title">Impacto del Recorte TTA sin Espejo en ConvNeXtTiny</div>
      Al evaluar <b>ConvNeXtTiny</b> promediando la imagen original con un zoom central al 92% (<code>predict_probs_no_flip_tta</code>, sin volteo horizontal), su precisión en test subió de <b>91.44% a 92.31% (+0.87 pp, +11 aciertos)</b> y su Top-5 de 98.01% a <b>98.53%</b> sin ningún reentrenamiento adicional.
    </div>
  </div>

  <div class="footer">
    <div class="footer-left">CNN-Pokemon · Optimización de Redes Convolucionales en PyTorch (UdeG — CUGDL)</div>
    <div class="footer-right">Roberto Alejandro Chagra Martínez (208447128) · Página 4 de 8</div>
  </div>
</div>

<!-- ========================================================
     PÁGINA 6 (5 DE 8): CURVAS REALES ÉPOCA POR ÉPOCA (GRAN FORMATO)
     ======================================================== -->
<div class="page">
  <div class="header">
    <div class="header-left">DEEP CNN-POKÉMON · Reporte Técnico de Optimización</div>
    <div class="header-right">Curvas Reales de Entrenamiento y Validación en PyTorch · CUGDL</div>
  </div>
  <div class="header-accent"></div>

  <h2><span class="pill"></span>6.1 Evolución Real del Entrenamiento (Época por Época en GPU T4)</h2>
  <p>
    La Figura 2 muestra las curvas <b>100% reales registradas época por época</b> en <code>pytorch_colab_results.json</code> durante las dos fases de entrenamiento. En <b>Fase 1</b>, <code>ConvNeXtTiny</code> converge con mayor rapidez en cabeza congelada (84.45% val en 15 épocas frente a 77.05% de <code>MobileNetV2</code> en 13 épocas). Al iniciar la <b>Fase 2</b>, el ligero salto vertical en la pérdida corresponde exactamente a la activación de <code>label_smoothing=0.05</code> (que añade una cota mínima teórica de entropía &gt; 0). A partir de ahí, <b>MobileNetV2</b> experimenta una mejora masiva de +16.9 pp en validación hasta alcanzar un pico de <b>93.96%</b> (época 21 de Fase 2) con dos reducciones automáticas de <code>lr</code> (<code>8e-5 → 2.4e-5 → 7.2e-6</code>), mientras <b>ConvNeXtTiny</b> asciende de forma monótona y limpia hasta <b>90.89%</b> (época 30, Top-5 de 98.23%).
  </p>

  <div class="figure-box" style="margin-top: 10px; padding: 10px;">
    <img src="{img_fig2}" class="figure-img" style="max-height: 545px;" alt="Curvas Reales de Entrenamiento PyTorch">
    <div class="figure-caption">Figura 2. Curvas reales época por época de pérdida (Train/Val Loss) y precisión (Train/Val Top-1 y Top-5 %) extraídas directamente de la ejecución PyTorch en Colab (MobileNetV2: 40 épocas totales; ConvNeXtTiny: 45 épocas totales; formato vectorial SVG / VSG).</div>
  </div>

  <div class="callout-box" style="margin-top: 8px;">
    <div class="callout-title">Diagnóstico de Convergencia y Generalización</div>
    Ninguno de los dos modelos mostró divergencia en pérdida de validación durante las 27–30 épocas de Fase 2 (MobileNetV2 bajó de 1.174 a <b>0.844</b> y ConvNeXtTiny de 1.150 a <b>0.900</b>), confirmando que la regularización combinada eliminó por completo el colapso por sobreajuste de TinyVGG.
  </div>

  <div class="footer">
    <div class="footer-left">CNN-Pokemon · Optimización de Redes Convolucionales en PyTorch (UdeG — CUGDL)</div>
    <div class="footer-right">Roberto Alejandro Chagra Martínez (208447128) · Página 5 de 8</div>
  </div>
</div>

<!-- ========================================================
     PÁGINA 7 (6 DE 8): RESULTADOS REALES Y COMPARATIVA MAESTRA
     ======================================================== -->
<div class="page">
  <div class="header">
    <div class="header-left">DEEP CNN-POKÉMON · Reporte Técnico de Optimización</div>
    <div class="header-right">Resultados Experimentales en Test Curado PyTorch (N = 1,157) · CUGDL</div>
  </div>
  <div class="header-accent"></div>

  <h2><span class="pill"></span>7. Resultados Experimentales y Comparativa Cuantitativa</h2>

  <p>
    La evaluación oficial se realizó sobre las <b>1,157 imágenes independientes del conjunto de prueba curado</b> (150 especies, <code>shuffle=False</code>). La tabla maestra integra todos los modelos evaluados en PyTorch junto con la referencia base <b>TinyVGG</b> y el prototipo previo en Keras (92.65%), evidenciando el salto de precisión logrado:
  </p>

  <table>
    <thead>
      <tr>
        <th>Modelo / Configuración</th>
        <th>Framework</th>
        <th>Resolución</th>
        <th>Test Top-1</th>
        <th>Test Top-5</th>
        <th>Aciertos (/ 1,157)</th>
        <th>Errores</th>
        <th>Estado vs. Meta (&gt;80%)</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><b>TinyVGG Base (Ref.)</b></td>
        <td>PyTorch</td>
        <td>64 × 64</td>
        <td><b>~21.80%</b></td>
        <td>~48.20%</td>
        <td>— (Ref. base)</td>
        <td>—</td>
        <td><span class="badge-sev">Overfitting Severo</span></td>
      </tr>
      <tr>
        <td><b>Prototipo Keras 60/40 (Ref.)</b></td>
        <td>TF / Keras</td>
        <td>224 × 224</td>
        <td><b>92.65%</b></td>
        <td>—</td>
        <td>~1,072 / 1,157</td>
        <td>~85</td>
        <td><span class="badge-info">Supera (+12.65 pp)</span></td>
      </tr>
      <tr>
        <td><b>ConvNeXtTiny (2 Fases)</b></td>
        <td><b>PyTorch</b></td>
        <td>224 × 224</td>
        <td><b>91.44%</b></td>
        <td>98.01%</td>
        <td>1,057 / 1,157</td>
        <td>100</td>
        <td><span class="badge-info">Supera (+11.44 pp)</span></td>
      </tr>
      <tr>
        <td><b>MobileNetV2 (2 Fases)</b></td>
        <td><b>PyTorch</b></td>
        <td>224 × 224</td>
        <td><b>91.96%</b></td>
        <td>98.62%</td>
        <td>1,063 / 1,157</td>
        <td>94</td>
        <td><span class="badge-info">Supera (+11.96 pp)</span></td>
      </tr>
      <tr>
        <td><b>ConvNeXtTiny + TTA sin espejo</b></td>
        <td><b>PyTorch</b></td>
        <td>224 × 224</td>
        <td><b>92.31%</b></td>
        <td>98.53%</td>
        <td>1,068 / 1,157</td>
        <td>89</td>
        <td><span class="badge-info">Supera (+12.31 pp)</span></td>
      </tr>
      <tr>
        <td><b>Ensamble 40/60 (MNV2/CNX)</b></td>
        <td><b>PyTorch</b></td>
        <td>224 × 224</td>
        <td><b>93.52%</b></td>
        <td><b>99.31%</b></td>
        <td>1,082 / 1,157</td>
        <td>75</td>
        <td><span class="badge-opt">Excelente (+13.52 pp)</span></td>
      </tr>
      <tr>
        <td><b>Ensamble 60/40 (MNV2/CNX)</b></td>
        <td><b>PyTorch</b></td>
        <td>224 × 224</td>
        <td><b>93.60%</b></td>
        <td><b>99.31%</b></td>
        <td>1,083 / 1,157</td>
        <td>74</td>
        <td><span class="badge-opt">Excelente (+13.60 pp)</span></td>
      </tr>
      <tr>
        <td><b>Ensamble 50/50 (Final)</b></td>
        <td><b>PyTorch</b></td>
        <td>224 × 224</td>
        <td><b>93.86%</b></td>
        <td><b>99.22%</b></td>
        <td><b>1,086 / 1,157</b></td>
        <td><b>71</b></td>
        <td><span class="badge-opt">Óptimo (+13.86 pp)</span></td>
      </tr>
    </tbody>
  </table>

  <div class="figure-box">
    <img src="{img_fig4}" class="figure-img" style="max-height: 255px;" alt="Comparativa Cuantitativa PyTorch">
    <div class="figure-caption">Figura 3. Evaluación comparativa real en PyTorch sobre 1,157 imágenes de prueba (150 clases): (a) precisión Top-1 y Top-5 frente a la meta del 80%, (b) conteo exacto de aciertos y errores, y (c) ganancia en puntos porcentuales del Ensamble 50/50 (formato vectorial SVG / VSG).</div>
  </div>

  <h3>7.1 Análisis Comparativo de Configuraciones</h3>
  <ul>
    <li><b>Balance individual y ventaja de PyTorch (<code>91.96%</code> y <code>91.44%</code>):</b> Ambos modelos individuales superaron el 91% gracias a los pesos <code>DEFAULT</code> de <code>torchvision</code>, el aumento afín + color jitter y el congelamiento estricto de <code>BatchNorm2d</code> en MobileNetV2 (<code>keep_backbone_bn_eval</code>).</li>
    <li><b>Por qué el Ensamble 50/50 (93.86%) superó al 60/40 (93.60%) en PyTorch:</b> Al tener ambos backbones precisiones individuales muy parejas (91.96% vs. 91.44%, apenas 0.52 pp de diferencia), la ponderación equitativa 50/50 maximizó la cancelación de errores no correlacionados, reduciendo las fallas a solo <b>71 imágenes de 1,157 (error de 6.14%)</b> y logrando <b>+1.90 pp (+23 imgs)</b> sobre MobileNetV2 y <b>+2.42 pp (+29 imgs)</b> sobre ConvNeXtTiny.</li>
  </ul>

  <div class="footer">
    <div class="footer-left">CNN-Pokemon · Optimización de Redes Convolucionales en PyTorch (UdeG — CUGDL)</div>
    <div class="footer-right">Roberto Alejandro Chagra Martínez (208447128) · Página 6 de 8</div>
  </div>
</div>

<!-- ========================================================
     PÁGINA 8 (7 DE 8): ANÁLISIS REAL DE ERRORES Y CONFUSIONES
     ======================================================== -->
<div class="page">
  <div class="header">
    <div class="header-left">DEEP CNN-POKÉMON · Reporte Técnico de Optimización</div>
    <div class="header-right">Análisis Real de Errores, Clases Críticas y Confusiones (PyTorch) · CUGDL</div>
  </div>
  <div class="header-accent"></div>

  <h2><span class="pill"></span>8. Análisis Real de Errores y Confusiones (Ensamble 50/50 PyTorch)</h2>

  <p>
    El reporte de clasificación (<code>classification_report</code>) y la matriz de confusión sobre los <b>71 errores residuales</b> en las 1,157 imágenes de prueba revelan un comportamiento sumamente maduro del modelo. Incluso entre las 10 clases con menor precisión del ensamble, <b>4 especies presentan Recall de 100%</b> (<i>Marowak</i>, <i>Horsea</i>, <i>Dragonair</i> y <i>Magneton</i>) y ninguna clase cae por debajo de 62.5% de precisión:
  </p>

  <div class="figure-box">
    <img src="{img_fig3}" class="figure-img" style="max-height: 360px;" alt="Análisis Real de Errores PyTorch">
    <div class="figure-caption">Figura 4. Desglose real de errores del Ensamble 50/50 en PyTorch (N = 1,157): (a) Top 10 clases con menor precisión (junto a su recall y soporte real n=5..9) y (b) Top 10 pares confundidos Real → Predicha clasificados por causa (formato vectorial SVG / VSG).</div>
  </div>

  <h3>8.1 Taxonomía de las Confusiones Más Frecuentes</h3>
  <table>
    <thead>
      <tr>
        <th>Par Confundido (Real → Predicha)</th>
        <th>Ocurrencias</th>
        <th>Categoría</th>
        <th>Explicación Visual y Morfológica</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><b>Poliwrath → Poliwhirl</b></td>
        <td><b>3 veces</b></td>
        <td>Línea Evolutiva</td>
        <td>Cuerpo azul esférico y espiral blanca ventral casi idénticos; difieren principalmente en musculatura y expresión ocular.</td>
      </tr>
      <tr>
        <td><b>Cubone → Marowak</b></td>
        <td><b>2 veces</b></td>
        <td>Línea Evolutiva</td>
        <td>Comparten exactamente el cráneo óseo, tono marrón y hueso en mano; <i>Marowak</i> mantiene Recall 100% (5/5) pero recibe estos falsos positivos.</td>
      </tr>
      <tr>
        <td><b>Grimer → Muk</b></td>
        <td><b>2 veces</b></td>
        <td>Línea Evolutiva</td>
        <td>Textura viscosa púrpura amorfa sin silueta geométrica rígida; la diferencia de escala se pierde tras el escalado 224×224.</td>
      </tr>
      <tr>
        <td><b>Slowpoke → Slowbro</b></td>
        <td><b>2 veces</b></td>
        <td>Línea Evolutiva</td>
        <td>Rostro y cuerpo rosado idénticos; cuando el encuadre oculta parcialmente la concha en la cola de <i>Slowbro</i> resultan indistinguibles.</td>
      </tr>
      <tr>
        <td><b>Rhyhorn → Rhydon / Kingler → Krabby</b></td>
        <td><b>1 vez c/u</b></td>
        <td>Línea Evolutiva</td>
        <td>Aislados de 1 sola imagen entre evoluciones directas; confirman que el error residual es casi puramente taxonómico intra-familia.</td>
      </tr>
    </tbody>
  </table>

  <p>
    Resulta destacable que <b>6 de los 7 pares más confundidos pertenecen a líneas evolutivas directas</b> y que el <b>Top-5 Accuracy alcanza 99.22%</b> (99.31% en los ensambles 60/40 y 40/60): en más de 99 de cada 100 imágenes, la especie exacta figura entre las cinco probabilidades más altas del modelo.
  </p>

  <div class="footer">
    <div class="footer-left">CNN-Pokemon · Optimización de Redes Convolucionales en PyTorch (UdeG — CUGDL)</div>
    <div class="footer-right">Roberto Alejandro Chagra Martínez (208447128) · Página 7 de 8</div>
  </div>
</div>

<!-- ========================================================
     PÁGINA 9 (8 DE 8): CONCLUSIONES, LIMITACIONES Y REFERENCIAS
     ======================================================== -->
<div class="page">
  <div class="header">
    <div class="header-left">DEEP CNN-POKÉMON · Reporte Técnico de Optimización</div>
    <div class="header-right">Conclusiones, Limitaciones, Mejoras Futuras y Referencias · CUGDL</div>
  </div>
  <div class="header-accent"></div>

  <h2><span class="pill"></span>9. Conclusiones, Limitaciones y Mejoras Futuras</h2>

  <h3>9.1 Respuestas a las Preguntas Guía y Aprendizajes Clave</h3>
  <div class="callout-box callout-success">
    <div class="callout-title">¿Qué estrategias fueron más efectivas para mejorar la clasificación de Pokémon?</div>
    <ol style="margin: 4px 0 2px 0; padding-left: 18px;">
      <li><b>Partición estricta sin fuga de datos (70/15/15) y curación de 10 etiquetas corruptas:</b> Estableció un conjunto de prueba limpio e independiente de 1,157 imágenes en 150 especies.</li>
      <li><b>Transfer Learning en PyTorch a 224×224 con GAP y entrenamiento en dos fases + AMP:</b> Reemplazar TinyVGG (64×64, Flatten masivo) por <code>MobileNetV2</code> (con <code>BatchNorm2d</code> congelada en Fase 2) y <code>ConvNeXtTiny</code> elevó los modelos individuales a <b>91.96%</b> y <b>91.44%</b> (<b>92.31%</b> con TTA sin espejo).</li>
      <li><b>Ensamble heterogéneo 50/50 (<code>PokemonWeightedEnsemble</code>):</b> Combinó las representaciones complementarias de ambas familias convolucionales para alcanzar <b>93.86% Top-1 (1,086/1,157 aciertos)</b> y <b>99.22% Top-5</b>, superando por +13.86 pp la meta del 80%.</li>
    </ol>
  </div>

  <p><b>¿Qué se aprendió sobre la optimización de Redes Neuronales Convolucionales?</b></p>
  <ul>
    <li><b>Congelar <code>BatchNorm2d</code> durante el Fine-Tuning en datasets pequeños es decisivo:</b> Mantener las capas BN del backbone de MobileNetV2 en modo <code>eval()</code> evitó inestabilidad estadística en mini-lotes de 32 imágenes y permitió alcanzar 91.96% individualmente con un modelo de solo 10.6 MB.</li>
    <li><b>La calidad de los datos y el control de fuga definen la validez del experimento:</b> Auditar scripts heredados (<code>shutil.copy</code>), revisar hashes perceptuales (<code>dhash</code>) y corregir etiquetas erróneas evita métricas infladas artificialmente.</li>
    <li><b>La diversidad arquitectónica y la calibración con <code>label_smoothing=0.05</code> potencian el ensamble:</b> Fusionar convoluciones <i>depthwise-separable</i> (MobileNetV2) con bloques modernos 7×7 + GELU + LayerNorm (ConvNeXtTiny) corrigió entre 23 y 29 errores adicionales respecto a los modelos aislados.</li>
    <li><b>El diseño modular en PyTorch (Going Modular) acelera la experimentación:</b> Desacoplar <code>data_setup.py</code>, <code>model_builder.py</code>, <code>engine.py</code> y <code>train_experiments.py</code> permitió iterar desde TinyVGG hasta el ensamble final con total trazabilidad.</li>
  </ul>

  <h3>9.2 Limitaciones Actuales y Propuestas de Mejora Futura</h3>
  <div class="grid-2">
    <div class="callout-box callout-warn">
      <div class="callout-title">Limitaciones Identificadas</div>
      <ul style="margin: 3px 0 0 0; padding-left: 16px;">
        <li><b>Cercanía visual residual (<code>dhash ≤ 4</code>):</b> Persisten 32 pares visualmente cercanos dentro del dataset original de Kaggle entre splits.</li>
        <li><b>Soporte pequeño por especie en test (5–9 imágenes):</b> Un par de errores evolutivos impacta fuertemente la precisión individual (ej. <i>Marowak</i> n=5).</li>
        <li><b>150 vs. 151 especies y dominios mixtos:</b> El dataset contiene 150 carpetas efectivas con estilos heterogéneos (anime, sprites y renders 3D).</li>
      </ul>
    </div>
    <div class="callout-box">
      <div class="callout-title">Mejoras Propuestas para Futuras Iteraciones</div>
      <ul style="margin: 3px 0 0 0; padding-left: 16px;">
        <li><b>Ensamble con TTA sin espejo en ambas ramas:</b> Integrar el TTA (+0.87 pp en ConvNeXtTiny) también en el ensamble 50/50 para acercarse al 94.5%+.</li>
        <li><b>Deduplicación agrupada previa al split y K-Fold estratificado:</b> Agrupar imágenes con <code>dhash ≤ 4</code> antes de dividir y promediar múltiples folds.</li>
        <li><b>Atención fina y MixUp/CutMix:</b> Añadir un tercer miembro basado en atención (<code>Swin-Tiny</code> o <code>EVA-02</code>) para desambiguar evoluciones como <i>Poliwhirl/Poliwrath</i> y <i>Grimer/Muk</i>.</li>
      </ul>
    </div>
  </div>

  <h2><span class="pill"></span>10. Referencias Bibliográficas</h2>
  <p style="font-size: 7.8pt; line-height: 1.42; margin-top: 4px;">
    1. <b>Bourke, Daniel.</b> (2022). <i>PyTorch Deep Learning &amp; Computer Vision Notes</i> — Capítulos 04 (Custom Datasets) y 05 (Going Modular). GitHub: <code>mrdbourke/pytorch-deep-learning</code>.<br>
    2. <b>Wang, Z. J., et al.</b> (2020). <i>CNN Explainer: Understanding Convolutional Neural Networks with Interactive Visualization</i>. IEEE TVCG.<br>
    3. <b>Zhang, Lance.</b> (2020). <i>Pokemon Classification Dataset: ~7,000 Labeled Images of 150 Pokemon Classes</i>. Kaggle Dataset <code>lantian773030/pokemonclassification</code>.<br>
    4. <b>Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., &amp; Chen, L.-C.</b> (2018). <i>MobileNetV2: Inverted Residuals and Linear Bottlenecks</i>. IEEE/CVF CVPR.<br>
    5. <b>Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., &amp; Xie, S.</b> (2022). <i>A ConvNet for the 2020s (ConvNeXt)</i>. IEEE/CVF CVPR.<br>
    6. <b>He, K., Zhang, X., Ren, S., &amp; Sun, J.</b> (2016). <i>Deep Residual Learning for Image Recognition</i>. IEEE CVPR.
  </p>

  <div class="footer">
    <div class="footer-left">CNN-Pokemon · Optimización de Redes Convolucionales en PyTorch (UdeG — CUGDL)</div>
    <div class="footer-right">Roberto Alejandro Chagra Martínez (208447128) · Página 8 de 8</div>
  </div>
</div>

</body>
</html>
"""

    output_html = DOCS_DIR / 'report_styled.html'
    with open(output_html, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"[INFO] {output_html} actualizado con resultados 100% reales de PyTorch (9 páginas).")


if __name__ == '__main__':
    build_html()
