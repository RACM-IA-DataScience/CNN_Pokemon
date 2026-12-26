"""Interfaz en Streamlit para el clasificador CNN de Pokémon (Gen 1) en PyTorch."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inference import MODEL_OPTIONS, MODELS_DIR, PokemonCNNPredictor, Prediction
from pokemon_data import TYPE_COLORS, get_pokemon_info

st.set_page_config(
    page_title="CNN Pokémon — Clasificador PyTorch (150 Especies)",
    page_icon="⚡",
    layout="wide",
)

CUSTOM_CSS = """
<style>
.top-card {
    padding: 1.25rem 1.5rem;
    border-radius: 14px;
    border: 1px solid rgba(128, 128, 128, 0.28);
    background: linear-gradient(135deg, rgba(239, 83, 80, 0.09), rgba(59, 130, 246, 0.09));
    margin-bottom: 1rem;
}
.poke-number {
    font-size: 0.9rem;
    font-weight: 600;
    opacity: 0.72;
    letter-spacing: 0.04em;
}
.poke-title {
    font-size: 2rem;
    font-weight: 800;
    margin: 0.1rem 0 0.5rem 0;
}
.type-badge {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    color: #ffffff;
    font-size: 0.8rem;
    font-weight: 700;
    margin-right: 0.4rem;
    text-shadow: 0 1px 2px rgba(0, 0, 0, 0.25);
}
.conf-row {
    margin-bottom: 0.75rem;
}
.conf-header {
    display: flex;
    justify-content: space-between;
    font-size: 0.95rem;
    margin-bottom: 0.25rem;
}
.conf-track {
    width: 100%;
    height: 12px;
    border-radius: 999px;
    background-color: rgba(128, 128, 128, 0.2);
    overflow: hidden;
}
.conf-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.3s ease;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Cargando checkpoints PyTorch entrenados desde models/...")
def load_predictor() -> PokemonCNNPredictor:
    return PokemonCNNPredictor(models_dir=MODELS_DIR)


def render_type_badges(types: tuple[str, ...]) -> str:
    badges = []
    for poke_type in types:
        color = TYPE_COLORS.get(poke_type, "#777777")
        safe_type = html.escape(poke_type)
        badges.append(
            f'<span class="type-badge" style="background-color: {color};">{safe_type}</span>'
        )
    return "".join(badges)


def render_top_prediction_card(pred: Prediction, elapsed_ms: float) -> None:
    safe_dex = html.escape(f"Pokédex {pred.info.dex_label}")
    safe_name = html.escape(pred.info.display_name)
    badges_html = render_type_badges(pred.info.types)
    pct = pred.confidence * 100

    st.markdown(
        f"""
        <div class="top-card">
            <div class="poke-number">{safe_dex}</div>
            <div class="poke-title">{safe_name}</div>
            <div>{badges_html}</div>
            <div style="margin-top: 0.85rem; font-size: 1.05rem;">
                Confianza: <strong>{pct:.2f}%</strong>
                <span style="opacity: 0.65; font-size: 0.85rem; margin-left: 0.75rem;">
                    ({elapsed_ms:.0f} ms)
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_confidence_bars(predictions: list[Prediction]) -> None:
    for rank, pred in enumerate(predictions, start=1):
        pct = pred.confidence * 100
        bar_color = "#EF5350" if rank == 1 else "#3B82F6"
        label = html.escape(
            f"{rank}. {pred.info.dex_label} {pred.info.display_name}"
        )

        st.markdown(
            f"""
            <div class="conf-row">
                <div class="conf-header">
                    <span><strong>{label}</strong></span>
                    <span><strong>{pct:.2f}%</strong></span>
                </div>
                <div class="conf-track">
                    <div class="conf-fill" style="width: {min(pct, 100):.2f}%; background-color: {bar_color};"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    banner_path = ROOT_DIR / "assets" / "banner.png"
    if banner_path.exists():
        st.image(str(banner_path), width="stretch")

    st.title("⚡ Clasificador CNN de los 150 Pokémon (PyTorch)")
    st.caption(
        "Interfaz conectada directamente a tus modelos entrenados en PyTorch "
        "(MobileNetV2 + ConvNeXtTiny · Ensamble Softmax 50/50 · 93.86% Top-1 / 99.22% Top-5)."
    )

    try:
        predictor = load_predictor()
    except Exception as exc:
        st.error(
            "No se pudieron cargar los checkpoints locales de PyTorch.\n\n"
            f"Detalle: `{exc}`"
        )
        return

    with st.sidebar:
        st.header("Configuración del Modelo")
        available_modes = predictor.available_modes
        selected_mode = st.selectbox(
            "Modelo de inferencia",
            options=available_modes,
            format_func=lambda key: MODEL_OPTIONS[key]["label"],
            index=0,
        )
        mode_meta = MODEL_OPTIONS[selected_mode]
        st.caption(f"**Benchmark test curado:** {mode_meta['metrics']}")
        st.caption(mode_meta["description"])

        use_tta = st.toggle(
            "Activar TTA sin espejo (zoom central 92%)",
            value=False,
            help="Promedia la imagen original con un recorte central al 92% (idéntico a src/engine.py).",
        )

        st.divider()
        top_k = st.slider(
            "Cantidad de predicciones (Top-K)",
            min_value=3,
            max_value=10,
            value=5,
            step=1,
        )
        low_conf_threshold = st.slider(
            "Umbral de alerta de baja confianza (%)",
            min_value=10,
            max_value=90,
            value=45,
            step=5,
            help="Muestra un aviso si la predicción principal queda por debajo de este porcentaje.",
        )

        st.divider()
        st.subheader("Estado local")
        device_label = (
            "GPU (CUDA)"
            if predictor.device.type == "cuda"
            else ("Apple Silicon (MPS)" if predictor.device.type == "mps" else "CPU")
        )
        st.markdown(f"- **Dispositivo:** `{device_label}`")
        st.markdown(f"- **Especies entrenadas:** `{predictor.num_classes}`")
        st.markdown(
            f"- **MobileNetV2:** `{'Cargado' if predictor.model_mnv2 else 'No encontrado'}`"
        )
        st.markdown(
            f"- **ConvNeXtTiny:** `{'Cargado' if predictor.model_cnx else 'No encontrado'}`"
        )

        with st.expander("Ver las 150 especies soportadas"):
            search_term = st.text_input("Filtrar por nombre", placeholder="Ej. Pikachu")
            rows = []
            for raw_cls in predictor.class_names:
                info = get_pokemon_info(raw_cls)
                if not search_term or search_term.lower() in info.display_name.lower():
                    rows.append(
                        {
                            "Pokédex": info.dex_label,
                            "Pokémon": info.display_name,
                            "Tipo(s)": " / ".join(info.types),
                        }
                    )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    uploaded_file = st.file_uploader(
        "Sube la imagen de un Pokémon (1.ª Generación)",
        type=["png", "jpg", "jpeg", "webp"],
        help="Formatos admitidos: PNG, JPG, JPEG y WEBP. Se reescala automáticamente a 224×224 con normalización ImageNet.",
    )

    if uploaded_file is None:
        st.info(
            "Arrastra y suelta una imagen arriba (o haz clic en **Browse files**) "
            "para clasificar al Pokémon con tu modelo PyTorch y ver el ranking Top-K con barras de confianza."
        )
        return

    try:
        image = Image.open(uploaded_file)
        image.load()
    except (UnidentifiedImageError, OSError):
        st.error("El archivo subido no es una imagen válida. Intenta con PNG, JPG o WEBP.")
        return

    col_img, col_pred = st.columns([1, 1.25], gap="large")

    with col_img:
        st.subheader("Imagen cargada")
        st.image(image, width="stretch")
        st.caption(
            f"Archivo: `{uploaded_file.name}` · Tamaño original: {image.width}×{image.height} px · Modo: {image.mode}"
        )

    with col_pred:
        st.subheader("Resultado de la identificación")
        with st.spinner("Ejecutando inferencia en PyTorch..."):
            result = predictor.predict(
                image=image,
                mode=selected_mode,
                top_k=top_k,
                use_tta=use_tta,
            )

        top_pred = result.predictions[0]
        render_top_prediction_card(top_pred, elapsed_ms=result.elapsed_ms)

        if top_pred.confidence * 100 < low_conf_threshold:
            st.warning(
                f"La confianza es baja ({top_pred.confidence * 100:.1f}%). "
                "Es posible que la imagen tenga demasiado fondo, esté borrosa o no pertenezca a las 150 especies entrenadas."
            )

        st.markdown(f"#### Top-{len(result.predictions)} predicciones")
        render_confidence_bars(result.predictions)

        if result.mnv2_top1 is not None and result.cnx_top1 is not None:
            st.markdown("#### Voto individual de cada arquitectura del ensamble")
            m_col, c_col = st.columns(2)
            with m_col:
                st.metric(
                    label="MobileNetV2 (Top-1)",
                    value=result.mnv2_top1.info.display_name,
                    delta=f"{result.mnv2_top1.confidence * 100:.2f}%",
                )
            with c_col:
                st.metric(
                    label="ConvNeXtTiny (Top-1)",
                    value=result.cnx_top1.info.display_name,
                    delta=f"{result.cnx_top1.confidence * 100:.2f}%",
                )

        with st.expander("Ver tabla detallada de probabilidades"):
            table_data = [
                {
                    "Posición": idx,
                    "Pokédex": p.info.dex_label,
                    "Pokémon": p.info.display_name,
                    "Clase dataset": p.raw_label,
                    "Tipo(s)": " / ".join(p.info.types) if p.info.types else "—",
                    "Confianza (%)": round(p.confidence * 100, 2),
                }
                for idx, p in enumerate(result.predictions, start=1)
            ]
            st.dataframe(
                pd.DataFrame(table_data),
                width="stretch",
                hide_index=True,
            )


if __name__ == "__main__":
    main()
