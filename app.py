import os
from pathlib import Path

import streamlit as st
from PIL import Image

from llm.assistant import ask_llm, llm_enabled
from utils.history import add_to_history, render_history
from utils.labels import format_label, load_class_names
from utils.predict import load_model_cached, predict_pil_image
from utils.recommendations import confidence_tier, render_recommendations
from utils.styles import APP_TITLE, MODEL_VERSION, inject_css


st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def render_header() -> None:
    st.markdown(
        f"""
        <div class='hero-wrap'>
            <div class='brand-row'>
                <div class='brand-mark'>🌿</div>
                <div>
                    <div class='hero-title'>{APP_TITLE}</div>
                    <div class='hero-subtitle'>Smart crop disease detection powered by your {MODEL_VERSION} classifier.</div>
                </div>
            </div>
            <div class='hero-meta'>
                <span class='status-chip status-live'>Model v1 active</span>
                <span class='status-chip'>224×224 input</span>
                <span class='status-chip'>Top-3 analysis</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(model_path_default: str, class_names_path_default: str):
    with st.sidebar:
        st.markdown("## Settings")
        model_path = st.text_input("Model path", value=model_path_default)
        class_names_path = st.text_input("Class names path", value=class_names_path_default)
        st.markdown("---")
        st.markdown("### Status")
        st.markdown(
            "<div class='sidebar-card'><strong>Model</strong><br><span class='small-muted'>EfficientNetB0 classifier loaded on demand.</span></div>",
            unsafe_allow_html=True,
        )
        if llm_enabled():
            st.success("LLM assistant enabled")
        else:
            st.info("LLM assistant disabled")
        st.caption("Add OPENAI_API_KEY later when you want the assistant enabled.")
    return model_path, class_names_path


def render_prediction_banner(prediction: dict) -> None:
    plant, disease = format_label(prediction["class_name"])
    confidence = float(prediction["confidence"])
    tier, dot = confidence_tier(confidence)
    badge_cls = "high" if confidence >= 0.90 else "medium" if confidence >= 0.70 else "low"
    summary = (
        f"No disease signs were detected for this {plant.lower()} leaf."
        if "healthy" in disease.lower()
        else f"The image pattern is most consistent with <strong>{disease}</strong> on <strong>{plant.lower()}</strong>."
    )
    st.markdown(
        f"""
        <div class='diagnosis-card'>
            <div class='diagnosis-top'>
                <div>
                    <div class='section-kicker'>Diagnosis</div>
                    <div class='diagnosis-title'>{plant} — {disease}</div>
                    <div class='diagnosis-subtitle'>{summary}</div>
                </div>
                <div class='confidence-pill {badge_cls}'>{dot} {tier} · {confidence:.1%}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_top_predictions(top_results: list[dict]) -> None:
    st.markdown("<div class='section-label'>Top predictions</div>", unsafe_allow_html=True)
    cols = st.columns(len(top_results), gap="small")
    for col, item in zip(cols, top_results):
        plant, disease = format_label(item["class_name"])
        confidence = float(item["confidence"])
        col.markdown(
            f"""
            <div class='mini-stat-card'>
                <div class='mini-stat-label'>{plant}</div>
                <div class='mini-stat-title'>{disease}</div>
                <div class='mini-stat-value'>{confidence:.1%}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_placeholder() -> None:
    st.markdown(
        """
        <div class='diagnosis-empty'>
            <div class='empty-icon'>🩺</div>
            <div class='empty-title'>Diagnosis will appear here</div>
            <div class='empty-copy'>Upload a clear crop leaf image, then click <strong>Analyze image</strong> to see the prediction, confidence, and recommended next steps.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_css()

    model_path, class_names_path = render_sidebar(
        os.getenv("AGRI_MODEL_PATH", "model/plant_disease_best.keras"),
        os.getenv("AGRI_CLASS_NAMES_PATH", "model/class_names.json"),
    )
    class_names = load_class_names(class_names_path)

    render_header()

    left, right = st.columns([0.98, 1.12], gap="large")

    with left:
        st.markdown("<div class='card-shell'>", unsafe_allow_html=True)
        st.markdown("<div class='card-title'>Start a New Scan</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='card-subtitle'>Upload a clear image of one leaf. Avoid blurry photos, distant shots, or non-plant objects.</div>",
            unsafe_allow_html=True,
        )

        uploaded_file = st.file_uploader(
            "Upload leaf image",
            type=["jpg", "jpeg", "png"],
            label_visibility="visible",
        )
        camera_file = st.camera_input("Or use your camera")

        chosen_file = camera_file or uploaded_file
        image = None
        if chosen_file is not None:
            image = Image.open(chosen_file).convert("RGB")
            st.image(image, use_container_width=True)

        analyze = st.button("Analyze image", type="primary", use_container_width=True, disabled=image is None)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown("<div class='card-shell'>", unsafe_allow_html=True)
        st.markdown("<div class='card-title'>Diagnosis & Analysis</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='card-subtitle'>See the top prediction, confidence level, and suggested next steps.</div>",
            unsafe_allow_html=True,
        )

        if analyze and image is not None:
            if not Path(model_path).exists():
                st.error(f"Model file not found: {model_path}")
            else:
                with st.spinner("Analyzing image..."):
                    model = load_model_cached(model_path)
                    top_results = predict_pil_image(image, model, class_names, top_k=3)
                    prediction = top_results[0]
                    add_to_history(image, prediction)
                st.session_state["latest_prediction"] = prediction
                st.session_state["latest_top_results"] = top_results

        prediction = st.session_state.get("latest_prediction")
        top_results = st.session_state.get("latest_top_results")

        if prediction and top_results:
            render_prediction_banner(prediction)
            if float(prediction["confidence"]) < 0.70:
                st.warning("Low-confidence result. Retake the photo with better lighting and keep a single leaf centered in frame.")
            render_top_predictions(top_results)

            tabs = st.tabs(["Recommended actions", "Why this result", "AI assistant"])
            with tabs[0]:
                render_recommendations(prediction["class_name"])
            with tabs[1]:
                plant, disease = format_label(prediction["class_name"])
                st.markdown(
                    f"""
                    <div class='info-card'>
                        <strong>How the model decided</strong><br><br>
                        The image was resized to 224×224 and passed through your {MODEL_VERSION} model. The app then ranked all classes and displayed the highest-probability result. The current best match is <strong>{disease}</strong> on <strong>{plant}</strong>.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with tabs[2]:
                if "chat_messages" not in st.session_state:
                    st.session_state.chat_messages = []
                if not llm_enabled():
                    st.info("Add OPENAI_API_KEY to enable the Agri Assistant.")
                else:
                    for msg in st.session_state.chat_messages:
                        with st.chat_message(msg["role"]):
                            st.markdown(msg["content"])
                    prompt = st.chat_input("Ask about treatment, prevention, or severity")
                    if prompt:
                        st.session_state.chat_messages.append({"role": "user", "content": prompt})
                        with st.chat_message("user"):
                            st.markdown(prompt)
                        with st.chat_message("assistant"):
                            with st.spinner("Thinking..."):
                                answer = ask_llm(prompt, prediction, top_results)
                            st.markdown(answer)
                        st.session_state.chat_messages.append({"role": "assistant", "content": answer})
        else:
            render_placeholder()
        st.markdown("</div>", unsafe_allow_html=True)

    bottom_left, bottom_right = st.columns([0.95, 1.15], gap="large")
    with bottom_left:
        st.markdown("<div class='card-shell compact'>", unsafe_allow_html=True)
        st.markdown("<div class='card-title'>Recent scans</div>", unsafe_allow_html=True)
        render_history()
        st.markdown("</div>", unsafe_allow_html=True)
    with bottom_right:
        st.markdown("<div class='card-shell compact'>", unsafe_allow_html=True)
        st.markdown("<div class='card-title'>Model notes</div>", unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class='info-grid'>
                <div class='info-card'><strong>Architecture</strong><br><span class='small-muted'>{MODEL_VERSION}</span></div>
                <div class='info-card'><strong>Input size</strong><br><span class='small-muted'>224 × 224 RGB</span></div>
                <div class='info-card'><strong>Prediction view</strong><br><span class='small-muted'>Top-3 classes with confidence</span></div>
                <div class='info-card'><strong>Use guidance</strong><br><span class='small-muted'>Use clear, well-lit images of a single leaf.</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
