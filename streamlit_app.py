"""Run with: python -m streamlit run streamlit_app.py"""

from pathlib import Path

import streamlit as st

from src.web_prediction import (WebCnnPredictor, WebSvmPredictor, decode_photo,
                                prepare_photo)

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="ISL Sign Studio", page_icon="\u270b", layout="wide")


@st.cache_resource(show_spinner=False)
def svm_predictor():
    return WebSvmPredictor()


@st.cache_resource(show_spinner=False)
def cnn_predictor(noise_level):
    return WebCnnPredictor(noise_level)


def show_result(result):
    with st.container(border=True):
        st.markdown(f"**{result['model']} prediction**")
        st.metric("Predicted sign", result["label"])
        score = result["score"]
        st.markdown(f"{result['score_name']}: **{'Unavailable' if score is None else f'{score:.1%}'}**")
        st.caption(f"Training-label noise: {result['noise_level']}%")


def prediction_page(model_choice, noise_level):
    st.subheader("Upload a hand-sign photo")
    st.write("Choose a clear photo with your full hand visible. The models recognize A\u2013Z and 0\u20139.")
    uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "bmp", "webp"],
                                key="hand_photo")
    if uploaded is None:
        st.info("Upload a photo, then select Predict sign.")
        return
    try:
        preview = decode_photo(uploaded.getvalue())
    except ValueError as error:
        st.error(str(error))
        return

    photo_column, result_column = st.columns([1.1, 1], gap="large")
    with photo_column:
        st.image(preview, caption="Your uploaded photo", use_column_width=True)
    with result_column:
        st.markdown("### Prediction")
        st.caption(f"{model_choice} \u00b7 {noise_level}% training-label noise")
        if not st.button("Predict sign", type="primary", use_container_width=True):
            return
        with st.spinner("Reading the hand sign..."):
            try:
                prepared = prepare_photo(preview)
            except (ValueError, RuntimeError, OSError) as error:
                st.error(str(error))
                return
            results = []
            models = ("SVM", "CNN") if model_choice == "Compare both" else (model_choice,)
            for name in models:
                try:
                    result = (svm_predictor().predict(prepared, noise_level) if name == "SVM"
                              else cnn_predictor(noise_level).predict(prepared))
                except (ValueError, RuntimeError, OSError) as error:
                    st.error(f"{name}: {error}")
                else:
                    results.append(result)
                    show_result(result)
        if len(results) == 2:
            if results[0]["label"] == results[1]["label"]:
                st.success(f"Both models predict {results[0]['label']}.")
            else:
                st.info("The models predict different signs. Compare the results above.")
        if results:
            st.caption("SVM confidence is calibrated. CNN scores are uncalibrated and are not directly comparable.")
            with st.expander("View the processed hand image"):
                st.image(prepared.preprocessed, caption="Processed hand with detected landmarks", width=256)


def evaluation_page():
    st.subheader("Model evaluation")
    st.write("Explore the saved experiments at 0%, 10%, and 20% training-label noise.")
    graphs = {
        "SVM vs CNN \u2014 overall accuracy": "CNN_Experiments/graphs/svm_cnn_comparison.png",
        "SVM vs CNN \u2014 unseen signers": "CNN_Experiments/graphs/held_out_signer_accuracy.png",
        "SVM vs CNN \u2014 A\u2013Z on unseen signers": "CNN_Experiments/graphs/alphabet_accuracy_held_out.png",
        "CNN \u2014 training and validation loss": "CNN_Experiments/graphs/training_curves.png",
        "SVM \u2014 overall accuracy": "SVM_Experiments/accuracy_graphs/overall_accuracy.png",
        "SVM \u2014 per-letter accuracy": "SVM_Experiments/accuracy_graphs/alphabet_accuracy_panels.png",
        "SVM \u2014 confusion matrix, 0% noise": "SVM_Experiments/slide_examples/05_confusion_noise_0.png",
        "SVM \u2014 confusion matrix, 10% noise": "SVM_Experiments/slide_examples/06_confusion_noise_10.png",
        "SVM \u2014 confusion matrix, 20% noise": "SVM_Experiments/slide_examples/07_confusion_noise_20.png",
    }
    selected = st.selectbox("Choose a graph", tuple(graphs), key="evaluation_graph")
    path = ROOT / graphs[selected]
    if path.is_file():
        st.image(str(path), caption=selected, use_column_width=True)
    else:
        st.info("This graph has not been generated in this checkout.")
    st.caption("Original-split accuracy includes duplicate overlap. Unseen-signer accuracy is much lower for both models.")
    for label, relative in (("Download SVM report", "SVM_Experiments/accuracy_graphs/svm_accuracy_report.pdf"),
                            ("Download comparison report", "CNN_Experiments/graphs/cnn_svm_report.pdf")):
        report = ROOT / relative
        if report.is_file():
            st.download_button(label, report.read_bytes(), file_name=report.name, mime="application/pdf")


def main():
    st.title("ISL Sign Studio")
    st.write("Upload a hand sign. Choose a model. See its prediction.")
    with st.sidebar:
        st.header("Prediction settings")
        model_choice = st.selectbox("Model", ("SVM", "CNN", "Compare both"), key="model_choice")
        noise_level = st.selectbox("Training-label noise", (0, 10, 20),
                                   format_func=lambda value: f"{value}%", key="noise_level")
        st.caption("Noise is the percentage of intentionally incorrect labels used during training.")
        st.divider()
        st.caption("36 signs: A\u2013Z and 0\u20139. Predictions use the saved original-split models.")
        st.caption("Photos stay in memory for prediction and are not added to the training dataset.")
    predict_tab, evaluation_tab = st.tabs(["Predict a sign", "Evaluation graphs"])
    with predict_tab:
        prediction_page(model_choice, noise_level)
    with evaluation_tab:
        evaluation_page()


if __name__ == "__main__":
    main()
