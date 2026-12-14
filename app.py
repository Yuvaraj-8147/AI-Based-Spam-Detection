"""Streamlit web application for Transformer-Based SMS Spam Detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from data_loader import load_raw_dataset
from pipeline import SpamPredictor
from preprocessing import preprocess_for_transformer
from utils import (
    DEFAULT_CSV_PATH,
    EMBEDDINGS_META_PATH,
    EMBEDDINGS_NPY_PATH,
    FIGURES_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    load_json,
)

st.set_page_config(
    page_title="SMS Spam Detection | DistilBERT + ML",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.metric-card {
    background: linear-gradient(135deg, #f8fafc 0%, #eef2f7 100%);
    border: 1px solid #d9e2ec;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
}
.metric-label {
    font-size: 0.85rem;
    font-weight: 600;
    color: #486581;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.25rem;
}
.metric-value {
    font-size: 1.9rem;
    font-weight: 700;
    color: #102a43;
    line-height: 1.2;
}
.metric-sub {
    font-size: 0.8rem;
    color: #627d98;
    margin-top: 0.3rem;
}
.result-spam {
    background-color: #fff1f2;
    border: 2px solid #e11d48;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    color: #881337;
}
.result-ham {
    background-color: #ecfdf5;
    border: 2px solid #059669;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    color: #064e3b;
}
.arch-box {
    background: #f8fafc;
    border: 1.5px solid #cbd5e1;
    border-radius: 10px;
    padding: 0.75rem 1.1rem;
    text-align: center;
    font-weight: 600;
    color: #0f172a;
    max-width: 480px;
    margin: 0.25rem auto;
}
.arch-arrow {
    text-align: center;
    font-size: 1.35rem;
    font-weight: 700;
    color: #2563eb;
    margin: 0.1rem 0;
}
[data-testid="stSidebar"] {
    background-color: #e5e7eb;
}
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p {
    color: #1f2937;
}
[data-testid="stSidebar"] [role="radiogroup"] label {
    background-color: #d1d5db;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    margin: 0.2rem 0;
    padding: 0.35rem 0.55rem;
    transition: background-color 0.15s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background-color: #cbd5e1;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background-color: #9ca3af;
    border-color: #6b7280;
}
[data-testid="stSidebar"] input[type="radio"] {
    accent-color: #4b5563;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data
def load_artifacts_metadata() -> dict[str, Any]:
    """Load precomputed EDA summary, evaluation results, and comparison CSV."""
    eda_path = REPORTS_DIR / "eda_summary.json"
    eval_path = REPORTS_DIR / "evaluation_results.json"
    comp_path = REPORTS_DIR / "model_comparison.csv"
    best_meta_path = MODELS_DIR / "best_model_meta.json"

    missing: list[str] = []
    for path in (eda_path, eval_path, comp_path, best_meta_path):
        if not path.exists():
            missing.append(str(path))

    if missing:
        return {"ready": False, "missing": missing}

    return {
        "ready": True,
        "eda": load_json(eda_path),
        "evaluation": load_json(eval_path),
        "comparison_df": pd.read_csv(comp_path),
        "best_meta": load_json(best_meta_path),
        "embeddings_meta": load_json(EMBEDDINGS_META_PATH)
        if EMBEDDINGS_META_PATH.exists()
        else {},
    }


@st.cache_data
def load_cleaned_dataframe() -> pd.DataFrame | None:
    """Load cleaned SMS dataframe from disk without triggering training."""
    if not DEFAULT_CSV_PATH.exists():
        return None
    raw_df, _ = load_raw_dataset(data_path=DEFAULT_CSV_PATH, auto_download=False)
    clean_df, _ = preprocess_for_transformer(raw_df)
    clean_df["char_len"] = clean_df["message"].str.len()
    clean_df["word_count"] = clean_df["message"].str.split().str.len()
    return clean_df


@st.cache_resource
def load_predictor() -> SpamPredictor:
    """Load DistilBERT embedder and saved classifiers once per Streamlit session."""
    return SpamPredictor(models_dir=MODELS_DIR)


def render_metric_card(label: str, value: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dashboard_overview(artifacts: dict[str, Any]) -> None:
    st.title("Transformer-Based SMS Spam Detection")
    st.caption(
        "Contextual DistilBERT embeddings (`distilbert-base-uncased`) paired with "
        "Logistic Regression, Support Vector Machine (SVM), and Random Forest classifiers."
    )

    eda = artifacts["eda"]
    cleaned = eda["cleaned_dataset"]
    raw = eda["raw_dataset"]
    eval_data = artifacts["evaluation"]
    best_model = eval_data["best_model"]
    split_info = eval_data["split_info"]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card(
            "Total Messages",
            f"{cleaned['total_messages']:,}",
            f"Raw UCI rows: {raw['raw_total_rows']:,} ({eda['cleaning_stats']['duplicates_removed']:,} duplicates removed)",
        )
    with col2:
        render_metric_card(
            "Spam Messages",
            f"{cleaned['spam_messages']:,}",
            f"{cleaned['spam_percentage']:.2f}% of unique SMS | Raw: {raw['raw_spam_count']:,}",
        )
    with col3:
        render_metric_card(
            "Ham Messages",
            f"{cleaned['ham_messages']:,}",
            f"{cleaned['ham_percentage']:.2f}% of unique SMS | Raw: {raw['raw_ham_count']:,}",
        )
    with col4:
        render_metric_card(
            "Best Model Accuracy",
            f"{best_model['accuracy'] * 100:.2f}%",
            f"{best_model['model_name']} (Spam F1: {best_model['f1_score']:.4f})",
        )

    st.markdown("---")
    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Experiment Snapshot")
        st.dataframe(artifacts["comparison_df"], width="stretch", hide_index=True)
        st.info(
            f"**Selected Best Model:** `{best_model['model_name']}` based on **Spam-class F1-score** "
            f"(`{best_model['f1_score']:.4f}`), achieving Precision `{best_model['precision']:.4f}` "
            f"and Recall `{best_model['recall']:.4f}` on the held-out stratified 20% test set "
            f"({split_info['test_size']:,} messages: {split_info['test_ham']:,} Ham, "
            f"{split_info['test_spam']:,} Spam)."
        )
    with right:
        st.subheader("Key Dataset Findings")
        for obs in eda["observations"]:
            st.markdown(f"- {obs}")


def render_dataset_analysis(artifacts: dict[str, Any]) -> None:
    st.title("Dataset Analysis & Exploratory Data Analysis (EDA)")
    eda = artifacts["eda"]
    raw = eda["raw_dataset"]
    cleaning = eda["cleaning_stats"]
    cleaned = eda["cleaned_dataset"]
    length_stats = eda["length_stats"]

    st.subheader("1. Dataset Statistics (Calculated Dynamically)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw Loaded Messages", f"{raw['raw_total_rows']:,}")
    c2.metric("Duplicates Removed", f"{cleaning['duplicates_removed']:,}")
    c3.metric("Unique Clean Messages", f"{cleaned['total_messages']:,}")
    c4.metric("Spam-to-Ham Ratio", f"{cleaned['spam_to_ham_ratio']:.4f}")

    st.markdown(
        f"**Class Balance:** `{cleaned['ham_messages']:,}` Ham ({cleaned['ham_percentage']:.2f}%) "
        f"vs. `{cleaned['spam_messages']:,}` Spam ({cleaned['spam_percentage']:.2f}%). "
        f"Missing/invalid rows removed: `{cleaning['missing_or_invalid_removed']}`."
    )

    st.subheader("2. Class Distribution & Message Length Analysis")
    fig_col1, fig_col2 = st.columns([1, 1.4])
    class_fig = FIGURES_DIR / "class_distribution.png"
    len_fig = FIGURES_DIR / "message_length_distribution.png"
    with fig_col1:
        if class_fig.exists():
            st.image(str(class_fig), caption="Spam vs. Ham Distribution", width="stretch")
    with fig_col2:
        if len_fig.exists():
            st.image(str(len_fig), caption="Message Length Distribution (Ham vs. Spam)", width="stretch")

    st.markdown("**Message Length Summary (Characters & Words):**")
    len_df = pd.DataFrame(
        [
            {"Subset": "Overall", **length_stats["overall"]},
            {"Subset": "Ham (Not Spam)", **length_stats["ham"]},
            {"Subset": "Spam", **length_stats["spam"]},
        ]
    )
    st.dataframe(len_df, width="stretch", hide_index=True)

    st.subheader("3. Most Frequent Words (Separate EDA Preprocessing)")
    st.caption(
        "Stopword removal and lowercasing are applied strictly for EDA word frequency charts "
        "and are NOT applied to DistilBERT inputs."
    )
    words_fig = FIGURES_DIR / "top_words_comparison.png"
    if words_fig.exists():
        st.image(str(words_fig), caption="Most Frequent Words in Spam vs. Ham SMS", width="stretch")

    w1, w2 = st.columns(2)
    with w1:
        st.markdown("**Top 15 Spam Words**")
        st.dataframe(pd.DataFrame(eda["top_spam_words"]), width="stretch", hide_index=True)
    with w2:
        st.markdown("**Top 15 Ham Words**")
        st.dataframe(pd.DataFrame(eda["top_ham_words"]), width="stretch", hide_index=True)

    st.subheader("4. Observations")
    for obs in eda["observations"]:
        st.markdown(f"- {obs}")

    clean_df = load_cleaned_dataframe()
    if clean_df is not None:
        with st.expander("Preview Cleaned Dataset Samples"):
            st.dataframe(
                clean_df[["label", "label_id", "char_len", "word_count", "message"]].head(25),
                width="stretch",
                hide_index=True,
            )


def render_sms_prediction(artifacts: dict[str, Any]) -> None:
    st.title("SMS Spam Prediction")
    st.markdown(
        "Enter an SMS message below or pick an example. The message is preprocessed while preserving "
        "context, converted into a 768-dimensional embedding via **DistilBERT**, and classified by the saved ML model."
    )

    if "sms_input" not in st.session_state:
        st.session_state["sms_input"] = ""

    examples = {
        "Spam Example 1": "Congratulations! You have won a free prize. Call now to claim.",
        "Ham Example 1": "Hey, are we meeting tomorrow?",
        "Spam Example 2": "URGENT! Your mobile number has won £2000 cash. Call 09061701461 now to claim your reward!",
        "Ham Example 2": "Can you pick up some milk on your way home? Thanks!",
    }

    st.markdown("**Quick Example SMS Messages:**")
    btn_cols = st.columns(len(examples))
    for col, (btn_label, text) in zip(btn_cols, examples.items()):
        if col.button(btn_label, width="stretch"):
            st.session_state["sms_input"] = text

    sms_text = st.text_area(
        "SMS Message Text",
        key="sms_input",
        height=130,
        placeholder="Type or paste an SMS message here...",
    )

    best_name = artifacts["best_meta"]["best_model_name"]
    opt_col1, opt_col2 = st.columns([1.2, 1])
    with opt_col1:
        model_choice = st.selectbox(
            "Classifier to Use",
            options=[
                ("best", f"Best Model ({best_name})"),
                ("logistic_regression", "Logistic Regression"),
                ("svm", "SVM (RBF Kernel, Platt Calibrated)"),
                ("random_forest", "Random Forest"),
            ],
            format_func=lambda item: item[1],
        )
    with opt_col2:
        compare_all = st.checkbox("Also compare all 3 models on this SMS", value=True)

    if st.button("Detect Spam", type="primary"):
        if not sms_text or not sms_text.strip():
            st.warning("Please enter a non-empty SMS message before clicking Detect Spam.")
            return

        try:
            predictor = load_predictor()
            result = predictor.predict(sms_text, model_key=model_choice[0])
        except Exception as exc:  # noqa: BLE001 - show clear user-friendly error
            st.error(f"Prediction failed: {exc}")
            return

        if result["is_spam"]:
            st.markdown(
                f"""
                <div class="result-spam">
                    <h3 style="margin:0;">🚨 Prediction: SPAM</h3>
                    <p style="margin:0.4rem 0 0 0;">
                        Classified as <strong>Spam</strong> by <strong>{result['model_name']}</strong>
                        in {result['inference_time_ms']:.1f} ms.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-ham">
                    <h3 style="margin:0;">✅ Prediction: HAM (Not Spam)</h3>
                    <p style="margin:0.4rem 0 0 0;">
                        Classified as <strong>Ham (Legitimate SMS)</strong> by <strong>{result['model_name']}</strong>
                        in {result['inference_time_ms']:.1f} ms.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("")
        if result["probability_supported"] and result["confidence"] is not None:
            p1, p2, p3 = st.columns(3)
            p1.metric("Confidence Score", f"{result['confidence'] * 100:.2f}%")
            p2.metric("Spam Probability", f"{result['spam_probability'] * 100:.2f}%")
            p3.metric("Ham Probability", f"{result['ham_probability'] * 100:.2f}%")
            st.progress(float(result["spam_probability"]), text=f"Spam probability: {result['spam_probability'] * 100:.2f}%")
            st.caption(f"Probability calibration: {result['probability_method']}")
        else:
            st.info("Calibrated probability is not available for the selected estimator.")

        with st.expander("Preprocessed Input Passed to DistilBERT"):
            st.code(result["cleaned_text"], language="text")

        if compare_all:
            st.subheader("All Three Classifiers on This Message")
            all_preds = predictor.predict_all_models(sms_text)
            rows = []
            for item in all_preds:
                rows.append(
                    {
                        "Model": f"{item['model_name']} (Best)" if item["is_best"] else item["model_name"],
                        "Prediction": item["label"],
                        "Confidence": f"{item['confidence'] * 100:.2f}%"
                        if item["confidence"] is not None
                        else "N/A",
                        "Spam Prob.": f"{item['spam_probability'] * 100:.2f}%"
                        if item["spam_probability"] is not None
                        else "N/A",
                        "Ham Prob.": f"{item['ham_probability'] * 100:.2f}%"
                        if item["ham_probability"] is not None
                        else "N/A",
                        "Calibration Method": item["probability_method"],
                    }
                )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def render_model_comparison(artifacts: dict[str, Any]) -> None:
    st.title("Model Evaluation & Classifier Comparison")
    eval_data = artifacts["evaluation"]
    comp_df = artifacts["comparison_df"]
    best = eval_data["best_model"]
    split_info = eval_data["split_info"]

    st.success(
        f"**Best-Performing Model (Primary Metric = Spam-Class F1-score): {best['model_name']}** "
        f"— Spam F1: `{best['f1_score']:.4f}` | Accuracy: `{best['accuracy']:.4f}` | "
        f"Precision: `{best['precision']:.4f}` | Recall: `{best['recall']:.4f}`"
    )

    st.caption(
        f"Evaluated on a stratified 80:20 split — Train: {split_info['train_size']:,} "
        f"(Ham={split_info['train_ham']:,}, Spam={split_info['train_spam']:,}) | "
        f"Test: {split_info['test_size']:,} (Ham={split_info['test_ham']:,}, Spam={split_info['test_spam']:,}). "
        f"All feature scaling was fitted strictly inside training folds."
    )

    st.subheader("1. Classifier Comparison Table")
    st.dataframe(comp_df, width="stretch", hide_index=True)

    st.subheader("2. Metric Comparison Charts")
    metrics = ["Accuracy", "Precision", "Recall", "F1-score"]
    palette = ["#2E86AB", "#F18F01", "#3B9B6C"]
    row1 = st.columns(2)
    row2 = st.columns(2)
    chart_cols = row1 + row2

    for col, metric in zip(chart_cols, metrics):
        with col:
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            bars = ax.bar(comp_df["Model"], comp_df[metric], color=palette[: len(comp_df)], width=0.5)
            for bar, val in zip(bars, comp_df[metric]):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.015,
                    f"{val:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=9.5,
                    fontweight="bold",
                )
            title = (
                "Overall Accuracy"
                if metric == "Accuracy"
                else f"Spam-Class {metric}"
            )
            ax.set_title(title, fontsize=11.5, fontweight="bold")
            ax.set_ylim(0, 1.14)
            ax.set_ylabel("Score")
            ax.grid(axis="y", linestyle="--", alpha=0.45)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    st.subheader("3. Confusion Matrices")
    models_list = eval_data["models"]
    cm_cols = st.columns(len(models_list))
    for col, res in zip(cm_cols, models_list):
        with col:
            cm = np.array(res["confusion_matrix"])
            fig, ax = plt.subplots(figsize=(4.2, 3.6))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                xticklabels=["Pred Ham", "Pred Spam"],
                yticklabels=["Actual Ham", "Actual Spam"],
                ax=ax,
                annot_kws={"size": 12, "weight": "bold"},
            )
            ax.set_title(f"{res['model_name']}\nSpam F1: {res['f1_score']:.4f}", fontsize=11, fontweight="bold")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            tn, fp, fn, tp = cm.ravel()
            st.caption(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    st.subheader("4. Precision–Recall Trade-off & Why Accuracy Alone Is Insufficient")
    st.markdown(
        """
        Because Ham messages form the large majority of SMS traffic, a naive classifier predicting *Ham* for
        every message still achieves high Accuracy (~87.6%) while catching **zero** Spam.
        - **Precision (Spam):** Fraction of flagged Spam alerts that are actually Spam. Low precision causes false alarms where legitimate messages are blocked.
        - **Recall (Spam):** Fraction of actual Spam messages successfully caught. Low recall lets scam/phishing texts reach the user.
        - **F1-score (Spam):** Harmonic mean of Precision and Recall, ensuring balanced detection performance without sacrificing legitimate messages.
        """
    )

    with st.expander("View Full Classification Reports"):
        for res in models_list:
            st.markdown(f"**{res['model_name']}**")
            st.code(res["classification_report_text"], language="text")


def render_how_it_works(artifacts: dict[str, Any]) -> None:
    st.title("How the System Works")
    st.markdown(
        "This system replaces sparse bag-of-words / TF-IDF features with dense contextual embeddings "
        "from a frozen pretrained Transformer (`distilbert-base-uncased`)."
    )

    steps = [
        "SMS Input",
        "Text Preprocessing (Whitespace Normalization, Context Preserved)",
        "DistilBERT Tokenizer (WordPiece, Padding & Truncation)",
        "Pretrained DistilBERT (distilbert-base-uncased, Frozen Weights)",
        "Contextual Embedding Extraction (Attention-Masked Mean Pooling -> 768-dim)",
        "Machine Learning Classifier (Logistic Regression / SVM / Random Forest)",
        "Spam / Ham Prediction + Calibrated Confidence Score",
    ]
    for idx, step in enumerate(steps):
        st.markdown(f'<div class="arch-box">{step}</div>', unsafe_allow_html=True)
        if idx < len(steps) - 1:
            st.markdown('<div class="arch-arrow">↓</div>', unsafe_allow_html=True)

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Why DistilBERT Instead of TF-IDF?")
        st.markdown(
            """
            - **Contextual Semantics:** TF-IDF treats words independently and misses phrasing, synonymy, and word order.
            - **No Aggressive Stemming/Stopword Loss:** Keeping function words and punctuation preserves spam signals such as urgency and calls to action.
            - **Attention-Masked Mean Pooling:** Averages token representations only across real tokens (ignoring padding), producing a fixed 768-dimensional vector per SMS.
            """
        )
    with c2:
        st.subheader("Leakage-Free Training Design")
        emb_meta = artifacts.get("embeddings_meta", {})
        st.markdown(
            f"""
            - **Deduplication Before Splitting:** Duplicate SMS messages are removed prior to train/test splitting.
            - **Stratified 80:20 Split:** Preserves the natural Spam-to-Ham class ratio across train and test sets.
            - **Pipeline Isolation:** Feature scaling (`StandardScaler`) is fitted exclusively on training embeddings.
            - **Cached Embeddings:** `{emb_meta.get('num_samples', 'N/A')}` x `{emb_meta.get('embedding_dim', 768)}` embeddings cached on disk (`device={emb_meta.get('device_used', 'cpu')}`).
            """
        )


def render_about_project(artifacts: dict[str, Any]) -> None:
    st.title("About the Project")
    eda = artifacts["eda"]
    cleaned = eda["cleaned_dataset"]
    raw = eda["raw_dataset"]

    st.subheader("Project Objective")
    st.markdown(
        "Build a reproducible, modular academic NLP system that classifies SMS messages into **Spam** or "
        "**Ham (Not Spam)** using pretrained **DistilBERT** contextual embeddings and compares three classical "
        "machine learning classifiers trained on identical Transformer features."
    )

    st.subheader("Dataset Information")
    st.markdown(
        f"""
        - **Source:** UCI Machine Learning Repository — SMS Spam Collection (`id=228`)
        - **Raw Loaded Records:** {raw['raw_total_rows']:,} ({raw['raw_ham_count']:,} Ham, {raw['raw_spam_count']:,} Spam)
        - **Unique Cleaned Records:** {cleaned['total_messages']:,} ({cleaned['ham_messages']:,} Ham, {cleaned['spam_messages']:,} Spam)
        - **Labels:** Binary (`0 = Ham`, `1 = Spam`)
        """
    )

    st.subheader("Technologies Used")
    st.markdown(
        """
        - **Deep Learning / NLP:** PyTorch, Hugging Face `transformers` (`distilbert-base-uncased`), NLTK (EDA only)
        - **Machine Learning:** Scikit-learn (`LogisticRegression`, `SVC`, `RandomForestClassifier`, `Pipeline`, `StandardScaler`)
        - **Data & Visualization:** Pandas, NumPy, Matplotlib, Seaborn, Joblib
        - **Web Dashboard:** Streamlit
        """
    )

    st.subheader("Classifier Descriptions")
    st.markdown(
        """
        1. **Logistic Regression:** Linear probabilistic classifier over standardized 768-dim DistilBERT embeddings; fast training and naturally calibrated probabilities.
        2. **Support Vector Machine (SVM):** RBF-kernel SVM calibrated via Platt scaling (`CalibratedClassifierCV` with 5-fold cross-validation on the training fold) for genuine probabilities.
        3. **Random Forest:** 200-tree ensemble classifier capturing non-linear interactions across embedding dimensions.
        """
    )

    st.subheader("Limitations & Future Enhancements")
    st.markdown(
        """
        - **Frozen Backbone:** Using frozen DistilBERT embeddings avoids expensive GPU training, though task-specific fine-tuning of DistilBERT could improve recall on subtle or obfuscated spam.
        - **Language Scope:** `distilbert-base-uncased` is trained primarily on English text; multilingual SMS requires a multilingual Transformer (e.g., `xlm-roberta-base`).
        - **Adversarial Obfuscation & Drift:** Spammers adapt slang, character substitutions (`fr33`, `w1n`), and shortened URLs over time, warranting periodic retraining and threshold tuning.
        """
    )


def main() -> None:
    artifacts = load_artifacts_metadata()

    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Select Section",
            options=[
                "Dashboard Overview",
                "Dataset Analysis",
                "SMS Prediction",
                "Model Comparison",
                "How the System Works",
                "About the Project",
            ],
        )

        st.markdown("---")
        st.subheader("Artifact Status")
        if artifacts["ready"]:
            best = artifacts["best_meta"]
            st.success("Models & Reports Ready")
            st.caption(f"Best Model: **{best['best_model_name']}**")
            st.caption(f"Spam F1: `{best['metrics']['f1_score']:.4f}`")
            st.caption(f"Embeddings: {'Cached' if EMBEDDINGS_NPY_PATH.exists() else 'Missing'}")
        else:
            st.warning("Artifacts Not Generated")

    if not artifacts["ready"]:
        st.error(
            "Required trained models or evaluation reports were not found. "
            "Streamlit does not retrain models automatically on startup."
        )
        st.markdown("Run the training pipeline first from the project root:")
        st.code("python main.py", language="bash")
        with st.expander("Missing artifact files"):
            for item in artifacts["missing"]:
                st.write(f"- `{item}`")
        return

    if page == "Dashboard Overview":
        render_dashboard_overview(artifacts)
    elif page == "Dataset Analysis":
        render_dataset_analysis(artifacts)
    elif page == "SMS Prediction":
        render_sms_prediction(artifacts)
    elif page == "Model Comparison":
        render_model_comparison(artifacts)
    elif page == "How the System Works":
        render_how_it_works(artifacts)
    elif page == "About the Project":
        render_about_project(artifacts)


if __name__ == "__main__":
    main()
