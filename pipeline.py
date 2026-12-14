"""Unified training, evaluation, reporting, and prediction pipeline."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data_loader import load_raw_dataset
from eda import run_eda
from preprocessing import (
    ID_TO_LABEL,
    clean_text_for_transformer,
    preprocess_for_transformer,
)
from transformer_embeddings import (
    DISTILBERT_ARTIFACTS_DIR,
    DistilBERTEmbedder,
    get_or_compute_embeddings,
)
from utils import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_MODEL_NAME,
    DEFAULT_SEED,
    FIGURES_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    ensure_directories,
    load_json,
    save_json,
    set_seed,
)

MODEL_SPECS = {
    "logistic_regression": {
        "display_name": "Logistic Regression",
        "filename": "logistic_regression.pkl",
        "probability_method": "Logistic sigmoid (native predict_proba)",
    },
    "svm": {
        "display_name": "SVM",
        "filename": "svm.pkl",
        "probability_method": "Platt scaling via 5-fold CV (CalibratedClassifierCV + SVC)",
    },
    "random_forest": {
        "display_name": "Random Forest",
        "filename": "random_forest.pkl",
        "probability_method": "Ensemble vote proportion (native predict_proba)",
    },
}


# ---------------------------------------------------------------------------
# Evaluation & Reporting
# ---------------------------------------------------------------------------


def evaluate_single_model(
    model_name: str,
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    train_time_sec: float,
) -> dict[str, Any]:
    """Evaluate a fitted classifier on the held-out test split."""
    start = time.perf_counter()
    y_pred = model.predict(X_test)
    predict_time_sec = time.perf_counter() - start

    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
    recall = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()

    report_text = classification_report(
        y_test,
        y_pred,
        target_names=["Ham (0)", "Spam (1)"],
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=["Ham", "Spam"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "model_name": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": cm,
        "train_time_sec": round(float(train_time_sec), 4),
        "predict_time_sec": round(float(predict_time_sec), 4),
        "classification_report_text": report_text,
        "classification_report_dict": report_dict,
    }


def select_best_model(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the best model using Spam-class F1-score as the primary metric."""
    if not results:
        raise ValueError("No evaluation results provided.")
    return max(
        results,
        key=lambda item: (item["f1_score"], item["recall"], item["accuracy"]),
    )


def generate_evaluation_figures(
    results: list[dict[str, Any]],
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, str]:
    """Generate comparison bar charts and confusion matrices for all models."""
    ensure_directories()
    sns.set_theme(style="whitegrid", context="notebook")

    df = pd.DataFrame(
        [
            {
                "Model": r["model_name"],
                "Accuracy": r["accuracy"],
                "Precision": r["precision"],
                "Recall": r["recall"],
                "F1-score": r["f1_score"],
            }
            for r in results
        ]
    )

    # 1. Metric comparison grid (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    metrics = ["Accuracy", "Precision", "Recall", "F1-score"]
    palette = ["#2E86AB", "#F18F01", "#3B9B6C"]

    for ax, metric in zip(axes.flat, metrics):
        bars = ax.bar(df["Model"], df[metric], color=palette[: len(df)], width=0.52)
        for bar, val in zip(bars, df[metric]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )
        ax.set_title(
            f"{metric} Comparison (Spam Class)"
            if metric != "Accuracy"
            else "Overall Accuracy Comparison",
            fontsize=11.5,
            fontweight="bold",
        )
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Score")
        ax.tick_params(axis="x", rotation=10)

    fig.tight_layout()
    comp_fig_path = figures_dir / "model_comparison.png"
    fig.savefig(comp_fig_path, dpi=180)
    plt.close(fig)

    # 2. Confusion matrices side by side
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4.3))
    if len(results) == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        cm = np.array(res["confusion_matrix"])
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
        ax.set_title(
            f"{res['model_name']}\nSpam F1: {res['f1_score']:.4f}",
            fontsize=11,
            fontweight="bold",
        )

    fig.tight_layout()
    cm_fig_path = figures_dir / "confusion_matrices.png"
    fig.savefig(cm_fig_path, dpi=180)
    plt.close(fig)

    return {
        "model_comparison": str(comp_fig_path),
        "confusion_matrices": str(cm_fig_path),
    }


def save_evaluation_outputs(
    results: list[dict[str, Any]],
    best_result: dict[str, Any],
    split_info: dict[str, Any],
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Save CSV comparison table, text report, JSON details, and figures."""
    ensure_directories()
    figure_paths = generate_evaluation_figures(results, figures_dir=figures_dir)

    comparison_rows = [
        {
            "Model": r["model_name"],
            "Accuracy": round(r["accuracy"], 4),
            "Precision": round(r["precision"], 4),
            "Recall": round(r["recall"], 4),
            "F1-score": round(r["f1_score"], 4),
            "Train Time (s)": r["train_time_sec"],
            "Prediction Time (s)": r["predict_time_sec"],
        }
        for r in results
    ]
    comparison_df = pd.DataFrame(comparison_rows)
    csv_path = reports_dir / "model_comparison.csv"
    comparison_df.to_csv(csv_path, index=False, encoding="utf-8")

    # Human-readable academic evaluation report
    lines = [
        "=" * 78,
        "TRANSFORMER-BASED SMS SPAM DETECTION - MODEL EVALUATION REPORT",
        "=" * 78,
        "Feature Extractor : DistilBERT (distilbert-base-uncased, attention-masked mean pooling)",
        f"Train Samples     : {split_info['train_size']} (Ham={split_info['train_ham']}, Spam={split_info['train_spam']})",
        f"Test Samples      : {split_info['test_size']} (Ham={split_info['test_ham']}, Spam={split_info['test_spam']})",
        "Primary Metric    : Spam-Class F1-score",
        "",
        "Model Comparison Summary:",
        comparison_df.to_string(index=False),
        "",
        f"Best-Performing Model: {best_result['model_name']} "
        f"(Spam F1={best_result['f1_score']:.4f}, Accuracy={best_result['accuracy']:.4f}, "
        f"Precision={best_result['precision']:.4f}, Recall={best_result['recall']:.4f})",
        "",
        "Precision-Recall Trade-off Note:",
        "Because Ham messages heavily outnumber Spam messages, Accuracy alone can mask",
        "missed Spam (false negatives). Precision measures how many flagged Spam alerts are",
        "truly Spam (minimizing false alarms on legitimate SMS), while Recall measures how",
        "many actual Spam messages are caught. Spam-class F1 balances both.",
        "",
    ]

    for r in results:
        lines.extend(
            [
                "-" * 78,
                f"Model: {r['model_name']}",
                f"Training Time: {r['train_time_sec']:.4f}s | Prediction Time: {r['predict_time_sec']:.4f}s",
                f"Confusion Matrix [[TN, FP], [FN, TP]]: {r['confusion_matrix']}",
                "",
                r["classification_report_text"],
            ]
        )

    txt_path = reports_dir / "evaluation_report.txt"
    txt_path.write_text("\n".join(lines), encoding="utf-8")

    full_payload = {
        "primary_selection_metric": "f1_score",
        "split_info": split_info,
        "best_model": {
            "model_name": best_result["model_name"],
            "accuracy": best_result["accuracy"],
            "precision": best_result["precision"],
            "recall": best_result["recall"],
            "f1_score": best_result["f1_score"],
        },
        "models": results,
        "figure_paths": figure_paths,
        "csv_path": str(csv_path),
        "report_path": str(txt_path),
    }
    json_path = reports_dir / "evaluation_results.json"
    save_json(full_payload, json_path)
    return full_payload


# ---------------------------------------------------------------------------
# Classifier Training
# ---------------------------------------------------------------------------


def build_classifiers(seed: int = DEFAULT_SEED) -> dict[str, Pipeline]:
    """Instantiate leakage-safe pipelines for the three required classifiers."""
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=seed,
                        solver="lbfgs",
                    ),
                ),
            ]
        ),
        "svm": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        estimator=SVC(
                            kernel="rbf",
                            C=1.0,
                            random_state=seed,
                        ),
                        method="sigmoid",
                        cv=5,
                        ensemble=False,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def run_training_pipeline(
    seed: int = DEFAULT_SEED,
    batch_size: int = 32,
    max_length: int = DEFAULT_MAX_LENGTH,
    force_recompute_embeddings: bool = False,
) -> dict[str, Any]:
    """Run dataset loading, EDA, DistilBERT embedding extraction, training, and evaluation."""
    ensure_directories()
    set_seed(seed)

    # Stage 1 & 2: Load dataset, preprocess, and run EDA
    raw_df, raw_meta = load_raw_dataset(auto_download=True)
    clean_df, clean_stats = preprocess_for_transformer(raw_df)
    eda_summary = run_eda(raw_meta, clean_df, clean_stats)

    # Stage 3: Extract or load cached DistilBERT embeddings
    texts = clean_df["message"].tolist()
    y = clean_df["label_id"].to_numpy(dtype=np.int64)
    X, emb_meta = get_or_compute_embeddings(
        texts=texts,
        model_name=DEFAULT_MODEL_NAME,
        max_length=max_length,
        batch_size=batch_size,
        seed=seed,
        force_recompute=force_recompute_embeddings,
    )

    # Stage 4: Stratified 80:20 split BEFORE fitting any scaler or classifier
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=seed,
    )

    split_info = {
        "test_size_ratio": 0.20,
        "random_state": seed,
        "train_size": int(len(y_train)),
        "train_ham": int(np.sum(y_train == 0)),
        "train_spam": int(np.sum(y_train == 1)),
        "test_size": int(len(y_test)),
        "test_ham": int(np.sum(y_test == 0)),
        "test_spam": int(np.sum(y_test == 1)),
    }

    # Train and evaluate all three models on the exact same split
    classifiers = build_classifiers(seed=seed)
    results: list[dict[str, Any]] = []
    trained_models: dict[str, Pipeline] = {}

    for key, pipeline in classifiers.items():
        spec = MODEL_SPECS[key]
        start_train = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_time_sec = time.perf_counter() - start_train

        model_path = MODELS_DIR / spec["filename"]
        joblib.dump(pipeline, model_path)
        trained_models[key] = pipeline

        eval_res = evaluate_single_model(
            model_name=spec["display_name"],
            model=pipeline,
            X_test=X_test,
            y_test=y_test,
            train_time_sec=train_time_sec,
        )
        eval_res["model_key"] = key
        eval_res["model_path"] = str(model_path)
        eval_res["probability_method"] = spec["probability_method"]
        results.append(eval_res)

    # Stage 5 & 6: Select and save best model and evaluation reports
    best_result = select_best_model(results)
    best_key = best_result["model_key"]
    best_model_path = MODELS_DIR / "best_model.pkl"
    joblib.dump(trained_models[best_key], best_model_path)

    best_meta = {
        "best_model_key": best_key,
        "best_model_name": best_result["model_name"],
        "best_model_path": str(best_model_path),
        "selection_metric": "Spam-class F1-score",
        "probability_method": best_result["probability_method"],
        "metrics": {
            "accuracy": best_result["accuracy"],
            "precision": best_result["precision"],
            "recall": best_result["recall"],
            "f1_score": best_result["f1_score"],
        },
        "embedding_model": DEFAULT_MODEL_NAME,
        "max_length": max_length,
        "seed": seed,
    }
    save_json(best_meta, MODELS_DIR / "best_model_meta.json")

    eval_payload = save_evaluation_outputs(
        results=results,
        best_result=best_result,
        split_info=split_info,
    )

    return {
        "raw_meta": raw_meta,
        "clean_stats": clean_stats,
        "eda_summary": eda_summary,
        "embeddings_meta": emb_meta,
        "evaluation": eval_payload,
        "best_model_meta": best_meta,
    }


# ---------------------------------------------------------------------------
# Prediction / Inference
# ---------------------------------------------------------------------------


def _predict_from_embedding(classifier: Any, embedding: np.ndarray) -> dict[str, Any]:
    """Predict label and calibrated probabilities (when supported) from an embedding."""
    pred_id = int(classifier.predict(embedding)[0])
    pred_label = ID_TO_LABEL[pred_id]

    probability_supported = hasattr(classifier, "predict_proba")
    ham_prob: float | None = None
    spam_prob: float | None = None
    confidence: float | None = None

    if probability_supported:
        probs = classifier.predict_proba(embedding)[0]
        classes = list(getattr(classifier, "classes_", [0, 1]))
        ham_idx = classes.index(0) if 0 in classes else 0
        spam_idx = classes.index(1) if 1 in classes else 1
        ham_prob = float(probs[ham_idx])
        spam_prob = float(probs[spam_idx])
        confidence = spam_prob if pred_id == 1 else ham_prob

    return {
        "label": pred_label,
        "label_id": pred_id,
        "is_spam": pred_id == 1,
        "confidence": confidence,
        "ham_probability": ham_prob,
        "spam_probability": spam_prob,
        "probability_supported": probability_supported,
    }


class SpamPredictor:
    """Loads saved DistilBERT embedder and classifiers for real-time SMS prediction."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        best_model_path = self.models_dir / "best_model.pkl"
        best_meta_path = self.models_dir / "best_model_meta.json"

        if not best_model_path.exists() or not best_meta_path.exists():
            raise FileNotFoundError(
                "Trained models not found. Please run 'python main.py' first to "
                "extract DistilBERT embeddings, train classifiers, and save artifacts."
            )

        self.best_meta: dict[str, Any] = load_json(best_meta_path)
        self.models: dict[str, Any] = {"best": joblib.load(best_model_path)}

        for key, spec in MODEL_SPECS.items():
            path = self.models_dir / spec["filename"]
            if path.exists():
                self.models[key] = joblib.load(path)

        model_name = self.best_meta.get("embedding_model", DEFAULT_MODEL_NAME)
        max_length = int(self.best_meta.get("max_length", DEFAULT_MAX_LENGTH))
        local_dir = (
            DISTILBERT_ARTIFACTS_DIR if DISTILBERT_ARTIFACTS_DIR.exists() else None
        )
        self.embedder = DistilBERTEmbedder(
            model_name=model_name,
            max_length=max_length,
            local_dir=local_dir,
        )

    def predict(self, sms_text: str, model_key: str = "best") -> dict[str, Any]:
        """Classify a single SMS message using DistilBERT embeddings."""
        cleaned = clean_text_for_transformer(sms_text)
        if not cleaned:
            raise ValueError("Input SMS message is empty after whitespace normalization.")

        if model_key not in self.models:
            raise KeyError(f"Requested model '{model_key}' is not loaded.")

        classifier = self.models[model_key]
        start = time.perf_counter()
        embedding = self.embedder.encode_texts([cleaned], batch_size=1, show_progress=False)
        pred_info = _predict_from_embedding(classifier, embedding)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        if model_key == "best":
            display_name = self.best_meta["best_model_name"]
            prob_method = self.best_meta.get("probability_method", "Calibrated predict_proba")
        else:
            display_name = MODEL_SPECS[model_key]["display_name"]
            prob_method = MODEL_SPECS[model_key]["probability_method"]

        return {
            "input_text": sms_text,
            "cleaned_text": cleaned,
            **pred_info,
            "probability_method": (
                prob_method if pred_info["probability_supported"] else "Not supported"
            ),
            "model_key": model_key,
            "model_name": display_name,
            "inference_time_ms": round(elapsed_ms, 2),
        }

    def predict_all_models(self, sms_text: str) -> list[dict[str, Any]]:
        """Run prediction across all available trained classifiers."""
        cleaned = clean_text_for_transformer(sms_text)
        if not cleaned:
            raise ValueError("Input SMS message is empty after whitespace normalization.")

        # Compute DistilBERT embedding once and share across all three models
        embedding = self.embedder.encode_texts([cleaned], batch_size=1, show_progress=False)
        outputs: list[dict[str, Any]] = []

        for key, spec in MODEL_SPECS.items():
            if key not in self.models:
                continue
            clf = self.models[key]
            start = time.perf_counter()
            pred_info = _predict_from_embedding(clf, embedding)
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            outputs.append(
                {
                    "model_key": key,
                    "model_name": spec["display_name"],
                    "is_best": key == self.best_meta["best_model_key"],
                    **pred_info,
                    "probability_method": (
                        spec["probability_method"]
                        if pred_info["probability_supported"]
                        else "Not supported"
                    ),
                    "classifier_time_ms": round(elapsed_ms, 2),
                }
            )
        return outputs


if __name__ == "__main__":
    output = run_training_pipeline()
    best = output["best_model_meta"]
    print(
        f"\nTraining complete! Best model: {best['best_model_name']} "
        f"(Spam F1={best['metrics']['f1_score']:.4f}, "
        f"Accuracy={best['metrics']['accuracy']:.4f})"
    )
