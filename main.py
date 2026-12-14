"""CLI entry point to run the full DistilBERT SMS Spam Detection pipeline."""

from __future__ import annotations

import argparse

from data_loader import load_raw_dataset
from eda import run_eda
from preprocessing import preprocess_for_transformer
from pipeline import run_training_pipeline
from utils import DEFAULT_MAX_LENGTH, DEFAULT_SEED, ensure_directories


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transformer-Based SMS Spam Detection and Classifier Comparison"
    )
    parser.add_argument(
        "--eda-only",
        action="store_true",
        help="Run only dataset loading, preprocessing, and EDA without training.",
    )
    parser.add_argument(
        "--force-recompute",
        action="store_true",
        help="Recompute DistilBERT embeddings even if a valid cache exists.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for DistilBERT feature extraction (default: 32).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=DEFAULT_MAX_LENGTH,
        help=f"Maximum token length for DistilBERT (default: {DEFAULT_MAX_LENGTH}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for reproducibility (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--predict",
        type=str,
        default=None,
        help="Optional SMS message to classify after loading saved models.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_directories()

    if args.predict:
        from pipeline import SpamPredictor

        predictor = SpamPredictor()
        result = predictor.predict(args.predict)
        print(f"Input SMS   : {result['input_text']}")
        print(f"Prediction  : {result['label']}")
        if result["probability_supported"] and result["confidence"] is not None:
            print(
                f"Confidence  : {result['confidence'] * 100:.2f}% "
                f"(Spam prob={result['spam_probability'] * 100:.2f}%, "
                f"Ham prob={result['ham_probability'] * 100:.2f}%)"
            )
        print(f"Model Used  : {result['model_name']} ({result['inference_time_ms']:.2f} ms)")
        return

    if args.eda_only:
        raw_df, raw_meta = load_raw_dataset(auto_download=True)
        clean_df, clean_stats = preprocess_for_transformer(raw_df)
        eda_summary = run_eda(raw_meta, clean_df, clean_stats)
        print("EDA completed successfully.")
        print(f"Raw messages     : {raw_meta['raw_total_rows']}")
        print(f"Cleaned messages : {eda_summary['cleaned_dataset']['total_messages']}")
        print(
            f"Ham / Spam       : {eda_summary['cleaned_dataset']['ham_messages']} / "
            f"{eda_summary['cleaned_dataset']['spam_messages']}"
        )
        return

    print("Running full pipeline (Dataset -> EDA -> DistilBERT -> Training -> Evaluation)...")
    results = run_training_pipeline(
        seed=args.seed,
        batch_size=args.batch_size,
        max_length=args.max_length,
        force_recompute_embeddings=args.force_recompute,
    )

    emb_meta = results["embeddings_meta"]
    best = results["best_model_meta"]
    print("\n--- Pipeline Summary ---")
    print(f"Dataset source     : {results['raw_meta']['source_path']}")
    print(
        f"Cleaned samples    : {results['clean_stats']['cleaned_total_rows']} "
        f"(Ham={results['clean_stats']['cleaned_ham_count']}, "
        f"Spam={results['clean_stats']['cleaned_spam_count']})"
    )
    print(
        f"Embeddings shape   : ({emb_meta['num_samples']}, {emb_meta['embedding_dim']}) "
        f"[cached={emb_meta['loaded_from_cache']}]"
    )
    print(
        f"Best Model         : {best['best_model_name']} "
        f"(Spam F1={best['metrics']['f1_score']:.4f}, "
        f"Accuracy={best['metrics']['accuracy']:.4f}, "
        f"Precision={best['metrics']['precision']:.4f}, "
        f"Recall={best['metrics']['recall']:.4f})"
    )
    print("\nModel Comparison Table:")
    for model_res in results["evaluation"]["models"]:
        print(
            f"  - {model_res['model_name']:<20} | "
            f"Acc={model_res['accuracy']:.4f} | "
            f"Prec={model_res['precision']:.4f} | "
            f"Rec={model_res['recall']:.4f} | "
            f"F1={model_res['f1_score']:.4f} | "
            f"Train={model_res['train_time_sec']:.2f}s"
        )


if __name__ == "__main__":
    main()
