"""DistilBERT contextual embedding extraction with attention-masked mean pooling."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from utils import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_MODEL_NAME,
    DEFAULT_SEED,
    EMBEDDINGS_META_PATH,
    EMBEDDINGS_NPY_PATH,
    MODELS_DIR,
    ensure_directories,
    get_device,
    load_json,
    save_json,
    set_seed,
)

DISTILBERT_ARTIFACTS_DIR = MODELS_DIR / "distilbert_artifacts"


class DistilBERTEmbedder:
    """Extracts frozen contextual embeddings from pretrained DistilBERT."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        max_length: int = DEFAULT_MAX_LENGTH,
        device: torch.device | None = None,
        local_dir: Path | str | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.device = device if device is not None else get_device()

        # Load tokenizer from local saved artifacts if present, otherwise Hugging Face Hub
        tokenizer_source = (
            str(local_dir)
            if local_dir is not None and Path(local_dir).exists()
            else model_name
        )
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
        except Exception:  # noqa: BLE001 - fall back to local cache when offline
            self.tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_source, local_files_only=True
            )

        try:
            self.model = AutoModel.from_pretrained(model_name)
        except Exception:  # noqa: BLE001 - fall back to local cache when offline
            self.model = AutoModel.from_pretrained(model_name, local_files_only=True)
        self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    def encode_texts(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Compute mean-pooled DistilBERT embeddings for a sequence of texts."""
        if len(texts) == 0:
            return np.empty((0, self.model.config.hidden_size), dtype=np.float32)

        all_embeddings: list[np.ndarray] = []
        indices = range(0, len(texts), batch_size)
        iterator = (
            tqdm(indices, desc="Extracting DistilBERT embeddings", unit="batch")
            if show_progress
            else indices
        )

        with torch.no_grad():
            for start in iterator:
                batch_texts = list(texts[start : start + batch_size])
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                input_ids = encoded["input_ids"].to(self.device)
                attention_mask = encoded["attention_mask"].to(self.device)

                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                token_embeddings = outputs.last_hidden_state

                # Attention-masked mean pooling ignores padding tokens
                mask_expanded = (
                    attention_mask.unsqueeze(-1)
                    .expand(token_embeddings.size())
                    .float()
                )
                sum_embeddings = torch.sum(token_embeddings * mask_expanded, dim=1)
                sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
                mean_pooled = sum_embeddings / sum_mask

                all_embeddings.append(mean_pooled.cpu().numpy().astype(np.float32))

        return np.vstack(all_embeddings)

    def save_artifacts(self, target_dir: Path = DISTILBERT_ARTIFACTS_DIR) -> Path:
        """Persist DistilBERT tokenizer and model configuration for inference."""
        target_dir.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save_pretrained(target_dir)
        self.model.config.save_pretrained(target_dir)
        save_json(
            {
                "model_name": self.model_name,
                "max_length": self.max_length,
                "hidden_size": int(self.model.config.hidden_size),
                "pooling": "mean_attention_mask",
            },
            target_dir / "embedding_config.json",
        )
        return target_dir


def _compute_dataset_fingerprint(
    texts: Sequence[str],
    model_name: str,
    max_length: int,
) -> str:
    """Create a deterministic SHA-256 hash to validate cached embeddings."""
    hasher = hashlib.sha256()
    hasher.update(f"{model_name}|{max_length}|mean_attention_mask|{len(texts)}".encode("utf-8"))
    for msg in texts:
        hasher.update(b"\n")
        hasher.update(msg.encode("utf-8"))
    return hasher.hexdigest()


def get_or_compute_embeddings(
    texts: Sequence[str],
    model_name: str = DEFAULT_MODEL_NAME,
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int = 32,
    seed: int = DEFAULT_SEED,
    force_recompute: bool = False,
    embeddings_path: Path = EMBEDDINGS_NPY_PATH,
    meta_path: Path = EMBEDDINGS_META_PATH,
    show_progress: bool = True,
) -> tuple[np.ndarray, dict]:
    """Load cached DistilBERT embeddings if valid, otherwise compute and save them."""
    ensure_directories()
    set_seed(seed)

    fingerprint = _compute_dataset_fingerprint(texts, model_name, max_length)

    if not force_recompute and embeddings_path.exists() and meta_path.exists():
        try:
            meta = load_json(meta_path)
            if meta.get("fingerprint") == fingerprint and meta.get("num_samples") == len(texts):
                cached = np.load(embeddings_path)
                if cached.shape[0] == len(texts):
                    meta["loaded_from_cache"] = True
                    return cached, meta
        except Exception:  # noqa: BLE001 - recompute cleanly if cache is corrupted
            pass

    embedder = DistilBERTEmbedder(model_name=model_name, max_length=max_length)
    embeddings = embedder.encode_texts(
        texts=texts,
        batch_size=batch_size,
        show_progress=show_progress,
    )
    embedder.save_artifacts()

    np.save(embeddings_path, embeddings)
    meta = {
        "model_name": model_name,
        "max_length": max_length,
        "batch_size": batch_size,
        "pooling": "mean_attention_mask",
        "device_used": str(embedder.device),
        "num_samples": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]),
        "dtype": str(embeddings.dtype),
        "fingerprint": fingerprint,
        "embeddings_path": str(embeddings_path),
        "loaded_from_cache": False,
    }
    save_json(meta, meta_path)
    return embeddings, meta
