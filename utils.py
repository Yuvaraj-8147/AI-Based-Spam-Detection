"""Shared configuration, paths, seeding, and I/O utilities."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Project directories resolved relative to repository root
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
EMBEDDINGS_DIR = PROJECT_ROOT / "embeddings"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

DEFAULT_CSV_PATH = DATA_DIR / "spam.csv"
RAW_UCI_PATH = DATA_DIR / "SMSSpamCollection"
EMBEDDINGS_NPY_PATH = EMBEDDINGS_DIR / "distilbert_embeddings.npy"
EMBEDDINGS_META_PATH = EMBEDDINGS_DIR / "embeddings_metadata.json"

DEFAULT_MODEL_NAME = "distilbert-base-uncased"
DEFAULT_MAX_LENGTH = 128
DEFAULT_SEED = 42


def ensure_directories() -> None:
    """Create all required project output directories if they do not exist."""
    for directory in (
        DATA_DIR,
        MODELS_DIR,
        EMBEDDINGS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        NOTEBOOKS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Select CUDA GPU automatically if available, otherwise fall back to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(payload: Any, path: Path | str) -> None:
    """Serialize a Python object as formatted UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def load_json(path: Path | str) -> Any:
    """Load a UTF-8 JSON file and return its parsed contents."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"JSON file not found: {target}")
    with target.open("r", encoding="utf-8") as fh:
        return json.load(fh)
