"""Dataset downloading, parsing, and loading for the UCI SMS Spam Collection."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Tuple

import pandas as pd
import requests

from utils import DEFAULT_CSV_PATH, RAW_UCI_PATH, ensure_directories

UCI_ZIP_URLS = [
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
]


def download_uci_dataset(
    raw_path: Path = RAW_UCI_PATH,
    csv_path: Path = DEFAULT_CSV_PATH,
    timeout: int = 30,
) -> Path:
    """Download the UCI SMS Spam Collection archive and extract SMSSpamCollection."""
    ensure_directories()
    last_error: Exception | None = None

    for url in UCI_ZIP_URLS:
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
                member_name = None
                for name in zf.namelist():
                    if name.endswith("SMSSpamCollection"):
                        member_name = name
                        break
                if member_name is None:
                    raise ValueError(
                        f"Expected 'SMSSpamCollection' inside archive from {url}."
                    )
                raw_bytes = zf.read(member_name)
                raw_path.write_bytes(raw_bytes)
                df = _parse_uci_raw_file(raw_path)
                df.to_csv(csv_path, index=False, encoding="utf-8")
                return csv_path
        except Exception as exc:  # noqa: BLE001 - try fallback mirror before raising
            last_error = exc

    raise RuntimeError(
        "Failed to download the UCI SMS Spam Collection dataset. "
        "Please check your internet connection or place 'SMSSpamCollection' or "
        f"'spam.csv' manually in '{raw_path.parent}'. Original error: {last_error}"
    )


def _parse_uci_raw_file(raw_path: Path) -> pd.DataFrame:
    """Parse the original tab-separated UCI SMSSpamCollection file."""
    for encoding in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(
                raw_path,
                sep="\t",
                header=None,
                names=["label", "message"],
                quoting=3,  # QUOTE_NONE: raw SMS text often contains unmatched quotes
                encoding=encoding,
                keep_default_na=False,
            )
            return df
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError(
        "utf-8", b"", 0, 1, f"Unable to decode raw UCI file at {raw_path}"
    )


def _load_csv_flexible(csv_path: Path) -> pd.DataFrame:
    """Load either normalized (label, message) or Kaggle-style (v1, v2) spam.csv."""
    last_error: Exception | None = None
    for encoding in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(csv_path, encoding=encoding, keep_default_na=True)
            break
        except UnicodeDecodeError as exc:
            last_error = exc
    else:
        raise RuntimeError(f"Could not decode {csv_path}: {last_error}")

    lower_cols = {c.lower().strip(): c for c in df.columns}
    if "label" in lower_cols and "message" in lower_cols:
        df = df[[lower_cols["label"], lower_cols["message"]]].rename(
            columns={lower_cols["label"]: "label", lower_cols["message"]: "message"}
        )
    elif "v1" in lower_cols and "v2" in lower_cols:
        df = df[[lower_cols["v1"], lower_cols["v2"]]].rename(
            columns={lower_cols["v1"]: "label", lower_cols["v2"]: "message"}
        )
    elif df.shape[1] >= 2:
        df = df.iloc[:, :2].copy()
        df.columns = ["label", "message"]
    else:
        raise ValueError(
            f"Unsupported CSV format in {csv_path}. Expected 'label' and 'message' columns."
        )
    return df


def load_raw_dataset(
    data_path: Path | str | None = None,
    auto_download: bool = True,
) -> Tuple[pd.DataFrame, dict]:
    """Load the SMS dataset from CSV or UCI raw file, downloading if unavailable.

    Returns:
        Tuple of (raw DataFrame with columns ['label', 'message'], metadata dict).
    """
    ensure_directories()
    target_csv = Path(data_path) if data_path is not None else DEFAULT_CSV_PATH

    source_used: Path
    if target_csv.exists():
        df = _load_csv_flexible(target_csv)
        source_used = target_csv
    elif RAW_UCI_PATH.exists():
        df = _parse_uci_raw_file(RAW_UCI_PATH)
        df.to_csv(target_csv, index=False, encoding="utf-8")
        source_used = RAW_UCI_PATH
    elif auto_download:
        downloaded_csv = download_uci_dataset(raw_path=RAW_UCI_PATH, csv_path=target_csv)
        df = _load_csv_flexible(downloaded_csv)
        source_used = downloaded_csv
    else:
        raise FileNotFoundError(
            f"Dataset not found at '{target_csv}' or '{RAW_UCI_PATH}' and auto_download=False."
        )

    # Normalize label casing/whitespace on raw view while preserving raw counts
    df = df.copy()
    df["label"] = df["label"].astype("string").str.strip().str.lower()

    raw_counts = df["label"].value_counts(dropna=False).to_dict()
    metadata = {
        "source_path": str(source_used),
        "raw_total_rows": int(len(df)),
        "raw_ham_count": int(raw_counts.get("ham", 0)),
        "raw_spam_count": int(raw_counts.get("spam", 0)),
        "raw_missing_labels": int(df["label"].isna().sum()),
        "raw_missing_messages": int(df["message"].isna().sum()),
    }
    return df, metadata
