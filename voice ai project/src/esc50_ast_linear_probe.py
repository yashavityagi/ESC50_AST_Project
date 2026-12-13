"""Utilities for ESC-50 classification with a linear-probed AST model.

The notebook is the main project demo, but this module collects the core
dataset and model-building logic in documented Python code for easier review.
It follows the same pipeline used in the notebook:

audio file -> waveform -> AST feature extractor -> frozen AST encoder
-> trainable 50-class classifier head.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import librosa
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import ASTForAudioClassification, AutoFeatureExtractor


TARGET_SAMPLE_RATE = 16_000
MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"


def load_esc50_metadata(esc50_dir: Path) -> pd.DataFrame:
    """Load ESC-50 metadata and attach absolute audio file paths.

    Args:
        esc50_dir: Path to the extracted ``ESC-50-master`` directory.

    Returns:
        A pandas DataFrame containing the ESC-50 metadata plus an
        ``audio_path`` column pointing to each WAV file.
    """

    metadata_path = esc50_dir / "meta" / "esc50.csv"
    audio_dir = esc50_dir / "audio"
    metadata = pd.read_csv(metadata_path)
    metadata["audio_path"] = metadata["filename"].apply(lambda name: audio_dir / name)
    return metadata


def build_label_maps(metadata: pd.DataFrame) -> tuple[dict[int, str], dict[str, int]]:
    """Create class-id/name mappings from ESC-50 metadata.

    Args:
        metadata: ESC-50 metadata DataFrame containing ``target`` and
            ``category`` columns.

    Returns:
        ``id2label`` and ``label2id`` dictionaries suitable for Hugging Face
        model configuration.
    """

    classes = metadata.sort_values("target").drop_duplicates("target")
    id2label = {int(row.target): row.category for row in classes.itertuples()}
    label2id = {label: idx for idx, label in id2label.items()}
    return id2label, label2id


def split_by_fold(
    metadata: pd.DataFrame,
    train_folds: Iterable[int] = (1, 2, 3, 4),
    test_fold: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ESC-50 metadata using the official fold assignments.

    Args:
        metadata: ESC-50 metadata DataFrame.
        train_folds: Fold numbers used for training.
        test_fold: Fold number used for evaluation.

    Returns:
        Training and test DataFrames.
    """

    train_df = metadata[metadata["fold"].isin(train_folds)].copy()
    test_df = metadata[metadata["fold"] == test_fold].copy()
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


class ESC50Dataset(Dataset):
    """PyTorch dataset that converts ESC-50 audio clips into AST inputs.

    Each item loads one WAV file, resamples it to 16 kHz, applies the AST
    feature extractor, and returns a dictionary containing ``input_values`` and
    the numeric class ``labels`` tensor.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        feature_extractor: AutoFeatureExtractor,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> None:
        """Store metadata and preprocessing configuration for later loading."""

        self.dataframe = dataframe.reset_index(drop=True)
        self.feature_extractor = feature_extractor
        self.sample_rate = sample_rate

    def __len__(self) -> int:
        """Return the number of audio clips in the dataset."""

        return len(self.dataframe)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Load and preprocess one ESC-50 example.

        Args:
            index: Row index in the dataset metadata.

        Returns:
            A dictionary with AST-ready ``input_values`` and integer
            classification ``labels``.
        """

        row = self.dataframe.iloc[index]
        waveform, _ = librosa.load(row.audio_path, sr=self.sample_rate, mono=True)
        inputs = self.feature_extractor(
            waveform,
            sampling_rate=self.sample_rate,
            return_tensors="pt",
        )
        return {
            "input_values": inputs["input_values"].squeeze(0),
            "labels": torch.tensor(int(row.target), dtype=torch.long),
        }


def build_linear_probe_model(
    id2label: dict[int, str],
    label2id: dict[str, int],
    model_name: str = MODEL_NAME,
) -> ASTForAudioClassification:
    """Load AST and freeze all parameters except the classifier head.

    Args:
        id2label: Mapping from numeric class IDs to ESC-50 category names.
        label2id: Mapping from ESC-50 category names to numeric class IDs.
        model_name: Hugging Face model checkpoint name.

    Returns:
        An ``ASTForAudioClassification`` model configured for 50 ESC-50
        classes, with only the classifier parameters trainable.
    """

    model = ASTForAudioClassification.from_pretrained(
        model_name,
        num_labels=50,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    for parameter in model.parameters():
        parameter.requires_grad = False

    for parameter in model.classifier.parameters():
        parameter.requires_grad = True

    return model


def count_parameters(model: torch.nn.Module) -> tuple[int, int, float]:
    """Count total and trainable model parameters.

    Args:
        model: PyTorch model.

    Returns:
        Total parameter count, trainable parameter count, and trainable
        percentage.
    """

    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    percentage = 100 * trainable / total
    return total, trainable, percentage
