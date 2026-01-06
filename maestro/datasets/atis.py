"""ATIS-mini style dataset utilities for NER experiments."""

from __future__ import annotations

import json
import random
import shutil
import tempfile
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import requests
import torch
from torch.utils.data import Dataset

from maestro.datasets.noise import Difficulty


class AtisMiniDataset(Dataset):
    """A lightweight ATIS-style NER dataset loader.

    Expected file format (one sample per line):
        token1 token2 token3\tLABEL1 LABEL2 LABEL3
    """

    def __init__(
        self,
        data_path: str | Path,
        token_to_id: Dict[str, int] | None = None,
        label_to_id: Dict[str, int] | None = None,
        build_vocab: bool = True,
        pad_token: str = "<pad>",
        unk_token: str = "<unk>",
    ):
        super().__init__()
        self.data_path = Path(data_path)
        self.token_to_id = dict(token_to_id) if token_to_id is not None else {pad_token: 0, unk_token: 1}
        self.label_to_id = dict(label_to_id) if label_to_id is not None else {}
        self.pad_token = pad_token
        self.unk_token = unk_token
        self.pad_id = self.token_to_id.get(pad_token, 0)
        self.unk_id = self.token_to_id.get(unk_token, 1)

        self.token_ids: List[List[int]] = []
        self.label_ids: List[List[int]] = []
        self._load(build_vocab=build_vocab)
        self.label_to_id_inv = {v: k for k, v in self.label_to_id.items()}

    def _load(self, build_vocab: bool = True) -> None:
        if not self.data_path.exists():
            raise FileNotFoundError(f"ATIS data file not found: {self.data_path}")

        fallback_label_id = self.label_to_id.get("O")
        with self.data_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) != 2:
                    # Gracefully handle malformed lines by assigning all "O" labels.
                    tokens = line.split()
                    labels = ["O"] * len(tokens)
                else:
                    tokens = parts[0].split()
                    labels = parts[1].split()
                if len(tokens) != len(labels):
                    # Attempt to realign lengths by padding/truncating labels.
                    if len(labels) > len(tokens):
                        labels = labels[: len(tokens)]
                    elif len(labels) < len(tokens):
                        labels = labels + ["O"] * (len(tokens) - len(labels))

                if build_vocab:
                    for tok in tokens:
                        if tok not in self.token_to_id:
                            self.token_to_id[tok] = len(self.token_to_id)
                    for lab in labels:
                        if lab not in self.label_to_id:
                            self.label_to_id[lab] = len(self.label_to_id)
                    fallback_label_id = self.label_to_id.get("O")

                token_ids = [self.token_to_id.get(tok, self.unk_id) for tok in tokens]
                if build_vocab:
                    label_ids = [self.label_to_id[lab] for lab in labels]
                else:
                    label_ids = []
                    for lab in labels:
                        lab_id = self.label_to_id.get(lab)
                        if lab_id is None:
                            if fallback_label_id is None:
                                raise ValueError(
                                    f"Unknown label {lab} in {self.data_path} and no fallback label 'O' defined."
                                )
                            lab_id = fallback_label_id
                        label_ids.append(lab_id)
                self.token_ids.append(token_ids)
                self.label_ids.append(label_ids)

    def __len__(self) -> int:
        return len(self.token_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens = torch.tensor(self.token_ids[idx], dtype=torch.long)
        labels = torch.tensor(self.label_ids[idx], dtype=torch.long)
        return tokens, labels

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @property
    def num_tags(self) -> int:
        return len(self.label_to_id)


def _assign_difficulties(
    length: int, easy_frac: float, medium_frac: float, hard_frac: float, seed: int | None
) -> List[Difficulty]:
    """Sample difficulty labels for each example."""
    if not np.isclose(easy_frac + medium_frac + hard_frac, 1.0):
        raise ValueError("easy/medium/hard fractions must sum to 1.0")
    rng = np.random.default_rng(seed)
    probs = [easy_frac, medium_frac, hard_frac]
    choices = rng.choice(
        [Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD], size=length, p=probs
    )
    return list(choices)


class NoisyAtisDataset(Dataset):
    """Apply simple token/label noise to ATIS samples for harder variants."""

    def __init__(
        self,
        base_dataset: AtisMiniDataset,
        token_dropout_prob: float = 0.1,
        label_flip_prob: float = 0.05,
        seed: int | None = None,
        easy_frac: float = 0.7,
        medium_frac: float = 0.2,
        hard_frac: float = 0.1,
        easy_token_dropout_prob: float | None = None,
        medium_token_dropout_prob: float | None = None,
        hard_token_dropout_prob: float | None = None,
        easy_label_flip_prob: float | None = None,
        medium_label_flip_prob: float | None = None,
        hard_label_flip_prob: float | None = None,
        enable_difficulties: bool = True,
        return_difficulty: bool = False,
    ):
        super().__init__()
        self.base_dataset = base_dataset
        self.token_dropout_prob = token_dropout_prob
        self.label_flip_prob = label_flip_prob
        self.seed = seed or 0
        self.return_difficulty = return_difficulty
        self.enable_difficulties = enable_difficulties
        # Expose vocab/label mappings for downstream components.
        self.token_to_id = base_dataset.token_to_id
        self.label_to_id = base_dataset.label_to_id
        self.label_to_id_inv = getattr(base_dataset, "label_to_id_inv", {v: k for k, v in self.label_to_id.items()})
        self.pad_id = getattr(base_dataset, "pad_id", 0)
        self.unk_id = getattr(base_dataset, "unk_id", 1)
        self.default_token_dropout_prob = token_dropout_prob
        self.default_label_flip_prob = label_flip_prob
        self.difficulties: List[Difficulty] = []
        if self.enable_difficulties:
            self.difficulties = _assign_difficulties(
                len(self.base_dataset), easy_frac, medium_frac, hard_frac, seed=self.seed
            )
        # Difficulty-specific noise rates (fall back to the legacy scalar values).
        base_drop = max(token_dropout_prob, 0.0)
        base_flip = max(label_flip_prob, 0.0)
        self.token_dropout_by_diff = {
            Difficulty.EASY: easy_token_dropout_prob if easy_token_dropout_prob is not None else max(base_drop * 0.5, 0.0),
            Difficulty.MEDIUM: medium_token_dropout_prob if medium_token_dropout_prob is not None else base_drop,
            Difficulty.HARD: hard_token_dropout_prob if hard_token_dropout_prob is not None else min(base_drop * 2.0, 1.0),
        }
        self.label_flip_by_diff = {
            Difficulty.EASY: easy_label_flip_prob if easy_label_flip_prob is not None else min(base_flip * 0.4, 1.0),
            Difficulty.MEDIUM: medium_label_flip_prob if medium_label_flip_prob is not None else base_flip,
            Difficulty.HARD: hard_label_flip_prob if hard_label_flip_prob is not None else min(base_flip * 2.0, 1.0),
        }

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens, labels = self.base_dataset[idx]
        tokens = tokens.clone()
        labels = labels.clone()
        rng = random.Random(self.seed + idx)
        label_choices = list(self.label_to_id.values())
        diff = self.difficulties[idx] if self.difficulties else None
        token_dropout = self.token_dropout_by_diff.get(diff, self.default_token_dropout_prob)
        label_flip = self.label_flip_by_diff.get(diff, self.default_label_flip_prob)

        for i in range(tokens.size(0)):
            if rng.random() < token_dropout:
                tokens[i] = self.unk_id
            if rng.random() < label_flip:
                current = int(labels[i].item())
                candidates = [lid for lid in label_choices if lid != current]
                if candidates:
                    labels[i] = rng.choice(candidates)
        if self.return_difficulty:
            diff_label = diff.value if isinstance(diff, Difficulty) else Difficulty.MEDIUM.value
            return tokens, labels, diff_label
        return tokens, labels

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @property
    def num_tags(self) -> int:
        return len(self.label_to_id)


def get_atis_dataset(config: Dict, variant: str | None = None) -> Tuple[AtisMiniDataset, AtisMiniDataset]:
    dataset_cfg = config.get("dataset", {})
    data_dir = Path(dataset_cfg.get("data_dir", "data/atis_mini"))
    train_file = dataset_cfg.get("train_file", "train.txt")
    val_file = dataset_cfg.get("val_file", "val.txt")
    train_path = data_dir / train_file
    val_path = data_dir / val_file

    train_dataset = AtisMiniDataset(train_path, build_vocab=True)
    val_dataset = AtisMiniDataset(
        val_path,
        token_to_id=train_dataset.token_to_id,
        label_to_id=train_dataset.label_to_id,
        build_vocab=False,
    )

    selected_variant = (variant or dataset_cfg.get("variant") or "clean").lower()
    if selected_variant == "clean":
        return train_dataset, val_dataset
    if selected_variant == "noisy":
        noise_cfg = config.get("noise", {})
        base_seed = config.get("training", {}).get("seed")
        train_dataset = NoisyAtisDataset(
            base_dataset=train_dataset,
            token_dropout_prob=noise_cfg.get("token_dropout_prob", 0.1),
            label_flip_prob=noise_cfg.get("label_flip_prob", 0.05),
            seed=base_seed,
            easy_frac=noise_cfg.get("easy_frac", 0.7),
            medium_frac=noise_cfg.get("medium_frac", 0.2),
            hard_frac=noise_cfg.get("hard_frac", 0.1),
            easy_token_dropout_prob=noise_cfg.get("token_dropout_prob_easy"),
            medium_token_dropout_prob=noise_cfg.get("token_dropout_prob_medium"),
            hard_token_dropout_prob=noise_cfg.get("token_dropout_prob_hard"),
            easy_label_flip_prob=noise_cfg.get("label_flip_prob_easy"),
            medium_label_flip_prob=noise_cfg.get("label_flip_prob_medium"),
            hard_label_flip_prob=noise_cfg.get("label_flip_prob_hard"),
            enable_difficulties=noise_cfg.get("enable_difficulties", True),
        )
        # Mirror train noise on validation so NER has difficulty labels for macro metrics.
        val_dataset = NoisyAtisDataset(
            base_dataset=val_dataset,
            token_dropout_prob=noise_cfg.get("token_dropout_prob", 0.1),
            label_flip_prob=noise_cfg.get("label_flip_prob", 0.05),
            seed=(base_seed + 1337) if base_seed is not None else None,
            easy_frac=noise_cfg.get("easy_frac", 0.7),
            medium_frac=noise_cfg.get("medium_frac", 0.2),
            hard_frac=noise_cfg.get("hard_frac", 0.1),
            easy_token_dropout_prob=noise_cfg.get("token_dropout_prob_easy"),
            medium_token_dropout_prob=noise_cfg.get("token_dropout_prob_medium"),
            hard_token_dropout_prob=noise_cfg.get("token_dropout_prob_hard"),
            easy_label_flip_prob=noise_cfg.get("label_flip_prob_easy"),
            medium_label_flip_prob=noise_cfg.get("label_flip_prob_medium"),
            hard_label_flip_prob=noise_cfg.get("label_flip_prob_hard"),
            enable_difficulties=noise_cfg.get("enable_difficulties", True),
        )
        return train_dataset, val_dataset

    raise ValueError(f"Unsupported ATIS variant: {selected_variant}")


def _rasa_json_to_bio_lines(json_path: Path) -> List[str]:
    """Convert Rasa-format ATIS JSON into BIO-tagged lines."""
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    examples = data.get("rasa_nlu_data", {}).get("common_examples", [])
    lines: List[str] = []
    for ex in examples:
        text = ex.get("text", "")
        if not text:
            continue
        tokens = text.strip().split()
        if not tokens:
            continue
        # Map tokens back to character spans for entity alignment.
        spans: List[Tuple[int, int]] = []
        cursor = 0
        for tok in tokens:
            start = text.find(tok, cursor)
            if start == -1:
                start = cursor
            end = start + len(tok)
            spans.append((start, end))
            cursor = end

        labels = ["O"] * len(tokens)
        for ent in ex.get("entities", []):
            ent_start = ent.get("start")
            ent_end = ent.get("end")
            ent_label = ent.get("entity")
            if ent_start is None or ent_end is None or not ent_label:
                continue
            first = True
            for i, (s, e) in enumerate(spans):
                if e <= ent_start or s >= ent_end:
                    continue
                labels[i] = f"{'B' if first else 'I'}-{ent_label}"
                first = False
        lines.append(f"{' '.join(tokens)}\t{' '.join(labels)}")
    return lines


def _clean_atis_bio_files(paths: List[Path]) -> int:
    """Normalize BIO files so token/label counts always match."""
    fixed = 0
    for path in paths:
        if not path.exists():
            continue
        cleaned: List[str] = []
        with path.open("r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) != 2:
                    # Fall back to all-O labels if the line is malformed.
                    tokens = line.split()
                    labels = ["O"] * len(tokens)
                    fixed += 1
                else:
                    tokens = parts[0].split()
                    labels = parts[1].split()
                if len(tokens) != len(labels):
                    fixed += 1
                    tokens_len = len(tokens)
                    labels = list(labels)
                    if len(labels) > tokens_len:
                        surplus = len(labels) - tokens_len
                        # Prefer removing extra leading/trailing "O" labels to keep entities intact.
                        while surplus and labels and labels[0] == "O":
                            labels.pop(0)
                            surplus -= 1
                        while surplus and labels and labels[-1] == "O":
                            labels.pop()
                            surplus -= 1
                        if surplus:
                            labels = labels[-tokens_len:]
                    elif len(labels) < tokens_len:
                        labels.extend(["O"] * (tokens_len - len(labels)))
                    if len(labels) > tokens_len:
                        labels = labels[:tokens_len]
                    elif len(labels) < tokens_len:
                        labels.extend(["O"] * (tokens_len - len(labels)))
                cleaned.append(f"{' '.join(tokens)}\t{' '.join(labels)}")
        path.write_text("\n".join(cleaned) + ("\n" if cleaned else ""), encoding="utf-8")
    return fixed


def maybe_prepare_atis_mini(data_dir: Path, train_file: str, val_file: str) -> None:
    """Ensure ATIS-mini files exist; download/convert from GitHub if missing."""
    train_path = data_dir / train_file
    val_path = data_dir / val_file
    if not (train_path.exists() and val_path.exists()):
        url = "https://github.com/howl-anderson/ATIS_dataset/archive/refs/heads/master.zip"
        tmpdir = Path(tempfile.mkdtemp(prefix="atis_download_"))
        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            with zipfile.ZipFile(BytesIO(resp.content)) as zf:
                zf.extractall(tmpdir)

            # Find the extracted repo root.
            candidates = [p for p in tmpdir.iterdir() if p.is_dir()]
            if not candidates:
                raise FileNotFoundError("ATIS archive extracted without a root directory.")
            repo_root = candidates[0]
            train_json = repo_root / "data" / "standard_format" / "rasa" / "train.json"
            val_json = repo_root / "data" / "standard_format" / "rasa" / "test.json"
            if not train_json.exists() or not val_json.exists():
                raise FileNotFoundError("Expected Rasa-format ATIS JSON files not found in archive.")

            data_dir.mkdir(parents=True, exist_ok=True)
            for src, dst in [(train_json, train_path), (val_json, val_path)]:
                lines = _rasa_json_to_bio_lines(src)
                with dst.open("w", encoding="utf-8") as f:
                    for line in lines:
                        f.write(line + "\n")
            print(f"[atis] Downloaded and prepared ATIS data to {data_dir}")
        except Exception as exc:  # pragma: no cover - safety net for download issues
            raise FileNotFoundError(
                f"Could not prepare ATIS data automatically: {exc}. "
                "Please download manually or set dataset.data_dir to existing files."
            ) from exc
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    cleaned = _clean_atis_bio_files([train_path, val_path])
    if cleaned:
        print(f"[atis] Auto-cleaned {cleaned} ATIS lines to align tokens and labels.")


__all__ = ["AtisMiniDataset", "NoisyAtisDataset", "get_atis_dataset", "maybe_prepare_atis_mini"]
