from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import threading
from typing import Any

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_ADAPTER_MODEL_ID = "SaProtHub/Model-Solubility-prediction-650M"
SOLUBILITY_LABELS = {0: "insoluble", 1: "soluble"}
VALID_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")


def _normalize_sequence_text(raw_text: str) -> str:
    text = raw_text.strip()
    if not text:
        raise ValueError("Protein sequence input is empty.")

    if text.startswith(">"):
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        text = "".join(line for line in lines if not line.startswith(">"))
    else:
        text = "".join(text.split())

    sequence = text.upper()
    invalid = sorted({char for char in sequence if char not in VALID_AMINO_ACIDS})
    if invalid:
        invalid_str = ", ".join(invalid)
        raise ValueError(
            "Protein sequence contains unsupported residues. "
            f"Supported residues: {''.join(sorted(VALID_AMINO_ACIDS))}. "
            f"Found: {invalid_str}."
        )
    return sequence


def load_sequence(sequence: str | None = None, sequence_file: str | Path | None = None) -> str:
    if sequence and sequence_file:
        raise ValueError("Provide either `sequence` or `sequence_file`, not both.")
    if sequence_file:
        return _normalize_sequence_text(Path(sequence_file).read_text())
    if sequence:
        return _normalize_sequence_text(sequence)
    raise ValueError("Either `sequence` or `sequence_file` is required.")


def sequence_to_saprot_aa(sequence: str) -> str:
    normalized = _normalize_sequence_text(sequence)
    return "".join(f"{residue}#" for residue in normalized)


def pick_device(preferred_device: str | None = None) -> str:
    if preferred_device:
        return preferred_device
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def pick_torch_dtype(device: str) -> torch.dtype:
    if not device.startswith("cuda"):
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


@dataclass
class SolubilityPrediction:
    sequence: str
    saprot_sequence: str
    predicted_class: int
    predicted_label: str
    soluble_probability: float
    insoluble_probability: float
    logits: list[float]
    device: str
    dtype: str
    base_model_id: str
    adapter_model_id: str
    max_length: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SaProtSolubilityPredictor:
    def __init__(
        self,
        adapter_model_id: str = DEFAULT_ADAPTER_MODEL_ID,
        *,
        base_model_id: str | None = None,
        device: str | None = None,
    ) -> None:
        self.adapter_model_id = adapter_model_id
        self.device = pick_device(device)
        self.dtype = pick_torch_dtype(self.device)

        peft_config = PeftConfig.from_pretrained(self.adapter_model_id)
        self.base_model_id = (
            str(base_model_id or "").strip()
            or peft_config.base_model_name_or_path
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_id)
        self.model = self._load_model()
        self.model.eval()
        self._predict_lock = threading.Lock()

        self.max_length = int(getattr(self.model.config, "max_position_embeddings", 1026))

    def _load_model(self) -> PeftModel:
        model = AutoModelForSequenceClassification.from_pretrained(
            self.base_model_id,
            num_labels=2,
            torch_dtype=self.dtype,
        )
        model = PeftModel.from_pretrained(model, self.adapter_model_id)
        model.to(device=self.device, dtype=self.dtype)
        return model

    def _reload_model(self, *, dtype: torch.dtype) -> None:
        self.dtype = dtype
        self.model = self._load_model()
        self.model.eval()

    def predict(self, sequence: str) -> SolubilityPrediction:
        normalized_sequence = _normalize_sequence_text(sequence)
        saprot_sequence = sequence_to_saprot_aa(normalized_sequence)
        with self._predict_lock:
            encoded = self.tokenizer(
                saprot_sequence,
                add_special_tokens=True,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}

            with torch.inference_mode():
                try:
                    outputs = self.model(**encoded)
                except RuntimeError as exc:
                    error_text = str(exc)
                    if (
                        self.device.startswith("cuda")
                        and self.dtype == torch.bfloat16
                        and (
                            "expected scalar type BFloat16 but found Float" in error_text
                            or "expected scalar type BFloat16" in error_text
                        )
                    ):
                        self._reload_model(dtype=torch.float32)
                        encoded = {key: value.to(self.device) for key, value in encoded.items()}
                        outputs = self.model(**encoded)
                    else:
                        raise
                logits_tensor = outputs.logits[0].detach().float().cpu()

        probabilities = torch.softmax(logits_tensor, dim=-1)
        if logits_tensor.numel() != 2:
            raise ValueError(
                f"Expected 2-class logits from the adapter, got shape {tuple(logits_tensor.shape)}."
            )

        predicted_class = int(torch.argmax(probabilities).item())
        return SolubilityPrediction(
            sequence=normalized_sequence,
            saprot_sequence=saprot_sequence,
            predicted_class=predicted_class,
            predicted_label=SOLUBILITY_LABELS.get(predicted_class, f"class_{predicted_class}"),
            soluble_probability=float(probabilities[1].item()),
            insoluble_probability=float(probabilities[0].item()),
            logits=[float(value) for value in logits_tensor.tolist()],
            device=self.device,
            dtype=str(self.dtype).replace("torch.", ""),
            base_model_id=self.base_model_id,
            adapter_model_id=self.adapter_model_id,
            max_length=self.max_length,
        )
