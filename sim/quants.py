"""GGUF weight files: exact sizes and per-tensor-group bytes.

- size_bytes: from the Hugging Face file listing
  `https://huggingface.co/api/models/<repo>/tree/main`, read 2026-12-13.
- tensor groups (experts / dense / output / input embedding): parsed from each
  file's GGUF header by `python -m sim.gguf_header --update` (header only, no
  weights), stored in sim/data/gguf_tensor_bytes.json.
Both are taken from files, not estimated. Text model only: the vision
projector (mmproj) is not loaded.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

LISTING_URL = "https://huggingface.co/api/models/{repo}/tree/main"
FILE_URL = "https://huggingface.co/{repo}/resolve/main/{filename}"
TENSOR_BYTES_JSON = Path(__file__).parent / "data" / "gguf_tensor_bytes.json"


@dataclass(frozen=True)
class TensorBytes:
    """Bytes per tensor group of one GGUF file (see sim.gguf_header)."""

    experts: int
    embed_in: int
    output_read: int  # output head bytes read per token (token_embd if tied)
    dense: int


@dataclass(frozen=True)
class QuantFile:
    model: str  # key in sim.models.CONFIGS
    quant: str
    size_bytes: int
    repo: str
    prefix: str  # filename = f"{prefix}-{quant}.gguf"

    @property
    def filename(self) -> str:
        return f"{self.prefix}-{self.quant}.gguf"

    @property
    def source_url(self) -> str:
        return LISTING_URL.format(repo=self.repo)

    @property
    def file_url(self) -> str:
        return FILE_URL.format(repo=self.repo, filename=self.filename)

    @property
    def tensors(self) -> TensorBytes:
        entry = _tensor_table()[self.filename]
        return TensorBytes(entry["experts"], entry["embed_in"], entry["output_read"], entry["dense"])


_UNSLOTH = {
    "gemma4-26b-a4b": ("unsloth/gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it", {
        "UD-IQ4_XS": 13597177568,
        "UD-Q4_K_M": 16947541728,
        "UD-Q4_K_XL": 17010980576,
        "MXFP4_MOE": 16551048928,
        "UD-Q5_K_M": 21150365408,
        "UD-Q6_K": 23172478688,
        "Q8_0": 26859861728,
    }),
    "qwen3.5-27b": ("unsloth/Qwen3.5-27B-GGUF", "Qwen3.5-27B", {
        "IQ4_XS": 14977484704,
        "Q4_K_M": 16740812704,
        "UD-Q4_K_XL": 17621125024,
        "Q5_K_M": 19608995744,
        "Q6_K": 22453933984,
        "Q8_0": 28595763104,
    }),
    "qwen3.5-35b-a3b": ("unsloth/Qwen3.5-35B-A3B-GGUF", "Qwen3.5-35B-A3B", {
        "UD-IQ4_XS": 17486174848,
        "UD-Q4_K_L": 20205632160,
        "Q4_K_M": 22016023168,
        "MXFP4_MOE": 21587638912,
        "Q5_K_M": 26249607808,
    }),
    "qwen3.5-4b": ("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B", {
        "Q4_K_M": 2740937888,
        "Q5_K_M": 3143656608,
        "Q6_K": 3525956768,
        "Q8_0": 4482403488,
    }),
    "qwen3.5-9b": ("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B", {
        "IQ4_XS": 5168653536,
        "Q4_K_M": 5680522464,
        "Q5_K_M": 6577841376,
        "Q6_K": 7458301152,
        "Q8_0": 9527502048,
    }),
    "gemma4-e4b": ("unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it", {
        "IQ4_XS": 4715416704,
        "Q4_K_M": 4977171584,
        "Q5_K_M": 5481798784,
        "Q6_K": 7074929792,
        "Q8_0": 8192953472,
    }),
}


def _build() -> list[QuantFile]:
    files = []
    for model, (repo, prefix, sizes) in _UNSLOTH.items():
        for quant, size in sizes.items():
            files.append(QuantFile(model, quant, size, repo, prefix))
    # gpt-oss ships with MXFP4 experts; the official ggml-org conversion keeps them as-is.
    files.append(QuantFile("gpt-oss-20b", "MXFP4", 12109566624, "ggml-org/gpt-oss-20b-GGUF", "gpt-oss-20b"))
    return files


@cache
def _tensor_table() -> dict:
    return json.loads(TENSOR_BYTES_JSON.read_text())["files"]


QUANTS: list[QuantFile] = _build()


def quants_for(model: str) -> list[QuantFile]:
    return [q for q in QUANTS if q.model == model]


def get(model: str, quant: str) -> QuantFile:
    for q in QUANTS:
        if q.model == model and q.quant == quant:
            return q
    raise KeyError(f"{model} {quant}")
