"""GGUF weight file sizes (bytes), from the Hugging Face file listings.

Source: `https://huggingface.co/api/models/<repo>/tree/main` (metadata only, no
weights downloaded), read 2026-12-13. These are exact file sizes, not
estimates. Text model only: the vision projector (mmproj) is not loaded.

`expert_bpw` is set where the expert tensors' format is known from the quant
name (MXFP4 = 4.25 bits/weight: 4-bit values + one 8-bit scale per 32). Then the
bits/weight of the remaining (dense) tensors is solved from the file size.
Otherwise one uniform bits/weight over all parameters is assumed (ESTIMATE:
real K-quant files keep some tensors at higher precision).
"""

from __future__ import annotations

from dataclasses import dataclass

LISTING_URL = "https://huggingface.co/api/models/{repo}/tree/main"
MXFP4_BPW = 4.25


@dataclass(frozen=True)
class QuantFile:
    model: str  # key in sim.models.CONFIGS
    quant: str
    size_bytes: int
    repo: str
    expert_bpw: float | None = None

    @property
    def source_url(self) -> str:
        return LISTING_URL.format(repo=self.repo)


_UNSLOTH = {
    "gemma4-26b-a4b": ("unsloth/gemma-4-26B-A4B-it-GGUF", {
        "UD-IQ4_XS": 13597177568,
        "UD-Q4_K_M": 16947541728,
        "UD-Q4_K_XL": 17010980576,
        "MXFP4_MOE": 16551048928,
        "UD-Q5_K_M": 21150365408,
        "UD-Q6_K": 23172478688,
        "Q8_0": 26859861728,
    }),
    "qwen3.5-27b": ("unsloth/Qwen3.5-27B-GGUF", {
        "IQ4_XS": 14977484704,
        "Q4_K_M": 16740812704,
        "UD-Q4_K_XL": 17621125024,
        "Q5_K_M": 19608995744,
        "Q6_K": 22453933984,
        "Q8_0": 28595763104,
    }),
    "qwen3.5-35b-a3b": ("unsloth/Qwen3.5-35B-A3B-GGUF", {
        "UD-IQ4_XS": 17486174848,
        "UD-Q4_K_L": 20205632160,
        "Q4_K_M": 22016023168,
        "MXFP4_MOE": 21587638912,
        "Q5_K_M": 26249607808,
    }),
    "qwen3.5-4b": ("unsloth/Qwen3.5-4B-GGUF", {
        "Q4_K_M": 2740937888,
        "Q5_K_M": 3143656608,
        "Q6_K": 3525956768,
        "Q8_0": 4482403488,
    }),
    "qwen3.5-9b": ("unsloth/Qwen3.5-9B-GGUF", {
        "IQ4_XS": 5168653536,
        "Q4_K_M": 5680522464,
        "Q5_K_M": 6577841376,
        "Q6_K": 7458301152,
        "Q8_0": 9527502048,
    }),
    "gemma4-e4b": ("unsloth/gemma-4-E4B-it-GGUF", {
        "IQ4_XS": 4715416704,
        "Q4_K_M": 4977171584,
        "Q5_K_M": 5481798784,
        "Q6_K": 7074929792,
        "Q8_0": 8192953472,
    }),
}


def _build() -> list[QuantFile]:
    files = []
    for model, (repo, sizes) in _UNSLOTH.items():
        for quant, size in sizes.items():
            bpw = MXFP4_BPW if quant == "MXFP4_MOE" else None
            files.append(QuantFile(model, quant, size, repo, bpw))
    # gpt-oss ships with MXFP4 experts; the official ggml-org conversion keeps them as-is.
    files.append(QuantFile("gpt-oss-20b", "MXFP4", 12109566624, "ggml-org/gpt-oss-20b-GGUF", MXFP4_BPW))
    return files


QUANTS: list[QuantFile] = _build()


def quants_for(model: str) -> list[QuantFile]:
    return [q for q in QUANTS if q.model == model]


def get(model: str, quant: str) -> QuantFile:
    for q in QUANTS:
        if q.model == model and q.quant == quant:
            return q
    raise KeyError(f"{model} {quant}")
