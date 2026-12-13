"""Model architectures, taken from each model's official Hugging Face config.json.

Every value in a CONFIGS[...]["config"] dict is copied verbatim from the
config.json at the given URL (the `text_config` part for multimodal models).
`layer_pattern` is a compact form of the config's `layer_types` list
(F = full_attention, S = sliding_attention, L = linear_attention, repeated).
`python -m sim.fetch_configs` re-downloads the files and checks every value.

Everything else here (layer counts, cache bytes, parameter counts) is DERIVED
by code from those values. Parameter counts ignore norms, biases and other
tensors below ~0.1% of the total; tests check them against published sizes.
"""

from __future__ import annotations

from dataclasses import dataclass

CONFIG_URL = "https://huggingface.co/{repo}/resolve/main/config.json"

CONFIGS: dict[str, dict] = {
    "gemma4-26b-a4b": {
        "name": "Gemma 4 26B-A4B",
        "repo": "google/gemma-4-26B-A4B-it",
        "family": "gemma4",
        "target": "gpu",
        "config": {
            "hidden_size": 2816,
            "num_hidden_layers": 30,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 256,
            "global_head_dim": 512,
            "num_global_key_value_heads": 2,
            "attention_k_eq_v": True,
            "sliding_window": 1024,
            "max_position_embeddings": 262144,
            "vocab_size": 262144,
            "intermediate_size": 2112,
            "enable_moe_block": True,
            "moe_intermediate_size": 704,
            "num_experts": 128,
            "top_k_experts": 8,
            "hidden_size_per_layer_input": 0,
            "num_kv_shared_layers": 0,
            "tie_word_embeddings": True,
            "layer_pattern": "SSSSSF",
        },
    },
    "qwen3.5-27b": {
        "name": "Qwen3.5-27B",
        "repo": "Qwen/Qwen3.5-27B",
        "family": "qwen3_5",
        "target": "gpu",
        "config": {
            "hidden_size": 5120,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "attn_output_gate": True,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "max_position_embeddings": 262144,
            "vocab_size": 248320,
            "intermediate_size": 17408,
            "tie_word_embeddings": False,
            "layer_pattern": "LLLF",
        },
    },
    "qwen3.5-35b-a3b": {
        "name": "Qwen3.5-35B-A3B",
        "repo": "Qwen/Qwen3.5-35B-A3B",
        "family": "qwen3_5_moe",
        "target": "gpu",
        "config": {
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "attn_output_gate": True,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "max_position_embeddings": 262144,
            "vocab_size": 248320,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "tie_word_embeddings": False,
            "layer_pattern": "LLLF",
        },
    },
    "gpt-oss-20b": {
        "name": "gpt-oss-20b",
        "repo": "openai/gpt-oss-20b",
        "family": "gpt_oss",
        "target": "gpu",
        "config": {
            "hidden_size": 2880,
            "num_hidden_layers": 24,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "sliding_window": 128,
            "max_position_embeddings": 131072,
            "vocab_size": 201088,
            "intermediate_size": 2880,
            "num_local_experts": 32,
            "num_experts_per_tok": 4,
            "tie_word_embeddings": False,
            "layer_pattern": "SF",
        },
    },
    "qwen3.5-4b": {
        "name": "Qwen3.5-4B",
        "repo": "Qwen/Qwen3.5-4B",
        "family": "qwen3_5",
        "target": "cpu",
        "config": {
            "hidden_size": 2560,
            "num_hidden_layers": 32,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "attn_output_gate": True,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "max_position_embeddings": 262144,
            "vocab_size": 248320,
            "intermediate_size": 9216,
            "tie_word_embeddings": True,
            "layer_pattern": "LLLF",
        },
    },
    "qwen3.5-9b": {
        "name": "Qwen3.5-9B",
        "repo": "Qwen/Qwen3.5-9B",
        "family": "qwen3_5",
        "target": "cpu",
        "config": {
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "attn_output_gate": True,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "max_position_embeddings": 262144,
            "vocab_size": 248320,
            "intermediate_size": 12288,
            "tie_word_embeddings": False,
            "layer_pattern": "LLLF",
        },
    },
    "gemma4-e4b": {
        "name": "Gemma 4 E4B",
        "repo": "google/gemma-4-E4B-it",
        "family": "gemma4",
        "target": "cpu",
        "config": {
            "hidden_size": 2560,
            "num_hidden_layers": 42,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "global_head_dim": 512,
            "num_global_key_value_heads": None,
            "attention_k_eq_v": False,
            "sliding_window": 512,
            "max_position_embeddings": 131072,
            "vocab_size": 262144,
            "intermediate_size": 10240,
            "enable_moe_block": False,
            "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262144,
            "num_kv_shared_layers": 18,
            "tie_word_embeddings": True,
            "layer_pattern": "SSSSSF",
        },
    },
}

GDN_STATE_BYTES = 4  # llama.cpp keeps Gated DeltaNet recurrent + conv state in f32


def config_url(key: str) -> str:
    return CONFIG_URL.format(repo=CONFIGS[key]["repo"])


def layer_types(pattern: str, n_layers: int) -> list[str]:
    names = {"F": "full_attention", "S": "sliding_attention", "L": "linear_attention"}
    return [names[pattern[i % len(pattern)]] for i in range(n_layers)]


@dataclass(frozen=True)
class Arch:
    """What the memory and speed models need, derived from one config."""

    key: str
    name: str
    target: str  # "gpu" or "cpu" (shortlist role from the plan)
    max_ctx: int
    hidden: int
    vocab: int
    tied: bool  # output head shares the input embedding tensor
    n_heads: int  # query heads (attention FLOPs)
    # layers that own a KV cache / state (shared-KV layers excluded)
    full_layers: int
    swa_layers: int
    linear_layers: int
    swa_window: int  # 0 if no sliding-window layers
    full_kv_heads: int
    full_head_dim: int
    full_k_eq_v: bool
    swa_kv_heads: int
    swa_head_dim: int
    linear_state_bytes: int  # per linear layer, per sequence
    # parameter counts (derived)
    params_embed_in: int  # input embedding tables (only one row read per token)
    params_output: int  # output head; read in full every token (tied = same tensor)
    params_dense: int  # all non-expert layer weights (read every token)
    params_expert_each: int  # one expert in one layer
    n_experts: int  # per MoE layer (0 = dense model)
    top_k: int
    moe_layers: int

    @property
    def params_experts_total(self) -> int:
        return self.params_expert_each * self.n_experts * self.moe_layers

    @property
    def params_total(self) -> int:
        """Unique parameters stored in the weights file."""
        output_extra = 0 if self.tied else self.params_output
        return self.params_embed_in + output_extra + self.params_dense + self.params_experts_total

    @property
    def params_active(self) -> int:
        """Weights read for one token at batch 1 (input embedding row ignored)."""
        return self.params_output + self.params_dense + self.params_expert_each * self.top_k * self.moe_layers


def _attn_params(h: int, heads: int, kv_heads: int, hd: int, out_gate: bool = False, k_eq_v: bool = False) -> int:
    q = h * heads * hd * (2 if out_gate else 1)
    k = h * kv_heads * hd
    v = 0 if k_eq_v else k
    o = heads * hd * h
    return q + k + v + o


def _gdn_params(h: int, kh: int, vh: int, kd: int, vd: int, kernel: int) -> int:
    """Gated DeltaNet layer: in_proj_qkv, in_proj_z, in_proj_a/b, conv1d, out_proj."""
    conv_dim = 2 * kh * kd + vh * vd
    return h * conv_dim + h * vh * vd + 2 * h * vh + conv_dim * kernel + vh * vd * h


def _gdn_state_bytes(kh: int, vh: int, kd: int, vd: int, kernel: int) -> int:
    recurrent = vh * kd * vd
    conv = (kernel - 1) * (2 * kh * kd + vh * vd)
    return (recurrent + conv) * GDN_STATE_BYTES


def _mlp(h: int, inter: int) -> int:
    return 3 * h * inter  # gate, up, down


def build_arch(key: str) -> Arch:
    entry = CONFIGS[key]
    c = entry["config"]
    fam = entry["family"]
    h, L, V = c["hidden_size"], c["num_hidden_layers"], c["vocab_size"]
    types = layer_types(c["layer_pattern"], L)
    tied = c["tie_word_embeddings"]

    n_experts = top_k = moe_layers = expert_each = 0
    linear_state = 0
    swa_window = c.get("sliding_window", 0) if "S" in c["layer_pattern"] else 0
    embed_in = V * h
    dense = 0

    if fam in ("qwen3_5", "qwen3_5_moe"):
        kh, vh = c["linear_num_key_heads"], c["linear_num_value_heads"]
        kd, vd, kern = c["linear_key_head_dim"], c["linear_value_head_dim"], c["linear_conv_kernel_dim"]
        full_attn = _attn_params(h, c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], c["attn_output_gate"])
        lin = _gdn_params(h, kh, vh, kd, vd, kern)
        linear_state = _gdn_state_bytes(kh, vh, kd, vd, kern)
        dense += sum(full_attn if t == "full_attention" else lin for t in types)
        if fam == "qwen3_5":
            dense += L * _mlp(h, c["intermediate_size"])
        else:
            n_experts, top_k, moe_layers = c["num_experts"], c["num_experts_per_tok"], L
            expert_each = _mlp(h, c["moe_intermediate_size"])
            dense += L * (_mlp(h, c["shared_expert_intermediate_size"]) + h + h * n_experts)  # shared expert, its gate, router
        full_kv, full_hd, k_eq_v = c["num_key_value_heads"], c["head_dim"], False
        swa_kv, swa_hd = 0, 0
        own_cache = types
    elif fam == "gpt_oss":
        attn = _attn_params(h, c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"])
        n_experts, top_k, moe_layers = c["num_local_experts"], c["num_experts_per_tok"], L
        expert_each = _mlp(h, c["intermediate_size"])
        dense += L * (attn + h * n_experts)
        full_kv = swa_kv = c["num_key_value_heads"]
        full_hd = swa_hd = c["head_dim"]
        k_eq_v = False
        own_cache = types
    elif fam == "gemma4":
        heads = c["num_attention_heads"]
        swa_kv, swa_hd = c["num_key_value_heads"], c["head_dim"]
        full_kv = c["num_global_key_value_heads"] or c["num_key_value_heads"]
        full_hd = c["global_head_dim"]
        k_eq_v = c["attention_k_eq_v"]
        for t in types:
            if t == "full_attention":
                dense += _attn_params(h, heads, full_kv, full_hd, k_eq_v=k_eq_v)
            else:
                dense += _attn_params(h, heads, swa_kv, swa_hd)
        dense += L * _mlp(h, c["intermediate_size"])
        if c["enable_moe_block"]:
            n_experts, top_k, moe_layers = c["num_experts"], c["top_k_experts"], L
            expert_each = _mlp(h, c["moe_intermediate_size"])
            dense += L * h * n_experts  # router
        ple = c["hidden_size_per_layer_input"]
        if ple:
            embed_in += c["vocab_size_per_layer_input"] * L * ple  # per-layer embeddings (row lookup)
            dense += h * L * ple + L * 2 * h * ple  # model projection + per-layer gate/proj
        # the last num_kv_shared_layers reuse earlier layers' cache
        own_cache = types[: L - c["num_kv_shared_layers"]]
    else:
        raise ValueError(f"unknown family {fam}")

    arch = Arch(
        key=key,
        name=entry["name"],
        target=entry["target"],
        max_ctx=c["max_position_embeddings"],
        hidden=h,
        vocab=V,
        tied=tied,
        n_heads=c["num_attention_heads"],
        full_layers=own_cache.count("full_attention"),
        swa_layers=own_cache.count("sliding_attention"),
        linear_layers=own_cache.count("linear_attention"),
        swa_window=swa_window,
        full_kv_heads=full_kv,
        full_head_dim=full_hd,
        full_k_eq_v=k_eq_v,
        swa_kv_heads=swa_kv,
        swa_head_dim=swa_hd,
        linear_state_bytes=linear_state,
        params_embed_in=embed_in,
        params_output=V * h,
        params_dense=dense,
        params_expert_each=expert_each,
        n_experts=n_experts,
        top_k=top_k,
        moe_layers=moe_layers,
    )
    return arch


ARCHS: dict[str, Arch] = {k: build_arch(k) for k in CONFIGS}
