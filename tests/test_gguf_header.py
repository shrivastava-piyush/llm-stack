"""GGUF header parser on a hand-built header, and consistency of the generated table."""

import struct

import pytest

from sim.gguf_header import classify, parse, tensor_bytes
from sim.models import ARCHS
from sim.quants import QUANTS


def _s(text: str) -> bytes:
    b = text.encode()
    return struct.pack("<Q", len(b)) + b


def _tensor(name: str, dims: list[int], ttype: int) -> bytes:
    return _s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", ttype, 0)


def _header() -> bytes:
    kv = (_s("general.architecture") + struct.pack("<I", 8) + _s("test")
          + _s("tokenizer.ggml.scores") + struct.pack("<IIQ", 9, 6, 3) + struct.pack("<3f", 0, 1, 2)  # f32 array
          + _s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + _s("a") + _s("bc"))         # string array
    tensors = [
        _tensor("token_embd.weight", [256, 1000], 12),        # Q4_K: 256*1000/256*144 = 144000
        _tensor("blk.0.attn_q.weight", [256, 256], 8),         # Q8_0: 65536/32*34 = 69632
        _tensor("blk.0.ffn_up_exps.weight", [256, 64, 8], 39),  # MXFP4: 131072/32*17 = 69632
        _tensor("blk.0.attn_norm.weight", [256], 0),           # F32: 1024
    ]
    return b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 3) + kv + b"".join(tensors)


def test_parse_hand_built_header():
    data = _header()
    g = parse(lambda start, n: data[start:start + n])
    assert g.embed_in == 144000 and g.token_embd == 144000
    assert g.output == 0 and g.output_read == 144000  # tied: no output.weight
    assert g.dense == 69632 + 1024
    assert g.experts == 69632
    assert g.header_bytes == len(data)


def test_parse_rejects_non_gguf():
    with pytest.raises(ValueError):
        parse(lambda s, n: b"NOPE" + b"\0" * 64)


@pytest.mark.parametrize("dims,ttype,expected", [
    ([4096], 0, 16384), ([32, 2], 1, 128), ([256], 14, 210), ([512], 23, 272), ([64], 39, 34), ([64], 30, 128),
])
def test_tensor_bytes(dims, ttype, expected):
    assert tensor_bytes(dims, ttype) == expected


def test_classify():
    assert classify("blk.3.ffn_down_exps.weight") == "experts"
    assert classify("blk.3.ffn_down_shexp.weight") == "dense"
    assert classify("per_layer_token_embd.weight") == "embed_in"
    assert classify("output.weight") == "output"


@pytest.mark.parametrize("q", QUANTS, ids=lambda q: q.filename)
def test_generated_table_accounts_for_whole_file(q):
    t = q.tensors
    # tied models have no output.weight: the output head is token_embd, already in embed_in
    output_tensor = 0 if ARCHS[q.model].tied else t.output_read
    header = q.size_bytes - (t.experts + t.embed_in + t.dense + output_tensor)
    assert 5e6 < header < 20e6  # GGUF headers here are 11-16 MB (mostly tokenizer)
