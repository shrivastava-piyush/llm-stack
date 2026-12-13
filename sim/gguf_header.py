"""Read tensor sizes from a GGUF file's header (no weights).

The GGUF header holds metadata and, for every tensor, its name, shape and ggml
type. From those we get exact bytes per tensor group. For a remote file only
the header is fetched, with HTTP range requests in 4 MiB chunks (typically
5-15 MB, mostly tokenizer metadata); the weights are never downloaded.

Groups (used by the roofline model):
  experts   routed MoE expert tensors (*_exps)      read: distinct experts used
  embed_in  token_embd (+ Gemma per-layer embedding) read: one row per token
  output    output.weight                            read: fully every token
  dense     everything else (attention, dense MLP, shared experts, norms, router)
  mtp       multi-token-prediction layers (unused in plain decode)
If there is no output.weight the output head is tied to token_embd.

Usage:
  python -m sim.gguf_header <url-or-path> [...]   print groups
  python -m sim.gguf_header --update              refresh sim/data/gguf_tensor_bytes.json
"""

from __future__ import annotations

import json
import struct
import sys
import urllib.request
from dataclasses import dataclass
from typing import Callable

# ggml type id -> (block size in values, bytes per block); from ggml.h / ggml.c type traits
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
}

# GGUF metadata value types: id -> struct format (None = special)
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_STRING, _ARRAY = 8, 9
CHUNK = 4 * 2**20


class _Reader:
    """Sequential reader over a byte source that is fetched lazily in chunks."""

    def __init__(self, fetch: Callable[[int, int], bytes]):
        self.fetch, self.buf, self.pos = fetch, b"", 0

    def take(self, n: int) -> bytes:
        while self.pos + n > len(self.buf):
            more = self.fetch(len(self.buf), CHUNK)
            if not more:
                raise EOFError("GGUF header truncated")
            self.buf += more
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def string(self) -> str:
        return self.take(self.u64()).decode("utf-8", errors="replace")

    def skip_value(self, vtype: int) -> object:
        if vtype in _SCALAR:
            fmt = _SCALAR[vtype]
            return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]
        if vtype == _STRING:
            return self.string()
        if vtype == _ARRAY:
            etype, n = self.u32(), self.u64()
            if etype in _SCALAR:  # fixed-size elements: skip in one go
                self.take(n * struct.calcsize(_SCALAR[etype]))
            else:
                for _ in range(n):
                    self.skip_value(etype)
            return None
        raise ValueError(f"unknown GGUF value type {vtype}")


@dataclass(frozen=True)
class TensorGroups:
    experts: int
    embed_in: int
    output: int  # 0 if tied (then the output head is token_embd)
    dense: int
    mtp: int
    token_embd: int  # bytes of token_embd alone (the tied output head)
    header_bytes: int  # bytes read to get here

    @property
    def total(self) -> int:
        return self.experts + self.embed_in + self.output + self.dense + self.mtp

    @property
    def output_read(self) -> int:
        """Bytes of the output head read per token."""
        return self.output or self.token_embd


def tensor_bytes(dims: list[int], ggml_type: int) -> int:
    _, block, size = GGML_TYPES[ggml_type]
    n = 1
    for d in dims:
        n *= d
    if n % block:
        raise ValueError(f"{n} values not a multiple of block {block}")
    return n // block * size


def classify(name: str) -> str:
    if "nextn" in name or name.startswith("mtp"):
        return "mtp"
    if "_exps" in name:
        return "experts"
    if name in ("token_embd.weight", "per_layer_token_embd.weight"):
        return "embed_in"
    if name == "output.weight":
        return "output"
    return "dense"


def parse(fetch: Callable[[int, int], bytes]) -> TensorGroups:
    r = _Reader(fetch)
    if r.take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version = r.u32()
    if version < 2:
        raise ValueError(f"GGUF v{version} not supported")
    n_tensors, n_kv = r.u64(), r.u64()
    for _ in range(n_kv):
        r.string()
        r.skip_value(r.u32())
    groups = {"experts": 0, "embed_in": 0, "output": 0, "dense": 0, "mtp": 0}
    token_embd = 0
    for _ in range(n_tensors):
        name = r.string()
        dims = [r.u64() for _ in range(r.u32())]
        ttype = r.u32()
        r.u64()  # data offset
        nbytes = tensor_bytes(dims, ttype)
        groups[classify(name)] += nbytes
        if name == "token_embd.weight":
            token_embd = nbytes
    return TensorGroups(token_embd=token_embd, header_bytes=r.pos, **groups)


def http_fetcher(url: str) -> Callable[[int, int], bytes]:
    def fetch(start: int, n: int) -> bytes:
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + n - 1}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            if resp.status != 206:
                raise RuntimeError(f"server ignored range request ({resp.status}); refusing full download")
            return resp.read()
    return fetch


def file_fetcher(path: str) -> Callable[[int, int], bytes]:
    def fetch(start: int, n: int) -> bytes:
        with open(path, "rb") as f:
            f.seek(start)
            return f.read(n)
    return fetch


def read_groups(src: str) -> TensorGroups:
    return parse(http_fetcher(src) if src.startswith("http") else file_fetcher(src))


def update_table() -> int:
    """Read the header of every file in sim.quants and write the JSON table."""
    from sim.quants import QUANTS, TENSOR_BYTES_JSON

    files, fetched, bad = {}, 0, 0
    for q in QUANTS:
        g = read_groups(q.file_url)
        fetched += g.header_bytes
        gap = q.size_bytes - g.header_bytes - g.total  # header padding to alignment only
        ok = 0 <= gap < 4096
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} {q.filename:42s} header {g.header_bytes / 1e6:5.1f} MB, gap {gap} B")
        files[q.filename] = {"url": q.file_url, "experts": g.experts, "embed_in": g.embed_in,
                             "output_read": g.output_read, "dense": g.dense, "mtp": g.mtp}
    TENSOR_BYTES_JSON.parent.mkdir(exist_ok=True)
    TENSOR_BYTES_JSON.write_text(json.dumps(
        {"note": "Generated by `python -m sim.gguf_header --update` from GGUF headers (no weights read).",
         "files": files}, indent=1, sort_keys=True) + "\n")
    print(f"headers fetched: {fetched / 1e6:.0f} MB total; wrote {TENSOR_BYTES_JSON}")
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--update"]:
        sys.exit(update_table())
    for src in sys.argv[1:]:
        g = read_groups(src)
        print(f"{src}\n  experts={g.experts} embed_in={g.embed_in} output={g.output} dense={g.dense} "
              f"mtp={g.mtp} token_embd={g.token_embd} total={g.total} header={g.header_bytes}")
