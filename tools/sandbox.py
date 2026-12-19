"""The `python` tool: run model-written code in a locked-down Docker container.

The container gets only the job workspace (at /work): no network, read-only root, no capabilities,
memory/CPU/process limits, the host user's uid (so files it writes belong to the owner).
Image: deploy/sandbox (build with deploy/sandbox/build.sh).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import uuid
from dataclasses import dataclass

from tools.base import Context, Tool, ToolError

IMAGE = os.environ.get("LLM_SANDBOX_IMAGE", "llm-sandbox:4")
MAX_OUTPUT_CHARS = 20_000
SPILL = ".spill"         # in the workspace (on disk): temp files of big sorts and joins, removed after the run


@dataclass(frozen=True)
class Profile:
    """Limits of one sandbox run. Numbers are choices (estimates of what fits), not measurements."""
    name: str
    memory: str
    cpus: str
    timeout_s: float


CHAT = Profile("chat", "2g", "2", 120.0)        # quick answers, next to both models in RAM
BATCH = Profile("batch", "8g", "6", 4 * 3600.0)  # long jobs: ~17 GiB RAM is free with both models loaded
TIMEOUT_S = CHAT.timeout_s


@dataclass(frozen=True)
class RunResult:
    exit_code: int | None  # None = killed at the timeout
    output: str            # stdout and stderr, interleaved


def docker_command(ctx: Context, name: str, image: str = IMAGE, profile: Profile = CHAT) -> list[str]:
    """TMPDIR points into the workspace: Python's and Polars' temp files spill to disk, not to the small /tmp."""
    return ["docker", "run", "--rm", "-i", "--name", name,
            "--network", "none", "--read-only", "--tmpfs", "/tmp:rw,size=256m",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--memory", profile.memory, "--memory-swap", profile.memory, "--cpus", profile.cpus,
            "--pids-limit", "256", "--user", f"{os.getuid()}:{os.getgid()}",
            "-e", f"TMPDIR=/work/{SPILL}", "-e", f"POLARS_TEMP_DIR=/work/{SPILL}", "-e", f"OMP_NUM_THREADS={profile.cpus}",
            "-v", f"{ctx.workspace.resolve()}:/work", "-w", "/work",
            image, "python", "-"]


def clip(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Keep the start and the end (errors are usually at the end)."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[... {len(text) - limit} chars cut ...]\n{text[-half:]}"


def run_code(code: str, ctx: Context, timeout_s: float | None = None, image: str = IMAGE,
             profile: Profile = CHAT) -> RunResult:
    name = f"llm-sbx-{uuid.uuid4().hex[:12]}"
    spill = ctx.workspace / SPILL
    spill.mkdir(parents=True, exist_ok=True)
    try:
        p = subprocess.run(docker_command(ctx, name, image, profile), input=code, text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout_s or profile.timeout_s)
    except subprocess.TimeoutExpired as e:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30)  # kill + remove, synchronous
        partial = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        return RunResult(None, clip(partial))
    finally:
        shutil.rmtree(spill, ignore_errors=True)
    out = p.stdout
    if p.returncode == 137:  # SIGKILL from the kernel: the memory limit
        out += (f"\n[killed: over the {profile.memory} memory limit. Do not load big data into pandas: use duckdb "
                "(SQL straight on CSV/Parquet files, spills to disk) or polars lazy scans, and aggregate before "
                "loading results.]")
    return RunResult(p.returncode, clip(out))


# Owner rules: deterministic only (no random numbers) and never invented data presented as real.
RANDOM = re.compile(r"\b(?:np\.random|numpy\.random|default_rng|import random\b|from random import|"
                    r"random\.(?:random|randint|uniform|gauss|choice|choices|sample|shuffle|seed)\b)")
INVENTED = re.compile(r"#[^\n]*\b(?:synthetic|hypothetical|realistic|illustrative|made[- ]up|fake|dummy|"
                      r"placeholder|sample data|example data|approximate data|simulated data)\b", re.I)


def refusal(code: str) -> str | None:
    if RANDOM.search(code):
        return ("refused: random numbers are not allowed (deterministic analysis only). Use real data: "
                "price_history, earnings_dates, download_url or the owner's files.")
    if INVENTED.search(code):
        return ("refused: this code works on invented data. Never make up data. Get real data (price_history, "
                "earnings_dates, download_url) or tell the owner exactly which data you could not get.")
    return None


def python_tool(args: dict, ctx: Context) -> str:
    code = args.get("code")
    if not isinstance(code, str) or not code.strip():
        raise ToolError("code must be a non-empty string")
    if (why := refusal(code)) is not None:
        return why
    profile = BATCH if "batch" in ctx.flags else CHAT
    r = run_code(code, ctx, profile=profile)
    if r.exit_code is None:
        return f"timeout after {profile.timeout_s:.0f} s (killed)\n{r.output}"
    return f"exit {r.exit_code}\n{r.output}" if r.output else f"exit {r.exit_code} (no output)"


PYTHON_TOOL = Tool(
    name="python",
    description=("Run Python 3.12 code in a sandbox with no network: numpy, pandas, duckdb, polars. "
                 "Big data (measured limits): pandas needs ~3.5x a CSV's size in memory, so for files over ~300 MB "
                 "use duckdb SQL straight on the files (spills to disk; convert big CSVs to Parquet once). Polars "
                 "cannot spill a group-by: use duckdb for many distinct keys. Same answer every run: aggregate "
                 "money as DECIMAL or round sums, and give ORDER BY a tie-breaker (float sums and tied rows change "
                 "with the CPU count). Skewed joins (one key in many rows): aggregate each side per key, then join. "
                 "The current folder is the job workspace: read input files and write results there. "
                 "Print what you need to see; only printed output comes back. Use this for every calculation."),
    parameters={"type": "object",
                "properties": {"code": {"type": "string", "description": "a complete Python script"}},
                "required": ["code"]},
    run=python_tool,
)
