# Progress

## Phase: simulations only (plan §9d Layer A) — 2026-12-13

### Done
- Repo initialised locally. Repo-local git identity uses the GitHub noreply address.
- `sim/models.py`: 7 model configs; every stored value verified against the official config.json (`python -m sim.fetch_configs` → all OK).
- `sim/quants.py` + `sim/gguf_header.py`: 33 GGUF files; sizes from HF listings; tensor-group bytes from GGUF headers
  (range reads, 423 MB of header metadata, no weights). Header + tensors = file size for all 33 (≤1.2 KB padding).
- `sim/vram.py`, `sim/roofline.py`, `sim/thermal.py`, `sim/report.py`; 93 pytest tests, all passing.
- Report: `~/llm-data/sim/layer-a-report.md`.

### Decisions
- Plain venv (`uv` not installed). Standard library only at runtime; pytest for tests.
- All estimates live in `sim/assumptions.py` with a note each; the report prints them. Config- and file-derived numbers are not estimates.
- Weights bytes read per token come from exact GGUF tensor groups, not a uniform bits/weight estimate
  (the uniform estimate under-counted dense/attention bytes by ~2x on unsloth MoE files and mis-ranked them).
- KV cache: K and V both stored for Gemma 4 global layers (`attention_k_eq_v`), conservative; option `k_eq_v_shares_cache` exists.
- Sliding-window cache = min(ctx, window + n_ubatch) per slot (llama.cpp default, not `--swa-full`).
- Full GGUF file counted in VRAM (conservative; llama.cpp may keep the input embedding in host RAM).
- MoE expert reads at batch > 1: closed-form expectation under uniform routing (upper bound). No sampling anywhere.
- Ranking: fitting configs by predicted per-slot tok/s with the context full, at the plan's 200 W cap.
- CPU evaluated at the plan's 5 GiB RAM budget and at 8 GiB for comparison.

### Next (owner requests, 2026-12-15, in order)
1. Audit dashboard chat "📊 Savings & stats": weekly condensed report (savings, GPU temp avg/max, power,
   energy, jobs, verification blocks, Claude usage) Mondays 09:00 + `stats` on demand; instant alerts only
   for extreme anomalies (GPU >= 83 °C 3 min, model down 10 min, 3+ restarts/h, disk < 5 %, 5+ failed
   jobs/h, Claude cap hit), once each, with "resolved". Needs a read-only GPU sampler (agent/telemetry.py).
   STATUS (2026-12-17): live. llm-telemetry.service samples the GPU every minute into audit.db (first samples
   checked). Fixed: the report crashed on chats logged before routes existed (route NULL, 10 rows from
   2026-12-14), which would have broken Monday's report and `stats`. Kept both nvidia-smi parsers: the trial one
   reads no load and fails on [N/A]; the agent one tolerates it. Alerts not triggered live (no test in the
   owner's chat); covered by unit tests.
2. Long-job mode: researched; edge cases and plan in docs/long-jobs-and-limits.md (durable stage runner,
   GPU slot for chat, budgeted Claude, big-data sandbox profile with DuckDB, analysis correctness).
   Found and fixed: jobs > 1 h ran twice (stale requeue ignored the owning worker).
3. Explore/exploit routing: deep read of Snell et al. 2024 (test-time compute) in
   docs/research/snell-2024-test-time-compute.md, with a mapping to this stack (§10). Key facts: the
   best strategy depends on model-specific difficulty; self-revision flips ~38 % of correct answers
   (need selection across attempts); the paper never pays for difficulty estimation (open problem).
   Measured: temperature-0 replies are byte-identical across 3 runs (one request at a time); not yet
   tested with the other slot busy. Next: design from §10.5, with outcome labels logged first.

4. Talk to Claude from the phone (2026-12-15): "claude, <msg>" for one message, "claude on/off" per chat;
   the reply says when Claude was unavailable and the local model answered. Live: a job through the real
   worker was answered by Claude (handoff logged). NOT yet tried by the owner in Element.
   Dashboard went live with this restart: crashed on SQLite cross-thread use; fixed, weekly report posted.

5. Claude budget (2026-12-15): replaced "6 calls / 5 h, 20 / day" with pacing on the subscription's real
   usage (each call reports 5-hour and weekly %; also read from Claude Code's cache). Owner-adjustable in
   chat: claude budget week|5h|burst <percent>. Defaults (choices): week cap 85 %, 5-hour cap 90 %, burst 20 %.
   Automatic hand-offs follow the even weekly line + burst; direct asks only hit the caps. Live: an owner
   ask went through the worker and recorded 5 h 8 %, week 37 %. Not yet tried by the owner in Element.
   Found: two workers migrating the jobs table at once crashed one (duplicate column); fixed.

6. Self-healing console (2026-12-16): the owner's tmux session ended at 00:36:32 while idle. Evidence: no reboot,
   OOM or tmux crash report (a test crash does leave one); Claude's shutdown record came 0.4 s before tmux ended,
   so Claude closed first and the window after it. Replays: a burst of Ctrl-D matches that order; killing tmux
   does not. What sent it is unknown. Fix: llm-console.service (tmux owned by systemd, not an SSH login) +
   scripts/console-session.sh (keeps Claude running, same conversation) + `llm` to attach from any terminal.
   Tested live: tmux killed 5 ways -> back in 2-4 s; real Claude closed / killed -> restarted; dropped client ->
   unaffected. NOT tested: a real reboot; the hand-over from the owner's current session.
   Not covered: Tailscale is the only remote route; power, internet and hardware failures.

7. Permissions (2026-12-16, owner: "it should rarely ask"): tools/policy.py rewritten. Reading never asks (also
   pipes, chains, $(pgrep ..)); undoable changes run at once; one yes covers the rest of a task; irreversible or
   secret-touching commands ask each time; the request says in plain words what changes. Replay of the 54 real
   requests: 7 would ask (5 of those were test runs without a job), was 54. Dropped on the owner's decision: the
   rule that every change asks after web content (still asks: irreversible, network, secrets, protected files).

8. Claude chat (2026-12-16): "🟣 Claude" room = full Claude Code session (agent/claude_chat.py,
   chat/claude_mode.py, chat/claude_live.py, llm-claude-worker.service); other chats keep the GPU + Claude mix.
   Continues across restarts, takes messages mid-task, stop, files both ways, background work, copies of terminal
   conversations (claude chats / claude open). Tested end to end with encryption on a throwaway server and test
   accounts with the real CLI, incl. both services restarted mid-task. NOT yet tried by the owner in Element.

9. Big data without Spark (2026-12-18): measured in the real sandbox up to 1B rows (docs/long-jobs-and-limits.md,
   "B, measured"). Sandbox image llm-sandbox:4: DuckDB 2.0.1, Polars 2.2.0, PyArrow 26.0.1; chat and batch
   profiles; temp files spill to the workspace disk; DuckDB capped at 60 % of the container (stopped OOM kills);
   tool guidance for pandas limits, skewed joins and deterministic sums. Open: which jobs get the batch profile
   (with the long-job runner and the chat GPU slot).

9. Spoken replies (2026-12-18, owner's rule): answers over 30 words go out as a voice message only, shorter ones as
   text; "... in text" in a question or the command `text` gives the writing; `voice on | off` per chat. Off in the
   Claude room. chat/voice.py: fixed rules turn Markdown into sentences (no model, so no fact changes), Kokoro
   reads them on the CPU in its own process; any failure falls back to text. Commands, approvals, errors and the
   dashboard stay text. Audio files now get a player (chat/audio.py). Checked end to end with encryption on a
   throwaway server: trials/e2e_voice.py, 8/8. Playback on the owner's phone: to be confirmed by the owner.

10. Outage 2026-12-20 (chats broken 16:23-23:15, GPU history missing from 03:25): agent/anomalies.py opened jobs.db every minute
   with `with sqlite3.connect()`, which never closes; the sampler ran out of file descriptors in the middle of a write and
   kept audit.db locked, so the GPU worker crash-looped (~600 restarts). Fixed: closing(), rollback on errors, a locked
   audit.db loses a log row instead of the answer, the sampler exits after 5 bad rounds (systemd restarts it), and the
   chat bot itself warns when no GPU sample arrives for 10 minutes.
   Also: a job that raises fails after 2 tries without stopping the worker; one cut off 3 times is given up.

11. Unanswered approvals (2026-12-20): job 118 asked three times for the same download; each wait took 10 minutes until
   Claude's 30-minute limit ended the task. Now one unanswered request (or two noes, or a no to the same command) settles
   it for that job: later requests are refused at once and the model is told to finish without and say what is missing.

### Blocked on user
- Second remote route that does not need Tailscale (Claude Remote Control): needs the owner's OK.
- NO REBOOTS until 2027-01-13 (owner, 2026-12-18): nothing that reboots or needs a reboot unless absolutely
  necessary. Pending updates that want one (libc6, dbus, gnome-shell) wait. The freeze watchdog (systemd 60 s)
  stays on: it only reboots a PC that is already hung. Reboot test and power-cut drill after that date.
- BIOS (owner away from the PC until further notice): "restore on AC power loss" = on, so the PC starts by itself after a power cut. UPS for short cuts.
- tmux upgraded to 3.6a-2ubuntu0.3 (2026-12-18). The running console server still uses the old binary until
  `systemctl --user restart llm-console` (ends the console's Claude for a few seconds; do it when idle).
- BIOS: only 8 of 16 cores online, SMT off (bare metal). Enable if intended (doubles data capacity).

### Open questions (need measurement; see the report's calibration list)
- GPU/CPU bandwidth efficiency (0.60 / 0.65 placeholders) → 3–5 llama-bench runs each.
- Power-cap → bandwidth curve and SM clock lock effect → short sweep.
- Real overhead and KV sizes from llama-server load logs (Gemma 4 K=V, SWA cache, embedding placement).
- Gemma 4 E4B on CPU: its 1.9 GB per-layer-embedding table is only row-read; resident RAM may be lower than the file size.
- Thermal R/C for GPU and room → auditor samples + a room sensor. One room time constant is a simplification.
- Trace-driven workload replay (Layer A item 4) needs recorded auditor traces → after the auditor exists.

## Phase: build step 1 (root setup) + step 3 prep — 2026-12-13
- `deploy/root-setup.sh` + `deploy/systemd/gpu-power-cap.service`: all build-step-1 root work in one idempotent script
  (CUDA toolkit 12.4 from Ubuntu, ninja, ccache, nvme-cli, sqlite3, NVIDIA Container Toolkit, apt blacklist,
  journald 2 GB, 200 W power cap at boot, Docker GPU runtime, watchdog if the chipset supports it, SMART + SSH checks).
- llama.cpp cloned to `~/llm-data/src/llama.cpp` at tag b13253; CPU build done (`build-cpu/bin`: llama-server, llama-bench, llama-cli; web UI assets not downloaded, API only).
- Decision recorded in the plan (§0b, §4b): one always-on hub, short-lived worker agents with fresh contexts,
  hub state in SQLite.
- `uv` not needed yet (plain venv works); left out of the root script.

## Build step 2: repo — 2026-12-13
- Public GitHub repo created (`main`), MIT licence, CLAUDE.md, gitleaks pre-commit hook (`.githooks`),
  GitHub secret scanning + push protection enabled. History scanned (gitleaks + personal-detail search) before the
  first push; the room's dimensions were removed from all commits (home details stay in the private plan).

## Framework for n GPUs — 2026-12-13
- `sim/hardware.py`: Device + Pool. GPU pools follow llama.cpp's layer split: memory and per-GPU overhead add up,
  step time = sum of each GPU's share / its bandwidth + one hop per boundary (hop latency is an estimate).
  vram, roofline, report and thermal (one RC node per GPU) take a pool; CLIs take `--gpus N`. n = 1 results unchanged.
- Open: row/tensor split (GPUs in parallel) not modelled; layer-granular fit across GPUs ignored (can lose ~1 layer/GPU).

## Build step 1 done (owner ran deploy/root-setup.sh) — 2026-12-13
- Verified: CUDA 12.4 (nvcc, host g++-13), nvidia-ctk + Docker `nvidia` runtime, nvme-cli, sqlite3, ninja, ccache;
  GPU power limit 200 W with `gpu-power-cap.service` enabled; apt blacklist; journald 2 GB; hardware watchdog
  (sp5100_tco) active with RuntimeWatchdogSec=60s.
- llama.cpp CUDA build (sm_86, nvcc 12.4 + host g++-13) done: `~/llm-data/src/llama.cpp/build-cuda/bin`; sees the RTX 3090.
- First measurement: CUDA total 24126 MiB, free 23847 MiB (desktop on the GPU) -> GPU budget 23.29 GiB (was 23.5
  assumed). 256K still fits for Gemma 4 26B-A4B (22.1 GiB, f16 KV) and Qwen3.5-35B-A3B (20.0 GiB, q8 KV).

- 2026-12-13: download of the calibration models approved (gpt-oss-20b MXFP4, Qwen3.5-35B-A3B UD-IQ4_XS, Qwen3.5-4B Q4_K_M) via `scripts/fetch-models.sh`; Gemma 4 26B not requested.

- 2026-12-13: delegation, first slice: `agent/` MCP server (`ask_local`, `local_status`) registered in `.mcp.json`;
  every local call is audited in `~/llm-data/audit.db`. Next: `submit_job` / `job_status` on a SQLite job queue (hub).
- 2026-12-13: `sim/calibrate.py` ready; runs once the models are downloaded.

- 2026-12-13: first real measurement. gpt-oss-20b MXFP4 on the 3090 at 200 W, q8 KV: 127 / 115 / 87 tok/s at
  depth 0 / 4K / 16K; SM clock pulled to 765-900 MHz by the cap (memory clock stays 9501 MHz); max 53 C, 200 W.
  Fitted bw efficiency 0.34 (was a 0.60 guess). Open: (1) speed falls faster with depth than the roofline's KV
  term predicts (fit err +21% at 16K): attention cost needs its own term; (2) is the 200 W cap compute-bound
  (low SM clock)? needs one run at a higher cap (owner's sudo) to separate cap loss from efficiency.
- 2026-12-13: delegation live: llama-server (gpt-oss, 2 x 128K) answers `ask_local`, ~129 tok/s.

- 2026-12-13: first delegated module: `agent/jobs.py` (SQLite job queue) and its tests drafted by local gpt-oss
  (~55 s GPU time); Claude reviewed: fixed 3 bugs in the module (lastrowid, stale claim result, no rollback) and
  2 wrong tests. Then `agent/worker.py` (gpt-oss draft; Claude fixed the audit-table bug) and MCP `submit_job` / `job_status`;
  verified live: MCP submit -> worker -> gpt-oss -> result. Next: user systemd units for server + worker, hub schedules.

- 2026-12-13: Qwen3.5-35B-A3B UD-IQ4_XS measured (200 W, q8 KV): 132 / 127 / 106 tok/s at depth 0 / 4K / 16K
  (gpt-oss 123 / 112 / 86, so Qwen wins and degrades less with depth). Joint fit: bw efficiency 0.356, rms 13.1%;
  max 56 C. VRAM at 2 x 256K: llama-server 23362 MiB measured vs 22.67 GiB simulated (sim 0.6% low).
  The GPU agent now serves Qwen3.5-35B (`scripts/serve-gpu.sh` default).

- 2026-12-13: `deploy/systemd-user/` units for the GPU server and worker + `deploy/install-user-units.sh`
  (no sudo); the worker now waits while the model is loading instead of failing jobs.

- 2026-12-13: CPU measured: Qwen3.5-4B Q4_K_M, 8 threads, q8 KV: 16.0 / 14.2 / 11.2 tok/s at depth 0 / 4K / 16K;
  fitted cpu bw efficiency 0.532 (was a 0.65 guess). All three models lose speed with depth faster than the
  roofline predicts (+17 to +28% error at 16K): next sim item is an attention-time term, fitted on these runs.

- 2026-12-13: DECIDED (owner): CPU agent RAM budget 5 GiB; CPU model Qwen3.5-4B Q4_K_M.

- 2026-12-13: all 4 user services run and start at boot (linger on): GPU server (Qwen3.5-35B, 2 x 256K) + worker,
  CPU server (Qwen3.5-4B, 1 x 96K, 4.7 GiB sim, Nice 10, MemoryMax 6G) + worker. CPU thinking off (it used the
  whole max_tokens and returned nothing); GPU thinking capped at 2048 tokens; empty replies now fail the job.

- 2026-12-13: roofline gained an additive decode-attention term (latency-bound kernels), fitted jointly with
  bandwidth efficiency by exact least squares on step time. GPU rms error 13.1% -> 6.4% (residual is a per-model
  offset, not depth); CPU 11.5% -> 0.5% (3 points, weak). Attention throughput is as run at 200 W.

- 2026-12-13: trial harness slice 1: `trials/stats.py` (Wilson, exact binomial/McNemar/sign/Wilcoxon, Holm,
  Pareto), drafted by Qwen3.5-35B in 28 s; Claude's hand-value tests caught 2 bugs (Pareto direction reversed;
  Wilcoxon ranks misaligned with signs for unsorted input). Slice 2: tool calls in `agent/backends.py` (live: both models
  call get_price(AAPL, USD) correctly) and `trials/tasks.py` (task format, matchers, scoring), Qwen draft; Claude
  fixed 2 bugs (first instead of last number; tool name read from the wrong schema level) and cut ~75 lines.
  Slice 3: `trials/runner.py` (suite runner, scorecard with Wilson CIs, pass bar, run folder in ~/llm-data/trials).
  Qwen's draft had 5 bugs (task kind, pass-bar lookup, base_url, dict vs Rate, failure truncation): rewritten.
  Delegation lesson so far: local drafts are good for focused pure functions (stats, worker, queue) and weak for
  glue code that ties several modules together; give those small specs or write them directly.
  Slice 4: first task set `trials/tasks/` (24 tasks: 14 known-answer, 10 tool-choice incl. 1 restraint task; every
  expected number computed in Python). First trial round (temperature 0, 1 repeat):
  - GPU Qwen3.5-35B UD-IQ4_XS: 24/24 (tool calls 9/9, answers 15/15), median 121 tok/s, 6.6 s mean latency. PASS.
  - CPU Qwen3.5-4B Q4_K_M: 22/24 (tool calls 9/9, answers 13/15: CAGR 17.0 instead of 16.5, 44 days instead of
    45, both genuine), 17 tok/s. PASS (bar 80%).
  24 tasks give wide CIs (overall 86-100%): grow the set to ~100 harder tasks before comparing configs (McNemar).
  Slice 5 (2026-12-14): +70 generated tasks (`trials/gen_tasks.py`, deterministic, answers computed in code) -> 94;
  GPU telemetry in the scorecard; `--only` id filter. Round 2, Qwen3.5-35B, 94 tasks: 87/94 (tool calls 19/19,
  answers 68/75 = 91%), PASS. Misses: one arithmetic slip (sum of squares 108 vs 112); long-context log counting
  correct up to 1600 lines, off by one from 2000 lines (6 tasks), each reply hitting the 2048-token thinking cap.
  GPU during tool tasks: max 62 C, 192 W, 0.04 Wh per task. First run lost 15 tasks to HTTP 500: the generator
  emitted bare tool schemas; fixed, and Task.from_dict now rejects non-OpenAI tool schemas.
  CPU Qwen3.5-4B, 94 tasks: 79/94. Short tasks 79/84 (94%; all CAGR tasks wrong, 2 stdev slips; tool calls all
  valid). Long-context logs from 1200 lines: 900 s timeouts (CPU prompt processing too slow) or over its 96K context.
  Routing rule for the hub: long documents (> ~20K tokens) go to the GPU model, never the CPU checker.
  Open trial factors: thinking budget (2048 vs 4096+) on long-context accuracy.

- 2026-12-14: one model-call wrapper `audit.audited_chat` (plan §9b); MCP tools, workers and the trial runner all
  go through it, so every call is in ~/llm-data/audit.db (trials as caller `trial:<name>`).

- 2026-12-14: build step 6 (chat), PC side done: Tuwunel 2.1.0 in Docker (pinned by digest; 127.0.0.1:8008;
  federation off; registration closed after creating `owner` + `llmbot`; secrets in ~/llm-data/matrix, 0600),
  `chat/` bot as user service (owner only, own room, job answers in threads, rate limit 10/10 min).
  Verified end to end over the Matrix API as the owner: `status` and a GPU job (17 x 23 -> 391) answered in threads.

- 2026-12-14: HTTPS for chat: owner enabled tailnet HTTPS certs + operator; `tailscale serve` (tailnet only) ->
  Tuwunel; /.well-known/matrix/client set for Element X discovery. Bot survives Tuwunel restarts.

- 2026-12-14: phone chat confirmed by the owner. Plain messages are a chat (typing, direct reply, last 4 turns);
  `job:`/`cpu:` prefixes run threaded background jobs.

- 2026-12-14: soak test `trials/soak.py` (plan §9c: no failed calls, no server restart, <= 10% slowdown first vs
  last 10 min, <= 72 C). 2-min smoke: PASS, ~120 tok/s, 64 C. Note: max_tokens must exceed the reasoning budget
  (512 gave 15/15 empty replies). 1-hour run on Qwen3.5-35B at 200 W: PASS: 174 calls, 0 failed, no restart, median 118.7 -> 116.3 tok/s (2.0% slowdown), max 64 C, mean 200 W, 200 Wh, VRAM 23427 MiB. The 90.9 tok/s low was the finance job sharing the GPU mid-run.

- 2026-12-14: build step 4, slice 1 (design: `docs/step4-design.md`): `tools/` (registry; workspace-confined file
  tools, Qwen draft + Claude fixes; `python` tool in a Docker sandbox: no network, read-only root, no caps,
  limits, removed at timeout), `agent/loop.py` (tool loop), jobs `tools` flag + per-job workspace
  (~/llm-data/jobs/<id>/, input files copied before the job commits), `agent/routing.py` (long inputs never to the
  CPU agent), `agent/cli.py` (submit/status/list). Test finance job `trials/finance_demo.py` live through CLI ->
  worker service -> sandbox: CAGR 15.76, max drawdown 12.50, volatility 13.03, all exact, 3 steps (read, python,
  answer). Next: slice 2 = hub (schedules, timeouts, GPU lease, retry policy); chat `job:` with tools.

- 2026-12-14: owner decision: one front agent, no model choice in chat ("I just want the answer"); the routing
  must be checked automatically, not by the owner. Done: `agent/front.py` routes every message (GPU healthy ->
  GPU; GPU down + short input -> CPU; else wait for GPU), every chat message is a tool job, route + reason logged in
  `chat_jobs`; `job:`/`cpu:` prefixes removed. Live: compound-interest question -> GPU, 1 python call, exact, 9 s.
  Next (routing checks without the owner): CPU checker reviews each answer after it is sent; daily routing
  report (routes, fallbacks, failures, latency, checker flags) and alerts only on anomalies; a fixed routing test
  set run on every rule change; Claude as a route in step 5 (usage guard).
- 2026-12-14: read-only internet for the GPU agent (owner decision): tools/web.py web_search (DuckDuckGo HTML),
  fetch_url (pages, Nasdaq quote/history API, Google News RSS), download_url (data files into the workspace).
  GET only, public IPs only (checked per hop, connection pinned to the checked IP), size/time limits.
  Taint: after web content, any change to the PC needs approval for the rest of the job. "No access to
  real-time data" answers count as failures -> Claude takeover. Live check: "why is CCL dropping today?"
  answered in 7 s from search + 2 news pages (reasons not independently verified).
  Yahoo chart API returned 429 from this IP; stooq needs JavaScript; Nasdaq API works.
- 2026-12-15: chat formatting: replies sent as Markdown -> HTML (chat/formatting.py; raw HTML escaped), reply
  style in the front prompt (bold one-line answer, emoji section labels, bullets, sources), approval and
  status messages as cards. Live: style followed. Open: "why did X move" reasons differed between two runs
  and sources were named without links -> require linked sources and claims taken from fetched pages.
- 2026-12-15: safe downloads only (csv/tsv/json/txt/md/xml/html/pdf/xlsx/docx/png/jpg/gif/webp, checked by
  content; no programs, scripts, archives, macros; saved non-executable). Safe links only: every URL and
  redirect checked locally against URLhaus, malware-filter phishing, Phishing Army and OpenPhish (~157K
  hosts, refreshed daily, fail closed); raw-IP links and unusual ports refused. 50 popular domains checked:
  none listed. Live: CCL 5-day change correct (-2.03%); a listed host refused before connecting.
- 2026-12-14: chat bot end-to-end encryption (Element encrypts chats the owner creates; the bot could not read
  them and stayed silent: a test gap, the API-based e2e sent unencrypted). Bot now has device keys
  (~/llm-data/matrix/crypto), decrypts text and files, replies visibly when it cannot decrypt.
  trials/e2e_chat.py now creates an encrypted chat and sends encrypted, like Element (failed on the old bot,
  passes now). Not yet verified from the owner's real Element client.
  Mistake: the e2e logged in AS THE OWNER, adding an unverified device; Element X then refused to send
  ("you have not verified one or more of your devices"). Device deleted. Rule: tests never use the owner's
  account. Open: create a tester account and let the bot answer it (status only) so e2e_chat can run again.
- 2026-12-14: multiple chats = projects (owner decision). Each chat: own history, running notes (CPU model
  folds turns older than the last 8 into a summary, chat/memory.py), own folder (~/llm-data/rooms/<hash>),
  own approvals ("yes" only answers that chat's requests). No session is kept alive: every message is a
  fresh agent run rebuilt from the chat's notes + recent turns + folder, so chats resume after any gap.
  New chat: "new <name>" or create a room in Element and invite the bot.
- 2026-12-14: fresh chat room (old one had heart emoji in its history); owner display name "owner".
- 2026-12-14: Tuwunel: config passed via TUWUNEL_CONFIG so the image health check passes (was "unhealthy" with a
  working server); `new_user_displayname_suffix = ""` (the default added a heart emoji to account names).

- 2026-12-14: owner decision: the agent must reach this PC, not only its sandbox ("clear disk space and stuff").
  Done: read-only `gpu_status`, `system_status`, `disk_usage` run freely; `run_command` runs any bash command as
  the owner's user (no sudo) only after the owner replies "yes" to the exact command in chat
  (`agent/approvals.py`; expires after 10 min; "ok" never approves). This replaces plan §4's "never alone:
  deleting outside its job folder" with "only with the owner's yes". Live: GPU temperature and the biggest home
  folders answered from chat in 6 s each.

- 2026-12-14: owner decision: the GPU front agent routes (decides complexity); complex tasks go to Claude, which
  decides what to hand back; hand-backs are fresh local runs (new context) sharing the job workspace; routing must
  be cheap. Done (step 5 slice 1): `hand_to_claude` tool (no extra routing call: the decision is part of the
  agent's first turn), `agent/claude_cli.py` (`claude -p`, Sonnet, no built-in tools, only the
  `run_local_task` MCP tool from `agent/senior_mcp.py`), `agent/usage_guard.py` (estimates: 6 hand-offs per 5 h,
  20 per day; a "limit" error blocks for 5 h). Also: read-only `top_processes`; workers requeue jobs cut off by a
  restart (job 21, an owner message, was stuck "running" after a worker restart).
  First live test (job 22, "keep this fund with a 1.5% fee?"): the GPU agent did NOT hand off and answered alone,
  with flaws (arithmetic-mean annual return 16.70% instead of CAGR 15.76%, assumed net of fee, strong verdict from
  2 years of data). Owner asked for a test of "GPU routes" vs "Claude routes": design in the open questions.
  Note: CPU llama-server RSS 8.5 GiB (mmap'd weights counted; unit MemoryMax 6G): check against the 5 GiB budget.

- 2026-12-14 (session close): routing A/B `trials/routing_ab.py`. Simple 8 + hard 8: GPU only 14/16, GPU routes
  16/16, Claude first 16/16 (16 Claude calls, ~4.5K tokens each); the GPU handed off 0/16 times, so "GPU routes"
  behaved as GPU only (its 2-task edge is run-to-run noise). Complex tier (5 file tasks): incomplete; sales and
  log right in all arms; meeting (DST trap) wrong in all arms (Claude-first failed on a built-in Read attempt,
  since fixed). Conclusion so far: the GPU's self-assessment does not trigger hand-offs (overconfident).
  Live setting for now: GPU first, hand_to_claude available (rarely used). Also built this session: images
  (view_image; mmproj downloaded, server restart pending), PDF/Word/Excel (read_document), phone attachments,
  approval policy (read-only/low-risk/trash-delete run without asking; only owner jobs can ask; "yes all"),
  e2e approval check `trials/e2e_approvals.py` (3/3 PASS, 0 live requests).

### Open questions
- DECIDED (owner, 2026-12-14): GPU first; when the local run fails (step limit, empty reply, repeated
  malformed tool calls) Claude takes the task over automatically (usage guard applies; agent/worker.py
  claude_takeover). The GPU's own hand_to_claude stays available. Later: add a CPU-checker flag as a trigger.
- 2026-12-15 backtest failure: the GPU "backtested" with invented numbers (sandbox has no network, yfinance
  failed, it wrote "create a realistic backtest... simulate"); Claude hand-off had NEVER run from the
  systemd worker (claude not on its PATH; fixed: absolute path + startup check, verified inside systemd-run).
  Added: tools/market.py (price_history: Nasdaq ~10y daily; earnings_dates: SEC 8-K 2.02 dates + Nasdaq EPS),
  sandbox refuses random/"synthetic/realistic/hypothetical" data, analysis requests route to Claude,
  per-job transcripts, and a verification gate (agent/verify.py): analysis answers need a successful data
  tool, a python run, and every number traceable to a tool output; else one Claude retry, then an honest
  "could not verify". Live (pre-gate): Claude+GPU backtest in 200 s; 6 checked closes matched Nasdaq, but
  Claude had pasted web prices into code -> the gate would have blocked it; Claude now told to use data tools.
- 2026-12-15 routing fix (owner: "the routing is incorrect"): the GPU gave a wrong CCL reason, admitted it when
  corrected, then repeated it on "dig deeper"; Claude was never used because only failures escalated.
  New deterministic triggers (chat/commands.py wants_senior): owner pushback in the chat (try again, dig
  deeper, that's wrong, are you sure, ...) or the last answer admitting a mistake -> the job starts with
  Claude (jobs.senior). Claude now has WebSearch/WebFetch; steps it hands back are web-tainted (changes need
  approval). Live: the same conversation -> sourced, dated answer (sector-wide sell-off, oil flat, fuel story
  retracted) in 47 s, 1 Claude call.
- Restart llm-gpu-server to load the vision projector (CPU, --no-mmproj-offload); test view_image live.
- Automatic trash purge (empty_trash) on a timer; "empty trash" chat command.
- Chat bot robustness: (1) nio crashed on a Tuwunel sync response without 'events' (after leaving a room;
  systemd restarted it in 15 s); (2) messages sent while the bot restarts are skipped (startup sync drops
  history): process messages newer than the last handled one instead.
- Travel: Element was blocked in India (MeitY, May 2023, Section 69A; challenged in court, current status
  unverified). Backup client: a web client served from this PC over Tailscale (no app store needed).

- 2026-12-21 Claude blocks (owner: Claude must not decide what can be worked on): when Claude Code reports
  `model_refusal_no_fallback` with category `frontier_llm`, a Claude chat hands the message to the GPU model
  (agent/claude_chat.py hand_to_local; local_only, answer labelled). Other categories are reported, not handed
  over. A polite refusal in plain text is not detected. `private on` in a chat: its jobs are local_only and
  tools/escalate.py never calls Claude for them. Tested with a simulated block + the real GPU model; no real
  block has been seen yet.
- 2026-12-23 plain words (owner: enforced in code, not a prompt rule): agent/plain.py measures a local model's
  chat answer (sentence length, long-word share; code and links left out) and, if hard, has the same model
  rewrite it once. Code blocks come back byte for byte; the rewrite is dropped if it is not plainer, adds a
  number, or fails the verification gate. Live: 2/2 hard GPU answers rewritten plainer (~20 s extra each).

### Blocked on user

- Optional: one benchmark at 300 W cap to measure what the 200 W cap costs (`! sudo nvidia-smi -pl 300`, then back to 200).
- Room thermal fit needs the USB room sensor (hardware).
- GNOME on the 3090 uses 279 MiB today (measured); moving the monitor to the iGPU frees it.
