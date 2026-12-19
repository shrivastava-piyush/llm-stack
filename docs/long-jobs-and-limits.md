# Long jobs and hard limits: research and edge cases (2026-12-15)

Owner's questions: how can this one-PC stack carry long jobs (e.g. writing a research paper over hours or
days), and what is hard without Spark or a cluster? Edge cases come from the real limits in the code and on
this PC, not from the happy path. Numbers marked (code) are from the repo, (measured) from this PC,
(estimate) are estimates.

## 1. This PC, measured

| Resource | Value | Note |
|---|---|---|
| CPU | Ryzen 9 9950X3D, **8 of 16 cores online, SMT off** (measured) | bare metal (no VM): likely a BIOS setting; 32 threads possible |
| RAM | 29 GiB total, ~13 GiB available with both models loaded (measured) | the CPU model takes ~8.5 GiB |
| Disk | 1.7 TB free NVMe (measured) | the real asset for big data (spill to disk) |
| GPU | RTX 3090 24 GiB, Qwen3.5-35B-A3B, 2 slots x 256K context (config) | the worker runs one job at a time |
| Services | user units with linger (measured) | survive reboot without login |

## 2. Research findings

- **Long-running agents work in sessions without memory; state must live outside the model.** Anthropic's
  harness for long-running agents: a first "initializer" session sets up the environment, a progress log
  and a structured task list (JSON; agents may only flip a "passes" field), then each later session makes
  incremental progress and records it. [Anthropic: effective harnesses for long-running agents](https://anthropic.com/engineering/effective-harnesses-for-long-running-agents)
- **Orchestrator-worker beats one long agent on research breadth, at a big token cost.** Lead agent plans
  and delegates to parallel subagents with precise briefs (objective, output format, tools, boundaries);
  vague briefs caused duplicated or wrong work. Agents use ~4x the tokens of chat, multi-agent ~15x.
  [Anthropic: multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system),
  [Simon Willison's notes](https://simonwillison.net/2025/Jun/14/multi-agent-research-system/)
- **Checkpoints are not the same as durable execution.** Frameworks that save state at step boundaries
  re-run the interrupted step on resume (side effects can repeat); journal-based engines (Temporal, DBOS)
  replay from an event log and run for months. Vendor sources, so weigh accordingly.
  [HackerNoon comparison](https://hackernoon.com/durable-execution-for-ai-agents-langgraph-dbos-inngest-and-temporal-compared),
  [Temporal](https://temporal.io/blog/temporal-langgraph-plugin-durable-execution),
  [Diagrid](https://www.diagrid.io/blog/checkpoints-are-not-durable-execution-why-langgraph-crewai-google-adk-and-others-fall-short-for-production-agent-workflows)
- **Long documents: research and outline first, then write per section.** Stanford STORM: multi-perspective
  question asking grounded in web sources -> hierarchical outline + references -> section-by-section
  writing with citations; better organisation and coverage than outline-only RAG.
  [STORM paper](https://arxiv.org/abs/2402.14207), [project](https://storm-project.stanford.edu/research/storm/)
- **Local models degrade as context grows ("context rot").** Reliability falls with context length even
  inside the window; positional bias; practitioner reports of small local models ignoring tool results after
  ~10 calls (anecdotal, small model). [LOCA-bench](https://arxiv.org/html/2602.07962),
  [positional bias](https://arxiv.org/html/2601.11564v1)
- **Big data on one machine: DuckDB (or Polars) instead of Spark.** DuckDB processes larger-than-memory data
  by spilling to disk (its 1.4 LTS benchmark: a 100 TB-CSV-equivalent dataset on one machine, ~7 TB spilled);
  a third-party test ran DuckDB on 140 GB with 32 GB RAM leaving ~30 GB free, Polars used over half the RAM.
  Spark wins only when you can add machines. [DuckDB 1.4 benchmark](https://duckdb.org/2025/10/09/benchmark-results-14-lts.html),
  [codecentric DuckDB vs Polars](https://codecentric.de/en/knowledge-hub/blog/duckdb-vs-polars-performance-and-memory-with-massive-parquet-data),
  [Coiled TPC-H](https://docs.coiled.io/blog/tpch)

## 3. Edge cases, from the actual limits

### A. Long jobs (time and state)

| # | Edge case | Today | Consequence |
|---|---|---|---|
| A1 | Job runs > 1 h | stale requeue ignored the owning worker (code) | **ran twice** (duplicate Claude calls, deletes). FIXED 2026-12-15 (0c5e755) |
| A2 | Job needs hundreds of steps | MAX_STEPS 20 per run (code) | a paper cannot fit in one run |
| A3 | Transcript grows | every tool output (up to 20K chars) stays in context (code) | context rot: quality falls long before 256K |
| A4 | Restart mid-job (deploy, crash, reboot) | job restarts from scratch; only files survive (code) | hours of work and Claude calls redone |
| A5 | Model server crash mid-job | BackendError -> whole job retried (code) | same as A4 |
| A6 | Long job holds the GPU | one worker, one job at a time (code); server has 2 slots | chat questions wait hours |
| A7 | Approval needed at 3 a.m. | waits 10 min, then expires (code) | overnight job stalls or skips a step |
| A8 | Claude budget | 6 calls / 5 h, 20 / day (estimate caps); multi-agent ~15x tokens (research) | a Claude-heavy plan exhausts the day |
| A9 | One Claude call too long | 30 min timeout (code) | a big planned stage is killed |
| A10 | Sources change or rate-limit mid-job | DuckDuckGo rate-limited us today (measured); Nasdaq refuses some dates (measured) | stages fail differently on retry |
| A11 | Side effects repeated on resume | resume re-runs the interrupted step (research) | deletes/edits/downloads must be idempotent |
| A12 | Owner sends a new message meanwhile | chat memory folds turns; the long job does not see corrections | job keeps going on stale instructions |
| A13 | Disk use grows | room folders, transcripts, downloads never cleaned (code) | slow fill; disk alert exists (not deployed) |

### B. Data at scale without Spark

| # | Edge case | Today | Consequence |
|---|---|---|---|
| B1 | CSV larger than ~200-400 MB | sandbox 2 GiB RAM, pandas holds all in memory (code; pandas often needs several x the file size, estimate) | out-of-memory kill |
| B2 | Long computation | sandbox 120 s timeout (code) | killed mid-analysis |
| B3 | Temp files | /tmp 256 MB, read-only root (code) | joins/sorts that spill fail |
| B4 | Few CPUs | sandbox 2 CPUs (code), PC 8 cores online (measured) | slow; half the CPU is off in BIOS |
| B5 | Big downloads | 100 MiB per file (code) | public datasets (GBs) cannot be fetched |
| B6 | Output size | 20K chars returned to the model (code) | model sees a slice; must summarise in code |
| B7 | Data larger than disk | 1.7 TB free (measured) | > ~1 TB raw: not feasible locally at all |
| B8 | Acquisition, not compute | free APIs rate-limit (measured today) | getting data is often the real bottleneck |

Genuinely out of reach on this PC (no workaround): multi-TB joins at interactive speed, training large
models, data that must stay in a cloud warehouse, real-time feeds at scale.

### B, measured (2026-12-18, `trials/bigdata.py`)

Real sandbox runs on data made by formula: events = 10M / 100M / 1B rows (Parquet 166 MiB / 1.7 GiB / 17 GiB),
users = half as many rows, plus a 10M-row CSV (430 MiB). Profiles: chat = 2 GiB, 2 CPUs, 120 s; batch = 8 GiB,
6 CPUs. Times in seconds (measured). OOM = killed at the memory limit.

| Case | 100M chat | 100M batch | 1B chat | 1B batch |
|---|---|---|---|---|
| pandas: 3 columns of the table | OOM | crash (5.4 GiB) | OOM | OOM |
| pandas: 430 MiB CSV (any size) | 3.7 (1.4 GiB peak) | 3.4 | same | same |
| DuckDB group by 50M / 500M keys | 3.8 (spill 1.4 GiB) | 1.1 | 60 (spill 31 GiB) | 20 (spill 23 GiB) |
| DuckDB exact distinct | 2.0 | 0.6 | 26 | 10 |
| DuckDB approx distinct (HLL, ~1-9 % off) | 0.4 | 0.3 | 2.9 | 1.1 |
| DuckDB full sort, write Parquet | 17 (spill 4 GiB) | 6.6 | OOM; with cap: timeout | 128 (spill 51 GiB) |
| DuckDB join to users | 4.4 | 1.4 | OOM; with cap: 62 | 27 |
| DuckDB window over all rows | 4.5 | 1.7 | 114 (near the limit) | 40 |
| DuckDB skewed join (10x output) | out-of-memory error | 3.2 | error | error |
| same, aggregated per key first | | | 4 | |
| Polars streaming group by | OOM | 1.3 | OOM | OOM |

Findings and what changed:
1. pandas needs ~3.5x a CSV's size (measured: 430 MiB -> 1.4-1.8 GiB): the chat sandbox holds a ~500 MB CSV
   at most. The python tool now says to use DuckDB beyond ~300 MB, and an OOM kill says the same.
2. DuckDB's default memory limit (75 % of the container) let sorts and joins grow past the limit: killed.
   At 60 % they spill in time. The sandbox image now sets 60 % on every DuckDB connection
   (`deploy/sandbox/sitecustomize.py`); code that sets its own limit wins.
3. Spill reaches ~3x the input (51 GiB for a 17 GiB sort). Temp files go to the job workspace on the NVMe
   (TMPDIR, DuckDB's .tmp), never the 256 MB /tmp, and are removed after each run, also after a kill.
   Disk bound (estimate from the 3x): ~500 GB of Parquet input with today's 1.6 TB free.
4. Skewed joins fail in any profile: DuckDB cannot split one hot key. Fix in the query: aggregate each side
   per key, then join (4 s at 1B rows). In the tool guidance.
5. Polars cannot spill a high-cardinality group-by: use DuckDB for those.
6. **Not deterministic by default:** float sums differed between runs and CPU counts (e.g. 71427863116.366 vs
   .356) and LIMIT on tied rows returned different rows. Owner rule is deterministic results, so the guidance
   says: DECIMAL or rounded money sums, ORDER BY with a tie-breaker.
7. The chat profile's 120 s is the real wall for 1B-row work (sort, window). Batch handles them; which jobs
   get batch comes with the durable long-job runner and the chat GPU slot (A6), so a 4-hour run never blocks
   chat.

### C. Correctness of analyses

| # | Edge case | Consequence |
|---|---|---|
| C1 | Prices not adjusted for dividends; split handling of the Nasdaq feed unverified | returns across splits/dividends wrong |
| C2 | Earnings before vs after market close not recorded (SEC filing date only) | reaction day misaligned for after-close reporters (CCL reports before the open: correct by luck) |
| C3 | Verification gate checks that numbers appear in tool output, not their lineage | code that calls a data tool but computes from pasted numbers still passes |
| C4 | Small samples (12 events), look-ahead bias, no costs | statistically weak conclusions presented confidently |
| C5 | Holidays, half days, time zones | windows (t-1, t+5) shift |

### D. Infrastructure

| # | Edge case | Consequence |
|---|---|---|
| D1 | Internet down | web/Claude fail; gate turns analyses into honest failures (ok); plain answers just fail |
| D2 | Claude Pro plan limit hit (separate from our caps) | CLI errors; detected as failure, not as "limit" |
| D3 | Bot's encryption store lost, or owner changes devices | encrypted chats unreadable until keys are re-shared |
| D4 | Disk full | SQLite writes fail -> services crash-loop |
| D5 | Two long jobs at once | second waits behind the first (A6) |

## 4. Plan (proposed order; each item tested on the real path before "done")

1. **Durable long-job runner** (A2-A7, A11-A12): a job = a JSON plan of stages (initializer pattern), each
   stage a fresh agent run with a short brief, writing its result file and a progress log; resume at the
   first unfinished stage after any restart; stage side effects idempotent (write to new files, never
   delete inside a long job); owner messages to that chat are appended to the plan's notes.
2. **GPU sharing** (A6): two workers on the server's two slots: one reserved for chat, one for long jobs.
3. **Budgeted Claude** (A8-A9): Claude plans and reviews per stage (not per step); per-job call budget;
   the GPU does bulk research/drafting (STORM-style: questions -> outline -> sections).
4. **Big-data sandbox profile** (B1-B6): DuckDB + Polars + pyarrow in the image; a batch profile (more RAM,
   more CPUs, spill directory on disk, long timeout) for long jobs only; CSV -> Parquet first.
5. **Analysis correctness** (C1-C5): adjusted prices or a split check, earnings timing, gate lineage check
   (numbers must come from python that read the data files), sample-size and caveat lines in reports.
6. **Owner actions** (not code): BIOS: enable all 16 cores / SMT if intended.
