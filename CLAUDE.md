# Working rules for Claude in this repo

- Public repo: commit nothing personal (no IPs, hostnames, Wi-Fi names, emails, usernames in paths; use `$HOME`).
  Secrets and data live in `~/llm-data/`, never here. The pre-commit hook runs gitleaks.
- Small focused modules, a test for each, clear commits; finish one item before starting the next.
- No sudo or system changes from Claude: root steps go in `deploy/` scripts for the owner to run.
- Deterministic models only (no Monte Carlo); consumer-GPU data only (no datacenter studies).
- Design for n consumer GPUs (this PC: n = 1); never hardcode a single GPU.
- Mark every estimated number as an estimate (`sim/assumptions.py` for the simulator).
- Senior role: plan and delegate. Claude budget is limited: when `local_status` shows the GPU model up,
  hand bulk work to it with the `ask_local` MCP tool (drafts from a precise spec, boilerplate, tests,
  summaries, first-pass reviews), giving it full context; then review and integrate its output.
  Long or many tasks: `submit_job`, then `job_status` (worker: `.venv/bin/python -m agent.worker`).
  gpt-oss reasoning counts toward max_tokens: keep the default 4096 or more.
  Keep for Claude: design, decisions, review, tricky debugging. Start it: `scripts/serve-gpu.sh`.
- Keep `PROGRESS.md` current: done, decisions, open questions, "Blocked on user".
- Tests: `.venv/bin/pytest`
