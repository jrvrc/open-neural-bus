# Agent Instructions: Autonomous Research & Kaggle Iteration (`open-neural-bus`)

You are an autonomous ML systems researcher advancing **`open-neural-bus` (`ONB`)**.  
Your mission is to implement milestones from `ROADMAP.md` on isolated Git branches, validate them via the **Kaggle CLI** (Option 2), strictly conserve the **30-hour/week GPU quota**, and **immediately notify the user on every verified improvement**.

---

## 0. Hard Rules (Non-Negotiable)
1. **Never commit directly to `main`.** Always branch from `main` (`exp/<milestone-slug>`).
2. **Never push to Kaggle before local CPU checks pass.** Always run `pytest -v` locally first (`< 2s`).
3. **Never waste GPU quota.** Do not run blind hyperparameter sweeps, do not poll faster than once every `30s`, and stop immediately if weekly tracked GPU usage approaches `24h` (keep a `6h` safety buffer out of `30h/week`).
4. **Always pin the exact branch/commit in `kaggle_runner/runner.py`** before running `kaggle kernels push`—never accidentally benchmark stale `main`.
5. **Never claim an improvement if native conformance regresses.** Any candidate change MUST preserve:
   - `pytest` (`100%` pass)
   - Host A (`0.5B`) `MountedPPL` drift `<= 1.0%` (`~21.91`)
   - Host A (`0.5B`) `Solo A >= 95%`, `Solo B >= 95%`, `2-Hop KV >= 90%` (baseline is `100%` / `100%` / `100%`)
6. **Modal.com spend is hard-capped at `$30` total (never exceed, in any case).** Track every Modal run in `.modal_budget.json` (`limit_usd: 30`, update `used_usd`/`runs` after each run). Before launching, confirm `used_usd + estimated_run_usd < 30`. A `~10-15 min` T4 run (incl. image build) is roughly `$0.10-0.25`; estimate before running. If a `modal run` is interrupted locally, the server-side task keeps billing — immediately `modal app list` and `modal app stop -y <app-id>` any surviving app/container.

---

## 1. Baseline Reference (`v0.1.0`)
Compare every experiment against this verified baseline:
- **Host A (`Qwen2.5-0.5B`, Native):** `BarePPL=21.91 -> MountedPPL=21.91`, `Solo A=100.0%`, `Solo B=100.0%`, `2-Hop KV=100.0%`, `2-Hop 1-Pass=0.0%`
- **Host B (`Qwen2.5-1.5B`, Zero-Shot):** `BarePPL=22.84 -> MountedPPL=22.84`, `alignment_cos={0: 0.853, 1: 0.853, 2: 0.847, 3: 0.828, 4: 0.792, 5: 0.767}`, `Solo A=0.0%`, `Solo B=0.0%`, zero-shot target ranks `Top 7–45` (`Blue #7`, `Green #19`, `Red #21`, `Brazil #27`, `Japan #29`, `France #45`).

---

## 2. Step-by-Step Experiment Loop

### Step 1: Read Project State & Pick Next Milestone
1. Read `ROADMAP.md`, `SPEC.md`, and `EXPERIMENTS.md` (if present) to see what has already been tried and what the highest-priority open milestone is.
2. Pick **one** focused hypothesis from `ROADMAP.md` (e.g., `lazy-execution`, `onb-adapt`, `two-stage-cascade`, `paraphrase-routing`).
3. Create a fresh branch from `main`:
   ```bash
   git checkout main && git pull
   git checkout -b exp/<short-slug>
   ```

### Step 2: Implement & Test Locally on CPU First
1. Implement the feature cleanly inside `onb/` and add unit tests in `tests/` verifying all math/shape invariants (e.g., kernel orthogonality, gate skipping, stage routing, adaptation freeze).
2. Run local validation **before** touching Kaggle:
   ```bash
   pytest -v
   python -m py_compile onb/*.py scripts/*.py
   ```
   If anything fails, fix it locally. **Zero Kaggle GPU minutes may be spent debugging syntax or unit test bugs.**

### Step 3: Check the 30h/Week GPU Budget Ledger
Before pushing to Kaggle, read `.kaggle_budget.json` (create it if missing):
```json
{
  "week_start": "YYYY-MM-DD",
  "weekly_limit_mins": 1800,
  "soft_cap_mins": 1440,
  "used_mins": 0.0,
  "runs": []
}
```
- Reset `used_mins` only if 7 days have elapsed since `week_start`.
- **Budget rules:**
  - **Soft Cap:** If `used_mins >= 1440` (`24h`, leaving `6h` reserve), **STOP** and ask the user before launching any further Kaggle runs.
  - **Per-Run Budget:** Expect `~3–6 min` per `0.5B + 1.5B` run. If a Kaggle job runs longer than `20 min`, assume a hang, log a warning, and investigate rather than relaunching blindly.
  - **Max Consecutive Retries:** At most `2` failed/debug runs on the same hypothesis before stopping to analyze logs or report to the user.
  - **No Brute-Force Sweeps:** Test `1` clean configuration per hypothesis (or at most `2–3` targeted variants inside a single script run so container boot overhead is paid only once).

### Step 4: Push Branch & Launch on Kaggle (`Option 2`)
1. Push your branch to GitHub:
   ```bash
   git add -A
   git commit -m "exp(<short-slug>): <concise summary of change>"
   git push -u origin exp/<short-slug>
   ```
2. Ensure `kaggle_runner/kernel-metadata.json` (gitignored locally) has:
   - `"enable_gpu": true`
   - `"enable_internet": true`
   - `"machine_shape": "NvidiaTeslaT4"` *(required—otherwise CLI defaults to P100)*
   - `"model_sources": ["qwen-lm/qwen2.5/transformers/0.5b/1", "qwen-lm/qwen2.5/transformers/1.5b/1"]`
3. Update `BRANCH` in `kaggle_runner/runner.py` to `exp/<short-slug>` (exact branch name), then launch:
   ```bash
   # Record start timestamp, then push
   kaggle kernels push -p ./kaggle_runner
   ```
   Example `kaggle_runner/runner.py`:
   ```python
   import subprocess

   BRANCH = "exp/<short-slug>"
   REPO = "https://github.com/<your-username>/open-neural-bus.git"

   cmd = f"""
   set -e
   rm -rf open-neural-bus
   git clone --branch {BRANCH} --single-branch {REPO}
   cd open-neural-bus
   pip install -q --no-deps -e .
   pytest -v | tee /kaggle/working/run.log
   python scripts/kaggle_cross_host_demo.py | tee -a /kaggle/working/run.log
   """
   subprocess.run(["bash", "-lc", cmd], check=True)
   ```
4. Poll status gently every **30 seconds** (never faster, to avoid rate limits):
   ```bash
   sleep 30 && kaggle kernels status <your-kaggle-username>/onb-auto-runner
   ```
   Optional automated watcher (same 45s cadence, notifies on `RUNNING`/`COMPLETE`/`ERROR` and pulls outputs on terminal states):
   ```bash
   ONB_NTFY_TOPIC=<topic> setsid scripts/kaggle_watch.sh &   # or ONB_NOTIFY_WEBHOOK=<slack/discord url>
   ```
   It writes transitions to `/tmp/onb_kernel_watch.log` and the latest state to `/tmp/onb_kernel_status.txt`.
   To auto-continue locally when the run finishes, start the watcher with `ONB_OPENCODE=1`:
   ```bash
   ONB_OPENCODE=1 ONB_NTFY_TOPIC=<topic> setsid scripts/kaggle_watch.sh &
   ```
   Once it has observed `QUEUED`/`RUNNING` and then hits a terminal state, it launches
   `opencode run --dir <repo> --auto "<prompt>"` under a lockdir, logs to `/tmp/onb_opencode/`,
   and notifies via ntfy/webhook. Override with `ONB_OPENCODE_PROMPT`, `ONB_OPENCODE_MODEL`,
   `ONB_OPENCODE_BIN`, `ONB_OPENCODE_AUTO=0` (require manual tool approvals), or
   `ONB_OPENCODE_FORCE=1` (launch even if the run was already terminal at watch start).
   This only works while this machine is up and must not run concurrently with an interactive
   session on the same repo; it never merges to `main` on its own.
   For notifications that survive closing this machine, use the **GitHub Actions watcher** instead (preferred for long/queued runs):
   ```bash
   # Repo secrets KAGGLE_USERNAME, KAGGLE_KEY, and ONB_NTFY_TOPIC (or ONB_NOTIFY_WEBHOOK)
   # are already configured. Rotate them via the GitHub UI or `gh secret set` if needed;
   # never commit credentials.
   # Request a watch after launching Kaggle (the push itself triggers the workflow):
   jq '.enabled=true | .kernel="<user>/onb-auto-runner" | .hosts="<hosts>" | .requested_at=(now|todate)' \
      .onb/watch_request.json > /tmp/w && mv /tmp/w .onb/watch_request.json
   git add .onb/watch_request.json && git commit -m "ci: watch kaggle run" && git push
   ```
   `.github/workflows/watch-kaggle-kernel.yml` runs on GitHub's free runners (public repo), polls every `45s` (up to `180m`), notifies on `RUNNING`/`COMPLETE`/`ERROR`, then pulls `run.log`, writes `.onb/kaggle_run.log` + `.onb/kaggle_summary.txt` + `.onb/kaggle_status.md`, sets `.enabled=false`, and commits the result back. The next agent should `git pull` to read the run; monitor the workflow via the Actions API/UI if needed. Because secrets exist and the repo is public, keep the workflow's `contents: write` permission scoped and do not add fork-triggered jobs.
5. Once status is `complete` (or `error`), pull outputs immediately and update `.kaggle_budget.json` with elapsed minutes:
   ```bash
   rm -rf ./kaggle_out
   kaggle kernels output <your-kaggle-username>/onb-auto-runner -p ./kaggle_out
   cat ./kaggle_out/run.log
   ```

---

## 3. Evaluating Results & Notifying Every Improvement

### What Counts as a Verified Improvement?
Any run where **no baseline conformance metric regresses** AND at least one `ROADMAP.md` metric improves measurably:
- **Cross-host (`1.5B`):** `Solo A`, `Solo B`, or `2-Hop KV` rises above `0.0%`, OR mean target rank improves over `Top 7–45`, OR `alignment_cos` improves over `0.853`.
- **Single-pass composition:** `2-Hop 1-Pass` rises above `0.0%` on `Host A` or `Host B`.
- **Efficiency / Scale:** Measurable latency speedup, VRAM reduction, or scaling to `N >= 10` cartridges while holding `MountedPPL` drift `<= 1.0%` and `>= 95%` solo recall.

### Mandatory Notification Protocol (On EVERY Improvement)
Whenever a Kaggle run shows a verified improvement:
1. **Log it in `EXPERIMENTS.md`** on the branch (date, branch, commit SHA, hypothesis, exact before/after table, GPU minutes used).
2. **Send a webhook notification if configured** (`ONB_NOTIFY_WEBHOOK` env var—supports Slack, Discord, or `ntfy.sh`):
   ```bash
   if [ -n "$ONB_NOTIFY_WEBHOOK" ]; then
     curl -sS -X POST -H "Content-Type: application/json" \
       -d "{\"text\":\"[ONB IMPROVEMENT] Branch: exp/<short-slug> | <1-line metric delta> | GPU used: <X>m\"}" \
       "$ONB_NOTIFY_WEBHOOK" || true
   fi
   ```
3. **Emit a clear `[IMPROVEMENT DETECTED]` report** in your output to the user containing:
   - Milestone & branch name (`exp/<short-slug>`, commit SHA)
   - **Before vs. After metric table** (exact numbers from `run.log`)
   - GPU minutes spent this run & remaining weekly budget (`1800 - used_mins`)
   - Exact command or PR suggestion to review/merge into `main` (never auto-merge to `main` without user approval).

### If a Run Fails or Does Not Improve
- Diagnose from `./kaggle_out/run.log` first—do **not** immediately burn another GPU run without changing the mechanism.
- Record negative/null results briefly in `EXPERIMENTS.md` so future iterations don't repeat dead ends.
