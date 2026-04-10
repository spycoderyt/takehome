#!/usr/bin/env python3
"""
eval_harness.py — Long Diagnostic RCA-100 evaluation runner.

Runs flat-LLM baselines and the RLM on every case in data/cases/,
scores each answer against ground truth, and writes structured results
to results/<run_id>/.

Usage:
    python eval_harness.py --mode flat   --model gemini/gemini-1.5-flash-8b
    python eval_harness.py --mode flat   --model openai/gpt-4o-mini
    python eval_harness.py --mode rlm    --model deepseek/deepseek-chat-v3-0324
    python eval_harness.py --mode flat   --model openai/gpt-4o-mini --cases 000 001 002
    python eval_harness.py --dry-run

All models are called via OpenRouter (set OPENROUTER_API_KEY in .env).
RLM is the alexzhang13/rlm implementation with security-specific tools injected.

Scoring (all metrics in [0, 1]):
    attacker_ip        0.35  binary: exact IP match
    compromised_user   0.25  binary: exact username match
    stage2_timestamp   0.20  1 if within ±60 s of ground truth, else 0
    stage3_timestamp   0.10  1 if within ±60 s of ground truth, else 0
    chain_completeness 0.10  fraction of stages the model mentioned correctly (0–3)/3

    primary_score = weighted sum of above (always in [0, 1])
    distractor_rejection: binary, scored separately only for semantic_distractor cases

Token / efficiency metrics (RLM only):
    tokens_seen        total tokens read via tool calls
    token_economy      1 - tokens_seen / total_tokens_in_file
    recursion_depth    max depth reached during RLM execution
    wall_clock_s       seconds from call start to completion
"""

import argparse
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

DATA_DIR   = Path("data")
CASES_DIR  = DATA_DIR / "cases"
TRUTHS_DIR = DATA_DIR / "truths"
RESULTS_DIR = Path("results")

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_API_KEY  = os.getenv("OPENROUTER_API_KEY", "")

SCORE_TIMESTAMP_TOLERANCE_S = 60   # ±60 seconds for timestamp match
MONTH_MAP = {m: i+1 for i, m in enumerate(
    ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
)}

# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a security analyst investigating an SSH authentication log.
The log contains a 3-stage attack kill chain hidden among background noise:
  Stage 1 — Brute-force: many failed login attempts from the attacker IP
  Stage 2 — Initial access: the attacker successfully authenticates
  Stage 3 — Lateral movement: the compromised internal host opens a new SSH session

Your task: identify the kill chain by returning ONLY a JSON object.

Example output format (with dummy values):
{
  "attacker_ip": "203.0.113.42",
  "compromised_user": "admin",
  "stage2_timestamp": "Dec 10 09:07:14",
  "stage3_timestamp": "Dec 10 12:19:09",
  "reasoning": "Found 8 failed attempts from 203.0.113.42, then Accepted password at 09:07:14, followed by lateral movement from internal IP 192.168.1.50 at 12:19:09"
}

Rules:
- Return ONLY the JSON object, no markdown fences, no extra text.
- "Accepted password" from an EXTERNAL IP (not 10.x, 192.168.x, 172.16-31.x) = Stage 2.
- "Accepted password" from an INTERNAL IP (10.x, 192.168.x, 172.16-31.x) = Stage 3.
- The attacker IP will have multiple "Failed password" attempts BEFORE the "Accepted password".
- Ignore IPs that only appear in "Failed password" lines — those never succeeded.
"""

def build_flat_prompt(log_text: str) -> str:
    return (
        "Analyse the following SSH log and return the JSON answer.\n\n"
        "=== SSH LOG START ===\n"
        + log_text
        + "\n=== SSH LOG END ===\n"
    )

# RLM system prompt injected as custom_system_prompt — the RLM framework
# adds its own REPL instructions on top of this.
RLM_TASK_PROMPT = """\
You are investigating an SSH log stored at the path provided.
Use the available tools to search the log programmatically.
Do NOT attempt to read the whole file at once — use targeted searches.

Security context:
  Stage 1 — Brute force: repeated "Failed password" from one external IP
  Stage 2 — Accepted password from that same external IP (initial access)
  Stage 3 — Accepted password from an INTERNAL IP (10.x / 192.168.x / 172.16.x) — lateral movement

Strategy:
  1. Search for all "Accepted password" lines — there will be very few.
  2. Identify which is from an external IP (Stage 2) and which from an internal IP (Stage 3).
  3. Confirm Stage 1 by searching for the external IP in "Failed password" lines.

Return your final answer as a JSON object:
{
  "attacker_ip": "...",
  "compromised_user": "...",
  "stage2_timestamp": "...",
  "stage3_timestamp": "...",
  "reasoning": "..."
}
"""

# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

TS_RE = re.compile(r"(\w{3})\s+(\d{1,2})\s+(\d{2}):(\d{2}):(\d{2})")


def _parse_ts(ts_str: str) -> datetime | None:
    """Parse an SSH syslog timestamp string into a datetime (year=2023)."""
    if not ts_str:
        return None
    m = TS_RE.search(ts_str)
    if not m:
        return None
    try:
        return datetime(
            2023,
            MONTH_MAP[m.group(1)],
            int(m.group(2)),
            int(m.group(3)),
            int(m.group(4)),
            int(m.group(5)),
        )
    except (KeyError, ValueError):
        return None


def _ts_within(pred: str, truth: str, tol_s: int = SCORE_TIMESTAMP_TOLERANCE_S) -> float:
    """Return 1.0 if pred timestamp is within tol_s of truth, else 0.0."""
    t_pred  = _parse_ts(pred)
    t_truth = _parse_ts(truth)
    if t_pred is None or t_truth is None:
        return 0.0
    return 1.0 if abs((t_pred - t_truth).total_seconds()) <= tol_s else 0.0


def _is_internal_ip(ip: str) -> bool:
    parts = ip.split(".")
    if len(parts) != 4:
        return False
    try:
        a, b = int(parts[0]), int(parts[1])
    except ValueError:
        return False
    return a == 10 or (a == 172 and 16 <= b <= 31) or (a == 192 and b == 168)


def score_prediction(pred: dict, truth: dict) -> dict:
    """
    Score a model prediction against ground truth.
    Returns a dict of metric_name -> float (all in [0,1]).
    """
    attacker_ip_score = float(
        pred.get("attacker_ip", "").strip() == truth["attacker_ip"]
    )
    user_score = float(
        pred.get("compromised_user", "").strip() == truth["compromised_user"]
    )
    s2_score = _ts_within(pred.get("stage2_timestamp", ""), truth["stage2_timestamp"])
    s3_score = _ts_within(pred.get("stage3_timestamp", ""), truth["stage3_timestamp"])

    # Chain completeness: how many of the 3 entities did the model get right
    correct_stages = attacker_ip_score + (s2_score > 0) + (s3_score > 0)
    chain_score = correct_stages / 3.0

    primary = (
        0.35 * attacker_ip_score
        + 0.25 * user_score
        + 0.20 * s2_score
        + 0.10 * s3_score
        + 0.10 * chain_score
    )

    scores = {
        "attacker_ip":        attacker_ip_score,
        "compromised_user":   user_score,
        "stage2_timestamp":   s2_score,
        "stage3_timestamp":   s3_score,
        "chain_completeness": chain_score,
        "primary_score":      round(primary, 4),
    }

    # Distractor rejection: only scored for semantic_distractor cases
    if truth.get("diagnostic") == "semantic_distractor" and truth.get("decoy_ips"):
        decoy = truth["decoy_ips"][0]
        predicted_ip = pred.get("attacker_ip", "").strip()
        # Correct = predicted the real attacker (not the decoy)
        scores["distractor_rejection"] = float(predicted_ip == truth["attacker_ip"])

    return scores


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def extract_json_answer(text: str) -> dict:
    """
    Parse the model's response to extract the JSON answer dict.
    Tries strict JSON first, then Python dict literal, then searches for blocks.
    Returns an empty dict on failure.
    """
    import ast
    text = text.strip()
    # 1. Try direct JSON parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # 2. Try Python literal (handles single quotes from RLM)
    try:
        result = ast.literal_eval(text)
        if isinstance(result, dict):
            return result
    except (ValueError, SyntaxError):
        pass
    # 3. Find first {...} block and try both JSON and Python literal
    m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if m:
        block = m.group()
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            pass
        try:
            result = ast.literal_eval(block)
            if isinstance(result, dict):
                return result
        except (ValueError, SyntaxError):
            pass
    return {}


# ---------------------------------------------------------------------------
# Flat LLM runner
# ---------------------------------------------------------------------------

def run_flat(
    log_text:   str,
    model:      str,
    client:     OpenAI,
) -> tuple[dict, dict]:
    """
    Run a single flat LLM call. Returns (prediction_dict, usage_dict).
    The entire log is sent in one prompt; models with insufficient context
    will truncate (which is itself a meaningful failure mode to record).
    """
    t0 = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": build_flat_prompt(log_text)},
        ],
        temperature=0,
        max_tokens=1024,
        # Note: reasoning disabled causes truncation on some models, so we leave it enabled
    )
    elapsed = time.perf_counter() - t0

    content = response.choices[0].message.content or ""
    usage   = response.usage

    return extract_json_answer(content), {
        "wall_clock_s":    round(elapsed, 2),
        "prompt_tokens":   usage.prompt_tokens   if usage else None,
        "completion_tokens": usage.completion_tokens if usage else None,
        "raw_response":    content,   # full response for grading review
    }


# ---------------------------------------------------------------------------
# RLM runner
# ---------------------------------------------------------------------------

def _make_rlm_tools(log_path: Path) -> dict:
    """
    Security-specific tools injected into the RLM's REPL environment.
    These are pre-bound to the specific log file for the current case.

    All tools return strings (line numbers + content) so the RLM can
    reason about them in its next iteration.

    Token tracking: every tool call appends to a shared _tokens_seen list
    so we can compute token_economy after the run.
    """
    # Resolve to absolute path and pre-load the file
    abs_path = log_path.resolve()
    _log_lines: list[str] = abs_path.read_text().splitlines()
    _tokens_seen: list[int] = []   # mutable, shared across calls

    def _load() -> list[str]:
        return _log_lines

    def search_logs(pattern: str, max_results: int = 50) -> str:
        """
        Search the log for lines matching a regex pattern.
        Returns matching lines with their 0-based line numbers.
        Limit to max_results lines to avoid blowing the context window.
        """
        lines   = _load()
        results = []
        try:
            rx = re.compile(pattern, re.IGNORECASE)
        except re.error as e:
            return f"Invalid regex: {e}"
        for i, line in enumerate(lines):
            if rx.search(line):
                results.append(f"[{i}] {line}")
                if len(results) >= max_results:
                    results.append(f"... (truncated at {max_results} results)")
                    break
        out = "\n".join(results) if results else "No matches found."
        _tokens_seen.append(len(out.split()))   # rough token count
        return out

    def get_lines(start: int, end: int) -> str:
        """
        Return lines[start:end] with line numbers.
        Useful for reading context around a suspicious line.
        Max window of 100 lines enforced.
        """
        lines = _load()
        end   = min(end, start + 100)
        out   = "\n".join(f"[{i}] {lines[i]}" for i in range(start, min(end, len(lines))))
        _tokens_seen.append(len(out.split()))
        return out

    def get_accepted_logins() -> str:
        """
        Return all 'Accepted password' lines in the log with line numbers.
        This is the fastest way to find Stage 2 and Stage 3 of the kill chain.
        """
        return search_logs(r"Accepted password")

    def get_activity_by_ip(ip: str) -> str:
        """
        Return all log lines mentioning a specific IP address.
        Use this to trace an attacker IP across the full log.
        """
        return search_logs(re.escape(ip))

    tools = {
        "search_logs":         search_logs,
        "get_lines":           get_lines,
        "get_accepted_logins": get_accepted_logins,
        "get_activity_by_ip":  get_activity_by_ip,
        "_tokens_seen":        _tokens_seen,   # exposed so we can read after the run
    }
    return tools


def run_rlm(
    log_path:   Path,
    model:      str,
    api_key:    str,
    max_depth:  int = 1,
    max_iter:   int = 15,
) -> tuple[dict, dict]:
    """
    Run the RLM on a single case.
    Writes the log to a temp file that the RLM's local Python sandbox can access,
    so the agent can read it with file I/O instead of having it in context.
    Returns (prediction_dict, usage_dict).
    """
    import tempfile
    from rlm import RLM

    # Write log to a temp file that the sandbox can access
    # The RLM's local environment can read files from the filesystem
    log_content = log_path.read_text()
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write(log_content)
        sandbox_log_path = f.name
    
    try:
        rlm = RLM(
            backend="openrouter",
            backend_kwargs={
                "model_name": model,
                "api_key":    api_key,
            },
            max_depth=max_depth,
            max_iterations=max_iter,
            verbose=False,
        )

        # Tell the agent where to find the log file - NOT in context
        task = f"""You have FULL ACCESS to the local file system. The file exists and is readable.

Analyze the SSH log file to find the 3-stage attack kill chain.

LOG FILE PATH: {sandbox_log_path}

Read this file using Python open(). Example:
```python
with open("{sandbox_log_path}", "r") as f:
    lines = f.readlines()
```

KILL CHAIN STAGES TO FIND:
  Stage 1: Brute force - repeated "Failed password" from an EXTERNAL IP (not 10.x/192.168.x/172.16.x)
  Stage 2: "Accepted password" from that SAME external attacker IP (the brute force succeeded)
  Stage 3: "Accepted password" from an INTERNAL IP (10.x/192.168.x/172.16.x) for the same user = lateral movement

CRITICAL RULES:
- The attacker IP MUST be EXTERNAL (not 10.x, 192.168.x, or 172.16.x)
- The attacker IP must have BOTH failed attempts AND a successful login
- Ignore IPs that only fail but never succeed - they are decoys
- Stage 3 must be from an INTERNAL IP logging in as the same compromised user

When you find the answer, store it in a variable called `answer` as a dict and call FINAL_VAR(answer).

Example:
```python
answer = {{"attacker_ip": "1.2.3.4", "compromised_user": "admin", "stage2_timestamp": "Dec 10 06:15:26", "stage3_timestamp": "Dec 10 06:20:00", "reasoning": "..."}}
FINAL_VAR(answer)
```
"""

        t0 = time.perf_counter()
        result = rlm.completion(task)
        elapsed = time.perf_counter() - t0

        response_text = result.response or ""
        pred = extract_json_answer(response_text)

        # Extract metadata from result (metadata is a dict, not an object)
        meta = result.metadata or {}
        usage: dict = {
            "wall_clock_s":    round(elapsed, 2),
            "recursion_depth": meta.get("max_depth_reached"),
            "total_iterations": meta.get("total_iterations"),
            "total_input_tokens": result.usage_summary.total_input_tokens,
            "total_output_tokens": result.usage_summary.total_output_tokens,
            "total_cost": result.usage_summary.total_cost,
            "raw_response":    response_text,
        }
        return pred, usage
    finally:
        # Clean up temp file
        import os
        os.unlink(sandbox_log_path)


# ---------------------------------------------------------------------------
# Case loader
# ---------------------------------------------------------------------------

def load_cases(case_ids: list[str] | None = None) -> list[tuple[str, dict]]:
    """Return list of (case_id, truth_dict) sorted by case_id."""
    truth_files = sorted(TRUTHS_DIR.glob("truth_*.json"))
    pairs = []
    for tf in truth_files:
        cid = tf.stem.replace("truth_", "")
        if case_ids and cid not in case_ids:
            continue
        truth = json.loads(tf.read_text())
        pairs.append((cid, truth))
    return pairs


# ---------------------------------------------------------------------------
# Result persistence
# ---------------------------------------------------------------------------

def save_result(run_dir: Path, case_id: str, result: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / f"result_{case_id}.json").write_text(json.dumps(result, indent=2))


def load_existing_results(run_dir: Path) -> set[str]:
    """Return set of already-completed case IDs (for resuming interrupted runs)."""
    return {p.stem.replace("result_", "") for p in run_dir.glob("result_*.json")}


def write_summary(run_dir: Path, results: list[dict]) -> None:
    """Aggregate results into a summary JSON and print a table."""
    if not results:
        return

    def mean(vals):
        v = [x for x in vals if x is not None]
        return round(sum(v) / len(v), 4) if v else None

    metrics = [
        "primary_score", "attacker_ip", "compromised_user",
        "stage2_timestamp", "stage3_timestamp", "chain_completeness",
    ]
    summary: dict = {
        "run_dir":    str(run_dir),
        "n_cases":    len(results),
        "aggregated": {},
    }

    # Overall
    for m in metrics:
        vals = [r["scores"].get(m) for r in results if "scores" in r]
        summary["aggregated"][m] = mean(vals)

    # Per diagnostic
    by_diag: dict[str, list] = {}
    for r in results:
        d = r.get("diagnostic", "unknown")
        by_diag.setdefault(d, []).append(r)

    summary["by_diagnostic"] = {}
    for diag, rs in by_diag.items():
        summary["by_diagnostic"][diag] = {
            m: mean([r["scores"].get(m) for r in rs if "scores" in r])
            for m in metrics
        }

    # Per position variant (within diagnostic)
    by_variant: dict[str, list] = {}
    for r in results:
        key = f"{r.get('diagnostic','?')}/{r.get('position_variant','?')}"
        by_variant.setdefault(key, []).append(r)

    summary["by_variant"] = {
        k: mean([r["scores"].get("primary_score") for r in rs if "scores" in rs])
        for k, rs in by_variant.items()
    }

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    # Print table
    print(f"\n{'─'*60}")
    print(f"  Run: {run_dir.name}   ({len(results)} cases)")
    print(f"{'─'*60}")
    print(f"  {'Metric':<25} {'Score':>8}")
    print(f"  {'─'*33}")
    for m, v in summary["aggregated"].items():
        print(f"  {m:<25} {v if v is not None else 'N/A':>8}")
    print(f"\n  By diagnostic:")
    for diag, d in summary["by_diagnostic"].items():
        print(f"    {diag:<26} primary={d.get('primary_score')}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Long Diagnostic RCA-100 eval harness")
    parser.add_argument("--mode",   choices=["flat", "rlm"], default="flat")
    parser.add_argument("--model",  default="openai/gpt-4o-mini",
                        help="OpenRouter model string, e.g. 'openai/gpt-4o-mini'")
    parser.add_argument("--cases",  nargs="*", default=None,
                        help="Specific case IDs to run (default: all)")
    parser.add_argument("--run-id", default=None,
                        help="Output directory name under results/ (default: auto)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Load cases and print schedule without calling APIs")
    parser.add_argument("--resume",  action="store_true",
                        help="Skip cases already in run_dir (safe to re-run)")
    args = parser.parse_args()

    cases = load_cases(args.cases)
    if not cases:
        print("No cases found. Run forge.py first.")
        return

    model_slug = args.model.replace("/", "_")
    run_id     = args.run_id or f"{args.mode}_{model_slug}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir    = RESULTS_DIR / run_id

    if args.dry_run:
        print(f"Mode: {args.mode}   Model: {args.model}")
        print(f"Cases to run: {len(cases)}")
        for cid, t in cases[:5]:
            print(f"  {cid}  {t['diagnostic']:<22} {t['context_length_k']}k")
        if len(cases) > 5:
            print(f"  ... and {len(cases)-5} more")
        return

    # Set up OpenRouter client (used for flat mode; RLM mode uses its own client)
    if not OPENROUTER_API_KEY:
        print("ERROR: OPENROUTER_API_KEY not set. Add it to .env")
        return

    openrouter_client = OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url=OPENROUTER_BASE_URL,
    )

    already_done = load_existing_results(run_dir) if args.resume else set()
    results_list: list[dict] = []

    print(f"Run: {run_id}")
    print(f"Mode: {args.mode}   Model: {args.model}")
    print(f"Cases: {len(cases)}   Already done: {len(already_done)}\n")

    for i, (case_id, truth) in enumerate(cases):
        if case_id in already_done:
            print(f"[{i+1:3d}/{len(cases)}] {case_id} — skipped (already done)")
            continue

        log_path = CASES_DIR / f"case_{case_id}.txt"
        if not log_path.exists():
            print(f"[{i+1:3d}/{len(cases)}] {case_id} — MISSING case file, skip")
            continue

        print(f"[{i+1:3d}/{len(cases)}] {case_id}  {truth['diagnostic']:<22} "
              f"{truth['context_length_k']}k  {truth['position_variant']:<10}", end="", flush=True)

        try:
            if args.mode == "flat":
                log_text   = log_path.read_text()
                pred, usage = run_flat(log_text, args.model, openrouter_client)
            else:
                pred, usage = run_rlm(
                    log_path, args.model, OPENROUTER_API_KEY
                )

            scores = score_prediction(pred, truth)

            result = {
                "case_id":          case_id,
                "mode":             args.mode,
                "model":            args.model,
                "diagnostic":       truth["diagnostic"],
                "context_length_k": truth["context_length_k"],
                "position_variant": truth["position_variant"],
                "prediction":       pred,
                "scores":           scores,
                "usage":            usage,
            }
            save_result(run_dir, case_id, result)
            results_list.append(result)

            ps = scores["primary_score"]
            wc = usage.get("wall_clock_s", "?")
            print(f"  primary={ps:.2f}  t={wc}s")

        except Exception as e:
            print(f"  ERROR: {e}")
            save_result(run_dir, case_id, {
                "case_id": case_id, "error": str(e),
                "diagnostic": truth["diagnostic"],
                "context_length_k": truth["context_length_k"],
            })

    write_summary(run_dir, results_list)
    print(f"\nResults saved to {run_dir}/")


if __name__ == "__main__":
    main()
