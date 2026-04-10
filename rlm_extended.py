"""
Extended RLM evaluation with custom tools.

Same as baseline RLM but with custom tools for structured log querying.
The model can still use standard Python (file I/O, regex, etc.) but also
has access to pre-built tools that eliminate the need for parsing code.
"""

import json
import os
import re
import tempfile
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Callable

from rlm import RLM


# ---------------------------------------------------------------------------
# Log parsing and tool building
# ---------------------------------------------------------------------------

@dataclass
class LoginEvent:
    timestamp: str
    ip: str
    user: str
    event_type: str  # "failed" or "accepted"
    line_num: int


def is_internal_ip(ip: str) -> bool:
    """Check if IP is internal (10.x, 192.168.x, 172.16-31.x)."""
    if ip.startswith("10."):
        return True
    if ip.startswith("192.168."):
        return True
    if ip.startswith("172."):
        parts = ip.split(".")
        if len(parts) >= 2:
            try:
                second = int(parts[1])
                if 16 <= second <= 31:
                    return True
            except ValueError:
                pass
    return False


def parse_log(log_content: str) -> list[LoginEvent]:
    """Parse SSH log into structured events."""
    events = []
    
    failed_pattern = re.compile(
        r'^(\w+\s+\d+\s+\d+:\d+:\d+).*Failed password.*?for (?:invalid user )?(\S+) from (\d+\.\d+\.\d+\.\d+)'
    )
    accepted_pattern = re.compile(
        r'^(\w+\s+\d+\s+\d+:\d+:\d+).*Accepted password for (\S+) from (\d+\.\d+\.\d+\.\d+)'
    )
    
    for i, line in enumerate(log_content.splitlines()):
        m = failed_pattern.match(line)
        if m:
            events.append(LoginEvent(
                timestamp=m.group(1),
                user=m.group(2),
                ip=m.group(3),
                event_type="failed",
                line_num=i,
            ))
            continue
        
        m = accepted_pattern.match(line)
        if m:
            events.append(LoginEvent(
                timestamp=m.group(1),
                user=m.group(2),
                ip=m.group(3),
                event_type="accepted",
                line_num=i,
            ))
    
    return events


def build_tools(log_content: str) -> dict[str, Callable]:
    """
    Build custom tools for RLM from log content.
    Returns a dict of tool functions for the RLM's custom_tools parameter.
    """
    events = parse_log(log_content)
    
    # Index events
    failed_by_ip: dict[str, list[LoginEvent]] = {}
    accepted_by_ip: dict[str, list[LoginEvent]] = {}
    accepted_by_user: dict[str, list[LoginEvent]] = {}
    
    for e in events:
        if e.event_type == "failed":
            failed_by_ip.setdefault(e.ip, []).append(e)
        else:
            accepted_by_ip.setdefault(e.ip, []).append(e)
            accepted_by_user.setdefault(e.user, []).append(e)
    
    def get_external_ips_with_failures() -> list[dict]:
        """Get all external IPs that have failed password attempts.
        Returns list of {ip, failure_count, users_targeted}."""
        results = []
        for ip, fails in failed_by_ip.items():
            if not is_internal_ip(ip):
                users = list(set(e.user for e in fails))
                results.append({
                    "ip": ip,
                    "failure_count": len(fails),
                    "users_targeted": users,
                })
        return sorted(results, key=lambda x: -x["failure_count"])
    
    def get_failed_attempts(ip: str) -> list[dict]:
        """Get failed password attempts for a specific IP.
        Returns list of {timestamp, user, line_num}."""
        fails = failed_by_ip.get(ip, [])
        return [{"timestamp": e.timestamp, "user": e.user, "line_num": e.line_num} for e in fails]
    
    def get_successful_logins(ip: str) -> list[dict]:
        """Get successful logins from a specific IP.
        Returns list of {timestamp, user, line_num}."""
        accepts = accepted_by_ip.get(ip, [])
        return [{"timestamp": e.timestamp, "user": e.user, "line_num": e.line_num} for e in accepts]
    
    def get_user_logins(user: str) -> dict:
        """Get all successful logins for a user, grouped by IP type.
        Returns {external: [...], internal: [...]}."""
        accepts = accepted_by_user.get(user, [])
        external = []
        internal = []
        for e in accepts:
            entry = {"timestamp": e.timestamp, "ip": e.ip, "line_num": e.line_num}
            if is_internal_ip(e.ip):
                internal.append(entry)
            else:
                external.append(entry)
        return {"external": external, "internal": internal}
    
    def find_brute_force_candidates() -> list[dict]:
        """Find external IPs that have BOTH failed attempts AND successful logins.
        These are Stage 1+2 candidates. Returns list of {ip, failure_count, success_count, users_compromised}."""
        candidates = []
        for ip in failed_by_ip:
            if not is_internal_ip(ip) and ip in accepted_by_ip:
                candidates.append({
                    "ip": ip,
                    "failure_count": len(failed_by_ip[ip]),
                    "success_count": len(accepted_by_ip[ip]),
                    "users_compromised": list(set(e.user for e in accepted_by_ip[ip])),
                })
        return sorted(candidates, key=lambda x: -x["failure_count"])
    
    def find_lateral_movement(user: str) -> list[dict]:
        """Find internal IP logins for a user (potential Stage 3).
        Returns list of {timestamp, ip, line_num}."""
        logins = get_user_logins(user)
        return logins.get("internal", [])
    
    return {
        "get_external_ips_with_failures": get_external_ips_with_failures,
        "get_failed_attempts": get_failed_attempts,
        "get_successful_logins": get_successful_logins,
        "get_user_logins": get_user_logins,
        "find_brute_force_candidates": find_brute_force_candidates,
        "find_lateral_movement": find_lateral_movement,
    }


# ---------------------------------------------------------------------------
# Extended RLM runner
# ---------------------------------------------------------------------------

def extract_json_answer(text: str) -> dict:
    """Parse the model's response to extract the JSON answer dict."""
    import ast
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        result = ast.literal_eval(text)
        if isinstance(result, dict):
            return result
    except (ValueError, SyntaxError):
        pass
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


def run_rlm_extended(
    log_path: Path,
    model: str,
    api_key: str,
    max_depth: int = 1,
    max_iter: int = 15,
) -> tuple[dict, dict]:
    """
    Run the extended RLM with custom tools on a single case.
    
    Same as baseline RLM but with custom tools for structured log querying.
    The log file is still written to sandbox so model can use standard Python too.
    """
    log_content = log_path.read_text()
    
    # Write log to temp file (model can still read it directly if needed)
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write(log_content)
        sandbox_log_path = f.name
    
    try:
        # Build custom tools from log content
        custom_tools = build_tools(log_content)
        
        rlm = RLM(
            backend="openrouter",
            backend_kwargs={
                "model_name": model,
                "api_key": api_key,
            },
            max_depth=max_depth,
            max_iterations=max_iter,
            verbose=False,
            custom_tools=custom_tools,
        )

        task = f"""Find the SSH attack kill chain using the custom tools.

TOOLS:
- find_brute_force_candidates() -> IPs with both failed AND successful logins
- get_successful_logins(ip) -> Successful logins from an IP
- find_lateral_movement(user) -> Internal IP logins for a user

APPROACH:
1. candidates = find_brute_force_candidates()
2. attacker = candidates[0]
3. stage2 = get_successful_logins(attacker["ip"])[0]
4. stage3 = find_lateral_movement(stage2["user"])[0]
5. Build answer dict and call FINAL_VAR(answer)

Return: {{attacker_ip, compromised_user, stage2_timestamp, stage3_timestamp, reasoning}}

Raw log also available at: {sandbox_log_path}
"""

        t0 = time.perf_counter()
        result = rlm.completion(task)
        elapsed = time.perf_counter() - t0

        response_text = result.response or ""
        pred = extract_json_answer(response_text)

        meta = result.metadata or {}
        usage = {
            "wall_clock_s": round(elapsed, 2),
            "recursion_depth": meta.get("max_depth_reached"),
            "total_iterations": meta.get("total_iterations"),
            "total_input_tokens": result.usage_summary.total_input_tokens,
            "total_output_tokens": result.usage_summary.total_output_tokens,
            "total_cost": result.usage_summary.total_cost,
            "raw_response": response_text,
        }
        return pred, usage
    finally:
        os.unlink(sandbox_log_path)


# ---------------------------------------------------------------------------
# Scoring (copied from eval_harness for standalone use)
# ---------------------------------------------------------------------------

def score_prediction(pred: dict, truth: dict) -> dict:
    """Score a prediction against ground truth."""
    scores = {}
    
    # Exact match fields
    for field in ["attacker_ip", "compromised_user", "stage2_timestamp", "stage3_timestamp"]:
        pred_val = pred.get(field)
        truth_val = truth.get(field)
        if pred_val is None or truth_val is None:
            scores[field] = 0.0
        else:
            scores[field] = 1.0 if str(pred_val).strip() == str(truth_val).strip() else 0.0
    
    # Chain completeness
    chain_fields = ["attacker_ip", "compromised_user", "stage2_timestamp", "stage3_timestamp"]
    scores["chain_completeness"] = sum(scores[f] for f in chain_fields) / len(chain_fields)
    
    # Primary score (weighted)
    weights = {"attacker_ip": 0.4, "compromised_user": 0.2, "stage2_timestamp": 0.2, "stage3_timestamp": 0.2}
    scores["primary_score"] = round(sum(scores[f] * w for f, w in weights.items()), 4)
    
    return scores


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: OPENROUTER_API_KEY not set")
        exit(1)
    
    # Test on case 030 (4k whitespace_noise - quick test)
    log_path = Path("data/cases/case_030.txt")
    truth_path = Path("data/truths/truth_030.json")
    
    if not log_path.exists():
        print(f"ERROR: {log_path} not found")
        exit(1)
    
    truth = json.loads(truth_path.read_text())
    
    print(f"Testing extended RLM on case 030")
    print(f"Diagnostic: {truth.get('diagnostic')}")
    print(f"Context: {truth.get('context_length_k')}k tokens")
    print()
    
    model = "google/gemini-2.5-flash"
    pred, usage = run_rlm_extended(log_path, model, api_key)
    scores = score_prediction(pred, truth)
    
    print("Prediction:", pred)
    print()
    print("Truth IP:", truth["attacker_ip"])
    print("Truth user:", truth["compromised_user"])
    print()
    print("Scores:", scores)
    print()
    print("Usage:", {k: v for k, v in usage.items() if k != "raw_response"})
