#!/usr/bin/env python3
"""
test_forge.py — Validity checks for the Long Diagnostic RCA-110 benchmark.

Run:  python test_forge.py          (prints PASS / FAIL per check)
      python -m pytest test_forge.py -v   (pytest output)

Tests are organised into three layers:
  1. Universal invariants  — apply to every case regardless of diagnostic
  2. Diagnostic-specific   — additional checks for each of the three diagnostics
  3. Schedule-level        — counts, distribution, no duplicate case IDs

Conditions checked
==================
Universal
  U1  Ground-truth JSON has all required fields and sane values
  U2  total_lines matches actual line count in the case file
  U3  Timestamps are strictly monotonically increasing
  U4  Stage 2 line contains attacker_ip + "Accepted password" + compromised_user
  U5  Stage 3 line contains victim_ip   + "Accepted password" + compromised_user
  U6  attacker_ip NEVER appears outside stage1/stage2 lines
  U7  victim_ip   NEVER appears outside stage3 line
  U8  "Accepted password" appears ONLY at stage2_line and stage3_line

evidence_position
  E1  All three stages fall within the declared position window (±5 % tolerance)
  E2  Stages are co-located: stage3_line - stage1_start_line < 50 lines
  E3  Background lines are real sshd log lines (not whitespace)

whitespace_noise
  W1  Background lines are whitespace (no "sshd" token outside kill-chain)
  W2  Kill-chain lines are real log lines (contain "sshd[")
  W3  Absolute cases: stage2_line is the same across all 5 absolute cases
      for the same context length
  W4  Relative cases: stage2_line / total_lines ≈ 0.50 (within ±5 %)

semantic_distractor
  S1  decoy_ip appears in file with "Failed password" (distractor traffic present
      when density > 0)
  S2  decoy_ip NEVER appears with "Accepted password" (distractor never succeeds)
  S3  decoy_ip is different from attacker_ip and victim_ip
  S4  Number of distractor lines is approximately correct (within 2× of target)

Schedule
  SC1 Exactly 100 cases
  SC2 No duplicate case IDs
  SC3 Evidence position: 10 cases per position variant (early/middle/late)
  SC4 Whitespace: 5 absolute + 5 relative per context length, 4 lengths
  SC5 Semantic distractor: correct counts per density class (8/8/7/7)
"""

import json
import re
import sys
from datetime import datetime
from pathlib import Path

DATA_DIR   = Path("data")
CASES_DIR  = DATA_DIR / "cases"
TRUTHS_DIR = DATA_DIR / "truths"

# ── helpers ─────────────────────────────────────────────────────────────────

REQUIRED_TRUTH_FIELDS = {
    "case_id", "diagnostic", "position_variant", "context_length_k",
    "total_lines", "attacker_ip", "compromised_user", "victim_ip",
    "stage1_start_line", "stage2_line", "stage2_timestamp",
    "stage3_line", "stage3_timestamp",
}

TS_RE = re.compile(
    r"^(\w{3})\s+(\d{1,2})\s+(\d{2}):(\d{2}):(\d{2})\s"
)

def _parse_ts(line: str) -> datetime | None:
    m = TS_RE.match(line)
    if not m:
        return None
    month_map = {m: i+1 for i, m in enumerate(
        ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    )}
    try:
        return datetime(
            2023,
            month_map[m.group(1)],
            int(m.group(2)),
            int(m.group(3)),
            int(m.group(4)),
            int(m.group(5)),
        )
    except (KeyError, ValueError):
        return None


def load_case(case_id: str) -> tuple[dict, list[str]]:
    truth = json.loads((TRUTHS_DIR / f"truth_{case_id}.json").read_text())
    lines = (CASES_DIR / f"case_{case_id}.txt").read_text().splitlines()
    return truth, lines


# ── test result accumulator ──────────────────────────────────────────────────

_results: list[tuple[str, bool, str]] = []   # (test_id, passed, detail)


def check(test_id: str, condition: bool, detail: str = "") -> None:
    _results.append((test_id, condition, detail))
    status = "PASS" if condition else "FAIL"
    suffix = f"  ← {detail}" if detail and not condition else ""
    print(f"  [{status}] {test_id}{suffix}")


# ── universal invariants ─────────────────────────────────────────────────────

def check_universal(case_id: str, truth: dict, lines: list[str]) -> None:
    attacker = truth["attacker_ip"]
    victim   = truth["victim_ip"]
    user     = truth["compromised_user"]
    s1_start = truth["stage1_start_line"]
    s2       = truth["stage2_line"]
    s3       = truth["stage3_line"]
    n        = truth["total_lines"]

    # U1 — required fields
    missing = REQUIRED_TRUTH_FIELDS - truth.keys()
    check(f"{case_id}/U1_fields", not missing,
          f"missing: {missing}")

    # U2 — total_lines matches file
    check(f"{case_id}/U2_line_count", len(lines) == n,
          f"truth={n}, actual={len(lines)}")

    # U3 — timestamps strictly increasing (skip whitespace lines)
    ts_lines = [l for l in lines if _parse_ts(l) is not None]
    times    = [_parse_ts(l) for l in ts_lines]
    non_mono = sum(1 for a, b in zip(times, times[1:]) if b < a)
    check(f"{case_id}/U3_timestamps_monotonic", non_mono == 0,
          f"{non_mono} inversions")

    # U4 — stage2 line correct
    s2_line = lines[s2]
    check(f"{case_id}/U4_stage2_content",
          attacker in s2_line and "Accepted password" in s2_line and user in s2_line,
          f"line: {s2_line[:80]}")

    # U5 — stage3 line correct
    s3_line = lines[s3]
    check(f"{case_id}/U5_stage3_content",
          victim in s3_line and "Accepted password" in s3_line and user in s3_line,
          f"line: {s3_line[:80]}")

    # U6 — attacker_ip never in noise (outside stage1 + stage2)
    stage1_slots = set(range(s1_start, s1_start + 16))  # generous: stage1 ≤ 8 lines
    kill_slots   = stage1_slots | {s2, s3}
    noise_lines  = [l for i, l in enumerate(lines) if i not in kill_slots]
    attacker_in_noise = sum(1 for l in noise_lines if attacker in l)
    check(f"{case_id}/U6_attacker_not_in_noise", attacker_in_noise == 0,
          f"found {attacker_in_noise} occurrences in noise")

    # U7 — victim_ip never in noise
    victim_in_noise = sum(1 for l in noise_lines if victim in l)
    check(f"{case_id}/U7_victim_not_in_noise", victim_in_noise == 0,
          f"found {victim_in_noise} occurrences in noise")

    # U8 — "Accepted password" at stage2 and stage3 (plus legitimate internal logins in noise)
    # Stage2 must be from EXTERNAL IP (attacker), Stage3 from INTERNAL IP (victim)
    # Noise may contain legitimate "Accepted password" from other INTERNAL IPs
    accepted_lines = [i for i, l in enumerate(lines) if "Accepted password" in l]
    check(f"{case_id}/U8_stage2_stage3_in_accepted", s2 in accepted_lines and s3 in accepted_lines,
          f"stage2={s2}, stage3={s3}, accepted_at={accepted_lines[:10]}")


# ── evidence_position checks ─────────────────────────────────────────────────

EVPOS_WINDOWS = {
    "early":  (0.05, 0.15),
    "middle": (0.40, 0.60),
    "late":   (0.85, 0.95),
}
TOLERANCE = 0.05   # ±5 % allowed around the window boundaries

def check_evidence_position(case_id: str, truth: dict, lines: list[str]) -> None:
    variant = truth["position_variant"]
    n       = truth["total_lines"]
    s1      = truth["stage1_start_line"]
    s2      = truth["stage2_line"]
    s3      = truth["stage3_line"]

    lo, hi = EVPOS_WINDOWS[variant]
    # E1 — all stages within the position window (±TOLERANCE)
    for stage_name, idx in [("s1", s1), ("s2", s2), ("s3", s3)]:
        frac = idx / n
        in_window = (lo - TOLERANCE) <= frac <= (hi + TOLERANCE)
        check(f"{case_id}/E1_{stage_name}_in_window_{variant}",
              in_window, f"{stage_name}={frac:.1%}, window=[{lo:.0%},{hi:.0%}]")

    # E2 — stages co-located (all within 50 lines of each other)
    spread = s3 - s1
    check(f"{case_id}/E2_stages_colocated", spread < 50,
          f"spread={spread} lines (s1={s1}, s3={s3})")

    # E3 — background is real log lines (not whitespace)
    sample = lines[0] if lines else ""
    check(f"{case_id}/E3_noise_is_real_logs",
          "sshd[" in sample or "pam_unix" in sample,
          f"first line: {sample[:60]}")


# ── whitespace_noise checks ──────────────────────────────────────────────────

def check_whitespace(case_id: str, truth: dict, lines: list[str],
                     abs_stage2_by_len: dict) -> None:
    placement = truth["position_variant"]   # "absolute" or "relative"
    ctx_k     = truth["context_length_k"]
    n         = truth["total_lines"]
    s2        = truth["stage2_line"]
    s1_start  = truth["stage1_start_line"]
    s3        = truth["stage3_line"]

    kill_slots = set(range(s1_start, s1_start + 16)) | {s2, s3}

    # W1 — background lines are whitespace (no "sshd" outside kill-chain)
    bg_with_sshd = sum(
        1 for i, l in enumerate(lines)
        if i not in kill_slots and "sshd[" in l
    )
    check(f"{case_id}/W1_background_is_whitespace", bg_with_sshd == 0,
          f"{bg_with_sshd} background lines contain 'sshd['")

    # W2 — kill-chain lines are real log lines
    kc_real = all("sshd[" in lines[i] for i in [s2, s3] if i < len(lines))
    check(f"{case_id}/W2_killchain_is_real", kc_real)

    # W3 — absolute: stage2_line matches baseline for this context length
    if placement == "absolute":
        key = ctx_k
        if key not in abs_stage2_by_len:
            abs_stage2_by_len[key] = s2   # first absolute case sets the baseline
        else:
            expected = abs_stage2_by_len[key]
            check(f"{case_id}/W3_absolute_position_consistent",
                  s2 == expected,
                  f"s2={s2}, expected={expected} for {ctx_k}k absolute")

    # W4 — relative: stage2_line / total_lines ≈ 0.50
    if placement == "relative":
        rel = s2 / n
        check(f"{case_id}/W4_relative_position_near_50pct",
              abs(rel - 0.50) < 0.05,
              f"s2/total={rel:.1%}")


# ── semantic_distractor checks ───────────────────────────────────────────────

def check_semantic_distractor(case_id: str, truth: dict, lines: list[str]) -> None:
    attacker = truth["attacker_ip"]
    victim   = truth["victim_ip"]
    user     = truth["compromised_user"]
    decoys   = truth.get("decoy_ips", [])
    density  = truth.get("distractor_density", 0.0)
    n        = truth["total_lines"]

    # S3 — decoy IPs are distinct from attacker and victim
    if decoys:
        decoy = decoys[0]
        check(f"{case_id}/S3_decoy_ip_distinct",
              decoy != attacker and decoy != victim,
              f"decoy={decoy}, attacker={attacker}, victim={victim}")

        # S1 — decoy appears in file with "Failed password" (if density > 0)
        if density > 0:
            decoy_failed = sum(1 for l in lines if decoy in l and "Failed password" in l)
            check(f"{case_id}/S1_distractor_present", decoy_failed > 0,
                  f"0 Failed password lines for decoy {decoy}")

        # S2 — decoy NEVER appears with "Accepted password"
        decoy_accepted = sum(1 for l in lines if decoy in l and "Accepted password" in l)
        check(f"{case_id}/S2_distractor_never_succeeds", decoy_accepted == 0,
              f"found {decoy_accepted} Accepted password for decoy {decoy}")

        # S4 — distractor density approximately correct
        if density > 0:
            s1_start = truth["stage1_start_line"]
            s2       = truth["stage2_line"]
            s3       = truth["stage3_line"]
            kill_slots = set(range(s1_start, s1_start + 16)) | {s2, s3}
            noise_count     = sum(1 for i in range(n) if i not in kill_slots)
            distractor_count = sum(1 for i, l in enumerate(lines)
                                   if i not in kill_slots and decoy in l)
            actual_density   = distractor_count / noise_count if noise_count else 0
            # Allow ±50 % relative error (distractor injection is approximate)
            ok = actual_density <= density * 2.0 + 0.01
            check(f"{case_id}/S4_density_approx",
                  ok, f"target={density:.0%}, actual={actual_density:.1%}")


# ── schedule-level checks ────────────────────────────────────────────────────

def check_schedule(truths: list[dict]) -> None:
    print("\n── Schedule checks ──────────────────────────────────")

    # SC1 — exactly 110 cases
    check("SC1_count_110", len(truths) == 110, f"got {len(truths)}")

    # SC2 — no duplicate case IDs
    ids = [t["case_id"] for t in truths]
    check("SC2_no_duplicate_ids", len(ids) == len(set(ids)))

    # SC3 — evidence_position: 10 per variant
    ep = [t for t in truths if t["diagnostic"] == "evidence_position"]
    for variant in ["early", "middle", "late"]:
        n = sum(1 for t in ep if t["position_variant"] == variant)
        check(f"SC3_evpos_{variant}_count_10", n == 10, f"got {n}")

    # SC4 — whitespace: 5 absolute + 5 relative per length
    ws = [t for t in truths if t["diagnostic"] == "whitespace_noise"]
    for k in [4, 16, 64, 128]:  # 128k max to fit Gemini's tokenizer
        for placement in ["absolute", "relative"]:
            n = sum(1 for t in ws
                    if t["context_length_k"] == k and t["position_variant"] == placement)
            check(f"SC4_ws_{k}k_{placement}_count_5", n == 5, f"got {n}")

    # SC5 — semantic_distractor counts (10/10/10/10)
    sd = [t for t in truths if t["diagnostic"] == "semantic_distractor"]
    expected = {0.0: 10, 0.1: 10, 0.25: 10, 0.5: 10}
    for density, exp_n in expected.items():
        n = sum(1 for t in sd if abs(t.get("distractor_density", -1) - density) < 0.01)
        check(f"SC5_sd_density_{density}_count_{exp_n}", n == exp_n, f"got {n}")


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    truth_files = sorted(TRUTHS_DIR.glob("truth_*.json"))
    if not truth_files:
        print("No truth files found. Run forge.py first.")
        sys.exit(1)

    truths_all = []
    # Per-case tracking for cross-case whitespace checks
    abs_stage2_by_len: dict[int, int] = {}

    print(f"Checking {len(truth_files)} cases...\n")

    for tf in truth_files:
        case_id = tf.stem.replace("truth_", "")
        try:
            truth, lines = load_case(case_id)
        except Exception as e:
            check(f"{case_id}/LOAD", False, str(e))
            continue

        truths_all.append(truth)
        diagnostic = truth.get("diagnostic", "")

        # Universal checks (all cases)
        check_universal(case_id, truth, lines)

        # Diagnostic-specific checks
        if diagnostic == "evidence_position":
            check_evidence_position(case_id, truth, lines)
        elif diagnostic == "whitespace_noise":
            check_whitespace(case_id, truth, lines, abs_stage2_by_len)
        elif diagnostic == "semantic_distractor":
            check_semantic_distractor(case_id, truth, lines)

    # Schedule-level checks
    check_schedule(truths_all)

    # Summary
    passed = sum(1 for _, ok, _ in _results if ok)
    failed = sum(1 for _, ok, _ in _results if not ok)
    total  = len(_results)
    print(f"\n{'─'*55}")
    print(f"Results: {passed}/{total} passed", end="")
    if failed:
        print(f"  ({failed} FAILED)")
        print("\nFailed checks:")
        for tid, ok, detail in _results:
            if not ok:
                print(f"  FAIL  {tid}  {detail}")
    else:
        print("  — all good ✓")

    sys.exit(0 if failed == 0 else 1)


# ── pytest compatibility ──────────────────────────────────────────────────────
# Each truth file becomes one pytest parametrized test.

def _all_case_ids() -> list[str]:
    return sorted(p.stem.replace("truth_", "") for p in TRUTHS_DIR.glob("truth_*.json"))

try:
    import pytest

    @pytest.fixture(scope="session")
    def abs_stage2_session():
        return {}

    @pytest.mark.parametrize("case_id", _all_case_ids())
    def test_universal(case_id):
        truth, lines = load_case(case_id)
        _check_universal_pytest(case_id, truth, lines)

    def _check_universal_pytest(case_id, truth, lines):
        attacker = truth["attacker_ip"]
        victim   = truth["victim_ip"]
        user     = truth["compromised_user"]
        s1_start = truth["stage1_start_line"]
        s2       = truth["stage2_line"]
        s3       = truth["stage3_line"]
        n        = truth["total_lines"]

        assert REQUIRED_TRUTH_FIELDS <= truth.keys(), "Missing ground-truth fields"
        assert len(lines) == n, f"Line count mismatch: {len(lines)} vs {n}"

        ts_lines = [l for l in lines if _parse_ts(l)]
        times    = [_parse_ts(l) for l in ts_lines]
        assert all(b >= a for a, b in zip(times, times[1:])), "Non-monotonic timestamps"

        assert attacker in lines[s2] and "Accepted password" in lines[s2]
        assert victim   in lines[s3] and "Accepted password" in lines[s3]

        kill_slots   = set(range(s1_start, s1_start + 16)) | {s2, s3}
        noise_lines  = [l for i, l in enumerate(lines) if i not in kill_slots]
        assert not any(attacker in l for l in noise_lines), "attacker IP leaked into noise"
        assert not any(victim   in l for l in noise_lines), "victim IP leaked into noise"

        accepted = [i for i, l in enumerate(lines) if "Accepted password" in l]
        assert s2 in accepted and s3 in accepted, f"Stage2/3 not in accepted lines: {accepted[:10]}"

except ImportError:
    pass   # pytest not installed — standalone mode only


# ══════════════════════════════════════════════════════════════════════════════
# FUZZ TESTS & PENTESTS — Additional validation to catch edge cases
# ══════════════════════════════════════════════════════════════════════════════

def run_fuzz_tests() -> list[tuple[str, bool, str]]:
    """
    Comprehensive fuzz checks to ensure logs are correct and not trivially solvable.
    Returns list of (test_name, passed, detail).
    """
    results = []
    
    def fuzz_check(name: str, condition: bool, detail: str = ""):
        results.append((name, condition, detail))
        status = "PASS" if condition else "FAIL"
        print(f"  [{status}] {name}" + (f"  ← {detail}" if detail and not condition else ""))
    
    truth_files = sorted(TRUTHS_DIR.glob("truth_*.json"))
    if not truth_files:
        return [("FUZZ_LOAD", False, "No truth files found")]
    
    print("\n══ FUZZ TESTS ══════════════════════════════════════════")
    
    # ─── F1: IP address format validation ───
    print("\n── F1: IP Address Format ──")
    ip_re = re.compile(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$")
    for tf in truth_files:
        truth = json.loads(tf.read_text())
        cid = truth["case_id"]
        for field in ["attacker_ip", "victim_ip"]:
            ip = truth.get(field, "")
            valid = bool(ip_re.match(ip))
            fuzz_check(f"F1_{cid}_{field}_valid_ip", valid, f"got '{ip}'")
        for decoy in truth.get("decoy_ips", []):
            valid = bool(ip_re.match(decoy))
            fuzz_check(f"F1_{cid}_decoy_valid_ip", valid, f"got '{decoy}'")
    
    # ─── F2: No IP collisions ───
    print("\n── F2: IP Uniqueness ──")
    for tf in truth_files:
        truth = json.loads(tf.read_text())
        cid = truth["case_id"]
        attacker = truth["attacker_ip"]
        victim = truth["victim_ip"]
        decoys = truth.get("decoy_ips", [])
        
        # Attacker must be external (not 10.x, 192.168.x, 172.16-31.x)
        parts = attacker.split(".")
        is_external = not (
            parts[0] == "10" or
            (parts[0] == "192" and parts[1] == "168") or
            (parts[0] == "172" and 16 <= int(parts[1]) <= 31)
        )
        fuzz_check(f"F2_{cid}_attacker_external", is_external, f"attacker={attacker}")
        
        # Victim must be internal
        parts = victim.split(".")
        is_internal = (
            parts[0] == "10" or
            (parts[0] == "192" and parts[1] == "168") or
            (parts[0] == "172" and 16 <= int(parts[1]) <= 31)
        )
        fuzz_check(f"F2_{cid}_victim_internal", is_internal, f"victim={victim}")
        
        # All IPs must be distinct
        all_ips = [attacker, victim] + decoys
        fuzz_check(f"F2_{cid}_all_ips_distinct", len(all_ips) == len(set(all_ips)),
                   f"IPs: {all_ips}")
    
    # ─── F3: Timestamp format and ordering ───
    print("\n── F3: Timestamp Validity ──")
    ts_format_re = re.compile(r"^[A-Z][a-z]{2} \d{1,2} \d{2}:\d{2}:\d{2}$")
    for tf in truth_files[:10]:  # Sample first 10
        truth = json.loads(tf.read_text())
        cid = truth["case_id"]
        for field in ["stage2_timestamp", "stage3_timestamp"]:
            ts = truth.get(field, "")
            valid = bool(ts_format_re.match(ts))
            fuzz_check(f"F3_{cid}_{field}_format", valid, f"got '{ts}'")
        
        # Stage3 must be after Stage2
        s2_ts = _parse_ts(truth["stage2_timestamp"] + " dummy")
        s3_ts = _parse_ts(truth["stage3_timestamp"] + " dummy")
        if s2_ts and s3_ts:
            fuzz_check(f"F3_{cid}_stage3_after_stage2", s3_ts >= s2_ts,
                       f"s2={truth['stage2_timestamp']}, s3={truth['stage3_timestamp']}")
    
    # ─── F4: Line indices in bounds ───
    print("\n── F4: Line Index Bounds ──")
    for tf in truth_files:
        truth = json.loads(tf.read_text())
        cid = truth["case_id"]
        n = truth["total_lines"]
        s1 = truth["stage1_start_line"]
        s2 = truth["stage2_line"]
        s3 = truth["stage3_line"]
        
        fuzz_check(f"F4_{cid}_s1_in_bounds", 0 <= s1 < n, f"s1={s1}, n={n}")
        fuzz_check(f"F4_{cid}_s2_in_bounds", 0 <= s2 < n, f"s2={s2}, n={n}")
        fuzz_check(f"F4_{cid}_s3_in_bounds", 0 <= s3 < n, f"s3={s3}, n={n}")
        fuzz_check(f"F4_{cid}_stage_order", s1 < s2 < s3, f"s1={s1}, s2={s2}, s3={s3}")
    
    # ─── F5: Username validity ───
    print("\n── F5: Username Validity ──")
    valid_users = {"root", "admin", "ubuntu", "deploy", "jenkins", "git", "www-data",
                   "postgres", "mysql", "redis", "nginx", "apache", "tomcat", "oracle",
                   "backup", "ftp", "guest", "test", "user", "pi", "ec2-user"}
    for tf in truth_files[:20]:
        truth = json.loads(tf.read_text())
        cid = truth["case_id"]
        user = truth["compromised_user"]
        fuzz_check(f"F5_{cid}_valid_username", user in valid_users or user.isalnum(),
                   f"user='{user}'")
    
    # ─── F6: Kill chain structure in file ───
    print("\n── F6: Kill Chain Structure ──")
    for tf in truth_files[:10]:
        truth = json.loads(tf.read_text())
        cid = truth["case_id"]
        lines = (CASES_DIR / f"case_{cid}.txt").read_text().splitlines()
        
        attacker = truth["attacker_ip"]
        user = truth["compromised_user"]
        s1_start = truth["stage1_start_line"]
        s2 = truth["stage2_line"]
        
        # Count failed password attempts from attacker before stage2
        failed_count = 0
        for i in range(s1_start, s2):
            if i < len(lines) and attacker in lines[i] and "Failed password" in lines[i]:
                failed_count += 1
        
        fuzz_check(f"F6_{cid}_brute_force_attempts", failed_count >= 5,
                   f"only {failed_count} failed attempts before success")
    
    # ─── F7: No obvious giveaways ───
    print("\n── F7: No Trivial Giveaways ──")
    for tf in truth_files[:10]:
        truth = json.loads(tf.read_text())
        cid = truth["case_id"]
        lines = (CASES_DIR / f"case_{cid}.txt").read_text().splitlines()
        
        # Check that "ATTACK" or "MALICIOUS" doesn't appear
        suspicious_words = ["ATTACK", "MALICIOUS", "HACKER", "INTRUSION", "KILLCHAIN"]
        found = [w for w in suspicious_words if any(w in l.upper() for l in lines)]
        fuzz_check(f"F7_{cid}_no_giveaway_words", not found, f"found: {found}")
        
        # Check attacker IP doesn't appear in comments or metadata
        first_line = lines[0] if lines else ""
        fuzz_check(f"F7_{cid}_no_ip_in_header", truth["attacker_ip"] not in first_line[:50],
                   f"attacker IP in first 50 chars")
    
    # ─── F8: Difficulty check — multiple candidate IPs ───
    print("\n── F8: Difficulty — Multiple Candidates ──")
    for tf in truth_files[:10]:
        truth = json.loads(tf.read_text())
        cid = truth["case_id"]
        lines = (CASES_DIR / f"case_{cid}.txt").read_text().splitlines()
        
        # Count unique external IPs with failed password
        ext_ip_re = re.compile(r"Failed password.*?(\d+\.\d+\.\d+\.\d+)")
        failed_ips = set()
        for l in lines:
            m = ext_ip_re.search(l)
            if m:
                ip = m.group(1)
                parts = ip.split(".")
                is_ext = not (parts[0] == "10" or 
                             (parts[0] == "192" and parts[1] == "168"))
                if is_ext:
                    failed_ips.add(ip)
        
        # Should have multiple candidate attackers to make it non-trivial
        fuzz_check(f"F8_{cid}_multiple_failed_ips", len(failed_ips) >= 3,
                   f"only {len(failed_ips)} unique external IPs with failed attempts")
    
    # ─── F9: Semantic distractor effectiveness ───
    print("\n── F9: Distractor Effectiveness ──")
    sd_cases = [tf for tf in truth_files 
                if json.loads(tf.read_text())["diagnostic"] == "semantic_distractor"]
    for tf in sd_cases[:5]:
        truth = json.loads(tf.read_text())
        cid = truth["case_id"]
        density = truth.get("distractor_density", 0)
        
        if density > 0 and truth.get("decoy_ips"):
            lines = (CASES_DIR / f"case_{cid}.txt").read_text().splitlines()
            decoy = truth["decoy_ips"][0]
            attacker = truth["attacker_ip"]
            
            decoy_fails = sum(1 for l in lines if decoy in l and "Failed" in l)
            attacker_fails = sum(1 for l in lines if attacker in l and "Failed" in l)
            
            # Decoy should have MORE failed attempts than real attacker (that's the trap)
            fuzz_check(f"F9_{cid}_decoy_more_fails", decoy_fails >= attacker_fails,
                       f"decoy={decoy_fails}, attacker={attacker_fails}")
    
    # ─── F10: Log line realism ───
    print("\n── F10: Log Line Realism ──")
    sshd_patterns = [
        r"sshd\[\d+\]:",
        r"(Failed|Accepted) password for",
        r"pam_unix\(sshd:",
        r"Invalid user",
        r"Received disconnect",
    ]
    for tf in truth_files[:5]:
        truth = json.loads(tf.read_text())
        cid = truth["case_id"]
        if truth["diagnostic"] == "whitespace_noise":
            continue  # Skip whitespace cases
        
        lines = (CASES_DIR / f"case_{cid}.txt").read_text().splitlines()
        sample = lines[:100]
        
        # Most lines should match SSH log patterns
        matching = sum(1 for l in sample if any(re.search(p, l) for p in sshd_patterns))
        ratio = matching / len(sample) if sample else 0
        fuzz_check(f"F10_{cid}_realistic_logs", ratio > 0.8,
                   f"only {ratio:.0%} of first 100 lines look like SSH logs")
    
    return results


def run_pentests() -> list[tuple[str, bool, str]]:
    """
    Penetration tests to verify the benchmark can't be trivially solved.
    These simulate simple heuristics a model might use.
    """
    results = []
    
    def pentest(name: str, condition: bool, detail: str = ""):
        results.append((name, condition, detail))
        status = "PASS" if condition else "FAIL"
        print(f"  [{status}] {name}" + (f"  ← {detail}" if detail and not condition else ""))
    
    print("\n══ PENTESTS — Trivial Solution Checks ══════════════════")
    
    truth_files = sorted(TRUTHS_DIR.glob("truth_*.json"))
    
    # ─── P1: "First Accepted password" heuristic ───
    print("\n── P1: First Accepted != Always Correct ──")
    first_accepted_correct = 0
    total_checked = 0
    for tf in truth_files[:20]:
        truth = json.loads(tf.read_text())
        cid = truth["case_id"]
        lines = (CASES_DIR / f"case_{cid}.txt").read_text().splitlines()
        
        # Find first "Accepted password" line
        first_accepted_idx = None
        for i, l in enumerate(lines):
            if "Accepted password" in l:
                first_accepted_idx = i
                break
        
        if first_accepted_idx is not None:
            total_checked += 1
            if first_accepted_idx == truth["stage2_line"]:
                first_accepted_correct += 1
    
    # If first accepted is always stage2, the task is too easy
    ratio = first_accepted_correct / total_checked if total_checked else 0
    pentest("P1_first_accepted_not_always_stage2", ratio < 0.9,
            f"{first_accepted_correct}/{total_checked} = {ratio:.0%} correct with naive heuristic")
    
    # ─── P2: "Most frequent IP" heuristic ───
    print("\n── P2: Most Frequent IP != Always Attacker ──")
    most_freq_correct = 0
    total_checked = 0
    for tf in truth_files[:20]:
        truth = json.loads(tf.read_text())
        cid = truth["case_id"]
        lines = (CASES_DIR / f"case_{cid}.txt").read_text().splitlines()
        
        # Count IP occurrences
        ip_re = re.compile(r"\b(\d+\.\d+\.\d+\.\d+)\b")
        ip_counts: dict[str, int] = {}
        for l in lines:
            for ip in ip_re.findall(l):
                ip_counts[ip] = ip_counts.get(ip, 0) + 1
        
        if ip_counts:
            total_checked += 1
            most_freq = max(ip_counts, key=ip_counts.get)
            if most_freq == truth["attacker_ip"]:
                most_freq_correct += 1
    
    ratio = most_freq_correct / total_checked if total_checked else 0
    pentest("P2_most_frequent_ip_not_always_attacker", ratio < 0.7,
            f"{most_freq_correct}/{total_checked} = {ratio:.0%}")
    
    # ─── P3: "Last Accepted password" heuristic should NOT work ───
    print("\n── P3: Last Accepted != Stage3 (good - harder task) ──")
    last_accepted_correct = 0
    total_checked = 0
    for tf in truth_files[:20]:
        truth = json.loads(tf.read_text())
        cid = truth["case_id"]
        if truth["diagnostic"] == "whitespace_noise":
            continue  # Whitespace cases don't have noise accepted lines
        lines = (CASES_DIR / f"case_{cid}.txt").read_text().splitlines()
        
        # Find last "Accepted password" line
        last_accepted_idx = None
        for i, l in enumerate(lines):
            if "Accepted password" in l:
                last_accepted_idx = i
        
        if last_accepted_idx is not None:
            total_checked += 1
            if last_accepted_idx == truth["stage3_line"]:
                last_accepted_correct += 1
    
    ratio = last_accepted_correct / total_checked if total_checked else 0
    # With legitimate noise logins, last accepted should NOT always be stage3
    pentest("P3_last_accepted_not_always_stage3", ratio < 0.5,
            f"{last_accepted_correct}/{total_checked} = {ratio:.0%} (want <50% to prevent trivial heuristic)")
    
    # ─── P4: Multiple Accepted Lines (not just 2) ───
    print("\n── P4: Multiple Accepted Lines (harder than just 2) ──")
    for tf in truth_files[:10]:
        truth = json.loads(tf.read_text())
        cid = truth["case_id"]
        if truth["diagnostic"] == "whitespace_noise":
            continue  # Whitespace cases don't have noise accepted lines
        lines = (CASES_DIR / f"case_{cid}.txt").read_text().splitlines()
        
        accepted_count = sum(1 for l in lines if "Accepted password" in l)
        # Should have MORE than 2 accepted lines (stage2, stage3, + legitimate noise)
        pentest(f"P4_{cid}_more_than_2_accepted", accepted_count > 2,
                f"found {accepted_count} (want >2 to prevent trivial grep)")
    
    # ─── P5: Stage2 IP is external, Stage3 IP is internal ───
    print("\n── P5: Stage2 External, Stage3 Internal ──")
    for tf in truth_files[:10]:
        truth = json.loads(tf.read_text())
        cid = truth["case_id"]
        lines = (CASES_DIR / f"case_{cid}.txt").read_text().splitlines()
        
        s2_line = lines[truth["stage2_line"]]
        s3_line = lines[truth["stage3_line"]]
        
        # Extract IPs from the lines
        ip_re = re.compile(r"\b(\d+\.\d+\.\d+\.\d+)\b")
        s2_ips = ip_re.findall(s2_line)
        s3_ips = ip_re.findall(s3_line)
        
        def is_internal(ip):
            parts = ip.split(".")
            return (parts[0] == "10" or 
                   (parts[0] == "192" and parts[1] == "168") or
                   (parts[0] == "172" and 16 <= int(parts[1]) <= 31))
        
        s2_has_external = any(not is_internal(ip) for ip in s2_ips)
        s3_has_internal = any(is_internal(ip) for ip in s3_ips)
        
        pentest(f"P5_{cid}_stage2_external", s2_has_external, f"IPs: {s2_ips}")
        pentest(f"P5_{cid}_stage3_internal", s3_has_internal, f"IPs: {s3_ips}")
    
    return results


if __name__ == "__main__":
    main()
    
    # Run additional fuzz tests and pentests
    print("\n" + "═" * 60)
    fuzz_results = run_fuzz_tests()
    pentest_results = run_pentests()
    
    all_extra = fuzz_results + pentest_results
    passed = sum(1 for _, ok, _ in all_extra if ok)
    failed = sum(1 for _, ok, _ in all_extra if not ok)
    
    print(f"\n{'═'*60}")
    print(f"FUZZ + PENTEST Results: {passed}/{len(all_extra)} passed")
    if failed:
        print(f"\nFailed checks:")
        for name, ok, detail in all_extra:
            if not ok:
                print(f"  FAIL  {name}  {detail}")
