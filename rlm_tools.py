"""
Custom tools for RLM extension.

These tools provide a structured interface for querying SSH log data,
eliminating the need for the model to write parsing code.
"""

import re
from dataclasses import dataclass
from typing import Callable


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
    
    # Patterns for failed and accepted password
    failed_pattern = re.compile(
        r'^(\w+\s+\d+\s+\d+:\d+:\d+).*Failed password.*?for (?:invalid user )?(\S+) from (\d+\.\d+\.\d+\.\d+)'
    )
    accepted_pattern = re.compile(
        r'^(\w+\s+\d+\s+\d+:\d+:\d+).*Accepted password for (\S+) from (\d+\.\d+\.\d+\.\d+)'
    )
    
    for i, line in enumerate(log_content.splitlines()):
        # Try failed password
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
        
        # Try accepted password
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
    
    Returns a dict of tool functions that can be passed to RLM's custom_tools parameter.
    """
    events = parse_log(log_content)
    
    # Index events by IP and user
    failed_by_ip: dict[str, list[LoginEvent]] = {}
    accepted_by_ip: dict[str, list[LoginEvent]] = {}
    accepted_by_user: dict[str, list[LoginEvent]] = {}
    
    for e in events:
        if e.event_type == "failed":
            failed_by_ip.setdefault(e.ip, []).append(e)
        else:
            accepted_by_ip.setdefault(e.ip, []).append(e)
            accepted_by_user.setdefault(e.user, []).append(e)
    
    # Tool functions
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
        These are the Stage 1+2 candidates. Returns list of {ip, failures, successes}."""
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


# Test the tools
if __name__ == "__main__":
    from pathlib import Path
    
    # Load a test case
    log_path = Path("data/cases/case_030.txt")
    if log_path.exists():
        log_content = log_path.read_text()
        tools = build_tools(log_content)
        
        print("=== Brute Force Candidates ===")
        candidates = tools["find_brute_force_candidates"]()
        for c in candidates[:5]:
            print(f"  {c}")
        
        if candidates:
            ip = candidates[0]["ip"]
            user = candidates[0]["users_compromised"][0]
            
            print(f"\n=== Successful logins from {ip} ===")
            logins = tools["get_successful_logins"](ip)
            for l in logins[:3]:
                print(f"  {l}")
            
            print(f"\n=== Lateral movement for {user} ===")
            lateral = tools["find_lateral_movement"](user)
            for l in lateral[:3]:
                print(f"  {l}")
