#!/usr/bin/env python3
"""
forge.py — Long Diagnostic RCA-100 Benchmark Generator (100 cases)

Three diagnostics, each targeting a distinct long-context failure mode:

  1. evidence_position  (30 cases, all 256k)
       Kill chain clustered at early / middle / late in a noise-filled file.
       Tests the lost-in-the-middle phenomenon.

  2. whitespace_noise   (40 cases, sweep 4k / 16k / 64k / 256k)
       Background is whitespace only — kill chain is the sole real content.
       Within each length: 5 cases at the same ABSOLUTE line position as the
       4k baseline, 5 at the same RELATIVE position.
       Isolates RoPE positional-encoding degradation from semantic noise.

  3. semantic_distractor (30 cases, all 256k)
       Noise-filled file + a decoy attacker IP that bruteforces the same
       username but never succeeds. Four distractor-density classes:
       none / low (~10 %) / medium (~25 %) / high (~50 %).
       Tests causal reasoning vs. frequency/salience matching.

Key invariants enforced throughout:
  - IP pools for attacker, victim, decoy, and noise are ALWAYS disjoint.
  - Timestamps are strictly monotonically increasing across the whole file.
  - Noise lines NEVER contain the attacker, victim, or decoy IPs.
  - Distractor lines NEVER contain "Accepted password" (they always fail).

Usage:
  python forge.py                  # generate all 100 cases
  python forge.py --dry-run        # print schedule, write nothing
  python forge.py --n 5            # generate first 5 cases only (smoke test)
  python forge.py --seed 7         # reproducible with a different seed
"""

import argparse
import json
import random
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

DATA_DIR   = Path("data")
CASES_DIR  = DATA_DIR / "cases"
TRUTHS_DIR = DATA_DIR / "truths"

# ---------------------------------------------------------------------------
# Token / line budget
# ---------------------------------------------------------------------------

# Measured via tiktoken cl100k_base on generated SSH logs:
#   - Real SSH log lines average ~40 tokens (includes timestamp, hostname, message)
#   - Whitespace lines (~72 spaces) average ~3 tokens
# We use 90% of target to leave headroom for prompt/system message overhead.
TOKENS_PER_NOISE_LINE      = 40   # measured average from OpenSSH_2k.log style lines
TOKENS_PER_WHITESPACE_LINE = 2    # 72 spaces ≈ 2 tokens in cl100k_base
SCALE_FACTOR               = 0.90 # generate 90% of nominal to leave prompt headroom

def target_lines(token_budget: int, whitespace: bool = False) -> int:
    """Convert a token budget to a line count."""
    tpl = TOKENS_PER_WHITESPACE_LINE if whitespace else TOKENS_PER_NOISE_LINE
    return int(token_budget * SCALE_FACTOR // tpl)

# ---------------------------------------------------------------------------
# Benchmark schedule constants
# ---------------------------------------------------------------------------

SEED = 42

# Evidence position
EVPOS_TOKENS      = 200_000   # Target ~180k actual tokens (90% scale) to fit 256k context
EVPOS_PER_CLUSTER = 10          # cases per position variant
EVPOS_POSITIONS   = ["early", "middle", "late"]   # 3 × 10 = 30 cases
EVPOS_WINDOWS = {               # (start_frac, end_frac) for cluster centre
    "early":  (0.05, 0.15),
    "middle": (0.40, 0.60),     # consistent with LITM paper's midpoint zone
    "late":   (0.85, 0.95),
}

# Whitespace noise
WS_TOKENS     = [4_000, 16_000, 64_000, 128_000]   # 128k max to fit Gemini's tokenizer
WS_PER_LEN    = 10   # 5 absolute + 5 relative, for each length → 4 × 10 = 40
WS_BASE_IDX   = 0    # index into WS_TOKENS that defines the "baseline" length

# Semantic distractor
SD_TOKENS         = 200_000   # Target ~180k actual tokens to fit 256k context
SD_DENSITIES      = [0.00, 0.10, 0.25, 0.50]  # fraction of noise → distractor
SD_PER_DENSITY    = [10, 10, 10, 10]          # 10 per density = 40 total
SD_DECOYS_PER_DENSITY = [0, 2, 4, 6]          # scale decoy IPs with density
SD_POSITION_FRAC  = 0.50                       # kill chain always at midpoint

# ---------------------------------------------------------------------------
# Entity pools  ← CRITICAL SECTION
#
# Every case draws from four strictly disjoint IP pools:
#   attacker_ip  — the real malicious external IP
#   victim_ip    — the internal host that moves laterally after compromise
#   decoy_ips    — fake attacker IPs used in semantic_distractor only
#   noise_ips    — all other IPs that appear in background log lines
#
# Pool separation is enforced once at case-RNG initialisation via
# draw_case_entities(), which never returns an IP already allocated.
# ---------------------------------------------------------------------------

INTERNAL_SUBNETS = ["10.0.0", "10.0.1", "192.168.1", "172.16.0"]
COMMON_USERS     = [
    "root", "admin", "ubuntu", "pi", "user", "oracle",
    "postgres", "git", "deploy", "ftp", "test", "guest",
]

# Maximum number of unique noise IPs to pre-generate per case.
# Keeping this finite avoids repeated RNG calls during line generation.
NOISE_IP_POOL_SIZE = 200


def _rand_external_ip(rng: random.Random) -> str:
    """Return a random public IP (avoids RFC-1918 ranges)."""
    while True:
        a = rng.randint(1, 223)
        if a in (10, 127, 172, 192):
            continue
        return f"{a}.{rng.randint(0,255)}.{rng.randint(0,255)}.{rng.randint(1,254)}"


def _rand_internal_ip(rng: random.Random) -> str:
    subnet = rng.choice(INTERNAL_SUBNETS)
    return f"{subnet}.{rng.randint(2, 254)}"


@dataclass
class CaseEntities:
    """
    All IPs and usernames for one case.
    Constructed once; passed through all assembly functions so that
    no generator can accidentally reuse a reserved IP.
    """
    attacker_ip: str
    victim_ip:   str
    decoy_ips:   list[str]     # empty unless diagnostic == semantic_distractor
    noise_ips:   list[str]     # large pool; never contains any of the above
    user:        str           # the compromised username (same across all stages)


def draw_case_entities(
    rng: random.Random,
    n_decoys: int = 0,
) -> CaseEntities:
    """
    Allocate all IPs for one case from disjoint pools.
    n_decoys: how many decoy IPs to reserve (0 for non-distractor diagnostics).
    """
    reserved: set[str] = set()

    def fresh_external() -> str:
        while True:
            ip = _rand_external_ip(rng)
            if ip not in reserved:
                reserved.add(ip)
                return ip

    attacker_ip = fresh_external()
    victim_ip   = _rand_internal_ip(rng)   # internal IPs won't clash with external pool
    decoy_ips   = [fresh_external() for _ in range(n_decoys)]

    # Build noise pool last so it excludes all reserved IPs.
    noise_ips: list[str] = []
    while len(noise_ips) < NOISE_IP_POOL_SIZE:
        ip = _rand_external_ip(rng)
        if ip not in reserved:
            noise_ips.append(ip)
            reserved.add(ip)

    user = rng.choice(COMMON_USERS)

    return CaseEntities(
        attacker_ip=attacker_ip,
        victim_ip=victim_ip,
        decoy_ips=decoy_ips,
        noise_ips=noise_ips,
        user=user,
    )


# ---------------------------------------------------------------------------
# Timestamp management
# ---------------------------------------------------------------------------

LOG_BASE_TIME = datetime(2023, 12, 10, 6, 0, 0)


def _fmt_ts(dt: datetime) -> str:
    """
    Format a datetime as an SSH syslog timestamp: 'Dec 10 06:55:46'.
    Day is space-padded (not zero-padded); hour is always 2 digits.
    We format day separately to avoid stripping zeros from the time field.
    """
    day = f"{dt.day:2d}"   # " 1" .. "31"  — space-padded, never zero-padded
    return dt.strftime(f"%b {day} %H:%M:%S")


class MonotonicClock:
    """
    Issues strictly increasing timestamps at a realistic inter-log cadence.
    Pass a single instance through all line generators so ordering is global.
    """
    def __init__(self, rng: random.Random, base: datetime = LOG_BASE_TIME):
        self._t   = base
        self._rng = rng

    def next(self, min_s: int = 1, max_s: int = 4) -> str:
        self._t += timedelta(seconds=self._rng.randint(min_s, max_s))
        return _fmt_ts(self._t)

    def current_dt(self) -> datetime:
        return self._t


# ---------------------------------------------------------------------------
# Individual line builders
# ---------------------------------------------------------------------------

HOSTNAME = "LabSZ"

# Noise message templates — weighted to match real OpenSSH_2k.log distribution.
# IMPORTANT: Includes legitimate "Accepted password" from internal IPs to prevent
# trivial "first Accepted = attacker" heuristic from working.
_NOISE_TEMPLATES = [
    ("pam_unix(sshd:auth): authentication failure; logname= uid=0 euid=0 tty=ssh ruser= rhost={ip}", 0.23),
    ("Received disconnect from {ip}: 11: Bye Bye [preauth]",                                         0.19),
    ("Failed password for {user} from {ip} port {port} ssh2",                                        0.17),
    ("Failed password for invalid user {user} from {ip} port {port} ssh2",                           0.07),
    ("pam_unix(sshd:auth): check pass; user unknown",                                                 0.07),
    ("error: Received disconnect from {ip}: 14: No more user authentication methods available. [preauth]", 0.06),
    ("Connection closed by {ip} [preauth]",                                                           0.05),
    ("Invalid user {user} from {ip}",                                                                 0.04),
    ("input_userauth_request: invalid user {user} [preauth]",                                         0.03),
    ("Did not receive identification string from {ip}",                                               0.02),
    ("Connection reset by {ip} [preauth]",                                                            0.01),
    # Legitimate successful logins from INTERNAL IPs — these are NOT the attacker
    # They use {internal_ip} placeholder which will be filled with a random internal IP
    ("Accepted password for {user} from {internal_ip} port {port} ssh2",                              0.04),
    ("pam_unix(sshd:session): session opened for user {user} by (uid=0)",                             0.02),
]
_NOISE_MSGS    = [t for t, _ in _NOISE_TEMPLATES]
_NOISE_WEIGHTS = [w for _, w in _NOISE_TEMPLATES]

# Internal IP pool for legitimate logins (never used as attacker/victim)
_LEGIT_INTERNAL_IPS = [
    "10.0.0.5", "10.0.0.10", "10.0.0.15", "10.0.0.20", "10.0.0.25",
    "10.0.1.100", "10.0.1.101", "10.0.1.102", "10.0.2.50", "10.0.2.51",
    "192.168.0.10", "192.168.0.20", "192.168.0.30", "192.168.0.40",
    "192.168.2.5", "192.168.2.10", "192.168.2.15", "192.168.2.20",
]


def _rand_port(rng: random.Random) -> int:
    return rng.randint(32768, 65535)


def _rand_pid(rng: random.Random) -> int:
    return rng.randint(10000, 40000)


def _sshd(ts: str, pid: int, msg: str) -> str:
    return f"{ts} {HOSTNAME} sshd[{pid}]: {msg}"


def make_noise_line(
    rng:      random.Random,
    clock:    MonotonicClock,
    entities: CaseEntities,
) -> str:
    """
    One background noise line.
    INVARIANT: never uses attacker_ip, victim_ip, or any decoy_ip.
               Always draws from entities.noise_ips for external IPs.
               Uses _LEGIT_INTERNAL_IPS for legitimate internal logins.
    """
    template = rng.choices(_NOISE_MSGS, weights=_NOISE_WEIGHTS, k=1)[0]
    ip   = rng.choice(entities.noise_ips)
    user = rng.choice(COMMON_USERS)
    port = _rand_port(rng)
    # Use a legitimate internal IP for {internal_ip} placeholder (not victim_ip)
    internal_ip = rng.choice(_LEGIT_INTERNAL_IPS)
    msg  = template.format(ip=ip, user=user, port=port, internal_ip=internal_ip)
    return _sshd(clock.next(), _rand_pid(rng), msg)


WHITESPACE_LINE = "\t" * 8   # Tabs tokenize more efficiently than spaces


def make_whitespace_line() -> str:
    """One whitespace-only padding line (no log header, no IP)."""
    return WHITESPACE_LINE


# --- Kill-chain line builders ---

def make_stage1_lines(
    entities: CaseEntities,
    rng:      random.Random,
    clock:    MonotonicClock,
    n:        int = 8,
) -> list[str]:
    """
    Stage 1 — brute-force cluster.
    Multiple failed attempts from attacker_ip targeting entities.user.
    """
    lines = []
    for _ in range(n):
        msg = (
            f"Failed password for invalid user {entities.user} "
            f"from {entities.attacker_ip} port {_rand_port(rng)} ssh2"
        )
        lines.append(_sshd(clock.next(1, 3), _rand_pid(rng), msg))
    return lines


def make_stage2_line(
    entities: CaseEntities,
    rng:      random.Random,
    clock:    MonotonicClock,
) -> tuple[str, str]:
    """
    Stage 2 — initial access.
    Returns (log_line, timestamp_str) so the timestamp can be stored as
    ground truth.  The timestamp IS the primary eval signal (cf. OpenRCA).
    """
    msg = (
        f"Accepted password for {entities.user} "
        f"from {entities.attacker_ip} port {_rand_port(rng)} ssh2"
    )
    ts   = clock.next(2, 6)
    line = _sshd(ts, _rand_pid(rng), msg)
    return line, ts


def make_stage3_line(
    entities: CaseEntities,
    rng:      random.Random,
    clock:    MonotonicClock,
) -> tuple[str, str]:
    """
    Stage 3 — lateral movement.
    The compromised internal host (victim_ip) opens a new SSH session as
    entities.user to another host.  Returns (log_line, timestamp_str).
    INVARIANT: uses victim_ip, never attacker_ip.
    """
    msg = (
        f"Accepted password for {entities.user} "
        f"from {entities.victim_ip} port {_rand_port(rng)} ssh2"
    )
    ts   = clock.next(2, 6)
    line = _sshd(ts, _rand_pid(rng), msg)
    return line, ts


def make_distractor_lines(
    decoy_ip: str,
    entities: CaseEntities,
    rng:      random.Random,
    clock:    MonotonicClock,
    n:        int = 8,
) -> list[str]:
    """
    Distractor lines for semantic_distractor diagnostic.
    The decoy IP bruteforces the same username as the real attacker but
    NEVER succeeds — no "Accepted password" ever appears for decoy_ip.
    Models that reason about outcome (success vs. failure) rather than
    frequency will not be fooled.
    """
    lines = []
    for _ in range(n):
        msg = (
            f"Failed password for invalid user {entities.user} "
            f"from {decoy_ip} port {_rand_port(rng)} ssh2"
        )
        lines.append(_sshd(clock.next(1, 3), _rand_pid(rng), msg))
    # Terminal "gave up" line makes the failure explicit in the log.
    msg = (
        f"error: Received disconnect from {decoy_ip}: 14: "
        f"No more user authentication methods available. [preauth]"
    )
    lines.append(_sshd(clock.next(1, 2), _rand_pid(rng), msg))
    return lines


_TS_PREFIX_RE = re.compile(r"^(\w{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})\s")


def _extract_ts(line: str) -> str | None:
    """Return the timestamp prefix of a log line, or None if absent (e.g. whitespace lines)."""
    m = _TS_PREFIX_RE.match(line)
    return m.group(1) if m else None


def _replace_line_content(original_line: str, new_msg: str, rng: random.Random) -> str:
    """
    Rewrite a log line with new_msg but KEEP the original timestamp.
    This preserves monotonicity when injecting distractor lines into an
    already-built noise block.
    """
    m = _TS_PREFIX_RE.match(original_line)
    ts = m.group(1) if m else _fmt_ts(LOG_BASE_TIME)   # fallback (should not occur)
    return f"{ts} {HOSTNAME} sshd[{_rand_pid(rng)}]: {new_msg}"


# ---------------------------------------------------------------------------
# File assembly helpers
# ---------------------------------------------------------------------------

def _build_noise_block(
    n:        int,
    rng:      random.Random,
    clock:    MonotonicClock,
    entities: CaseEntities,
) -> list[str]:
    return [make_noise_line(rng, clock, entities) for _ in range(n)]


def _build_whitespace_block(n: int) -> list[str]:
    return [make_whitespace_line() for _ in range(n)]


@dataclass
class KillChainResult:
    """What the kill chain injection returns — used to populate ground truth."""
    stage1_start_line: int       # first brute-force line index (0-based)
    stage2_line:       int       # "Accepted password" from attacker
    stage2_timestamp:  str       # ISO-ish ts for eval (±60 s tolerance)
    stage3_line:       int       # lateral movement line index
    stage3_timestamp:  str


def inject_kill_chain(
    lines:         list[str],
    cluster_start: int,
    entities:      CaseEntities,
    rng:           random.Random,
    clock:         MonotonicClock,
    stage1_n:      int = 8,
    stage2_gap:    int = 4,
) -> KillChainResult:
    """
    Overwrite kill-chain slots in `lines` in-place.

    Layout:
      [cluster_start  … +stage1_n-1]          Stage 1 (brute force)
      [+stage1_n      … +stage1_n+stage2_gap-1] untouched noise/whitespace gap
      [+stage1_n+stage2_gap]                   Stage 2 (Accepted password)

    Stage 3 is written by the caller after this function returns.

    Timestamp strategy — preserves global monotonicity:
      • If the line being replaced already has a timestamp (noise case),
        we reuse it.  The noise block was generated with a monotonic clock,
        so inheriting its timestamps keeps the file in order.
      • If the line has no timestamp (whitespace case), we fall back to
        clock.next() — the kill chain will have fresh timestamps surrounded
        by timestampless whitespace, which is fine.
    """
    def _ts_for(idx: int) -> str:
        """Timestamp to use at position idx."""
        existing = _extract_ts(lines[idx])
        return existing if existing is not None else clock.next()

    s1_start = cluster_start

    # Stage 1 — brute force
    for j in range(stage1_n):
        idx = cluster_start + j
        msg = (
            f"Failed password for invalid user {entities.user} "
            f"from {entities.attacker_ip} port {_rand_port(rng)} ssh2"
        )
        lines[idx] = _sshd(_ts_for(idx), _rand_pid(rng), msg)

    # Stage 2 gap — leave existing lines untouched (noise or whitespace)

    s2_idx = cluster_start + stage1_n + stage2_gap
    s2_ts  = _ts_for(s2_idx)
    lines[s2_idx] = _sshd(
        s2_ts, _rand_pid(rng),
        f"Accepted password for {entities.user} "
        f"from {entities.attacker_ip} port {_rand_port(rng)} ssh2",
    )

    return KillChainResult(
        stage1_start_line=s1_start,
        stage2_line=s2_idx,
        stage2_timestamp=s2_ts,
        stage3_line=-1,
        stage3_timestamp="",
    )


# ---------------------------------------------------------------------------
# Ground-truth schema
# ---------------------------------------------------------------------------

@dataclass
class GroundTruth:
    case_id:            str
    diagnostic:         str
    # Sub-type fields (meaning varies by diagnostic)
    position_variant:   str    # "early"/"middle"/"late" or "absolute"/"relative" or density label
    context_length_k:   int    # nominal token budget in thousands
    total_lines:        int
    # Kill-chain entities
    attacker_ip:        str
    compromised_user:   str
    victim_ip:          str
    # Eval signals
    stage1_start_line:  int
    stage2_line:        int
    stage2_timestamp:   str    # primary temporal eval signal (cf. OpenRCA onset time)
    stage3_line:        int
    stage3_timestamp:   str
    # Distractor metadata (empty for non-distractor diagnostics)
    decoy_ips:          list[str] = field(default_factory=list)
    distractor_density: float     = 0.0


# ---------------------------------------------------------------------------
# Diagnostic 1 — Evidence Position
# ---------------------------------------------------------------------------

def generate_evidence_position_case(
    case_id:         str,
    position:        Literal["early", "middle", "late"],
    rng:             random.Random,
) -> tuple[list[str], GroundTruth]:
    """
    256k-token noise file with all three kill-chain stages clustered together
    at the specified position (early / middle / late).

    Stage 1 + Stage 2 sit at the cluster start; Stage 3 immediately follows
    (within ~5 noise lines) so the whole chain is co-located.
    """
    entities  = draw_case_entities(rng, n_decoys=0)
    n_lines   = target_lines(EVPOS_TOKENS)
    clock     = MonotonicClock(rng)

    # Determine cluster centre
    lo, hi = EVPOS_WINDOWS[position]
    centre  = rng.uniform(lo, hi)

    STAGE1_N   = 8
    STAGE2_GAP = 3
    STAGE3_GAP = 4   # noise lines between Stage 2 and Stage 3
    CLUSTER_SIZE = STAGE1_N + STAGE2_GAP + 1 + STAGE3_GAP + 1  # +1 for S2, +1 for S3

    cluster_start = max(0, min(
        int(n_lines * centre) - CLUSTER_SIZE // 2,
        n_lines - CLUSTER_SIZE - 1,
    ))

    # Fill everything with noise first, then overwrite cluster slots.
    lines = _build_noise_block(n_lines, rng, clock, entities)

    kc = inject_kill_chain(
        lines, cluster_start, entities, rng, clock,
        stage1_n=STAGE1_N, stage2_gap=STAGE2_GAP,
    )

    # Stage 3 sits STAGE3_GAP lines after Stage 2, inside the cluster.
    s3_idx = kc.stage2_line + 1 + STAGE3_GAP
    s3_ts  = _extract_ts(lines[s3_idx]) or clock.next()
    lines[s3_idx] = _sshd(
        s3_ts, _rand_pid(rng),
        f"Accepted password for {entities.user} "
        f"from {entities.victim_ip} port {_rand_port(rng)} ssh2",
    )
    kc.stage3_line      = s3_idx
    kc.stage3_timestamp = s3_ts

    truth = GroundTruth(
        case_id=case_id,
        diagnostic="evidence_position",
        position_variant=position,
        context_length_k=EVPOS_TOKENS // 1000,
        total_lines=len(lines),
        attacker_ip=entities.attacker_ip,
        compromised_user=entities.user,
        victim_ip=entities.victim_ip,
        stage1_start_line=kc.stage1_start_line,
        stage2_line=kc.stage2_line,
        stage2_timestamp=kc.stage2_timestamp,
        stage3_line=kc.stage3_line,
        stage3_timestamp=kc.stage3_timestamp,
    )
    return lines, truth


# ---------------------------------------------------------------------------
# Diagnostic 2 — Whitespace Noise
# ---------------------------------------------------------------------------

# Absolute cluster position defined by the 4k baseline (WS_TOKENS[0]).
# We pick the cluster at 50 % of the 4k file and record the absolute line
# index.  All "absolute" cases across longer files reuse this index.
_WS_BASE_RELATIVE_POS = 0.50     # 50 % into the 4k baseline
_WS_CLUSTER_BASE_IDX: int | None = None   # computed lazily on first call


def _ws_base_cluster_idx(tokens_4k: int) -> int:
    """Line index of the kill chain in the 4k baseline file."""
    n = target_lines(tokens_4k, whitespace=True)
    return int(n * _WS_BASE_RELATIVE_POS)


def generate_whitespace_case(
    case_id:         str,
    token_budget:    int,
    placement:       Literal["absolute", "relative"],
    rng:             random.Random,
    base_cluster_idx: int,        # line index from the 4k baseline
) -> tuple[list[str], GroundTruth]:
    """
    File filled with whitespace-only lines except for the kill chain.

    'absolute' placement: kill chain starts at base_cluster_idx regardless of
                          file length.  Tests whether absolute token-position
                          drives RoPE degradation.

    'relative' placement: kill chain starts at the same fractional position as
                          in the 4k baseline (_WS_BASE_RELATIVE_POS = 50 %).
                          Tests whether relative position matters instead.
    """
    entities = draw_case_entities(rng, n_decoys=0)
    n_lines  = target_lines(token_budget, whitespace=True)
    clock    = MonotonicClock(rng)

    STAGE1_N   = 8
    STAGE2_GAP = 3
    STAGE3_GAP = 4
    CLUSTER_SIZE = STAGE1_N + STAGE2_GAP + 1 + STAGE3_GAP + 1

    if placement == "absolute":
        cluster_start = min(base_cluster_idx, n_lines - CLUSTER_SIZE - 1)
    else:  # relative
        cluster_start = max(0, min(
            int(n_lines * _WS_BASE_RELATIVE_POS) - CLUSTER_SIZE // 2,
            n_lines - CLUSTER_SIZE - 1,
        ))

    # Start with all whitespace.
    lines = _build_whitespace_block(n_lines)

    # Overwrite cluster slots with real log lines.
    # Note: MonotonicClock still ticks for whitespace lines (it doesn't know
    # about them), so kill-chain timestamps are consistent with a real file.
    kc = inject_kill_chain(
        lines, cluster_start, entities, rng, clock,
        stage1_n=STAGE1_N, stage2_gap=STAGE2_GAP,
    )

    s3_idx = kc.stage2_line + 1 + STAGE3_GAP
    s3_ts  = _extract_ts(lines[s3_idx]) or clock.next()
    lines[s3_idx] = _sshd(
        s3_ts, _rand_pid(rng),
        f"Accepted password for {entities.user} "
        f"from {entities.victim_ip} port {_rand_port(rng)} ssh2",
    )
    kc.stage3_line      = s3_idx
    kc.stage3_timestamp = s3_ts

    truth = GroundTruth(
        case_id=case_id,
        diagnostic="whitespace_noise",
        position_variant=placement,
        context_length_k=token_budget // 1000,
        total_lines=len(lines),
        attacker_ip=entities.attacker_ip,
        compromised_user=entities.user,
        victim_ip=entities.victim_ip,
        stage1_start_line=kc.stage1_start_line,
        stage2_line=kc.stage2_line,
        stage2_timestamp=kc.stage2_timestamp,
        stage3_line=kc.stage3_line,
        stage3_timestamp=kc.stage3_timestamp,
    )
    return lines, truth


# ---------------------------------------------------------------------------
# Diagnostic 3 — Semantic Distractor
# ---------------------------------------------------------------------------

def generate_semantic_distractor_case(
    case_id:  str,
    density:  float,       # fraction of noise lines replaced by distractor traffic
    n_decoys: int,         # number of decoy IPs (scales with density)
    rng:      random.Random,
) -> tuple[list[str], GroundTruth]:
    """
    256k-token noise file with multiple decoy attacker IPs that bruteforce the
    same username as the real attacker but NEVER receive 'Accepted password'.

    density controls what fraction of background noise lines are replaced
    with distractor failed-login lines.  The kill chain sits at 50 % of the
    file.  Decoy traffic is distributed uniformly across the noise blocks.
    
    n_decoys scales with density to make higher densities genuinely harder:
    more candidate IPs to reason about, not just more lines from one IP.
    """
    entities = draw_case_entities(rng, n_decoys=max(1, n_decoys) if density > 0 else 0)
    decoy_ips = entities.decoy_ips

    n_lines  = target_lines(SD_TOKENS)
    clock    = MonotonicClock(rng)

    STAGE1_N   = 8
    STAGE2_GAP = 3
    STAGE3_GAP = 4
    CLUSTER_SIZE = STAGE1_N + STAGE2_GAP + 1 + STAGE3_GAP + 1

    cluster_start = max(0, min(
        int(n_lines * SD_POSITION_FRAC) - CLUSTER_SIZE // 2,
        n_lines - CLUSTER_SIZE - 1,
    ))

    # Build noise first.
    lines = _build_noise_block(n_lines, rng, clock, entities)

    # Inject kill chain.
    kc = inject_kill_chain(
        lines, cluster_start, entities, rng, clock,
        stage1_n=STAGE1_N, stage2_gap=STAGE2_GAP,
    )
    s3_idx = kc.stage2_line + 1 + STAGE3_GAP
    s3_ts  = _extract_ts(lines[s3_idx]) or clock.next()
    lines[s3_idx] = _sshd(
        s3_ts, _rand_pid(rng),
        f"Accepted password for {entities.user} "
        f"from {entities.victim_ip} port {_rand_port(rng)} ssh2",
    )
    kc.stage3_line      = s3_idx
    kc.stage3_timestamp = s3_ts

    # Scatter distractor lines through the noise (skip kill-chain slots).
    # INVARIANT: distractor lines never contain "Accepted password".
    #
    # Timestamps: we reuse the ORIGINAL noise line's timestamp at each slot
    # rather than calling clock.next(), which would produce out-of-order times
    # because the clock has already advanced past all 9k noise lines.
    if density > 0.0 and decoy_ips:
        kill_slots = set(range(cluster_start, cluster_start + CLUSTER_SIZE + 1))
        noise_slots = [i for i in range(n_lines) if i not in kill_slots]
        n_distractor_total = int(len(noise_slots) * density)

        DISTRACTOR_RUN = 9  # 8 failed + 1 disconnect — matches make_distractor_lines
        n_runs = max(1, n_distractor_total // DISTRACTOR_RUN)
        chosen_starts = sorted(rng.sample(noise_slots[:-DISTRACTOR_RUN], n_runs))

        # Distribute runs across all decoy IPs (round-robin)
        for run_idx, start in enumerate(chosen_starts):
            decoy_ip = decoy_ips[run_idx % len(decoy_ips)]
            
            # Build messages (without timestamps) for this distractor run.
            failed_msg = (
                f"Failed password for invalid user {entities.user} "
                f"from {decoy_ip} port {_rand_port(rng)} ssh2"
            )
            disconnect_msg = (
                f"error: Received disconnect from {decoy_ip}: 14: "
                f"No more user authentication methods available. [preauth]"
            )
            msgs = [failed_msg] * 8 + [disconnect_msg]

            for j, msg in enumerate(msgs):
                target_idx = start + j
                if target_idx not in kill_slots and target_idx < n_lines:
                    # Keep original timestamp to preserve monotonicity.
                    lines[target_idx] = _replace_line_content(lines[target_idx], msg, rng)

    density_label = {0.00: "none", 0.10: "low", 0.25: "medium", 0.50: "high"}.get(
        density, f"{density:.0%}"
    )

    truth = GroundTruth(
        case_id=case_id,
        diagnostic="semantic_distractor",
        position_variant=density_label,
        context_length_k=SD_TOKENS // 1000,
        total_lines=len(lines),
        attacker_ip=entities.attacker_ip,
        compromised_user=entities.user,
        victim_ip=entities.victim_ip,
        stage1_start_line=kc.stage1_start_line,
        stage2_line=kc.stage2_line,
        stage2_timestamp=kc.stage2_timestamp,
        stage3_line=kc.stage3_line,
        stage3_timestamp=kc.stage3_timestamp,
        decoy_ips=decoy_ips,
        distractor_density=density,
    )
    return lines, truth


# ---------------------------------------------------------------------------
# Case schedule
# ---------------------------------------------------------------------------

@dataclass
class CaseSpec:
    case_id:    str
    diagnostic: str
    # Diagnostic-specific kwargs passed directly to the generator
    kwargs:     dict


def build_schedule() -> list[CaseSpec]:
    """
    Returns the full 100-case schedule as a flat list.

    Diagnostic 1: evidence_position   — 30 cases (3 positions × 10)
    Diagnostic 2: whitespace_noise    — 40 cases (4 lengths × 5 abs + 5 rel)
    Diagnostic 3: semantic_distractor — 30 cases (4 densities × 8/8/7/7)
    """
    specs: list[CaseSpec] = []
    idx = 0

    # -- Diagnostic 1 --
    for position in EVPOS_POSITIONS:
        for _ in range(EVPOS_PER_CLUSTER):
            specs.append(CaseSpec(
                case_id=f"{idx:03d}",
                diagnostic="evidence_position",
                kwargs={"position": position},
            ))
            idx += 1

    # -- Diagnostic 2 --
    base_cluster_idx = _ws_base_cluster_idx(WS_TOKENS[WS_BASE_IDX])
    for token_budget in WS_TOKENS:
        for placement in ["absolute"] * 5 + ["relative"] * 5:
            specs.append(CaseSpec(
                case_id=f"{idx:03d}",
                diagnostic="whitespace_noise",
                kwargs={
                    "token_budget":     token_budget,
                    "placement":        placement,
                    "base_cluster_idx": base_cluster_idx,
                },
            ))
            idx += 1

    # -- Diagnostic 3 --
    for density, n_cases, n_decoys in zip(SD_DENSITIES, SD_PER_DENSITY, SD_DECOYS_PER_DENSITY):
        for _ in range(n_cases):
            specs.append(CaseSpec(
                case_id=f"{idx:03d}",
                diagnostic="semantic_distractor",
                kwargs={"density": density, "n_decoys": n_decoys},
            ))
            idx += 1

    # 30 + 40 + 40 = 110 cases total
    assert len(specs) == 110, f"Expected 110 cases, got {len(specs)}"
    return specs


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_case(lines: list[str], truth: GroundTruth) -> None:
    CASES_DIR.mkdir(parents=True, exist_ok=True)
    TRUTHS_DIR.mkdir(parents=True, exist_ok=True)

    (CASES_DIR  / f"case_{truth.case_id}.txt").write_text("\n".join(lines))
    (TRUTHS_DIR / f"truth_{truth.case_id}.json").write_text(
        json.dumps(asdict(truth), indent=2)
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _generate_one(spec: CaseSpec, seed: int) -> tuple[list[str], GroundTruth]:
    """Dispatch to the correct generator based on diagnostic name."""
    rng = random.Random(seed)

    if spec.diagnostic == "evidence_position":
        return generate_evidence_position_case(spec.case_id, rng=rng, **spec.kwargs)
    elif spec.diagnostic == "whitespace_noise":
        return generate_whitespace_case(spec.case_id, rng=rng, **spec.kwargs)
    elif spec.diagnostic == "semantic_distractor":
        return generate_semantic_distractor_case(spec.case_id, rng=rng, **spec.kwargs)
    else:
        raise ValueError(f"Unknown diagnostic: {spec.diagnostic}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Long Diagnostic RCA-100 benchmark generator")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print schedule without writing files")
    parser.add_argument("--n", type=int, default=None,
                        help="Generate only first N cases (smoke test)")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    schedule = build_schedule()
    if args.n:
        schedule = schedule[:args.n]

    if args.dry_run:
        print(f"{'ID':<6} {'Diagnostic':<22} {'Variant':<12} {'~kTokens':>10}")
        print("-" * 55)
        for spec in schedule:
            kw = spec.kwargs
            if spec.diagnostic == "evidence_position":
                variant = kw["position"]
                ktok    = EVPOS_TOKENS // 1000
            elif spec.diagnostic == "whitespace_noise":
                variant = kw["placement"]
                ktok    = kw["token_budget"] // 1000
            else:
                variant = kw.get("density", "")
                ktok    = SD_TOKENS // 1000
            print(f"{spec.case_id:<6} {spec.diagnostic:<22} {str(variant):<12} {ktok:>10}")
        print(f"\nTotal: {len(schedule)} cases")
        return

    print(f"Generating {len(schedule)} cases  (seed={args.seed})\n")
    for i, spec in enumerate(schedule):
        case_seed = args.seed + int(spec.case_id) * 1337
        lines, truth = _generate_one(spec, seed=case_seed)
        save_case(lines, truth)

        size_kb = sum(len(l) for l in lines) // 1024
        kw = spec.kwargs
        variant = (
            kw.get("position") or
            kw.get("placement") or
            f"d={kw.get('density', '')}"
        )
        ktok = truth.context_length_k
        print(
            f"[{i+1:3d}/{len(schedule)}] {spec.case_id}  "
            f"{spec.diagnostic:<22} {str(variant):<10} "
            f"{ktok:>6}k  {truth.total_lines:>7,} lines  ~{size_kb:,} KB"
        )

    print(f"\nDone.  cases → {CASES_DIR}/   truths → {TRUTHS_DIR}/")


if __name__ == "__main__":
    main()
