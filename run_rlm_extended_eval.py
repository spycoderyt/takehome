#!/usr/bin/env python3
"""
Run extended RLM evaluation with custom tools on Long Diagnostic RCA-110.
"""

import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).parent))

from rlm_extended import run_rlm_extended, score_prediction

CASES_DIR = Path("data/cases")
TRUTHS_DIR = Path("data/truths")
MODEL = "google/gemini-2.5-flash"
OUTPUT_DIR = Path("baselines/rlm_extended_gemini_2.5_flash")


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


def main():
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: OPENROUTER_API_KEY not set")
        sys.exit(1)
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cases = load_cases()
    
    # Check for already completed cases
    done = set()
    for f in OUTPUT_DIR.glob("result_*.json"):
        cid = f.stem.replace("result_", "")
        done.add(cid)
    
    remaining = [(cid, truth) for cid, truth in cases if cid not in done]
    
    print(f"Model: {MODEL}")
    print(f"Mode: RLM Extended (custom tools)")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Total: {len(cases)}, Done: {len(done)}, Remaining: {len(remaining)}")
    print()
    
    if not remaining:
        print("All cases already complete!")
        return
    
    for i, (cid, truth) in enumerate(remaining, 1):
        log_path = CASES_DIR / f"case_{cid}.txt"
        
        try:
            t0 = time.time()
            pred, usage = run_rlm_extended(log_path, MODEL, api_key)
            scores = score_prediction(pred, truth)
            elapsed = time.time() - t0
            
            result = {
                "case_id": cid,
                "mode": "rlm_extended",
                "model": MODEL,
                "diagnostic": truth.get("diagnostic"),
                "context_length_k": truth.get("context_length_k"),
                "position_variant": truth.get("position_variant"),
                "prediction": pred,
                "scores": scores,
                "usage": usage,
            }
            
            out_path = OUTPUT_DIR / f"result_{cid}.json"
            out_path.write_text(json.dumps(result, indent=2) + "\n")
            
            score = scores.get("primary_score", 0)
            tokens = usage.get("total_input_tokens", 0)
            diag = truth.get("diagnostic", "?")[:12]
            print(f"[{i:3}/{len(remaining)}] {cid}  {diag:12}  primary={score:.2f}  tokens={tokens}  t={elapsed:.1f}s", flush=True)
            
        except Exception as e:
            print(f"[{i:3}/{len(remaining)}] {cid}  ERROR: {e}", flush=True)
    
    # Summary
    results = []
    for f in OUTPUT_DIR.glob("result_*.json"):
        results.append(json.loads(f.read_text()))
    
    if results:
        avg_score = sum(r["scores"].get("primary_score", 0) for r in results) / len(results)
        avg_tokens = sum(r["usage"].get("total_input_tokens", 0) for r in results) / len(results)
        print(f"\n{MODEL} (extended): {len(results)} cases, avg_primary={avg_score:.1%}, avg_tokens={avg_tokens:.0f}")


if __name__ == "__main__":
    main()
