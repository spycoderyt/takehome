#!/usr/bin/env python3
"""
Run ai21/jamba-mini-1.7 baseline evaluation on Long Diagnostic RCA-100.
"""

import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).parent))

from eval_harness import load_cases, run_flat, score_prediction, CASES_DIR

MODEL = "ai21/jamba-mini-1.7"
OUTPUT_DIR = Path("baselines/jamba_mini_1.7")


def run_single_case(cid: str, truth: dict, api_key: str) -> dict:
    """Run flat baseline on a single case."""
    log_path = CASES_DIR / f"case_{cid}.txt"
    
    t0 = time.time()
    pred, usage = run_flat(log_path, MODEL, api_key)
    scores = score_prediction(pred, truth)
    elapsed = time.time() - t0
    
    result = {
        "case_id": cid,
        "mode": "flat",
        "model": MODEL,
        "diagnostic": truth.get("diagnostic"),
        "context_length_k": truth.get("context_length_k"),
        "position_variant": truth.get("position_variant"),
        "prediction": pred,
        "scores": scores,
        "usage": usage,
    }
    
    return result, elapsed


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
    print(f"Output: {OUTPUT_DIR}")
    print(f"Total: {len(cases)}, Done: {len(done)}, Remaining: {len(remaining)}")
    print()
    
    if not remaining:
        print("All cases already complete!")
        return
    
    for i, (cid, truth) in enumerate(remaining, 1):
        try:
            result, elapsed = run_single_case(cid, truth, api_key)
            
            out_path = OUTPUT_DIR / f"result_{cid}.json"
            out_path.write_text(json.dumps(result, indent=2) + "\n")
            
            score = result["scores"].get("primary_score", 0)
            diag = truth.get("diagnostic", "?")[:12]
            print(f"[{i:3}/{len(remaining)}] {cid}  {diag:12}  primary={score:.2f}  t={elapsed:.1f}s", flush=True)
            
        except Exception as e:
            print(f"[{i:3}/{len(remaining)}] {cid}  ERROR: {e}", flush=True)
    
    # Summary
    results = []
    for f in OUTPUT_DIR.glob("result_*.json"):
        results.append(json.loads(f.read_text()))
    
    if results:
        avg = sum(r["scores"].get("primary_score", 0) for r in results) / len(results)
        print(f"\n{MODEL}: {len(results)} cases, avg={avg:.1%}")


if __name__ == "__main__":
    main()
