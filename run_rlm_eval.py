#!/usr/bin/env python3
"""
Run RLM evaluation on all 100 cases for both Gemini models.
Uses the original RLM approach (no custom tools, Python file I/O).
Parallelizes cases within each model for speed.
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).parent))

from eval_harness import load_cases, run_rlm, score_prediction, CASES_DIR


def run_single_case(cid: str, truth: dict, model: str, api_key: str, output_dir: Path):
    """Run RLM on a single case."""
    log_path = CASES_DIR / f"case_{cid}.txt"
    
    try:
        t0 = time.time()
        pred, usage = run_rlm(log_path, model, api_key)
        scores = score_prediction(pred, truth)
        elapsed = time.time() - t0
        
        result = {
            "case_id": cid,
            "mode": "rlm",
            "model": model,
            "diagnostic": truth.get("diagnostic"),
            "context_length_k": truth.get("context_length_k"),
            "position_variant": truth.get("position_variant"),
            "prediction": pred,
            "scores": scores,
            "usage": usage,
        }
        
        out_path = output_dir / f"result_{cid}.json"
        out_path.write_text(json.dumps(result, indent=2) + "\n")
        
        return cid, scores.get("primary_score", 0), elapsed, None
    except Exception as e:
        return cid, 0, 0, str(e)


def run_model(model: str, output_dir: Path, api_key: str):
    """Run RLM on all cases for a single model sequentially."""
    cases = load_cases()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Check for already completed cases
    done = set()
    for f in output_dir.glob("result_*.json"):
        cid = f.stem.replace("result_", "")
        done.add(cid)
    
    remaining = [(cid, truth) for cid, truth in cases if cid not in done]
    model_short = model.split("/")[-1]
    print(f"\n{'='*60}", flush=True)
    print(f"Model: {model_short}", flush=True)
    print(f"Output: {output_dir}", flush=True)
    print(f"Total: {len(cases)}, Done: {len(done)}, Remaining: {len(remaining)}", flush=True)
    print(f"{'='*60}\n", flush=True)
    
    if not remaining:
        print("All cases already complete!", flush=True)
        return
    
    for i, (cid, truth) in enumerate(remaining, 1):
        cid, score, elapsed, error = run_single_case(cid, truth, model, api_key, output_dir)
        if error:
            print(f"[{model_short}] [{i:3}/{len(remaining)}] {cid}  ERROR: {error}", flush=True)
        else:
            print(f"[{model_short}] [{i:3}/{len(remaining)}] {cid}  primary={score:.2f}  t={elapsed:.1f}s", flush=True)
    
    # Summary
    results = []
    for f in output_dir.glob("result_*.json"):
        results.append(json.loads(f.read_text()))
    
    if results:
        avg = sum(r["scores"].get("primary_score", 0) for r in results) / len(results)
        print(f"\n{model_short}: {len(results)} cases, avg={avg:.1%}", flush=True)


def main():
    import threading
    
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: OPENROUTER_API_KEY not set")
        sys.exit(1)
    
    models = [
        ("google/gemini-2.0-flash-001", Path("baselines/rlm_gemini_2.0_flash")),
        ("google/gemini-2.5-flash", Path("baselines/rlm_gemini_2.5_flash")),
    ]
    
    # Run both models in parallel threads
    threads = []
    for model, output_dir in models:
        t = threading.Thread(target=run_model, args=(model, output_dir, api_key))
        t.start()
        threads.append(t)
    
    for t in threads:
        t.join()
    
    print("\n" + "="*60)
    print("RLM evaluation complete!")
    print("="*60)


if __name__ == "__main__":
    main()
