#!/usr/bin/env python3
"""
Run Gemini 2.0 Flash and 2.5 Flash on the new semantic distractor cases (070-109).
"""

import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

sys.path.insert(0, str(Path(__file__).parent))

from eval_harness import load_cases, run_flat, score_prediction, CASES_DIR


def run_model(model: str, output_dir: Path, client: OpenAI, case_range: range):
    """Run flat baseline on specified cases for a single model."""
    cases = load_cases()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Filter to specified case range
    target_cases = [(cid, truth) for cid, truth in cases if int(cid) in case_range]
    
    # Check for already completed cases
    done = set()
    for f in output_dir.glob("result_*.json"):
        cid = f.stem.replace("result_", "")
        done.add(cid)
    
    remaining = [(cid, truth) for cid, truth in target_cases if cid not in done]
    model_short = model.split("/")[-1]
    
    print(f"\n{'='*60}", flush=True)
    print(f"Model: {model_short}", flush=True)
    print(f"Output: {output_dir}", flush=True)
    print(f"Target: {len(target_cases)}, Done: {len(done)}, Remaining: {len(remaining)}", flush=True)
    print(f"{'='*60}\n", flush=True)
    
    if not remaining:
        print("All cases already complete!", flush=True)
        return
    
    for i, (cid, truth) in enumerate(remaining, 1):
        log_path = CASES_DIR / f"case_{cid}.txt"
        log_text = log_path.read_text()
        
        try:
            t0 = time.time()
            pred, usage = run_flat(log_text, model, client)
            scores = score_prediction(pred, truth)
            elapsed = time.time() - t0
            
            result = {
                "case_id": cid,
                "mode": "flat",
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
            
            score = scores.get("primary_score", 0)
            ip_acc = scores.get("attacker_ip", 0)
            diag = truth.get("position_variant", "?")
            print(f"[{model_short}] [{i:3}/{len(remaining)}] {cid}  {diag:8}  ip={ip_acc:.0f}  primary={score:.2f}  t={elapsed:.1f}s", flush=True)
            
        except Exception as e:
            print(f"[{model_short}] [{i:3}/{len(remaining)}] {cid}  ERROR: {e}", flush=True)
    
    # Summary
    results = []
    for f in output_dir.glob("result_*.json"):
        r = json.loads(f.read_text())
        if r.get("diagnostic") == "semantic_distractor":
            results.append(r)
    
    if results:
        avg = sum(r["scores"].get("primary_score", 0) for r in results) / len(results)
        ip_avg = sum(r["scores"].get("attacker_ip", 0) for r in results) / len(results)
        print(f"\n{model_short} semantic_distractor: {len(results)} cases, ip_acc={ip_avg:.1%}, primary={avg:.1%}", flush=True)


def main():
    import threading
    
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: OPENROUTER_API_KEY not set")
        sys.exit(1)
    
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )
    
    # Semantic distractor cases: 070-109
    case_range = range(70, 110)
    
    models = [
        ("google/gemini-2.0-flash-001", Path("baselines/gemini_2.0_flash")),
        ("google/gemini-2.5-flash", Path("baselines/gemini_2.5_flash")),
    ]
    
    # Run both models in parallel threads
    threads = []
    for model, output_dir in models:
        t = threading.Thread(target=run_model, args=(model, output_dir, client, case_range))
        t.start()
        threads.append(t)
    
    for t in threads:
        t.join()
    
    print("\n" + "="*60)
    print("Semantic distractor evaluation complete!")
    print("="*60)


if __name__ == "__main__":
    main()
