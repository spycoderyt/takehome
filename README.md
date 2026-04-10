# Long Diagnostic RCA Benchmark

A systematic evaluation framework for testing Large Language Models (LLMs) on **long-context security log analysis**. This project compares three approaches to analyzing large SSH authentication logs:

1. **Flat LLM baselines** - Single-shot prompting with the full log in context
2. **Agentic RLM (Recursive Language Model)** - Model writes code to search the log file
3. **RLM with Custom Tools** - Pre-built structured query tools for log analysis

## The Problem

Security analysts need to identify multi-stage attack kill chains hidden within massive log files. A typical scenario: finding a 3-stage SSH attack (brute force → initial access → lateral movement) among millions of legitimate authentication events. Traditional approaches either:
- Require humans to manually sift through logs (slow, error-prone)
- Use rigid rule-based systems (miss novel attack patterns)

LLMs promise to automate this, but their performance degrades with long contexts. This benchmark tests where and how different LLM approaches fail.

## The Benchmark

**Long Diagnostic RCA** (Root Cause Analysis) consists of **110 test cases** with three diagnostic categories designed to isolate specific failure modes:

### Diagnostic Categories

| Category | Cases | What It Tests |
|----------|-------|---------------|
| **Evidence Position** | 30 | "Lost in the middle" - attack placed at early/middle/late positions in 256k token logs |
| **Whitespace Noise** | 40 | Signal extraction - attack is only real content among 4k/16k/32k/64k tokens of whitespace |
| **Semantic Distractor** | 40 | Distractor rejection - 0%/10%/25%/50% density of fake failed logins mixed with real attack |

Each case contains:
- A synthetic SSH authentication log (`case_XXX.txt`)
- Ground truth answer (`truth_XXX.json`) with attacker IP, compromised user, timestamps

## Key Research Questions

1. **Do LLMs suffer from "lost in the middle"** when evidence appears mid-document?
2. **Can LLMs extract weak signals** when most of the context is noise?
3. **Do LLMs correctly reject distractors** that look similar to real attacks?
4. **Are agentic approaches (RLM) more efficient** than flat prompting?
5. **Do custom tools help** the agent, or is code-writing sufficient?

## Approaches Compared

### 1. Flat Baselines (Single-Shot)
Models: Gemini 2.0 Flash, Gemini 2.5 Flash, Qwen3 Coder Flash, Grok 4.1 Fast
- Send full log + system prompt in one request
- Simple, predictable, but expensive for large logs
- Baseline for comparison

### 2. RLM Baseline (Agent with Code)
Models: Gemini 2.0 Flash, Gemini 2.5 Flash
- Model writes Python code to search the log file
- Executes code in sandbox, iterates based on results
- High variance: sometimes efficient, sometimes gets stuck writing/debugging parsers

### 3. RLM + Custom Tools (Agent with Tools)
Model: Gemini 2.5 Flash
- Pre-built tools: `find_brute_force_candidates()`, `find_lateral_movement()`, etc.
- Model calls tools instead of writing parsing code
- **10x more token-efficient** than baseline RLM
- More consistent performance

## Quick Results Summary

| Approach | Avg Accuracy | Avg Input Tokens | Key Finding |
|----------|--------------|------------------|-------------|
| Flat (Gemini 2.5) | High | ~250k | Reliable but expensive |
| Flat (Qwen3) | High | ~250k | Competitive with Gemini |
| RLM Baseline | Medium | High variance (10k-400k) | Unreliable - may iterate many times |
| **RLM + Tools** | **High** | **~20k** | **Best of both worlds** |

**Bottom line**: Custom tools dramatically improve agentic efficiency without sacrificing accuracy. The model doesn't need to reinvent log parsing.

## Main Python Files

### Core Benchmark Files

#### `forge.py`
The benchmark generator. Creates all 110 test cases with controlled randomization.
- Generates synthetic SSH authentication logs
- Embeds 3-stage attack kill chains at specified positions
- Creates truth files with ground truth answers
- Supports `--dry-run` for testing without writing files

**Usage:**
```bash
python forge.py              # Generate all 110 cases
python forge.py --dry-run    # Preview without writing
python forge.py --n 10       # Generate only first 10 cases (smoke test)
```

#### `eval_harness.py`
The core evaluation engine. Provides shared functions for running models and scoring results.
- `run_flat()` - Run flat LLM baselines (single-shot with full log)
- `run_rlm()` - Run Recursive Language Model with sandbox file I/O
- `score_prediction()` - Score predictions against ground truth
- `load_cases()` - Load all cases with their truth files

This is the main import for baseline evaluation scripts.

#### `test_forge.py`
Validity checker for the benchmark. Ensures case integrity.
- Validates each case contains a complete 3-stage kill chain
- Checks answer key formats and IP/user validity
- Verifies log file sizes and attack positions
- Ensures no duplicate case IDs

**Usage:**
```bash
python test_forge.py                    # Print PASS/FAIL per check
python -m pytest test_forge.py -v       # Pytest output
```

### Baseline Evaluation Scripts

#### `run_qwen3_baseline.py`
Runs flat baseline evaluation for **Qwen3 Coder Flash**.
- Single-shot evaluation with 256k context window
- Imports `run_flat` from `eval_harness.py`
- Outputs to `baselines/qwen3_coder_flash/`

#### `run_grok_baseline.py`
Runs flat baseline evaluation for **Grok 4.1 Fast**.
- Single-shot evaluation with large context window
- Uses same `run_flat` from `eval_harness.py`
- Outputs to `baselines/grok_4_fast/`

#### `run_jamba_baseline.py`
Runs flat baseline evaluation for **AI21 Jamba Mini 1.7**.
- For testing hybrid attention models
- Outputs to `baselines/jamba_mini/` (if run)

#### `run_sd_baselines.py`
**Context:** This was originally created to run the Semantic Distractor cases (070-109) specifically for Gemini 2.0 Flash and 2.5 Flash after the initial EP and WN cases were complete. It allows running specific case ranges for targeted evaluation.

- Runs flat baselines on specific case ranges
- Supports selective re-evaluation of specific diagnostics
- Useful when adding new case batches to existing results

### RLM Evaluation Scripts

#### `run_rlm_eval.py`
Runs baseline **RLM** (Recursive Language Model) evaluation without custom tools.
- Uses Python sandbox file I/O for log analysis
- Model writes and executes code to search logs
- Can be slow/high variance (model may iterate many times writing parsing code)
- Supports parallel execution for speed

**Models tested:**
- `google/gemini-2.0-flash-001`
- `google/gemini-2.5-flash`

#### `rlm_extended.py`
The extended RLM implementation with **custom tools**.
- Provides pre-built tools: `find_brute_force_candidates()`, `find_successful_logins()`, etc.
- Model can still use Python but has structured query access
- Much more token-efficient than baseline RLM (10x fewer tokens)
- Higher consistency and accuracy

Key difference from baseline RLM: Tools eliminate the need for the model to write parsing code from scratch.

#### `rlm_tools.py`
Tool definitions used by `rlm_extended.py`.
- `parse_log()` - Parse SSH log into structured `LoginEvent` objects
- `find_brute_force_candidates()` - Find IPs with many failed attempts
- `find_successful_logins()` - Find accepted password events
- `find_lateral_movement()` - Find internal IP logins after external access
- `find_attacker_chain()` - Full chain detection in one call

These tools return structured data instead of requiring the model to write regex/parsing code.

#### `run_rlm_extended_eval.py`
Runs the **RLM+Tools** evaluation for Gemini 2.5 Flash.
- Uses `run_rlm_extended()` from `rlm_extended.py`
- Outputs to `baselines/rlm_extended_gemini_2.5_flash/`
- Most efficient RLM approach tested

### Analysis

#### `analysis/plot_results.py`
Generates all benchmark figures.

**Figures produced:**
1. **fig1_primary_score.png** - Accuracy heatmap (old style, all diagnostics)
2. **fig2_wall_clock.png** - Wall clock time (absolute values)
3. **fig3_input_tokens.png** - Input tokens (absolute values)
4. **fig4_total_cost.png** - Total cost in USD (absolute values)
5. **fig5_wall_clock_variance.png** - Wall clock time standard deviation (consistency)
6. **fig6_input_tokens_variance.png** - Input tokens standard deviation (consistency)

**Usage:**
```bash
cd analysis && python plot_results.py
```

## Directory Structure

```
.
├── forge.py                 # Benchmark generator
├── eval_harness.py          # Core evaluation functions
├── test_forge.py            # Benchmark validity checker
│
├── run_qwen3_baseline.py    # Flat baseline: Qwen3
├── run_grok_baseline.py      # Flat baseline: Grok
├── run_jamba_baseline.py     # Flat baseline: Jamba (optional)
├── run_sd_baselines.py       # Targeted range evaluation
│
├── run_rlm_eval.py          # RLM baseline (no tools)
├── rlm_extended.py          # RLM with custom tools
├── rlm_tools.py             # Tool definitions
├── run_rlm_extended_eval.py  # RLM+Tools evaluation
│
├── analysis/
│   └── plot_results.py      # Figure generation
│
├── data/
│   ├── cases/               # Log files (case_000.txt to case_109.txt)
│   └── truths/              # Ground truth (truth_000.json to truth_109.json)
│
└── baselines/               # Evaluation results
    ├── gemini_2.0_flash/
    ├── gemini_2.5_flash/
    ├── qwen3_coder_flash/
    ├── grok_4_fast/
    ├── rlm_gemini_2.0_flash/
    ├── rlm_gemini_2.5_flash/
    └── rlm_extended_gemini_2.5_flash/
```

## Environment Setup

Requires `OPENROUTER_API_KEY` environment variable for API access:

```bash
export OPENROUTER_API_KEY="your_key_here"
```

Install dependencies:
```bash
pip install -r requirements.txt  # If available, or install: openai, python-dotenv, matplotlib, numpy
```

## Running Evaluations

### Generate benchmark (if needed):
```bash
python forge.py
```

### Run flat baselines:
```bash
python run_qwen3_baseline.py
python run_grok_baseline.py
```

### Run RLM evaluations:
```bash
python run_rlm_eval.py              # Baseline RLM
python run_rlm_extended_eval.py     # RLM with tools (more efficient)
```

### Generate figures:
```bash
python analysis/plot_results.py
```

## Key Results Summary

| Model | Approach | Avg Accuracy | Avg Tokens | Avg Cost |
|-------|----------|--------------|------------|----------|
| Gemini 2.5 Flash | Flat | High | ~250k | Low |
| Qwen3 Coder Flash | Flat | High | ~250k | Low |
| Gemini 2.5 Flash RLM | Agent | Medium | High variance | Medium |
| Gemini 2.5 Flash RLM+Tools | Agent | High | ~20k (10x less) | Low |

Key finding: **Custom tools dramatically improve RLM efficiency** by eliminating the need for the model to write parsing code from scratch. The RLM+Tools approach achieves similar accuracy to flat baselines with ~10x fewer tokens and much more consistent performance.

## Notes

- All evaluations are 0-indexed: case IDs range from 000 to 109 (110 total)
- Each case has a corresponding `.txt` log file and `.json` truth file
- Results are saved incrementally - interrupted runs can be resumed
- The `rlm/` directory contains the Recursive Language Model library (external dependency)
