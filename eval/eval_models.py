"""
PromQL Model Evaluation
========================
Compares the fine-tuned model against base models using:
  - Parser validity (promql_parser)
  - LLM-as-judge scoring (Anthropic Opus)
  - Exact match rate

Prerequisites:
  pip install anthropic promql-parser requests
  Set environment variables: ANTHROPIC_API_KEY=sk-...

Models must be available in Ollama:
  ollama pull qwen3:1.7b             # base instruct
  ollama create promql -f Modelfile  # the fine-tuned model

Usage:
  # Basic - compare promql vs qwen3:1.7b base
  python eval_models.py \
      --test  val_dataset_final.jsonl \
      --models promql qwen3:1.7b \
      --n 100

  # Full comparison including a larger reference model
  python eval_models.py \
      --test  val_dataset_final.jsonl \
      --models promql qwen3:1.7b llama3.1:8b \
      --n 100
"""

import argparse
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import anthropic
import promql_parser
import requests

# Config
OLLAMA_URL   = "http://localhost:11434"
JUDGE_MODEL  = "claude-opus-4-6"

SYSTEM_PROMPT = (
    "You are a PromQL expert. Given a monitoring request and context, "
    "return only the PromQL query with no explanation."
)

JUDGE_PROMPT = """\
You are a PromQL expert evaluating a model-generated query.

Description: {description}
Generated Query: {query}

Evaluate:
1. Does the query correctly implement what the description asks?
2. Is it valid, idiomatic PromQL?

Respond ONLY with valid JSON:
{{"score": <1-5>, "reason": "<one sentence>", "correct": <true|false>}}

Score: 5=perfect 4=good 3=acceptable 2=wrong 1=invalid"""


# Helpers
def load_jsonl(path: str) -> list:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def extract_fields(entry: dict) -> tuple:
    raw = entry.get("input", entry.get("description", ""))
    reference = entry.get("output", entry.get("query", ""))
    desc_m = re.search(r"Request:\s*(.+?)(?:\nContext:|$)", raw, re.DOTALL)
    ctx_m  = re.search(r"Context:\s*(.+?)$", raw, re.DOTALL)
    description = desc_m.group(1).strip() if desc_m else raw.strip()
    context     = ctx_m.group(1).strip()  if ctx_m  else ""
    return description, context, reference.strip()


def is_valid_promql(query: str) -> bool:
    if not query or not query.strip():
        return False
    try:
        promql_parser.parse(query.strip())
        return True
    except Exception:
        return False


def normalize_query(q: str) -> str:
    """Normalize for exact match - strip whitespace, lowercase."""
    return re.sub(r'\s+', ' ', q.strip().lower())


def ollama_generate(model: str, prompt: str, timeout: int = 60) -> str | None:
    """Call Ollama API for a completion."""
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt},
                ],
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": 200,
                },
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        content = resp.json()["message"]["content"].strip()
        # Strip any thinking tags Qwen3 might emit
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        # Strip markdown fences if model wrapped the query
        content = re.sub(r"^```(?:promql)?\s*|\s*```$", "", content, flags=re.MULTILINE).strip()
        return content
    except Exception as e:
        print(f"      Ollama error ({model}): {e}")
        return None


def check_ollama_model(model: str) -> bool:
    """Check if model is available in Ollama."""
    try:
        resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        models = [m["name"] for m in resp.json().get("models", [])]
        # Allow partial match (e.g. "qwen3:1.7b" matches "qwen3:1.7b-instruct")
        return any(model in m or m in model for m in models)
    except Exception:
        return False


def judge_output(client, description: str, query: str) -> dict:
    """Score a generated query with Opus."""
    if not query:
        return {"score": 0, "reason": "empty output", "correct": False}
    try:
        full_text = ""
        with client.messages.stream(
            model=JUDGE_MODEL,
            max_tokens=150,
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(
                description=description, query=query
            )}],
        ) as stream:
            for text in stream.text_stream:
                full_text += text
        clean  = re.sub(r"^```(?:json)?\s*|\s*```$", "", full_text.strip(), flags=re.MULTILINE)
        parsed = json.loads(clean.strip())
        return {
            "score":   int(parsed.get("score", 0)),
            "reason":  str(parsed.get("reason", "")),
            "correct": bool(parsed.get("correct", False)),
        }
    except Exception as e:
        return {"score": 0, "reason": f"judge error: {e}", "correct": False}


# Main evaluation
def evaluate_model(model: str, examples: list, client, use_judge: bool) -> dict:
    """Run evaluation for a single model. Returns per-example results."""
    results = []
    total   = len(examples)

    print(f"\n  Evaluating {model} on {total} examples...")

    for i, entry in enumerate(examples):
        desc, context, reference = extract_fields(entry)

        # Build prompt - /no_think suppresses Qwen3 chain-of-thought
        prompt = f"Request: {desc}"
        if context:
            prompt += f"\nContext: {context}"
        prompt += "\n/no_think"

        print(f"    [{i+1:3d}/{total}]", end="", flush=True)

        # Generate
        generated = ollama_generate(model, prompt)
        if generated is None:
            generated = ""

        # Metrics
        parser_valid = is_valid_promql(generated)
        exact_match  = normalize_query(generated) == normalize_query(reference)

        # LLM judge
        judgment = {"score": None, "correct": None, "reason": ""}
        if use_judge and generated:
            judgment = judge_output(client, desc, generated)
            time.sleep(0.1)

        result = {
            "description":   desc,
            "context":       context,
            "reference":     reference,
            "generated":     generated,
            "parser_valid":  parser_valid,
            "exact_match":   exact_match,
            "judge_score":   judgment["score"],
            "judge_correct": judgment["correct"],
            "judge_reason":  judgment["reason"],
            "type":          entry.get("type", ""),
        }
        results.append(result)

        status = "✓" if (parser_valid and (judgment.get("correct") or exact_match)) else "✗"
        score_str = f"★{judgment['score']}" if judgment['score'] else "  "
        print(f" {status} {score_str}  {desc[:50]}{'…' if len(desc)>50 else ''}")

    return results


def print_report(all_results: dict, models: list):
    """Print comparison table."""
    print("\n" + "═" * 70)
    print("EVALUATION REPORT")
    print("═" * 70)

    # Summary table
    print(f"\n{'Model':<30} {'Valid%':>7} {'Exact%':>7} {'Correct%':>9} {'Avg★':>6}")
    print(f"{'-'*30} {'-'*7} {'-'*7} {'-'*9} {'-'*6}")

    for model in models:
        results = all_results[model]
        n       = len(results)
        if n == 0:
            continue

        n_valid   = sum(1 for r in results if r["parser_valid"])
        n_exact   = sum(1 for r in results if r["exact_match"])
        n_correct = sum(1 for r in results if r["judge_correct"])
        scores    = [r["judge_score"] for r in results if r["judge_score"]]
        avg_score = round(sum(scores) / len(scores), 2) if scores else 0

        print(f"  {model:<28} {100*n_valid//n:>6}% {100*n_exact//n:>6}% "
              f"{100*n_correct//n:>8}% {avg_score:>6}")

    # Score distribution per model
    print(f"\n{'Score Distribution':}")
    print(f"{'Model':<30} {'★1':>5} {'★2':>5} {'★3':>5} {'★4':>5} {'★5':>5}")
    print(f"{'-'*30} {'-'*5} {'-'*5} {'-'*5} {'-'*5} {'-'*5}")
    for model in models:
        results = all_results[model]
        from collections import Counter
        dist = Counter(r["judge_score"] for r in results if r["judge_score"])
        print(f"  {model:<28}", end="")
        for sc in [1,2,3,4,5]:
            print(f" {dist.get(sc,0):>5}", end="")
        print()

    # Per-type breakdown for main model (first in list)
    main_model = models[0]
    results    = all_results[main_model]
    by_type    = defaultdict(list)
    for r in results:
        t = r["type"]
        norm = "expert" if t.startswith("expert") else t
        by_type[norm].append(r)

    if len(by_type) > 1:
        print(f"\n  {main_model} - per type breakdown:")
        print(f"  {'Type':<20} {'N':>4} {'Valid%':>7} {'Correct%':>9} {'Avg★':>6}")
        print(f"  {'-'*20} {'-'*4} {'-'*7} {'-'*9} {'-'*6}")
        for t, items in sorted(by_type.items()):
            n       = len(items)
            n_valid = sum(1 for r in items if r["parser_valid"])
            n_corr  = sum(1 for r in items if r["judge_correct"])
            scs     = [r["judge_score"] for r in items if r["judge_score"]]
            avg     = round(sum(scs)/len(scs), 1) if scs else 0
            print(f"  {t:<20} {n:>4} {100*n_valid//n:>6}% {100*n_corr//n:>8}% {avg:>6}")

    # Show failures from main model
    failures = [r for r in results if not r["judge_correct"] and r["judge_score"] is not None]
    if failures:
        print(f"\n  Sample failures ({main_model}):")
        random.seed(42)
        for r in random.sample(failures, min(5, len(failures))):
            print(f"    desc      : {r['description'][:80]}")
            print(f"    reference : {r['reference'][:80]}")
            print(f"    generated : {r['generated'][:80]}")
            print(f"    reason    : {r['judge_reason'][:80]}")
            print()

    print("═" * 70)


# Main
def main():
    parser = argparse.ArgumentParser(description="Evaluate PromQL models")
    parser.add_argument("--test",    required=True, help="Test JSONL file")
    parser.add_argument("--models",  nargs="+", required=True,
                        help="Ollama model names to evaluate (first = primary)")
    parser.add_argument("--n",       type=int, default=100,
                        help="Number of examples to evaluate (default: 100)")
    parser.add_argument("--seed",    type=int, default=42)
    parser.add_argument("--no-judge", action="store_true",
                        help="Skip LLM judge (parser + exact match only, free)")
    parser.add_argument("--output",  default="eval_results.jsonl",
                        help="Save detailed results here")
    args = parser.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key and not args.no_judge:
        print("ANTHROPIC_API_KEY not set. Use --no-judge for free eval.")
        return

    client = anthropic.Anthropic(api_key=api_key) if api_key else None

    print(f"\n PromQL Model Evaluation")
    print(f"   Test file : {args.test}")
    print(f"   Models    : {', '.join(args.models)}")
    print(f"   N         : {args.n}")
    print(f"   Judge     : {'Opus' if not args.no_judge else 'disabled'}")

    # Check Ollama is running
    try:
        requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
    except Exception:
        print(f"\n Ollama not running. Start it with: ollama serve")
        return

    # Check models exist
    for model in args.models:
        if not check_ollama_model(model):
            print(f"\n  Model '{model}' not found in Ollama.")
            print(f"   Pull it with: ollama pull {model}")
            print(f"   Or create it: ollama create {model} -f Modelfile")

    # Load and sample test set
    print(f"\n[1/3] Loading test set...")
    data = load_jsonl(args.test)
    rng  = random.Random(args.seed)

    if args.n < len(data):
        # Stratified sample - equal per type
        by_type = defaultdict(list)
        for e in data:
            t = e.get("type","unknown")
            norm = "expert" if t.startswith("expert") else t
            by_type[norm].append(e)

        n_per_type = max(1, args.n // len(by_type))
        examples   = []
        for items in by_type.values():
            examples.extend(rng.sample(items, min(n_per_type, len(items))))
        rng.shuffle(examples)
        examples = examples[:args.n]
    else:
        examples = data

    print(f"  Using {len(examples)} examples")
    from collections import Counter
    type_dist = Counter("expert" if e.get("type","").startswith("expert")
                        else e.get("type","unknown") for e in examples)
    for t, c in sorted(type_dist.items()):
        print(f"    {t:<25} {c}")

    # Evaluate each model
    print(f"\n[2/3] Running inference + scoring...")
    all_results = {}
    for model in args.models:
        all_results[model] = evaluate_model(
            model, examples, client, use_judge=not args.no_judge
        )

    # Save detailed results
    print(f"\n[3/3] Saving results -> {args.output}")
    with open(args.output, "w", encoding="utf-8") as f:
        for model in args.models:
            for r in all_results[model]:
                out = {"model": model, **r}
                f.write(json.dumps(out) + "\n")

    # Print report
    print_report(all_results, args.models)

    print(f"\n  Detailed results saved -> {args.output}")


if __name__ == "__main__":
    main()