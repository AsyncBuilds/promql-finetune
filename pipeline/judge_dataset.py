"""
LLM-as-Judge for PromQL Dataset Validation
============================================
Requirements:
    Set ANTHROPIC_API_KEY=sk-... in environment variables

Two modes:
  Sample mode (default) - sample N per type, write human_review.md + judge sample:
    python judge_dataset.py \
        --input train_dataset_fixed.jsonl \
        --human-n 10 --llm-n 100 --seed 42

  Full mode - judge every row in the dataset (use Haiku, to reduce cost. Change MODEL_FULL to opus if you wish):
    python judge_dataset.py \
        --input train_dataset_fixed.jsonl \
        --full \
        --results-out full_judge_results.jsonl
"""

import argparse
import json
import os
import random
import re
import time
from collections import defaultdict, Counter
from pathlib import Path

import anthropic
import promql_parser

# Config
MODEL_SAMPLE = "claude-opus-4-6"           # quality - for sample runs (~300 rows)
MODEL_FULL   = "claude-haiku-4-5-20251001" # cheap   - for full dataset (~9k rows)

JUDGE_PROMPT = """\
You are a PromQL expert evaluating a fine-tuning training example for quality.

Description: {description}
PromQL Query: {query}

Evaluate strictly on three criteria:
1. CORRECTNESS  - Does the query correctly implement what the description asks?
2. IDIOMATIC    - Is it written in standard PromQL style (e.g. uses regex exclusions like !~"^$|POD" rather than duplicate label matchers, uses standard functions correctly)?
3. CLARITY      - Is the description clear, specific, and unambiguous?

Respond ONLY with valid JSON, no markdown, no explanation:
{{"score": <1-5>, "reason": "<one concise sentence>", "accept": <true|false>, "issues": "<empty string or comma-separated list of issues: wrong_query|vague_description|invalid_promql|bad_style>"}}

Scoring:
5 = Perfect - correct, idiomatic, clear description
4 = Good    - minor style issues or slightly vague description
3 = OK      - works but has notable issues worth fixing
2 = Poor    - description and query don't fully match
1 = Wrong   - invalid PromQL or completely incorrect"""


# Helpers
def is_valid_promql(query: str) -> bool:
    try:
        promql_parser.parse(query)
        return True
    except Exception:
        return False


def normalize_type(t: str) -> str:
    if t and t.startswith("expert"):
        return "expert"
    return t or "unknown"


def load_jsonl(path: str) -> list:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                entry["_idx"] = i
                rows.append(entry)
            except json.JSONDecodeError:
                pass
    return rows


def extract_fields(entry: dict) -> tuple:
    raw_input = entry.get("input", entry.get("description", ""))
    query     = entry.get("output", entry.get("query", ""))
    desc_match = re.search(r"Request:\s*(.+?)(?:\nContext:|$)", raw_input, re.DOTALL)
    ctx_match  = re.search(r"Context:\s*(.+?)$", raw_input, re.DOTALL)
    description = desc_match.group(1).strip() if desc_match else raw_input.strip()
    context     = ctx_match.group(1).strip()  if ctx_match  else ""
    return description, context, query.strip()


def sample_per_type(data: list, n: int, seed: int) -> list:
    rng     = random.Random(seed)
    buckets = defaultdict(list)
    for entry in data:
        buckets[normalize_type(entry.get("type", "unknown"))].append(entry)

    sampled = []
    for bucket_type, items in sorted(buckets.items()):
        chosen = rng.sample(items, min(n, len(items)))
        for item in chosen:
            item["_norm_type"] = bucket_type
        sampled.extend(chosen)

    print(f"\n  Sampled {len(sampled)} examples across {len(buckets)} types:")
    for t, items in sorted(buckets.items()):
        print(f"    {t:30s} {min(n,len(items)):4d} / {len(items):5d} total")
    return sampled


# Judge (shared by both modes)
def run_judge(samples: list, api_key: str, model: str, output_path: str,
              checkpoint_every: int = 100) -> list:
    client  = anthropic.Anthropic(api_key=api_key)
    results = []
    total   = len(samples)

    # Resume from checkpoint if output file already has partial results
    done_idxs = set()
    if Path(output_path).exists():
        with open(output_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        r = json.loads(line)
                        done_idxs.add(r["_idx"])
                        results.append(r)
                    except Exception:
                        pass
        if done_idxs:
            print(f"  Resuming - {len(done_idxs)} already judged, {total - len(done_idxs)} remaining")

    pending = [e for e in samples if e["_idx"] not in done_idxs]
    print(f"  Judging {len(pending)} examples with {model}...")

    for i, entry in enumerate(pending):
        desc, _, query = extract_fields(entry)
        pct = int(100 * (len(done_idxs) + i + 1) / total)
        print(f"  [{len(done_idxs)+i+1:5d}/{total} {pct:3d}%] {desc[:65]}{'…' if len(desc)>65 else ''}",
              end="", flush=True)

        parser_valid = is_valid_promql(query)

        try:
            full_text = ""
            with client.messages.stream(
                model=model, max_tokens=300,
                messages=[{"role": "user", "content": JUDGE_PROMPT.format(
                    description=desc, query=query
                )}],
            ) as stream:
                for text in stream.text_stream:
                    full_text += text

            clean  = re.sub(r"^```(?:json)?\s*|\s*```$", "", full_text.strip(), flags=re.MULTILINE)
            parsed = json.loads(clean.strip())

            score  = int(parsed.get("score", 0))
            reason = str(parsed.get("reason", ""))
            accept = bool(parsed.get("accept", False))
            issues = str(parsed.get("issues", ""))

            if not parser_valid and score > 2:
                score  = 2
                accept = False
                issues = ("invalid_promql," + issues).strip(",")
                reason = f"[Parser: invalid] {reason}"

            print(f"  → ★{score} {'✓' if accept else '✗'}  {reason[:55]}")

        except Exception as e:
            score, reason, accept, issues = 0, f"Error: {e}", False, "judge_error"
            print(f"  -> ERROR: {e}")

        out = {k: v for k, v in entry.items() if k != "_idx"}
        out["_idx"]          = entry["_idx"]
        out["_norm_type"]    = entry.get("_norm_type", normalize_type(entry.get("type","")))
        out["_parser_valid"] = parser_valid
        out["_llm_score"]    = score
        out["_llm_reason"]   = reason
        out["_llm_accept"]   = accept
        out["_llm_issues"]   = issues
        results.append(out)

        # Checkpoint — append to file incrementally so progress is never lost
        with open(output_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")

        time.sleep(0.15)

    return results


# Human review Markdown generation
def write_human_review(samples: list, output_path: str):
    lines = [
        "# PromQL Dataset - Human Review Sample", "",
        f"**Total examples:** {len(samples)}  ",
        "**Purpose:** Spot-check dataset quality before fine-tuning  ", "",
        "For each example verify:",
        "- [ ] Description clearly describes what the query does",
        "- [ ] Query correctly implements the description",
        "- [ ] Query is valid and idiomatic PromQL", "",
        "---", "",
    ]
    by_type = defaultdict(list)
    for s in samples:
        by_type[s["_norm_type"]].append(s)

    for bucket_type, items in sorted(by_type.items()):
        lines += [f"## {bucket_type.upper().replace('_',' ')} ({len(items)} examples)", ""]
        for i, entry in enumerate(items, 1):
            desc, context, query = extract_fields(entry)
            valid_badge = "valid" if is_valid_promql(query) else "INVALID"
            lines += [
                f"### {i}. {desc[:80]}{'…' if len(desc)>80 else ''}", "",
                f"**Type:** `{entry.get('type','')}` | **Parser:** {valid_badge} | **Row:** #{entry['_idx']}", "",
            ]
            if context:
                lines += [f"**Context:** {context}", ""]
            lines += [
                "**Query:**", "```promql", query, "```", "",
                "**Review:**",
                "- Correct: ☐ Yes  ☐ No  ☐ Partially",
                "- Notes: ___", "", "---", "",
            ]
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")
    print(f"  Human review written -> {output_path}")


# Summary
def print_summary(results: list):
    print("\n" + "-" * 60)
    print("JUDGE SUMMARY")
    print("-" * 60)

    total    = len(results)
    scored   = [r for r in results if r["_llm_score"] > 0]
    accepted = [r for r in results if r["_llm_accept"]]
    invalid  = [r for r in results if not r["_parser_valid"]]
    avg      = round(sum(r["_llm_score"] for r in scored) / len(scored), 2) if scored else 0

    print(f"  Total judged  : {total:,}")
    print(f"  Accepted (≥3) : {len(accepted):,} ({100*len(accepted)//total}%)")
    print(f"  Rejected (≤2) : {total-len(accepted):,} ({100*(total-len(accepted))//total}%)")
    print(f"  Invalid PromQL: {len(invalid):,}")
    print(f"  Avg score     : {avg} / 5")

    dist = {1:0,2:0,3:0,4:0,5:0}
    for r in results:
        sc = r["_llm_score"]
        if sc in dist:
            dist[sc] += 1
    print(f"\n  Score distribution:")
    for sc, cnt in dist.items():
        bar = "█" * min(cnt, 80)
        print(f"    ★{sc}  {bar} {cnt}")

    by_type = defaultdict(list)
    for r in results:
        by_type[r.get("_norm_type", "unknown")].append(r)
    print(f"\n  Per-type breakdown:")
    print(f"  {'Type':<25} {'N':>6} {'Accepted':>9} {'Rejected':>9} {'Avg':>6}")
    print(f"  {'-'*25} {'-'*6} {'-'*9} {'-'*9} {'-'*6}")
    for t, items in sorted(by_type.items()):
        n_acc = sum(1 for r in items if r["_llm_accept"])
        sc    = [r["_llm_score"] for r in items if r["_llm_score"] > 0]
        avg_t = round(sum(sc)/len(sc), 1) if sc else 0
        print(f"  {t:<25} {len(items):>6,} {n_acc:>9,} {len(items)-n_acc:>9,} {avg_t:>6}")

    all_issues = []
    for r in results:
        if r.get("_llm_issues"):
            all_issues.extend([x.strip() for x in r["_llm_issues"].split(",") if x.strip()])
    if all_issues:
        print(f"\n  Common issues:")
        for issue, cnt in Counter(all_issues).most_common():
            print(f"    {issue:<30} {cnt:,}")
    print("─" * 60)


# Main
def main():
    parser = argparse.ArgumentParser(description="LLM-as-Judge for PromQL datasets")
    parser.add_argument("--input",        required=True, help="Input JSONL path")
    parser.add_argument("--full",         action="store_true",
                        help="Judge every row (uses Haiku). For full dataset runs.")
    parser.add_argument("--human-n",      type=int, default=10,
                        help="[sample mode] Examples per type for human review")
    parser.add_argument("--llm-n",        type=int, default=100,
                        help="[sample mode] Examples per type for LLM judging")
    parser.add_argument("--seed",         type=int, default=42)
    parser.add_argument("--human-out",    default="human_review.md")
    parser.add_argument("--results-out",  default="judge_results.jsonl")
    parser.add_argument("--skip-judge",   action="store_true",
                        help="Only write human review file, skip LLM judging")
    args = parser.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key and not args.skip_judge:
        print("ANTHROPIC_API_KEY not set. Use --skip-judge to skip judging.")
        return

    print(f"\n PromQL Dataset Judge  ({'FULL' if args.full else 'SAMPLE'} mode)")
    print(f"   Input : {args.input}")

    print(f"\n[1/3] Loading dataset...")
    data = load_jsonl(args.input)
    print(f"  Loaded {len(data):,} rows")

    if args.full:
        # Full mode - add _norm_type to every row, skip human review
        for entry in data:
            entry["_norm_type"] = normalize_type(entry.get("type", "unknown"))
        to_judge = data
        model    = MODEL_FULL

        print(f"  Output         : {args.results_out}")
        print(f"  Checkpointing  : yes - safe to Ctrl+C and resume\n")

        if not args.skip_judge:
            # Clear existing output if starting fresh (no partial results)
            if Path(args.results_out).exists():
                print(f"  Found existing {args.results_out} - will resume from checkpoint")
            results = run_judge(to_judge, api_key, model, args.results_out)
            print_summary(results)
            print(f"\n  Full judge results -> {args.results_out}")
            print(f"\n  Next step:")
            print(f"    python filter_dataset.py \\")
            print(f"      --input {args.input} \\")
            print(f"      --scores {args.results_out} \\")
            print(f"      --min-score 3")

    else:
        # Sample mode
        print(f"\n[2/3] Sampling for human review ({args.human_n} per type)...")
        human_samples = sample_per_type(data, args.human_n, args.seed)
        write_human_review(human_samples, args.human_out)

        if args.skip_judge:
            print(f"\n  Skipping LLM judge (--skip-judge)")
            return

        print(f"\n[3/3] Sampling & judging ({args.llm_n} per type, Opus)...")
        human_idxs = {e["_idx"] for e in human_samples}
        remainder  = [e for e in data if e["_idx"] not in human_idxs]
        llm_samples = sample_per_type(remainder, args.llm_n, args.seed + 1)

        results = run_judge(llm_samples, api_key, MODEL_SAMPLE, args.results_out)
        print_summary(results)
        print(f"\n  Sample judge results -> {args.results_out}")
        print(f"  Human review        -> {args.human_out}")


if __name__ == "__main__":
    main()