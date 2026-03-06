"""
Filter Dataset by Judge Scores
================================
After running judge_dataset.py --full, use this to remove low-scoring
examples from the training set.

Usage:
  python filter_dataset.py \
      --input  train_dataset_fixed.jsonl \
      --scores full_judge_results.jsonl \
      --min-score 3 \
      --output train_dataset_clean.jsonl
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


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


def main():
    parser = argparse.ArgumentParser(description="Filter dataset by LLM judge scores")
    parser.add_argument("--input",     required=True, help="Original dataset JSONL")
    parser.add_argument("--scores",    required=True, help="judge_results.jsonl from judge_dataset.py --full")
    parser.add_argument("--min-score", type=int, default=3,
                        help="Keep rows with score >= this value (default: 3). "
                             "Use 3 to remove only clear failures. "
                             "Use 4 for a stricter high-quality subset.")
    parser.add_argument("--output",    default="train_dataset_clean.jsonl")
    parser.add_argument("--dry-run",   action="store_true",
                        help="Print stats only, don't write output file")
    args = parser.parse_args()

    print(f"\n Dataset Filter")
    print(f"   Input     : {args.input}")
    print(f"   Scores    : {args.scores}")
    print(f"   Min score : {args.min_score} (keeping ★{args.min_score}–★5)")
    print(f"   Output    : {args.output}")

    # Load scores - build lookup by original row index
    print(f"\n[1/3] Loading judge scores...")
    score_rows = load_jsonl(args.scores)
    score_map  = {}   # _idx -> score row
    for r in score_rows:
        idx = r.get("_idx")
        if idx is not None:
            score_map[idx] = r

    print(f"  Loaded {len(score_map):,} scored rows")

    # Load original dataset
    print(f"\n[2/3] Loading original dataset...")
    data = load_jsonl(args.input)
    print(f"  Loaded {len(data):,} rows")

    # Warn if coverage is incomplete
    unscored = [e for i, e in enumerate(data) if i not in score_map]
    if unscored:
        print(f"    {len(unscored):,} rows have no score "
              f"(judge run may be incomplete - these will be KEPT)")

    # Filter
    print(f"\n[3/3] Filtering...")
    kept     = []
    removed  = []
    kept_unscored = []

    for i, entry in enumerate(data):
        score_row = score_map.get(i)

        if score_row is None:
            # No score - keep but flag
            kept_unscored.append(entry)
            kept.append(entry)
            continue

        score = score_row.get("_llm_score", 0)
        if score == 0 or score >= args.min_score:
            # score=0 means judge errored - keep to be safe
            kept.append(entry)
        else:
            removed.append({
                "idx":    i,
                "type":   entry.get("type",""),
                "score":  score,
                "reason": score_row.get("_llm_reason",""),
                "issues": score_row.get("_llm_issues",""),
            })

    # Stats
    print(f"\n  {'Kept':<12}: {len(kept):,}  ({100*len(kept)//len(data)}%)")
    print(f"  {'Removed':<12}: {len(removed):,}  ({100*len(removed)//len(data)}%)")
    if kept_unscored:
        print(f"  {'Unscored':<12}: {len(kept_unscored):,}  (kept, no score available)")

    # Per-type breakdown
    kept_by_type    = Counter(e.get("type","unknown") for e in kept)
    removed_by_type = Counter(r["type"] for r in removed)

    # Normalize expert types for display
    def norm(t): return "expert" if t.startswith("expert") else t

    kept_norm    = Counter()
    removed_norm = Counter()
    for t, c in kept_by_type.items():    kept_norm[norm(t)]    += c
    for t, c in removed_by_type.items(): removed_norm[norm(t)] += c

    all_types = sorted(set(list(kept_norm.keys()) + list(removed_norm.keys())))
    print(f"\n  Per-type breakdown:")
    print(f"  {'Type':<25} {'Kept':>8} {'Removed':>8} {'Removal%':>9}")
    print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*9}")
    for t in all_types:
        k = kept_norm.get(t, 0)
        r = removed_norm.get(t, 0)
        total_t = k + r
        pct = int(100 * r / total_t) if total_t else 0
        print(f"  {t:<25} {k:>8,} {r:>8,} {pct:>8}%")

    # Score distribution of removed
    if removed:
        removed_scores = Counter(r["score"] for r in removed)
        print(f"\n  Removed score distribution:")
        for sc in sorted(removed_scores):
            print(f"    ★{sc}  {removed_scores[sc]:,}")

    # Common issues in removed
    all_issues = []
    for r in removed:
        if r.get("issues"):
            all_issues.extend([x.strip() for x in r["issues"].split(",") if x.strip()])
    if all_issues:
        print(f"\n  Issues in removed rows:")
        for issue, cnt in Counter(all_issues).most_common():
            print(f"    {issue:<30} {cnt:,}")

    if args.dry_run:
        print(f"\n  Dry run - no file written.")
        return

    # Write output - strip internal _idx field if present
    with open(args.output, "w", encoding="utf-8") as f:
        for entry in kept:
            out = {k: v for k, v in entry.items() if not k.startswith("_")}
            f.write(json.dumps(out) + "\n")

    size_mb = Path(args.output).stat().st_size / 1_000_000
    print(f"\n  Written -> {args.output}  ({len(kept):,} rows, {size_mb:.1f} MB)")


if __name__ == "__main__":
    main()