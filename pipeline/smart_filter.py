"""
Smart Dataset Filter
=====================
Filters the dataset using two judge result files:
  1. full_judge_results.jsonl  - Haiku scores for all rows
  2. score2_opus_results.jsonl - Opus re-scores for Haiku 2 score rows

Removal logic:
  - Remove if wrong_query is in issues AND score <= 2  (genuine errors)
  - Remove if score == 1  (always remove regardless of issue tag)
  - Keep if vague_description only  (correct query, just imprecise wording)
  - When a row has both Haiku and Opus scores, Opus takes precedence

Usage:
  python smart_filter.py \
      --input  train_dataset_fixed.jsonl \
      --haiku  full_judge_results.jsonl \
      --opus   score2_opus_results.jsonl \
      --output train_dataset_final.jsonl
"""

import argparse
import json
from collections import Counter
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


def has_issue(row: dict, tag: str) -> bool:
    issues = row.get("_llm_issues", "")
    return tag in issues


def should_remove(row: dict) -> tuple[bool, str]:
    """
    Returns (remove: bool, reason: str).

    Rules in priority order:
    1. score == 1 -> always remove (clearly wrong)
    2. wrong_query AND score <= 2 -> remove (bad query confirmed by score)
    3. everything else -> keep
       - vague_description only -> keep (query is fine, description is imprecise)
       - bad_style only -> keep (query works, just not idiomatic)
       - score == 2 without wrong_query -> keep (borderline, not definitively bad)
    """
    score = row.get("_llm_score", 0)

    if score == 1:
        return True, f"score=1 ({row.get('_llm_reason','')[:60]})"

    if has_issue(row, "wrong_query") and score <= 2:
        return True, f"wrong_query + score={score} ({row.get('_llm_reason','')[:60]})"

    return False, ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  required=True, help="Original fixed dataset")
    parser.add_argument("--haiku",  required=True, help="full_judge_results.jsonl (Haiku, all rows)")
    parser.add_argument("--opus",   required=True, help="score2_opus_results.jsonl (Opus, 2 score rows only)")
    parser.add_argument("--output", default="train_dataset_final.jsonl")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    print(f"\n Smart Dataset Filter")
    print(f"   Input  : {args.input}")
    print(f"   Haiku  : {args.haiku}")
    print(f"   Opus   : {args.opus}")
    print(f"   Output : {args.output}")

    # Load judge results - build score map keyed by _idx
    # Opus takes precedence when both exist for the same row
    print(f"\n[1/3] Loading judge scores...")

    haiku_rows = load_jsonl(args.haiku)
    opus_rows  = load_jsonl(args.opus)

    score_map = {}
    for r in haiku_rows:
        idx = r.get("_idx")
        if idx is not None:
            score_map[idx] = r

    opus_count = 0
    for r in opus_rows:
        idx = r.get("_idx")
        if idx is not None:
            score_map[idx] = r   # Opus overwrites Haiku
            opus_count += 1

    print(f"  Haiku scores : {len(haiku_rows):,}")
    print(f"  Opus scores  : {len(opus_rows):,} (override Haiku for 2 score rows)")
    print(f"  Total unique : {len(score_map):,}")

    # Load original dataset
    print(f"\n[2/3] Loading original dataset...")
    data = load_jsonl(args.input)
    print(f"  Loaded {len(data):,} rows")

    # Filter
    print(f"\n[3/3] Applying filter rules...")
    kept    = []
    removed = []

    score_source = Counter()  # haiku vs opus
    keep_reasons = Counter()
    remove_reasons = Counter()

    for i, entry in enumerate(data):
        row = score_map.get(i)

        if row is None:
            kept.append(entry)
            keep_reasons["no_score"] += 1
            continue

        source = "opus" if row.get("_idx") in {r.get("_idx") for r in opus_rows} else "haiku"
        score_source[source] += 1

        remove, reason = should_remove(row)

        if remove:
            removed.append({"idx": i, "type": entry.get("type",""),
                            "score": row.get("_llm_score"), "reason": reason,
                            "source": source})
            remove_reasons[reason.split(" (")[0]] += 1
        else:
            kept.append(entry)
            # Track why we kept it
            score = row.get("_llm_score", 0)
            issues = row.get("_llm_issues", "")
            if score >= 3:
                keep_reasons[f"score≥3"] += 1
            elif "vague_description" in issues and "wrong_query" not in issues:
                keep_reasons["vague_only (kept)"] += 1
            elif "bad_style" in issues and "wrong_query" not in issues:
                keep_reasons["bad_style_only (kept)"] += 1
            else:
                keep_reasons[f"score={score}_no_wrong_query (kept)"] += 1

    # Stats
    total = len(data)
    print(f"\n  {'Kept':<12}: {len(kept):,}  ({100*len(kept)//total}%)")
    print(f"  {'Removed':<12}: {len(removed):,}  ({100*len(removed)//total}%)")

    print(f"\n  Why kept:")
    for reason, cnt in keep_reasons.most_common():
        print(f"    {reason:<40} {cnt:,}")

    print(f"\n  Why removed:")
    for reason, cnt in remove_reasons.most_common():
        print(f"    {reason:<40} {cnt:,}")

    # Per-type breakdown
    def norm(t): return "expert" if t.startswith("expert") else t
    kept_by    = Counter(norm(e.get("type","")) for e in kept)
    removed_by = Counter(norm(r["type"]) for r in removed)
    all_types  = sorted(set(list(kept_by) + list(removed_by)))

    print(f"\n  Per-type breakdown:")
    print(f"  {'Type':<25} {'Kept':>8} {'Removed':>8} {'Removal%':>9}")
    print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*9}")
    for t in all_types:
        k = kept_by.get(t, 0)
        r = removed_by.get(t, 0)
        pct = int(100 * r / (k + r)) if (k + r) else 0
        print(f"  {t:<25} {k:>8,} {r:>8,} {pct:>8}%")

    if args.dry_run:
        print(f"\n  Dry run - no file written.")
        return

    with open(args.output, "w", encoding="utf-8") as f:
        for entry in kept:
            out = {k: v for k, v in entry.items() if not k.startswith("_")}
            f.write(json.dumps(out) + "\n")

    size_mb = Path(args.output).stat().st_size / 1_000_000
    print(f"\n  Written -> {args.output}  ({len(kept):,} rows, {size_mb:.1f} MB)")


if __name__ == "__main__":
    main()