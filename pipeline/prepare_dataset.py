"""
PromQL Fine-tuning Dataset Preparation (Synchronous)
=====================================================
Pipeline:
  1. Load & parse Kaggle PromQL dataset
  2. Split into general / hard-negative / val buckets
  3. Augment general descriptions 3x via Claude Haiku (cheaper)
  4. Generate expert examples via Claude Opus (better quality thank Haiku for expert level queries)
  5. Build val set mirroring train distribution (general + hard_neg + expert)
  6. Save train / val JSONL + raw clean dataset for HuggingFace

Usage:
  pip install kagglehub promql-parser anthropic
  set environment variable -> ANTHROPIC_API_KEY=sk-...

  python prepare_dataset.py
"""

import csv
import json
import os
import random
import re
from collections import Counter

import anthropic
import kagglehub
import promql_parser

# Config
AUGMENT_MODEL        = "claude-haiku-4-5-20251001"   # cheap - used for augmentation calls
EXPERT_MODEL         = "claude-opus-4-6"             # better quality - used for expert calls

GENERAL_COUNT        = 2000
HARD_NEG_COUNT       = 1000
AUGMENT_VARIANTS     = 3     # description rewrites per query
EXPERT_PER_CATEGORY  = 20    # examples per expert category (single call each)

VAL_GENERAL          = 200
VAL_HARD_NEG         = 60
VAL_EXPERT           = 40

RANDOM_SEED          = 42

random.seed(RANDOM_SEED)
client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

EXPERT_CATEGORIES = [
    # Joins
    ("join_group_left",        "a binary join using group_left() to match one-to-many series, e.g. enriching metrics with node labels"),
    ("join_group_right",       "a binary join using group_right() to match many-to-one series, e.g. attaching cluster-level info to pod metrics"),
    ("join_on_ignoring",       "a binary operation using 'on()' or 'ignoring()' to control which labels are matched during joins"),
    # Aggregations
    ("multi_metric_ratio",     "a ratio of two different metrics with label matching, e.g. error rate = errors/total"),
    ("histogram_quantile",     "histogram_quantile() over a histogram metric with le buckets, e.g. p50/p95/p99 latency"),
    ("topk_bottomk",           "topk() or bottomk() with a secondary aggregation, e.g. top 5 pods by memory"),
    ("aggregation_by_without", "sum/avg/max aggregation using 'by()' or 'without()' to control label dimensions"),
    ("count_values",           "count_values() to count the number of elements with the same value, e.g. version distribution"),
    # Functions
    ("predict_linear",         "predict_linear() or deriv() for trend forecasting, e.g. disk full in N hours"),
    ("label_replace",          "label_replace() or label_join() to rewrite or combine label values"),
    ("absent_changes",         "absent() or changes() for alerting on missing or flapping series"),
    ("clamp_round",            "clamp_min(), clamp_max(), or round() to bound or round metric values"),
    ("time_functions",         "time(), day_of_week(), hour() or similar time-based functions for business-hours alerting"),
    ("resets_increase",        "resets() or increase() to detect counter resets or total increases over a range"),
    # Subqueries & recording rules
    ("nested_subquery",        "a nested subquery using the [duration:step] syntax, e.g. max_over_time of a rate"),
    ("recording_rule",         "a complex aggregation intended as a recording rule, pre-computing expensive queries"),
    # Alerting patterns
    ("for_clause_alerting",    "a query designed as an alerting rule that would use a 'for' clause, e.g. sustained high error rate"),
    ("multi_window_alerting",  "comparing short-window vs long-window rates to detect sudden spikes, e.g. 1m vs 5m error rate"),
    # Infrastructure domains
    ("kubernetes_resources",   "Kubernetes resource queries, e.g. pod CPU/memory requests vs limits, OOMKill detection"),
    ("slo_error_budget",       "SLO error budget burn rate queries using multi-window multi-burn-rate alerting pattern"),
]


# Extract PromQL metrics with promql_parser
def extract_metrics(query: str) -> list:
    try:
        ast = promql_parser.parse(query)
        metrics = []

        def walk(node):
            if node is None:
                return
            node_type = type(node).__name__
            if node_type == "VectorSelector":
                if node.name:
                    metrics.append(str(node.name))
                return
            if node_type == "MatrixSelector":
                walk(node.vector_selector)
            elif node_type == "SubqueryExpr":
                walk(node.expr)
            elif node_type == "Call":
                for arg in (node.args or []):
                    walk(arg)
            elif node_type == "AggregateExpr":
                walk(node.expr)
            elif node_type == "BinaryExpr":
                walk(node.lhs)
                walk(node.rhs)
            elif node_type == "UnaryExpr":
                walk(node.expr)
            elif node_type == "ParenExpr":
                walk(node.expr)

        walk(ast)
        return list(dict.fromkeys(metrics))
    except Exception:
        return []


# 2. LLM Helpers
def call_llm(prompt: str, max_tokens: int = 512, model: str = AUGMENT_MODEL) -> str | None:
    try:
        full_text = ""
        with client.messages.stream(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            for text in stream.text_stream:
                full_text += text
        return full_text.strip()
    except Exception as e:
        print(f"API error: {e}")
        return None


def call_llm_many(prompts: list[tuple], label: str, model: str = AUGMENT_MODEL) -> list:
    """
    Call the API for a list of (prompt, max_tokens) tuples sequentially.
    Shows progress every 50 calls. Returns results in same order.
    """
    results = []
    total = len(prompts)
    for i, (prompt, max_tokens) in enumerate(prompts):
        if i % 50 == 0:
            print(f"    {label}: {i}/{total}...")
        results.append(call_llm(prompt, max_tokens, model=model))
    print(f"    {label}: {total}/{total} done")
    return results


def parse_json_response(text: str):
    """Strip markdown fences and parse JSON safely."""
    if not text:
        return None
    clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    try:
        return json.loads(clean.strip())
    except (json.JSONDecodeError, ValueError):
        return None


def clean_query(raw: str) -> str:
    """Unescape quotes, strip backticks, collapse newlines."""
    return (
        raw
        .replace('\\"', '"')   # unescape \" -> " (survives JSON parsing in some LLM outputs)
        .replace("\\n", " ")   # unescape \n
        .replace("\n", " ")    # literal newlines
        .strip()
        .strip("`")
        .strip()
    )


def is_placeholder(query: str) -> bool:
    """Return True if query contains template placeholders and not real PromQL."""
    if re.search(r'<[a-zA-Z_][a-zA-Z0-9_]*>', query):
        return True
    if any(token in query for token in ["YOUR_METRIC", "METRIC_NAME", "your_metric"]):
        return True
    return False


# 3. Load & Filter Dataset
print("\n[1/6] Downloading and loading dataset...")
path = kagglehub.dataset_download("davechedjounkenguep/promql-final-corrected")
CSV_FILE = f"{path}/Promset/promset_dataset.csv"

raw_data = []
with open(CSV_FILE, mode="r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        query = row["PromQL"].strip()
        metrics = extract_metrics(query)
        if not metrics:
            continue
        raw_data.append({
            "question": row["Description"].strip(),
            "query":    query,
            "metrics":  metrics,
        })

print(f"  Loaded {len(raw_data)} valid rows")

all_metric_names = list({m for d in raw_data for m in d["metrics"]})
print(f"  Unique metrics in pool: {len(all_metric_names)}")


# 4. Split val from each bucket BEFORE building examples
random.shuffle(raw_data)

general_val   = raw_data[:VAL_GENERAL]
general_train = raw_data[VAL_GENERAL : VAL_GENERAL + GENERAL_COUNT]

hard_neg_offset = VAL_GENERAL + GENERAL_COUNT
hard_neg_val    = raw_data[hard_neg_offset : hard_neg_offset + VAL_HARD_NEG]
hard_neg_train  = raw_data[hard_neg_offset + VAL_HARD_NEG : hard_neg_offset + VAL_HARD_NEG + HARD_NEG_COUNT]

print(f"\n  Split sizes:")
print(f"    general_train : {len(general_train)}")
print(f"    general_val   : {len(general_val)}")
print(f"    hard_neg_train: {len(hard_neg_train)}")
print(f"    hard_neg_val  : {len(hard_neg_val)}")


# 5. Augment descriptions via Haiku (cheap, ~2000 calls)
print(f"\n[2/6] Augmenting {len(general_train)} descriptions x{AUGMENT_VARIANTS} (Haiku)...")

AUGMENT_PROMPT = (
    "Rewrite the following monitoring/observability request in {n} different ways.\n"
    "Keep the same meaning but vary the phrasing, formality, and wording.\n"
    "Return ONLY a JSON array of {n} strings. No explanation, no markdown fences.\n\n"
    "Original: {description}"
)

augment_prompts = [
    (AUGMENT_PROMPT.format(n=AUGMENT_VARIANTS, description=item["question"]), 400)
    for item in general_train
]

augment_responses = call_llm_many(augment_prompts, "Augmentation", model=AUGMENT_MODEL)

augmented_general_train = []
for i, item in enumerate(general_train):
    augmented_general_train.append(item)  # keep original
    variants = parse_json_response(augment_responses[i])
    if isinstance(variants, list):
        for variant in variants[:AUGMENT_VARIANTS]:
            if isinstance(variant, str) and variant.strip():
                augmented_general_train.append({**item, "question": variant.strip()})

print(f"  Augmented general train: {len(augmented_general_train)} examples")


# 6. Generate Expert Examples via Opus (quality, 20 calls)
print(f"\n[3/6] Generating expert PromQL examples ({len(EXPERT_CATEGORIES)} categories x {EXPERT_PER_CATEGORY}) via Opus...")

EXPERT_PROMPT = (
    "Generate {n} realistic PromQL training examples for: {description}.\n\n"
    "Each must have a natural language description (as a DevOps engineer would write it) "
    "and a valid, non-trivial PromQL query.\n\n"
    "IMPORTANT: Each query must be a single line with no newlines or line breaks inside it.\n\n"
    "Return ONLY a JSON array like:\n"
    '[{{"description": "...", "query": "..."}}]\n\n'
    "No explanation, no markdown fences. Just the JSON array."
)

# One call per category, 20 examples each, 30K tokens (higher number to avoid truncation)
expert_prompts = [
    (EXPERT_PROMPT.format(n=EXPERT_PER_CATEGORY, description=cat_desc), 30000, cat_name)
    for cat_name, cat_desc in EXPERT_CATEGORIES
]

expert_responses = call_llm_many(
    [(prompt, max_tok) for prompt, max_tok, _ in expert_prompts],
    "Expert generation",
    model=EXPERT_MODEL,
)

all_expert_examples = []
seen_queries = set()

for idx, (_, _, cat_name) in enumerate(expert_prompts):
    items = parse_json_response(expert_responses[idx])
    if not isinstance(items, list):
        continue
    for item in items:
        if not isinstance(item, dict):
            continue
        desc  = item.get("description", "").strip()
        query = clean_query(item.get("query", ""))
        if not desc or not query:
            continue
        if is_placeholder(query):
            continue
        if query in seen_queries:
            continue
        seen_queries.add(query)
        metrics = extract_metrics(query)
        if not metrics:
            continue
        all_expert_examples.append({
            "question": desc,
            "query":    query,
            "metrics":  metrics,
            "category": cat_name,
        })

random.shuffle(all_expert_examples)
expert_val   = all_expert_examples[:VAL_EXPERT]
expert_train = all_expert_examples[VAL_EXPERT:]

print(f"  Valid expert examples: {len(all_expert_examples)} "
      f"(train={len(expert_train)}, val={len(expert_val)})")


# 7. Build training set
print("\n[4/6] Building training set...")

final_training = []

# General (augmented)
for item in augmented_general_train:
    final_training.append({
        "instruction": "Convert the request to PromQL.",
        "input":       f"Request: {item['question']}\nContext: Metric {', '.join(item['metrics'])}",
        "output":      item["query"],
        "type":        "general",
    })

# Hard negatives
for item in hard_neg_train:
    pool = [m for m in all_metric_names if m not in item["metrics"]]
    if len(pool) < 2:
        continue
    distractors = random.sample(pool, k=2)
    context = item["metrics"] + distractors
    random.shuffle(context)
    final_training.append({
        "instruction": "Convert the request to PromQL using the correct metric from the context.",
        "input":       f"Request: {item['question']}\nContext: Available Metrics: {', '.join(context)}",
        "output":      item["query"],
        "type":        "hard_negative",
    })

# Expert
for item in expert_train:
    final_training.append({
        "instruction": "Convert the request to PromQL.",
        "input":       f"Request: {item['question']}\nContext: Metric {', '.join(item['metrics'])}",
        "output":      item["query"],
        "type":        f"expert_{item['category']}",
    })

random.shuffle(final_training)


# 8. Build validation set (mirrors train distribution)
print("[5/6] Building validation set...")

validation_set = []

for item in general_val:
    validation_set.append({
        "instruction": "Convert the request to PromQL.",
        "input":       f"Request: {item['question']}\nContext: Metric {', '.join(item['metrics'])}",
        "output":      item["query"],
        "type":        "general",
    })

for item in hard_neg_val:
    pool = [m for m in all_metric_names if m not in item["metrics"]]
    if len(pool) < 2:
        continue
    distractors = random.sample(pool, k=2)
    context = item["metrics"] + distractors
    random.shuffle(context)
    validation_set.append({
        "instruction": "Convert the request to PromQL using the correct metric from the context.",
        "input":       f"Request: {item['question']}\nContext: Available Metrics: {', '.join(context)}",
        "output":      item["query"],
        "type":        "hard_negative",
    })

for item in expert_val:
    validation_set.append({
        "instruction": "Convert the request to PromQL.",
        "input":       f"Request: {item['question']}\nContext: Metric {', '.join(item['metrics'])}",
        "output":      item["query"],
        "type":        f"expert_{item['category']}",
    })

random.shuffle(validation_set)

val_counts = Counter(e["type"] for e in validation_set)
print(f"  Val breakdown: general={val_counts.get('general', 0)}, "
      f"hard_negative={val_counts.get('hard_negative', 0)}, "
      f"expert={sum(v for k, v in val_counts.items() if k.startswith('expert'))}")


# 9. Save datasets
print("\n[6/6] Saving datasets...")

with open("train_dataset.jsonl", "w") as f:
    for entry in final_training:
        f.write(json.dumps(entry) + "\n")

with open("val_dataset.jsonl", "w") as f:
    for entry in validation_set:
        f.write(json.dumps(entry) + "\n")


train_counts = Counter(e["type"] for e in final_training)
expert_train_total = sum(v for k, v in train_counts.items() if k.startswith("expert"))
expert_val_total   = sum(v for k, v in val_counts.items()   if k.startswith("expert"))

print(f"""
Done!

Training set ({len(final_training)} total)
  general       : {train_counts.get('general', 0)}  (original + {AUGMENT_VARIANTS}x augmented)
  hard_negative : {train_counts.get('hard_negative', 0)}
  expert        : {expert_train_total}  ({len(EXPERT_CATEGORIES)} categories x ~{EXPERT_PER_CATEGORY})

Validation set ({len(validation_set)} total)
  general       : {val_counts.get('general', 0)}
  hard_negative : {val_counts.get('hard_negative', 0)}
  expert        : {expert_val_total}

Files saved
  train_dataset.jsonl         - fine-tuning
  val_dataset.jsonl           - eval during training
""")