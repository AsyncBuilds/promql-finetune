# promql-finetune

Fine-tuning [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) on PromQL query generation from natural language descriptions.

- **Model:** [AsyncBuilds/qwen3-1.7b-promql](https://huggingface.co/AsyncBuilds/qwen3-1.7b-promql)
- **Dataset:** [AsyncBuilds/promql-instruct](https://huggingface.co/datasets/AsyncBuilds/promql-instruct)

## Results

| Model | Valid PromQL | Correct% | Avg Score |
|---|---|---|---|
| qwen3-1.7b-promql (this) | 90% | 35% | 3.55 / 5 |
| qwen3:1.7b (base) | 6% | 4% | - |

Evaluated on 100 held-out examples using PromQL parser validation and LLM-as-judge scoring.

## Quick Start

**Run with Ollama:**

```bash
# Download the GGUF from HuggingFace, then:
cat > Modelfile << 'EOF'
FROM ./qwen3-1.7b.Q4_K_M.gguf

TEMPLATE """<|im_start|>system
You are a PromQL expert. Given a monitoring request and context, return only the PromQL query with no explanation.<|im_end|>
<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
"""

PARAMETER temperature 0.1
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|im_start|>"
EOF

ollama create promql -f Modelfile
ollama run promql "Request: Show HTTP error rate over 5 minutes
Context: Metric http_requests_total with labels code, method"
# rate(http_requests_total{code=~"5.."}[5m])
```

## Pipeline

The full pipeline from raw data to fine-tuned model:

```
PromSet (Kaggle)
      +
Expert generation (Claude Opus)
      +
Augmentation (Claude Haiku)
      ↓
~9,300 raw examples
      ↓
postprocess_dataset.py     # fix non-idiomatic style patterns
      ↓
judge_dataset.py           # LLM-as-judge scoring (Haiku full run + Opus on borderline)
      ↓
smart_filter.py            # remove wrong_query + score <= 2
      ↓
~6,680 clean examples
      ↓
promql_finetune.ipynb      # QLoRA fine-tuning on Colab A100 (~24 min)
      ↓
eval_models.py             # evaluate vs base model
```

### Data pipeline scripts

| Script | Description |
|---|---|
| `pipeline/judge_dataset.py` | LLM-as-judge scoring with sampling or full dataset mode |
| `pipeline/smart_filter.py` | Filter by issue tags and score using Haiku + Opus results |
| `pipeline/filter_dataset.py` | Simple score-based filter |
| `pipeline/postprocess_dataset.py` | Fix non-idiomatic PromQL style patterns |

### Tools

| Script | Description |
|---|---|
| `eval/eval_models.py` | Evaluate and compare Ollama models on a test set |

## Training

Open `promql_finetune.ipynb` in Google Colab.

Requirements:
- Google Colab Pro (A100 recommended, T4 works but takes 3-4 hours)
- `train_dataset_final.jsonl` and `val_dataset_final.jsonl` in Google Drive under a `promql-finetune/` folder
- Anthropic API key (for judge scripts)

The notebook handles:
- 4-bit QLoRA via Unsloth
- Checkpointing to Google Drive (safe to disconnect and resume)
- GGUF export (Q4_K_M)
- Push to HuggingFace

## Dataset

The training dataset is published at [AsyncBuilds/promql-instruct](https://huggingface.co/datasets/AsyncBuilds/promql-instruct).

Built from:
- [PromSet](https://www.kaggle.com/datasets/davechedjounkenguep/promql-final-corrected) as the base
- Expert and augmented examples generated via Claude API
- Multi-stage quality filtering using [PromQL parser](https://github.com/messense/py-promql-parser) validation and LLM-as-judge scoring

~31% of raw examples were removed during quality filtering. Final dataset: 6,397 train / 283 val.

## Requirements

```bash
pip install anthropic promql-parser datasets transformers peft
```

For the eval script:
```bash
# Install Ollama: https://ollama.com
ollama pull qwen3:1.7b
```

## License

Code: MIT
Dataset: CC BY-SA 4.0 (inherited from PromSet)
Model weights: Apache 2.0