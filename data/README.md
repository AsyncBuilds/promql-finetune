# Data

The dataset is not stored in this repo. It is published on HuggingFace:

**[AsyncBuilds/promql-instruct](https://huggingface.co/datasets/AsyncBuilds/promql-instruct)**

- 6,397 train examples
- 283 validation examples
- Format: JSONL with `instruction`, `input`, `output`, `type` fields
- License: CC BY-SA 4.0

## Generating the dataset

The pipeline scripts in `pipeline/` were used to build and clean the dataset:

1. Start from [PromSet on Kaggle](https://www.kaggle.com/datasets/davechedjounkenguep/promql-final-corrected)
2. Generate expert and augmented examples via the Anthropic API
3. Run `pipeline/postprocess_dataset.py` to fix style issues
4. Run `pipeline/judge_dataset.py` to score examples with an LLM judge
5. Run `pipeline/smart_filter.py` to remove low quality examples

See the root README for the full pipeline diagram.