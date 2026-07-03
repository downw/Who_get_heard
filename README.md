# LLM Annotation Pipeline for Disaster Help-Seeking Posts

This folder contains the LLM annotation code used to produce the paper's three computational measures:

- `help_type`: `Instrumental`, `Psychological`, or `Non-help`
- `distress_intensity`: continuous score in `[0, 1]`
- `info_completeness`: continuous score in `[0, 1]`

The implementation follows the paper's independent-agent design. Each construct is annotated with a separate prompt so that help-type classification, distress scoring, and information-completeness scoring do not directly condition on each other.

## Setup

```bash
cd LLM-annotation
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The default model is `google/gemma-3-12b-it`. You must have access to the model on Hugging Face and a local GPU setup compatible with `transformers`, `accelerate`, and `bitsandbytes`.

## Quick Test

The example file contains anonymized posts drawn from the Henan Weibo dataset. User handles, contact names, phone numbers, links, and other direct identifiers are masked.

```bash
python3 annotate.py \
  --input examples/example_posts.csv \
  --output outputs/example_annotated.csv \
  --text-column text \
  --id-column post_id \
  --language zh \
  --model-id google/gemma-3-12b-it
```

For machines without enough GPU memory, use a smaller compatible instruction model:

```bash
python3 annotate.py \
  --input examples/example_posts.csv \
  --output outputs/example_annotated.csv \
  --text-column text \
  --language zh \
  --model-id google/gemma-3-4b-it
```

## Henan Weibo Annotation

```bash
python3 annotate.py \
  --input ../data/data河南暴雨博文.xlsx \
  --output outputs/henan_llm_annotations.csv \
  --text-column title \
  --id-column weibo_id \
  --language zh \
  --model-id google/gemma-3-12b-it \
  --batch-size 4
```

## Hurricane Harvey Twitter Annotation

```bash
python3 annotate.py \
  --input ../data/TS_Harvey_Tweets.csv \
  --output outputs/harvey_llm_annotations.csv \
  --text-column Tweet \
  --id-column ID \
  --language en \
  --model-id google/gemma-3-12b-it \
  --batch-size 8
```

## Output Columns

The output file preserves the original input columns and adds:

- `help_type`
- `distress_intensity`
- `info_completeness`
- `raw_help_type_output`
- `raw_distress_output`
- `raw_info_output`

The raw output columns are included for auditability. They can be removed before public data release if the annotated text is sensitive.

## Notes For Public Release

Do not commit raw social media data unless redistribution is permitted by the platform and ethics protocol. A common public-release pattern is to share this code, schema documentation, aggregate outputs, and post IDs only, while requiring users to rehydrate or obtain the original data under the relevant terms.
