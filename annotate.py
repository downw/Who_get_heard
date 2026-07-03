"""Run independent LLM annotation agents for disaster social media posts."""

import argparse
import logging
import os
import re
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd
import torch
from tqdm import tqdm
from transformers import BitsAndBytesConfig, pipeline

from prompts import HELP_LABELS, distress_prompt, help_type_prompt, info_prompt


LOGGER = logging.getLogger("llm_annotation")


class AnnotationConfig:
    def __init__(
        self,
        input_path: Path,
        output_path: Path,
        text_column: str,
        id_column: Optional[str],
        language: str,
        model_id: str,
        batch_size: int,
        max_text_chars: int,
        max_new_tokens: int,
        device_map: str,
        load_in_4bit: bool,
    ) -> None:
        self.input_path = input_path
        self.output_path = output_path
        self.text_column = text_column
        self.id_column = id_column
        self.language = language
        self.model_id = model_id
        self.batch_size = batch_size
        self.max_text_chars = max_text_chars
        self.max_new_tokens = max_new_tokens
        self.device_map = device_map
        self.load_in_4bit = load_in_4bit


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f"Unsupported input format: {suffix}. Use .csv, .xlsx, or .xls.")


def chunked(items: List[str], size: int) -> Iterable[List[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def build_pipe(config: AnnotationConfig):
    model_kwargs = {}
    if config.load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    text_pipe = pipeline(
        "text-generation",
        model=config.model_id,
        model_kwargs=model_kwargs,
        device_map=config.device_map,
    )
    text_pipe.model.generation_config.max_new_tokens = config.max_new_tokens
    text_pipe.model.config.max_length = None
    if text_pipe.tokenizer.pad_token_id is None:
        text_pipe.tokenizer.pad_token_id = text_pipe.tokenizer.eos_token_id
    text_pipe.tokenizer.padding_side = "left"
    return text_pipe


def generate_labels(text_pipe, prompts: List[str], batch_size: int, max_new_tokens: int) -> List[str]:
    results = []  # type: List[str]
    for batch in tqdm(list(chunked(prompts, batch_size)), desc="LLM annotation"):
        chat_batch = [[{"role": "user", "content": prompt}] for prompt in batch]
        outputs = text_pipe(
            chat_batch,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            return_full_text=False,
        )
        for output in outputs:
            results.append(str(output[0]["generated_text"]).strip())
    return results


def parse_help_type(raw: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip().lower()
    if "instrumental" in text:
        return "Instrumental"
    if "psychological" in text or "emotional" in text:
        return "Psychological"
    if "non-help" in text or "non help" in text or "nonhelp" in text:
        return "Non-help"
    for label in HELP_LABELS:
        if label.lower() in text:
            return label
    return "Non-help"


def parse_score(raw: str) -> float:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    match = re.search(r"([01](?:\.\d+)?)", text)
    if not match:
        return 0.5
    value = float(match.group(1))
    return max(0.0, min(1.0, value))


def annotate(df: pd.DataFrame, config: AnnotationConfig) -> pd.DataFrame:
    if config.text_column not in df.columns:
        raise KeyError(f"Text column '{config.text_column}' not found. Available columns: {list(df.columns)}")

    texts = (
        df[config.text_column]
        .fillna("")
        .astype(str)
        .map(lambda x: x[: config.max_text_chars])
        .tolist()
    )

    LOGGER.info("Loading model: %s", config.model_id)
    text_pipe = build_pipe(config)

    prompt_sets = {
        "help_type": [help_type_prompt(text, config.language) for text in texts],
        "distress_intensity": [distress_prompt(text, config.language) for text in texts],
        "info_completeness": [info_prompt(text, config.language) for text in texts],
    }

    raw_help = generate_labels(text_pipe, prompt_sets["help_type"], config.batch_size, config.max_new_tokens)
    raw_distress = generate_labels(text_pipe, prompt_sets["distress_intensity"], config.batch_size, config.max_new_tokens)
    raw_info = generate_labels(text_pipe, prompt_sets["info_completeness"], config.batch_size, config.max_new_tokens)

    out = df.copy()
    out["help_type"] = [parse_help_type(x) for x in raw_help]
    out["distress_intensity"] = [parse_score(x) for x in raw_distress]
    out["info_completeness"] = [parse_score(x) for x in raw_info]
    out["raw_help_type_output"] = raw_help
    out["raw_distress_output"] = raw_distress
    out["raw_info_output"] = raw_info

    if config.id_column and config.id_column in out.columns:
        cols = [config.id_column, config.text_column, "help_type", "distress_intensity", "info_completeness"]
        raw_cols = ["raw_help_type_output", "raw_distress_output", "raw_info_output"]
        remaining = [c for c in out.columns if c not in cols + raw_cols]
        out = out[cols + remaining + raw_cols]

    return out


def parse_args() -> AnnotationConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Input CSV/XLSX file.")
    parser.add_argument("--output", required=True, type=Path, help="Output CSV file.")
    parser.add_argument("--text-column", required=True, help="Column containing post/tweet text.")
    parser.add_argument("--id-column", default=None, help="Optional ID column to keep first in output.")
    parser.add_argument("--language", choices=("zh", "en"), default="en", help="Prompt language.")
    parser.add_argument("--model-id", default="google/gemma-3-12b-it", help="Hugging Face model ID.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-text-chars", type=int, default=400)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantized loading.")
    parser.add_argument("--hf-home", default=None, help="Optional Hugging Face cache directory.")
    args = parser.parse_args()

    if args.hf_home:
        os.environ["HF_HOME"] = args.hf_home
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    return AnnotationConfig(
        input_path=args.input,
        output_path=args.output,
        text_column=args.text_column,
        id_column=args.id_column,
        language=args.language,
        model_id=args.model_id,
        batch_size=args.batch_size,
        max_text_chars=args.max_text_chars,
        max_new_tokens=args.max_new_tokens,
        device_map=args.device_map,
        load_in_4bit=not args.no_4bit,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = parse_args()
    df = read_table(config.input_path)
    LOGGER.info("Loaded %s rows from %s", len(df), config.input_path)
    out = annotate(df, config)
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.output_path, index=False, encoding="utf-8-sig")
    LOGGER.info("Saved annotated file to %s", config.output_path)


if __name__ == "__main__":
    main()
