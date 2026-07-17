"""Подготовка HotpotQA distractor → JSONL в формате PipelineInput.

Скачивает validation-сплит (config: distractor), нормализует примеры,
перемешивает с seed=42 и сохраняет три непересекающихся подвыборки:
smoke (2), dev (5), benchmark (30).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset

from rag_compare.common.schemas import (
    ContextParagraph,
    PipelineInput,
    SupportingFact,
)

# Hub-путь (namespace/name). Классический алиас «hotpot_qa» без namespace
# на новых huggingface_hub уже не резолвится.
DATASET_ID = "hotpotqa/hotpot_qa"
DATASET_CONFIG = "distractor"
DATASET_SPLIT = "validation"

# Число параграфов в distractor-сплите HotpotQA (2 supporting + 8 distractors).
EXPECTED_PARAGRAPH_COUNT = 10

# Размеры непересекающихся подвыборок после shuffle.
SMOKE_SIZE = 2
DEV_SIZE = 5
BENCHMARK_SIZE = 30
TOTAL_NEEDED = SMOKE_SIZE + DEV_SIZE + BENCHMARK_SIZE

RANDOM_SEED = 42

# Корень репозитория: .../src/rag_compare/data/prepare_hotpotqa.py → parents[3]
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data"


def _extract_paragraphs(context: dict[str, Any]) -> list[ContextParagraph]:
    """Преобразует HotpotQA context (titles + sentences) в ContextParagraph."""
    titles: list[str] = list(context["title"])
    sentences_lists: list[list[str]] = list(context["sentences"])

    if len(titles) != EXPECTED_PARAGRAPH_COUNT:
        raise ValueError(
            f"Ожидалось {EXPECTED_PARAGRAPH_COUNT} параграфов, получено {len(titles)}"
        )
    if len(sentences_lists) != EXPECTED_PARAGRAPH_COUNT:
        raise ValueError(
            "Число списков предложений не совпадает с числом заголовков: "
            f"{len(sentences_lists)} vs {len(titles)}"
        )

    paragraphs: list[ContextParagraph] = []
    for i, (title, sentences) in enumerate(zip(titles, sentences_lists, strict=True)):
        paragraphs.append(
            ContextParagraph(
                index=i + 1,  # 1-based позиция в промпте
                title=title,
                sentences=list(sentences),
            )
        )
    return paragraphs


def _extract_supporting_facts(supporting_facts: dict[str, Any]) -> list[SupportingFact]:
    """Преобразует HotpotQA supporting_facts в список SupportingFact."""
    titles: list[str] = list(supporting_facts["title"])
    sent_ids: list[int] = list(supporting_facts["sent_id"])

    if len(titles) != len(sent_ids):
        raise ValueError(
            "supporting_facts: длина title и sent_id не совпадает: "
            f"{len(titles)} vs {len(sent_ids)}"
        )

    return [
        SupportingFact(title=title, sentence_idx=int(sent_id))
        for title, sent_id in zip(titles, sent_ids, strict=True)
    ]


def map_example(example: dict[str, Any]) -> PipelineInput:
    """Маппинг сырого примера HotpotQA → PipelineInput."""
    return PipelineInput(
        question_id=str(example["id"]),
        question=str(example["question"]),
        paragraphs=_extract_paragraphs(example["context"]),
        gold_answer=str(example["answer"]),
        gold_supporting_facts=_extract_supporting_facts(example["supporting_facts"]),
    )


def filter_valid_example(example: dict[str, Any]) -> bool:
    """Оставляем только примеры с ровно 10 параграфами."""
    context = example["context"]
    return len(context["title"]) == EXPECTED_PARAGRAPH_COUNT


def write_jsonl(path: Path, items: list[PipelineInput]) -> None:
    """Записывает список PipelineInput в JSONL (по одному JSON на строку)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(item.model_dump_json())
            f.write("\n")


def prepare(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seed: int = RANDOM_SEED,
) -> dict[str, Path]:
    """Скачивает HotpotQA, нормализует и сохраняет smoke/dev/benchmark JSONL.

    Returns:
        Словарь имя_сплита → путь к файлу.
    """
    raw: Dataset = load_dataset(DATASET_ID, DATASET_CONFIG, split=DATASET_SPLIT)
    filtered = raw.filter(filter_valid_example)
    mapped = filtered.map(
        lambda ex: map_example(ex).model_dump(),
        remove_columns=filtered.column_names,
    )
    shuffled = mapped.shuffle(seed=seed)

    if len(shuffled) < TOTAL_NEEDED:
        raise RuntimeError(
            f"После фильтрации недостаточно примеров: {len(shuffled)} < {TOTAL_NEEDED}"
        )

    subset = shuffled.select(range(TOTAL_NEEDED))
    records = [PipelineInput.model_validate(row) for row in subset]

    smoke = records[:SMOKE_SIZE]
    dev = records[SMOKE_SIZE : SMOKE_SIZE + DEV_SIZE]
    benchmark = records[SMOKE_SIZE + DEV_SIZE : TOTAL_NEEDED]

    paths = {
        "smoke": output_dir / "smoke.jsonl",
        "dev": output_dir / "dev.jsonl",
        "benchmark": output_dir / "benchmark.jsonl",
    }
    write_jsonl(paths["smoke"], smoke)
    write_jsonl(paths["dev"], dev)
    write_jsonl(paths["benchmark"], benchmark)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Подготовка HotpotQA distractor → JSONL (PipelineInput)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Каталог для JSONL (по умолчанию: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Seed для shuffle (по умолчанию: {RANDOM_SEED})",
    )
    args = parser.parse_args()
    paths = prepare(output_dir=args.output_dir, seed=args.seed)
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
