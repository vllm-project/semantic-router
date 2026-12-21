"""
MMLU and MMLU-Pro Dataset Implementations

Original MMLU (cais/mmlu) across 57 subjects and MMLU-Pro
(TIGER-Lab/MMLU-Pro) with Chain-of-Thought reasoning support.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from datasets import load_dataset

from ..dataset_interface import DatasetInfo, DatasetInterface, PromptFormatter, Question

_MAX_CHOICE_INDEX = 26


def _format_choice_answer(answer: object) -> str:
    if isinstance(answer, (int, np.integer)) and not isinstance(answer, bool):
        idx = int(answer)
        if 0 <= idx < _MAX_CHOICE_INDEX:
            return chr(ord("A") + idx)
        raise ValueError(f"MMLU answer index out of range: {idx}")

    text = str(answer).strip()
    if text.isdigit():
        idx = int(text)
        if 0 <= idx < _MAX_CHOICE_INDEX:
            return chr(ord("A") + idx)
    return text


def _extract_options(raw_options: object) -> list[str]:
    if isinstance(raw_options, (list, tuple, np.ndarray)):
        return [str(opt) for opt in raw_options]
    return []


def _sample_per_category(
    df: pd.DataFrame,
    category_col: str,
    samples_per_category: int | None,
    seed: int,
) -> pd.DataFrame:
    if not samples_per_category:
        return df

    sampled_dfs = []
    for category in df[category_col].unique():
        category_df = df[df[category_col] == category]
        if len(category_df) > samples_per_category:
            sampled_dfs.append(
                category_df.sample(n=samples_per_category, random_state=seed)
            )
        else:
            sampled_dfs.append(category_df)
    return pd.concat(sampled_dfs)


class MMLUDataset(DatasetInterface):
    """Original MMLU dataset implementation (cais/mmlu)."""

    def __init__(self) -> None:
        self._dataset_cache: pd.DataFrame | None = None
        self._categories_cache: list[str] | None = None

    @property
    def dataset_name(self) -> str:
        return "MMLU"

    @property
    def supports_cot(self) -> bool:
        return False

    def load_dataset(
        self,
        categories: list[str] | None = None,
        samples_per_category: int | None = None,
        seed: int = 42,
    ) -> tuple[list[Question], DatasetInfo]:
        """Load original MMLU dataset."""
        if self._dataset_cache is None:
            dataset = load_dataset("cais/mmlu", "all", split="test")
            self._dataset_cache = pd.DataFrame(dataset)

        df = self._dataset_cache.copy()
        category_col = "subject" if "subject" in df.columns else "category"
        all_categories = sorted(df[category_col].unique().tolist())
        self._categories_cache = all_categories

        if categories:
            df = df[df[category_col].isin(categories)]
            if df.empty:
                valid_categories = ", ".join(all_categories)
                raise ValueError(
                    f"No data found for specified categories. "
                    f"Valid categories are: {valid_categories}"
                )

        df = _sample_per_category(df, category_col, samples_per_category, seed)

        questions = []
        for _, row in df.iterrows():
            raw_options = row["choices"] if "choices" in row else row.get("options")
            category = str(row[category_col])
            question = Question(
                question_id=str(row.get("question_id", f"mmlu_{len(questions)}")),
                category=category,
                question=str(row["question"]),
                options=_extract_options(raw_options),
                correct_answer=_format_choice_answer(row["answer"]),
                cot_content=None,
                metadata={
                    "source": "MMLU",
                    "subject": category,
                },
            )
            questions.append(question)

        dataset_info = DatasetInfo(
            name="MMLU",
            description="Massive Multitask Language Understanding",
            categories=list(df[category_col].unique()),
            total_questions=len(questions),
            format_type="multiple_choice",
            difficulty_level="undergraduate",
        )

        return questions, dataset_info

    def get_available_categories(self) -> list[str]:
        """Get all available MMLU subject categories."""
        if self._categories_cache is None:
            self.load_dataset()
        return self._categories_cache or []

    def format_prompt(self, question: Question, prompt_style: str = "plain") -> str:
        """Format MMLU question into prompt."""
        if prompt_style == "plain":
            return PromptFormatter.format_plain_prompt(
                question.question, question.options
            )
        if prompt_style == "cot":
            return PromptFormatter.format_cot_prompt(
                question.question, question.options
            )
        if prompt_style == "explicit_cot":
            return PromptFormatter.format_explicit_cot_prompt(
                question.question, question.options, question.cot_content
            )
        raise ValueError(f"Unknown prompt style: {prompt_style}")


class MMLUProDataset(DatasetInterface):
    """MMLU-Pro dataset implementation (TIGER-Lab/MMLU-Pro)."""

    def __init__(self) -> None:
        self._dataset_cache: pd.DataFrame | None = None
        self._categories_cache: list[str] | None = None

    @property
    def dataset_name(self) -> str:
        return "MMLU-Pro"

    @property
    def supports_cot(self) -> bool:
        return True

    def load_dataset(
        self,
        categories: list[str] | None = None,
        samples_per_category: int | None = None,
        seed: int = 42,
    ) -> tuple[list[Question], DatasetInfo]:
        """Load MMLU-Pro dataset."""
        if self._dataset_cache is None:
            dataset = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
            self._dataset_cache = pd.DataFrame(dataset)

        df = self._dataset_cache.copy()
        all_categories = sorted(df["category"].unique().tolist())
        self._categories_cache = all_categories

        if categories:
            df = df[df["category"].isin(categories)]
            if df.empty:
                valid_categories = ", ".join(all_categories)
                raise ValueError(
                    f"No data found for specified categories. "
                    f"Valid categories are: {valid_categories}"
                )

        df = _sample_per_category(df, "category", samples_per_category, seed)

        questions = []
        for _, row in df.iterrows():
            question = Question(
                question_id=str(row.get("question_id", f"mmlu_pro_{len(questions)}")),
                category=str(row["category"]),
                question=str(row["question"]),
                options=_extract_options(row.get("options")),
                correct_answer=str(row["answer"]),
                cot_content=(
                    row.get("cot_content") if pd.notna(row.get("cot_content")) else None
                ),
                metadata={
                    "source": "MMLU-Pro",
                    "difficulty": row.get("difficulty", "unknown"),
                },
            )
            questions.append(question)

        dataset_info = DatasetInfo(
            name="MMLU-Pro",
            description="Massive Multitask Language Understanding - Professional",
            categories=list(df["category"].unique()),
            total_questions=len(questions),
            format_type="multiple_choice",
            difficulty_level="undergraduate",
        )

        return questions, dataset_info

    def get_available_categories(self) -> list[str]:
        """Get all available MMLU-Pro categories."""
        if self._categories_cache is None:
            self.load_dataset()
        return self._categories_cache or []

    def format_prompt(self, question: Question, prompt_style: str = "plain") -> str:
        """Format MMLU-Pro question into prompt."""
        if prompt_style == "plain":
            return PromptFormatter.format_plain_prompt(
                question.question, question.options
            )
        if prompt_style == "cot":
            return PromptFormatter.format_cot_prompt(
                question.question, question.options
            )
        if prompt_style == "explicit_cot":
            return PromptFormatter.format_explicit_cot_prompt(
                question.question, question.options, question.cot_content
            )
        raise ValueError(f"Unknown prompt style: {prompt_style}")


def load_mmlu_pro_dataset(
    categories: list[str] | None = None,
    samples_per_category: int | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[str]]:
    """Legacy function for backward compatibility."""
    mmlu_pro = MMLUProDataset()
    questions, dataset_info = mmlu_pro.load_dataset(
        categories, samples_per_category, seed
    )

    records = [
        {
            "question_id": q.question_id,
            "category": q.category,
            "question": q.question,
            "options": q.options,
            "answer": q.correct_answer,
            "cot_content": q.cot_content,
        }
        for q in questions
    ]

    df = pd.DataFrame(records)
    return df, dataset_info.categories
