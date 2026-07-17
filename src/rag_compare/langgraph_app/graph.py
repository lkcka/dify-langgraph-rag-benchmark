"""LangGraph-граф: Generate → Verify → (Correct | END)."""

from __future__ import annotations

import time
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from rag_compare.common.llm_client import LlmClientError, OpenRouterClient
from rag_compare.common.prompts import CORRECT_PROMPT, GENERATE_PROMPT, VERIFY_PROMPT
from rag_compare.common.schemas import (
    ContextParagraph,
    GeneratedAnswer,
    LlmCallStats,
    PipelineInput,
    PipelineOutput,
    SupportingFact,
    VerificationResult,
)


class AgentState(TypedDict):
    """Состояние агентного графа между узлами."""

    input_data: PipelineInput
    generated_answer: GeneratedAnswer | None
    verification: VerificationResult | None
    calls: list[LlmCallStats]
    corrected: bool
    error: str | None


def format_context_text(paragraphs: list[ContextParagraph]) -> str:
    """Сериализация 10 параграфов в формат из DESIGN.md §2."""
    blocks: list[str] = []
    for paragraph in paragraphs:
        header = f"[{paragraph.index}] Title: {paragraph.title}"
        body = "\n".join(paragraph.sentences)
        blocks.append(f"{header}\n{body}")
    return "\n\n".join(blocks)


def _answer_json_for_prompt(answer: GeneratedAnswer) -> str:
    """JSON кандидата без отладочного raw_response."""
    return answer.model_dump_json(exclude={"raw_response"})


async def generate_node(state: AgentState) -> dict[str, object]:
    """Узел Generate: один LLM-вызов → GeneratedAnswer."""
    input_data = state["input_data"]
    context_text = format_context_text(input_data.paragraphs)
    user_prompt = GENERATE_PROMPT["user"].format(
        question=input_data.question,
        context_text=context_text,
    )
    client = OpenRouterClient()
    try:
        answer, stats = await client.complete(
            step="generate",
            system_prompt=GENERATE_PROMPT["system"],
            user_prompt=user_prompt,
            response_model=GeneratedAnswer,
        )
    except LlmClientError as exc:
        return {
            "calls": state["calls"] + [exc.stats],
            "error": str(exc),
        }
    return {
        "generated_answer": answer,
        "calls": state["calls"] + [stats],
        "error": None,
    }


async def verify_node(state: AgentState) -> dict[str, object]:
    """Узел Verify: анти-галлюцинация → VerificationResult."""
    if state.get("error"):
        return {}
    input_data = state["input_data"]
    generated = state["generated_answer"]
    if generated is None:
        return {"error": "generate_node не вернул GeneratedAnswer"}

    context_text = format_context_text(input_data.paragraphs)
    user_prompt = VERIFY_PROMPT["user"].format(
        question=input_data.question,
        context_text=context_text,
        generated_answer_json=_answer_json_for_prompt(generated),
    )
    client = OpenRouterClient()
    try:
        verification, stats = await client.complete(
            step="verify",
            system_prompt=VERIFY_PROMPT["system"],
            user_prompt=user_prompt,
            response_model=VerificationResult,
        )
    except LlmClientError as exc:
        return {
            "calls": state["calls"] + [exc.stats],
            "error": str(exc),
        }
    return {
        "verification": verification,
        "calls": state["calls"] + [stats],
        "error": None,
    }


async def correct_node(state: AgentState) -> dict[str, object]:
    """Узел Correct: одна коррекция → новый GeneratedAnswer."""
    if state.get("error"):
        return {}
    input_data = state["input_data"]
    generated = state["generated_answer"]
    verification = state["verification"]
    if generated is None or verification is None:
        return {"error": "correct_node: нет ответа или верификации"}

    context_text = format_context_text(input_data.paragraphs)
    user_prompt = CORRECT_PROMPT["user"].format(
        question=input_data.question,
        context_text=context_text,
        generated_answer_json=_answer_json_for_prompt(generated),
        verification_rationale=verification.rationale,
    )
    client = OpenRouterClient()
    try:
        corrected_answer, stats = await client.complete(
            step="correct",
            system_prompt=CORRECT_PROMPT["system"],
            user_prompt=user_prompt,
            response_model=GeneratedAnswer,
        )
    except LlmClientError as exc:
        return {
            "calls": state["calls"] + [exc.stats],
            "corrected": True,
            "error": str(exc),
        }
    return {
        "generated_answer": corrected_answer,
        "calls": state["calls"] + [stats],
        "corrected": True,
        "error": None,
    }


def route_after_verify(state: AgentState) -> Literal["correct_node", "__end__"]:
    """Условный переход: valid → END, иначе → correct_node."""
    if state.get("error"):
        return END
    verification = state.get("verification")
    if verification is None or verification.is_valid:
        return END
    return "correct_node"


def build_graph() -> StateGraph:
    """Собрать (ещё не скомпилированный) StateGraph пайплайна."""
    graph = StateGraph(AgentState)
    graph.add_node("generate_node", generate_node)
    graph.add_node("verify_node", verify_node)
    graph.add_node("correct_node", correct_node)

    graph.add_edge(START, "generate_node")
    graph.add_edge("generate_node", "verify_node")
    graph.add_conditional_edges(
        "verify_node",
        route_after_verify,
        {
            "correct_node": "correct_node",
            END: END,
        },
    )
    graph.add_edge("correct_node", END)
    return graph


async def run_langgraph(input_data: PipelineInput) -> PipelineOutput:
    """Скомпилировать граф, прогнать один вопрос, собрать PipelineOutput."""
    compiled = build_graph().compile()
    started = time.perf_counter()
    initial: AgentState = {
        "input_data": input_data,
        "generated_answer": None,
        "verification": None,
        "calls": [],
        "corrected": False,
        "error": None,
    }
    final_state: AgentState = await compiled.ainvoke(initial)
    total_latency_ms = (time.perf_counter() - started) * 1000.0

    calls = list(final_state.get("calls") or [])
    # end-to-end по DESIGN; если wall-clock пустой — сумма latency вызовов
    if total_latency_ms <= 0 and calls:
        total_latency_ms = sum(c.latency_ms for c in calls)

    error = final_state.get("error")
    generated = final_state.get("generated_answer")
    verification = final_state.get("verification")
    corrected = bool(final_state.get("corrected"))
    success = error is None and generated is not None and verification is not None

    final_answer = generated.answer if generated is not None else ""
    final_facts: list[SupportingFact] = (
        list(generated.supporting_facts) if generated is not None else []
    )

    return PipelineOutput(
        question_id=input_data.question_id,
        system="langgraph",
        success=success,
        corrected=corrected,
        final_answer=final_answer,
        final_supporting_facts=final_facts,
        verification=verification,
        calls=calls,
        total_latency_ms=total_latency_ms,
        total_llm_calls=len(calls),
        error=error,
    )
