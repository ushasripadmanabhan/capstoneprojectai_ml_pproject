import json
import os
import re
from typing import Literal, TypedDict
import requests
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, ValidationError

try:
    from support_assistant.ingest import retrieve_top_k
    from support_assistant.prompt_template import build_grounded_prompt
except ModuleNotFoundError:
    from ingest import retrieve_top_k
    from prompt_template import build_grounded_prompt

POLICY_KEYWORDS = (
    "delivery",
    "return",
    "refund",
    "membership",
    "tracking",
    "cancel",
    "gift card",
    "support hours",
)


class AssistantResponse(BaseModel):
    answer: str
    sources: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class GraphState(TypedDict):
    query: str
    intent: Literal["policy_question", "general_question"]
    retrieved_chunks: list[dict]
    response: dict


def is_mock_llm() -> bool:
    """Default (unset or '1') is deterministic offline mock mode."""
    val = os.getenv("MOCK_LLM", "1").strip().lower()
    return val not in {"0", "false", "no"}


def _call_external_llm(prompt: str) -> str:
    """Optional MOCK_LLM=0 extension using Groq API (or another OpenAI-compatible endpoint)."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "MOCK_LLM=0 is set, but GROQ_API_KEY is not configured.")

    model = os.getenv("LLM_MODEL", "llama-3.1-8b-instant").strip()
    url = os.getenv(
        "LLM_API_URL", "https://api.groq.com/openai/v1/chat/completions").strip()

    resp = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def _extract_json_payload(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    fenced = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    return json.loads(cleaned)


def _generate_validated_llm_response(base_prompt: str, fallback_sources: list[str]) -> AssistantResponse:
    """Call real LLM (MOCK_LLM=0) and retry up to 2 additional times (3 total) on schema error."""
    prompt = base_prompt
    max_attempts = 3  # initial attempt + up to 2 retries
    last_error: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            raw_output = _call_external_llm(prompt)
            parsed = _extract_json_payload(raw_output)
            return AssistantResponse.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError, KeyError, TypeError, requests.RequestException) as exc:
            last_error = exc
            prompt = (
                f"{base_prompt}\n\nCorrection attempt {attempt}: Your previous response did not match "
                "the required JSON schema {'answer': str, 'sources': list[str], 'confidence': float 0..1}. "
                "Return strictly valid JSON only."
            )

    return AssistantResponse(
        answer=f"Unable to generate a schema-valid response after retries: {last_error}",
        sources=fallback_sources,
        confidence=0.0,
    )


def classify_intent(state: GraphState) -> dict:
    query = state["query"]
    if is_mock_llm():
        lowered = query.lower()
        matched = any(kw in lowered for kw in POLICY_KEYWORDS)
        intent: Literal["policy_question", "general_question"] = (
            "policy_question" if matched else "general_question"
        )
        return {"intent": intent}

    classify_prompt = (
        "Classify the user query as strictly 'policy_question' (about Zepto delivery, returns, refunds, "
        "membership, tracking, cancellation, gift cards, or support hours) or 'general_question'. "
        f"Reply with one label only.\nQuery: {query}"
    )
    try:
        label = _call_external_llm(classify_prompt).strip().lower()
        intent = "policy_question" if "policy_question" in label else "general_question"
    except Exception:
        lowered = query.lower()
        intent = "policy_question" if any(
            kw in lowered for kw in POLICY_KEYWORDS) else "general_question"
    return {"intent": intent}


def retrieve_and_answer(state: GraphState) -> dict:
    chunks = retrieve_top_k(state["query"], k=3)
    chunk_ids = [c["id"] for c in chunks]

    if is_mock_llm():
        top_text = chunks[0]["text"] if chunks else ""
        snippet = top_text[:200]
        validated = AssistantResponse(
            answer=f"Based on the retrieved context: {snippet}",
            sources=chunk_ids,
            confidence=1.0,
        )
        return {
            "retrieved_chunks": chunks,
            "response": validated.model_dump(),
        }

    prompt = build_grounded_prompt(question=state["query"], chunks=chunks)
    validated = _generate_validated_llm_response(
        prompt, fallback_sources=chunk_ids)
    return {
        "retrieved_chunks": chunks,
        "response": validated.model_dump(),
    }


def direct_answer(state: GraphState) -> dict:
    if is_mock_llm():
        validated = AssistantResponse(
            answer="I can only answer questions about Zepto policies right now.",
            sources=[],
            confidence=1.0,
        )
        return {
            "retrieved_chunks": [],
            "response": validated.model_dump(),
        }

    general_prompt = (
        "Answer the user's general question concisely and helpfully without claiming Zepto policy details:\n"
        f"{state['query']}"
    )
    validated = _generate_validated_llm_response(
        general_prompt, fallback_sources=[])
    return {
        "retrieved_chunks": [],
        "response": validated.model_dump(),
    }


def route_by_intent(state: GraphState) -> Literal["retrieve_and_answer", "direct_answer"]:
    if state.get("intent") == "policy_question":
        return "retrieve_and_answer"
    return "direct_answer"


def build_support_graph():
    builder = StateGraph(GraphState)
    builder.add_node("classify_intent", classify_intent)
    builder.add_node("retrieve_and_answer", retrieve_and_answer)
    builder.add_node("direct_answer", direct_answer)

    builder.add_edge(START, "classify_intent")
    builder.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {
            "retrieve_and_answer": "retrieve_and_answer",
            "direct_answer": "direct_answer",
        },
    )
    builder.add_edge("retrieve_and_answer", END)
    builder.add_edge("direct_answer", END)

    return builder.compile()


support_graph = build_support_graph()


def run_assistant(query: str) -> AssistantResponse:
    final_state = support_graph.invoke(
        {
            "query": query,
            "intent": "general_question",
            "retrieved_chunks": [],
            "response": {},
        }
    )
    return AssistantResponse.model_validate(final_state["response"])


if __name__ == "__main__":
    print("Policy test:", run_assistant(
        "What is the delivery fee and time?").model_dump())
    print("General test:", run_assistant("What is 2 + 2?").model_dump())
