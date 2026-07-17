"""Eval runner for the /ask endpoint. Measures keyword coverage, refusal accuracy, and LLM-judge score."""
import json
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

# Load .env from project root (evals/ is one level down)
load_dotenv(Path(__file__).parent.parent / ".env")

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8081")
API_KEY = os.environ["API_KEY"]

openai_client = OpenAI()


class JudgeGrade(BaseModel):
    score: int    # 0-5
    reasoning: str


def load_dataset() -> list[dict]:
    with open(Path(__file__).parent / "qa_dataset.json") as f:
        return json.load(f)


def call_ask(question: str) -> dict:
    """Hit the /ask endpoint. Returns {answer, sources}."""
    r = httpx.post(
        f"{API_URL}/ask",
        headers={"X-API-Key": API_KEY, "Content-Type": "application/json"},
        json={"question": question},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def is_refusal(answer: str) -> bool:
    lower = answer.lower()
    return any(phrase in lower for phrase in [
        "don't have enough information",
        "i don't know",
        "not in the context",
    ])


def keyword_coverage(answer: str, keywords: list[str]) -> float:
    """Fraction of expected keywords present in the answer (case-insensitive)."""
    if not keywords:
        return 1.0
    lower = answer.lower()
    hits = sum(1 for kw in keywords if kw.lower() in lower)
    return hits / len(keywords)


def llm_judge(question: str, expected_keywords: list[str], actual: str) -> JudgeGrade:
    """A separate LLM grades whether the actual answer covers the expected content."""
    if is_refusal(actual):
        return JudgeGrade(score=0, reasoning="Model refused (may or may not be correct — check should_refuse separately)")

    completion = openai_client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You grade AI answers. Score 0-5:\n"
                    "5 = fully answers the question, covers all expected key points\n"
                    "3 = partially covers, some key points missing or vague\n"
                    "1 = weakly related\n"
                    "0 = wrong, off-topic, or unhelpful"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n"
                    f"Expected key points: {', '.join(expected_keywords) or '(open-ended)'}\n"
                    f"Actual answer: {actual}"
                ),
            },
        ],
        response_format=JudgeGrade,
    )
    return completion.choices[0].message.parsed


def main():
    dataset = load_dataset()
    print(f"Running evals on {len(dataset)} questions...\n")

    total_coverage = 0.0
    total_judge = 0
    refusal_correct = 0
    refusal_expected = 0
    refusal_actual_but_not_expected = 0
    n = len(dataset)

    for i, item in enumerate(dataset, 1):
        q = item["question"]
        expected_kw = item.get("expected_keywords", [])
        should_refuse = item.get("should_refuse", False)

        try:
            response = call_ask(q)
        except Exception as e:
            print(f"[{i}/{n}] {q}\n    ERROR: {e}\n")
            continue

        answer = response["answer"]
        sources = response["sources"]
        refused = is_refusal(answer)

        coverage = keyword_coverage(answer, expected_kw) if not should_refuse else None
        judge = llm_judge(q, expected_kw, answer) if not should_refuse else None

        # Refusal accounting
        if should_refuse:
            refusal_expected += 1
            if refused:
                refusal_correct += 1
        else:
            if refused:
                refusal_actual_but_not_expected += 1

        print(f"[{i}/{n}] {q}")
        print(f"    answer: {answer[:110]}...")
        print(f"    sources: {sources}")
        if should_refuse:
            print(f"    should_refuse=True → refused={refused} {'✓' if refused else '✗ WRONG'}")
        else:
            print(f"    coverage: {coverage:.0%}   judge: {judge.score}/5   refused: {refused}")
            print(f"    judge reasoning: {judge.reasoning[:120]}")
            total_coverage += coverage
            total_judge += judge.score
        print()

    non_refusal_questions = n - refusal_expected
    print("=" * 60)
    print("SUMMARY")
    print(f"  Non-refusal questions:      {non_refusal_questions}")
    print(f"    Avg keyword coverage:     {(total_coverage / non_refusal_questions):.0%}" if non_refusal_questions else "    (none)")
    print(f"    Avg judge score:          {(total_judge / non_refusal_questions):.2f}/5" if non_refusal_questions else "    (none)")
    print(f"    Bad refusals (over-cautious): {refusal_actual_but_not_expected}")
    print(f"  Should-refuse questions:    {refusal_expected}")
    print(f"    Correctly refused:        {refusal_correct}/{refusal_expected}")


if __name__ == "__main__":
    main()
