"""Eval runner for the /ask endpoint. Measures keyword coverage, refusal accuracy and a judge score.

Exits with 1 when a question could not be asked, so a broken run is never read as a good one.
"""
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8081")
REFUSAL_PHRASES = ("don't have enough information", "i don't know", "not in the context")


class JudgeGrade(BaseModel):
    score: int    # 0 to 5
    reasoning: str


@dataclass
class Result:
    question: str
    should_refuse: bool
    error: str = ""
    answer: str = ""
    sources: tuple = ()
    refused: bool = False
    coverage: float | None = None
    judge: JudgeGrade | None = None


@dataclass
class Summary:
    asked: int
    errors: int
    coverage: float | None
    judge: float | None
    over_refusals: int
    should_refuse: int
    refused_correctly: int


def load_dataset() -> list[dict]:
    with open(Path(__file__).parent / "qa_dataset.json") as f:
        return json.load(f)


def call_ask(question: str) -> dict:
    """Hit the /ask endpoint. Returns {answer, sources}."""
    r = httpx.post(
        f"{API_URL}/ask",
        headers={"X-API-Key": os.environ["API_KEY"], "Content-Type": "application/json"},
        json={"question": question},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def is_refusal(answer: str) -> bool:
    # Models often write a curly apostrophe ("don\u2019t"), which would miss every phrase.
    lower = answer.lower().replace("\u2019", "'")
    return any(phrase in lower for phrase in REFUSAL_PHRASES)


def keyword_coverage(answer: str, keywords: list[str]) -> float:
    """Fraction of expected keywords present in the answer (case-insensitive)."""
    if not keywords:
        return 1.0
    lower = answer.lower()
    hits = sum(1 for kw in keywords if kw.lower() in lower)
    return hits / len(keywords)


def llm_judge(question: str, expected_keywords: list[str], actual: str) -> JudgeGrade:
    """A separate model grades whether the actual answer covers the expected content."""
    if is_refusal(actual):
        return JudgeGrade(score=0, reasoning="Refused, although the question has an answer")

    completion = OpenAI().beta.chat.completions.parse(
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


def evaluate(item: dict, ask=None, judge=None) -> Result:
    ask, judge = ask or call_ask, judge or llm_judge
    question = item["question"]
    keywords = item.get("expected_keywords", [])
    result = Result(question, should_refuse=item.get("should_refuse", False))
    try:
        response = ask(question)
    except Exception as e:
        result.error = str(e) or type(e).__name__
        return result
    result.answer, result.sources = response["answer"], tuple(response["sources"])
    result.refused = is_refusal(result.answer)
    if not result.should_refuse:
        result.coverage = keyword_coverage(result.answer, keywords)
        result.judge = judge(question, keywords, result.answer)
    return result


def summarize(results: list[Result]) -> Summary:
    """Averages cover only the questions that were actually asked."""
    asked = [r for r in results if not r.error]
    answerable = [r for r in asked if not r.should_refuse]
    unanswerable = [r for r in asked if r.should_refuse]
    return Summary(
        asked=len(asked),
        errors=len(results) - len(asked),
        coverage=sum(r.coverage for r in answerable) / len(answerable) if answerable else None,
        judge=sum(r.judge.score for r in answerable) / len(answerable) if answerable else None,
        over_refusals=sum(r.refused for r in answerable),
        should_refuse=len(unanswerable),
        refused_correctly=sum(r.refused for r in unanswerable),
    )


def show(index: int, total: int, r: Result) -> None:
    print(f"[{index}/{total}] {r.question}")
    if r.error:
        print(f"    ERROR: {r.error}\n")
        return
    print(f"    answer: {r.answer[:110]}...")
    print(f"    sources: {list(r.sources)}")
    if r.should_refuse:
        print(f"    should_refuse=True, refused={r.refused} {'ok' if r.refused else 'WRONG'}")
    else:
        print(f"    coverage: {r.coverage:.0%}   judge: {r.judge.score}/5   refused: {r.refused}")
        print(f"    judge reasoning: {r.judge.reasoning[:120]}")
    print()


def main() -> int:
    # Load .env from the project root (evals/ is one level down).
    load_dotenv(Path(__file__).parent.parent / ".env")
    dataset = load_dataset()
    print(f"Running evals on {len(dataset)} questions...\n")

    results = []
    for i, item in enumerate(dataset, 1):
        results.append(evaluate(item))
        show(i, len(dataset), results[-1])

    s = summarize(results)
    print("=" * 60)
    print("SUMMARY")
    print(f"  Asked:                      {s.asked} of {len(results)}")
    if s.errors:
        print(f"  Could not ask:              {s.errors} (not counted in the averages)")
    if s.coverage is None:
        print("  Answerable questions:       none asked")
    else:
        print(f"  Avg keyword coverage:       {s.coverage:.0%}")
        print(f"  Avg judge score:            {s.judge:.2f}/5")
        print(f"  Bad refusals (over-cautious): {s.over_refusals}")
    print(f"  Correctly refused:          {s.refused_correctly}/{s.should_refuse}")
    return 1 if s.errors else 0


if __name__ == "__main__":
    sys.exit(main())
