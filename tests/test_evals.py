"""The eval runner's scoring, with the API and the judge replaced. No database or key needed."""
from evals import run_evals as ev


def fixed_judge(score):
    return lambda question, keywords, answer: ev.JudgeGrade(score=score, reasoning="test")


def replies(answers):
    """Stands in for /ask. An Exception in the table is raised instead of answered."""
    def ask(question):
        answer = answers[question]
        if isinstance(answer, Exception):
            raise answer
        return {"answer": answer, "sources": [1]}
    return ask


def test_refusal_is_found_with_a_curly_apostrophe():
    assert ev.is_refusal("I don\u2019t have enough information to answer that.")
    assert ev.is_refusal("I DON'T KNOW.")
    assert not ev.is_refusal("pgvector stores embeddings in PostgreSQL.")


def test_keyword_coverage_ignores_case():
    assert ev.keyword_coverage("FastAPI runs on Starlette.", ["starlette", "pydantic"]) == 0.5
    assert ev.keyword_coverage("anything", []) == 1.0


def test_a_question_that_could_not_be_asked_is_not_averaged_as_zero():
    dataset = [
        {"question": "good", "expected_keywords": ["tiger"]},
        {"question": "broken", "expected_keywords": ["tiger"]},
    ]
    ask = replies({"good": "A tiger sleeps.", "broken": ConnectionError("API is down")})
    results = [ev.evaluate(item, ask=ask, judge=fixed_judge(4)) for item in dataset]

    summary = ev.summarize(results)
    assert results[1].error == "API is down"
    assert (summary.asked, summary.errors) == (1, 1)
    assert summary.coverage == 1.0
    assert summary.judge == 4


def test_refusals_are_counted_on_the_right_side():
    dataset = [
        {"question": "capital of France?", "should_refuse": True},
        {"question": "train an LLM?", "should_refuse": True},
        {"question": "what is pgvector?", "expected_keywords": ["pgvector"]},
    ]
    ask = replies({
        "capital of France?": "I don't have enough information to answer that.",
        "train an LLM?": "Use a big GPU cluster.",
        "what is pgvector?": "I don't know.",
    })
    judged = []

    def judge(question, keywords, answer):
        judged.append(question)
        return ev.llm_judge(question, keywords, answer)  # a refusal scores 0 without a model call

    summary = ev.summarize([ev.evaluate(item, ask=ask, judge=judge) for item in dataset])
    assert judged == ["what is pgvector?"]
    assert (summary.refused_correctly, summary.should_refuse) == (1, 2)
    assert summary.over_refusals == 1
    assert (summary.coverage, summary.judge) == (0.0, 0)


def test_main_fails_when_a_question_could_not_be_asked(monkeypatch, capsys):
    monkeypatch.setattr(ev, "load_dataset", lambda: [{"question": "q", "should_refuse": True}])
    monkeypatch.setattr(ev, "call_ask", replies({"q": TimeoutError()}))

    assert ev.main() == 1
    output = capsys.readouterr().out
    assert "ERROR: TimeoutError" in output
    assert "Could not ask:              1" in output
