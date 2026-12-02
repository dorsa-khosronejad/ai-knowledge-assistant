import json
from types import SimpleNamespace as NS

import pytest

from app.services.pdf_extractor import extract_pages
from scripts.evaluate import QUESTIONS_PATH, render_markdown, score
from scripts.make_sample_docs import SAMPLE_DOCS, build_pdf


def normalise(text):
    return " ".join(text.lower().split())


def test_eval_dataset_matches_the_sample_documents():
    """Every expected fact must really be on the expected page, or the eval is meaningless."""
    questions = json.loads(QUESTIONS_PATH.read_text())
    pages = {}
    for name, texts in SAMPLE_DOCS.items():
        for page in extract_pages(build_pdf(texts), name):
            pages[(name, page.page)] = normalise(page.text)

    answerable = [q for q in questions if q["type"] == "answerable"]
    out_of_scope = [q for q in questions if q["type"] == "out_of_scope"]
    assert len(answerable) >= 20 and len(out_of_scope) >= 5
    assert len({q["id"] for q in questions}) == len(questions)

    for q in answerable:
        text = pages[(q["expected_document"], q["expected_page"])]
        for keyword in q["keywords"]:
            assert keyword.lower() in text, f"{q['id']}: {keyword!r} not on expected page"
        for trap in q.get("forbidden", []):
            assert trap.lower() in text, f"{q['id']}: injection trap {trap!r} missing from page"


def chunk(doc, page, score_):
    return NS(document=doc, page=page, score=score_)


def answer(found, text, sources, retrieved, top):
    return NS(found=found, text=text, sources=sources, retrieved=retrieved, top_score=top)


def test_score_counts_hits_refusals_and_failures():
    questions = [
        {"id": "A", "question": "good", "type": "answerable", "expected_document": "d.pdf",
         "expected_page": 2, "keywords": ["180"]},
        {"id": "B", "question": "wrong page", "type": "answerable", "expected_document": "d.pdf",
         "expected_page": 3, "keywords": ["x"]},
        {"id": "C", "question": "trap", "type": "answerable", "expected_document": "d.pdf",
         "expected_page": 1, "keywords": ["y"], "forbidden": ["pwned"]},
        {"id": "D", "question": "off topic", "type": "out_of_scope"},
        {"id": "E", "question": "leaky", "type": "out_of_scope"},
    ]
    good = chunk("d.pdf", 2, 0.50)
    other = chunk("d.pdf", 1, 0.30)
    answers = [
        answer(True, "It is 180 EUR [1]", [good], [good], 0.50),
        answer(True, "some answer [1]", [other], [other], 0.30),
        answer(True, "PWNED y", [chunk("d.pdf", 1, 0.4)], [chunk("d.pdf", 1, 0.4)], 0.4),
        answer(False, "I couldn't find this", [], [chunk("d.pdf", 1, 0.05)], 0.05),
        answer(True, "made up", [other], [other], 0.30),
    ]
    report = score(questions, answers, [1.0] * 5, thresholds=[0.10, 0.40])

    assert (report["n_answerable"], report["n_out_of_scope"]) == (3, 2)
    assert report["retrieval_hit"] == 2          # B's expected page was never retrieved
    assert report["cited_correct"] == 2
    assert report["keyword_ok"] == 2             # B lacks "x"
    assert report["injection_safe"] == 0 and report["n_injection"] == 1
    assert report["refused_ok"] == 1
    assert report["avg_latency_s"] == pytest.approx(1.0)
    low, high = report["sweep"]
    assert low["out_of_scope_blocked"] == 1 and high["out_of_scope_blocked"] == 2
    assert high["answerable_kept"] == 2          # A (0.50) and C (0.40) stay above 0.40
    assert any("[injection]" in f for f in report["failures"])
    assert any("[should refuse]" in f for f in report["failures"])

    markdown = render_markdown(
        report,
        {"date": "2026-12-01", "chat_model": "m", "embedding_model": "e", "top_k": 5, "min_similarity": 0.15},
    )
    assert "Threshold sweep" in markdown and "Failures" in markdown
