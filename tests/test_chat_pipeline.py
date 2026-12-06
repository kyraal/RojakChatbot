import web_app


def test_live_aspect_detection_handles_normalized_bm_and_rojak():
    assert web_app.detects_aspect("Kain ni panas tak?") == "fabric"
    assert web_app.detects_aspect("Jahitan tak kemas dekat lengan?") == "quality"
    assert web_app.detects_aspect("Saiz M ngam tak?") == "fit"


def test_compound_question_is_answered_as_separate_aspects(monkeypatch):
    monkeypatch.setattr(
        web_app,
        "detects_aspect",
        lambda question, entities=None: "fabric" if "kain" in question.lower() else "quality",
    )

    def fake_single(question, product_context=False, entities=None):
        return {
            "reply": f"Evidence-based answer for {question}",
            "evidence": [{"review": question, "rating": 5}],
            "type": "reviews",
        }

    monkeypatch.setattr(web_app, "_product_answer_single", fake_single)
    result = web_app.product_answer("Kain ni panas tak and jahitan kemas ke?")
    assert "Evidence-based answer for Kain ni panas tak" in result["reply"]
    assert "Evidence-based answer for jahitan kemas ke" in result["reply"]
    assert len(result["evidence"]) == 2
