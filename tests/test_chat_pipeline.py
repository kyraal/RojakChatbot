import web_app


def test_live_aspect_detection_handles_normalized_bm_and_rojak():
    assert web_app.detects_aspect("Kain ni panas tak?") == "fabric"
    assert web_app.detects_aspect("Jahitan tak kemas dekat lengan?") == "quality"
    assert web_app.detects_aspect("Saiz M ngam tak?") == "fit"


def test_price_question_uses_selected_catalogue_product():
    result = web_app._respond_base("berapa harga", {"kind": "product", "id": "BM-101"})
    assert result["type"] == "catalogue_price"
    assert "RM89.00" in result["reply"]


def test_cod_and_goodbye_have_dedicated_replies():
    cod = web_app._respond_base("COD boleh ke?")
    goodbye = web_app._respond_base("bye")
    assert cod["type"] == "payment_policy"
    assert "COD" in cod["reply"]
    assert goodbye["type"] == "social"
    assert "Goodbye" in goodbye["reply"]


def test_stitching_complaint_does_not_trigger_overall_sentiment(monkeypatch):
    def unexpected_sentiment_answer(language):
        raise AssertionError("A specific stitching complaint is not a corpus-wide sentiment question")
    monkeypatch.setattr(web_app, "sentiment_answer", unexpected_sentiment_answer)
    monkeypatch.setattr(
        web_app, "_respond_base",
        lambda question, context=None: {
            "reply": "Stitching-specific review response",
            "evidence": [], "type": "reviews"
        }
    )
    result = web_app.respond("not happy with the stitching")
    assert result["type"] == "reviews"
    assert "Stitching-specific review response" in result["reply"]


def test_in_transit_demo_order_has_updated_eta():
    assert web_app.ORDERS[0]["eta"] == "12 Dec 2026"


def test_compound_question_is_answered_as_separate_aspects(monkeypatch):
    monkeypatch.setattr(web_app, "detects_aspect", lambda question, entities=None: "fabric" if "kain" in question.lower() else "quality")
    def fake_single(question, product_context=False, entities=None):
        return {"reply": f"Evidence-based answer for {question}", "evidence": [{"review": question, "rating": 5}], "type": "reviews"}
    monkeypatch.setattr(web_app, "_product_answer_single", fake_single)
    result = web_app.product_answer("Kain ni panas tak and jahitan kemas ke?")
    assert "Evidence-based answer for Kain ni panas tak" in result["reply"]
    assert "Evidence-based answer for jahitan kemas ke" in result["reply"]
    assert len(result["evidence"]) == 2
