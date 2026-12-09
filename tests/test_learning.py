import learning


def test_typo_suggestions_use_only_the_explicit_dictionary():
    assert learning.suggest_typo("kain ni kurang selesa") is None
    assert learning.suggest_typo("wanna check this") is None
    suggestion = learning.suggest_typo("matarial ni lembut")
    assert suggestion["corrected"] == "material"


def test_negation_is_preserved():
    text = learning.normalize_rojak("Kain ni tak panas, comfy tak?")
    assert "tak" in text
    assert "fabric" in text


def test_seed_classifier_recognises_common_rojak_questions():
    assert learning.predict_aspect("Kain ni panas tak?")["aspect"] == "fabric"
    assert learning.predict_aspect("Saiz dia ngam ke?")["aspect"] == "fit"
    assert learning.predict_aspect("Jahitan nampak sloppy ke?")["aspect"] == "quality"


def test_feedback_requires_human_approval(tmp_path, monkeypatch):
    monkeypatch.setattr(learning, "DB_PATH", tmp_path / "learning.db")
    feedback_id = learning.submit_feedback("parcel aku stuck", "It is delayed", "delivery")
    assert len(learning.feedback_rows("pending")) == 1
    assert len(learning.feedback_rows("approved")) == 0
    learning.review_feedback(feedback_id, "approved", "delivery", "stuck", "delivery")
    assert learning.feedback_rows("approved")[0]["id"] == feedback_id
    assert learning.vocabulary()["stuck"] == "delivery"


def test_unapproved_correction_does_not_enter_training(tmp_path, monkeypatch):
    monkeypatch.setattr(learning, "DB_PATH", tmp_path / "learning.db")
    before, _ = learning.training_data()
    learning.submit_feedback("colour very cun", "Looks beautiful", "colour")
    after, _ = learning.training_data()
    assert len(after) == len(before)


def test_fixed_test_set_has_all_aspects_and_no_seed_duplicates():
    examples = learning.load_test_examples()
    assert len(examples) >= 30
    assert set(label for _, label in examples) == set(learning.ASPECTS)
    assert not set(question for question, _ in examples).intersection(question for question, _ in learning.SEED_EXAMPLES)


def test_evaluation_compares_baseline_and_learned_model(tmp_path, monkeypatch):
    monkeypatch.setattr(learning, 'DB_PATH', tmp_path / 'learning.db')
    result = learning.evaluate_classifier()
    assert result['test_examples'] >= 30
    assert {'accuracy', 'macro_f1'} <= set(result['baseline'])
    assert {'accuracy', 'macro_precision', 'macro_recall', 'macro_f1'} <= set(result['learned'])
    assert len(result['confusion_matrix']) == len(learning.ASPECTS)
    assert set(result['three_models']) == {'rule_based', 'supervised', 'hybrid'}
    for model_result in result['three_models'].values():
        assert 0.0 <= model_result['accuracy'] <= 1.0
        assert 0.0 <= model_result['macro_f1'] <= 1.0
    assert learning.summary()['latest_evaluation'] is not None


def test_classifier_character_features_tolerate_a_small_typo():
    assert learning.predict_aspect("kaim ni panas tak")["aspect"] == "fabric"


def test_approved_rojak_vocabulary_adds_retrieval_anchor(tmp_path, monkeypatch):
    monkeypatch.setattr(learning, "DB_PATH", tmp_path / "learning.db")
    before = learning.normalize_rojak("syok gila")
    assert "stitching" not in before
    feedback_id = learning.submit_feedback("syok gila jahitan", "The stitching is neat", "quality")
    learning.review_feedback(feedback_id, "approved", "quality", "syok", "quality")
    after = learning.normalize_rojak("syok gila")
    assert "stitching" in after
    assert "quality" in after
