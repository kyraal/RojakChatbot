"""Train a compact spaCy NER model for the Rojak e-commerce domain.

Run: python train_ner.py
The saved model is local under models/rojak_ner and is not committed to Git.
"""
from __future__ import annotations

import random
import shutil
from pathlib import Path

import spacy
from spacy.training import Example
from spacy.util import minibatch

from ner_training_data import LABELS, TRAIN_TEXTS, DEV_TEXTS, TEST_TEXTS, convert

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "models" / "rojak_ner"
BEST_OUTPUT = ROOT / "models" / "rojak_ner_best_tmp"


def main():
    train_rows = convert(TRAIN_TEXTS)
    dev_rows = convert(DEV_TEXTS)
    test_rows = convert(TEST_TEXTS)
    nlp = spacy.blank("xx")  # multilingual tokenizer; domain NER learns the entity labels
    ner = nlp.add_pipe("ner")
    for label in LABELS:
        ner.add_label(label)

    train_examples = [Example.from_dict(nlp.make_doc(text), annotation) for text, annotation in train_rows]
    dev_examples = [Example.from_dict(nlp.make_doc(text), annotation) for text, annotation in dev_rows]
    test_examples = [Example.from_dict(nlp.make_doc(text), annotation) for text, annotation in test_rows]

    optimizer = nlp.initialize(lambda: train_examples)
    random.seed(42)
    BEST_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(BEST_OUTPUT, ignore_errors=True)
    best_dev_f1 = -1.0
    for epoch in range(35):
        random.shuffle(train_examples)
        losses = {}
        for batch in minibatch(train_examples, size=8):
            nlp.update(batch, sgd=optimizer, drop=0.25, losses=losses)
        if (epoch + 1) % 5 == 0:
            scores = nlp.evaluate(dev_examples)
            dev_f1 = float(scores.get("ents_f", 0.0))
            print(
                f"Epoch {epoch + 1:02d} | loss={sum(losses.values()):.3f} "
                f"| dev P={scores.get('ents_p', 0):.3f} "
                f"R={scores.get('ents_r', 0):.3f} F1={dev_f1:.3f}"
            )
            # Select the checkpoint using dev data only; the test set stays
            # untouched until model selection is complete.
            if dev_f1 > best_dev_f1:
                best_dev_f1 = dev_f1
                shutil.rmtree(BEST_OUTPUT, ignore_errors=True)
                nlp.to_disk(BEST_OUTPUT)

    nlp = spacy.load(BEST_OUTPUT)
    shutil.rmtree(BEST_OUTPUT, ignore_errors=True)
    final_scores = nlp.evaluate(test_examples)
    print(
        f"Held-out NER test | P={final_scores.get('ents_p', 0):.3f} "
        f"R={final_scores.get('ents_r', 0):.3f} F1={final_scores.get('ents_f', 0):.3f}"
    )
    # Per-label scores reveal whether aggregate performance hides a weak class.
    for label, metrics in final_scores.get("ents_per_type", {}).items():
        print(
            f"  {label:<10} P={metrics.get('p', 0):.3f} "
            f"R={metrics.get('r', 0):.3f} F1={metrics.get('f', 0):.3f}"
        )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nlp.to_disk(OUTPUT)
    print(f"Saved spaCy NER model to: {OUTPUT}")
    print("This is a small starter corpus, not production-level evidence.")
    print("Add independently annotated English/BM/Rojak examples; keep the test split untouched.")
    print("Restart web_app.py after training so rojak_ner.py loads the saved model.")


if __name__ == "__main__":
    main()
