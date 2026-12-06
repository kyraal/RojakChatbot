# RojakChatbot — Malaysian Rojak Product Enquiry Assistant

A local e-commerce customer-support prototype for answering product-experience questions using a customer-review knowledge base. Users can type or record questions in English, Bahasa Melayu or mixed Malaysian Rojak. The system retrieves supporting reviews and displays the original evidence rather than inventing seller policies.

## Run locally

Use Python 3.11:

```bash
cd ~/RojakChatbot
python3 -m venv venv311
source venv311/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
python3 web_app.py
```

Open `http://127.0.0.1:8765`. The admin dashboard is at `http://127.0.0.1:8765/admin`.

The first voice transcription downloads the Malaysian Whisper model from Hugging Face. A working internet connection is required for that first download.

## User workflow

1. Select the Baju Melayu collection.
2. Ask a question by typing or recording it.
3. For voice input, review and edit the transcript in the message box, then press Send.
4. The chatbot predicts the enquiry aspect, retrieves relevant customer reviews and displays evidence.
5. Users can submit corrections. Corrections remain pending until an admin reviews and approves them.

## Live NLP pipeline

- **Preprocessing and Rojak normalisation:** text cleaning, curated typo correction, approved vocabulary mappings and word/character features.
- **Aspect classification:** word- and character-level TF-IDF with Logistic Regression. The hybrid decision path uses confidence-aware rule/entity fallbacks.
- **Named Entity Recognition:** spaCy multilingual NER with an EntityRuler augmentation for domain entities (PRODUCT, COLOUR, SIZE, MATERIAL and PLATFORM). The statistical model must be trained locally with `python3 train_ner.py`; otherwise only the EntityRuler fallback is active.
- **Knowledge-based retrieval:** word and character TF-IDF vectors with cosine similarity rank the review corpus. Original review text and ratings are retained as evidence.
- **Human-in-the-loop learning:** pending feedback is not used for training. Only admin-approved aspect annotations and vocabulary mappings are incorporated.
- **Response generation:** controlled response templates summarise retrieved evidence. This is not an LLM and does not generate verified store-policy facts.
- **Speech-to-text:** Hugging Face Transformers loads `mesolitica/malaysian-whisper-base`; PyAV decodes browser-recorded audio and resamples it to 16 kHz mono before transcription.
- **Supplementary review analysis:** sentiment is evaluated against star-rating-derived proxy labels; LDA topics are exploratory and require human interpretation. These are dashboard analyses, not the core answering model.

## Evaluation

Run the automated tests:

```bash
python3 -m pytest -q
```

Train and evaluate the statistical NER model:

```bash
python3 train_ner.py
```

The admin dashboard compares rule-based, supervised and hybrid aspect classification on the fixed `data/aspect_test_set.csv` and evaluates retrieval against `data/retrieval_test_set.csv`. These are starter evaluation sets and must be expanded and independently checked with unseen classmate examples before reporting general performance.

For STT, prepare manually corrected reference transcripts for the same recordings and report Word Error Rate (WER), transcription latency and performance across English, BM and code-switched speech. Do not claim that the model understands all Rojak varieties without this testing.

## Dataset scope and limitations

- `data/dataset.csv` contains 450 customer reviews from the Pheiying Malaysian Rojak review dataset. The review corpus represents a W Baju Melayu collection.
- The storefront product cards and sample orders are simulated. The review dataset is not tagged to those individual storefront items, so review evidence must not be presented as verified product-specific facts.
- The review corpus is not a complete FAQ or seller-policy database. The chatbot cannot verify stock, exact product specifications, refunds, return windows or real-time order status beyond the local simulated order records.
- The language profile is a lexical-marker estimate, not gold-standard language identification.
- The NER training corpus and aspect test set are small starter datasets. Report their sample sizes and measured metrics; do not present them as representative of all Malaysian Rojak.
- Rating-derived sentiment is a proxy label and may not match the sentiment expressed in the review text.
- The local admin workflow is intended for classroom demonstration. Do not expose the unauthenticated local admin endpoint publicly.

## Repository structure

- `web_app.py` — local HTTP server, chat API and Whisper endpoint
- `learning.py` — Rojak vocabulary, typo handling, aspect classifier, feedback approval and evaluation
- `nlp_engine.py` — review preprocessing, TF-IDF retrieval, sentiment and LDA
- `rojak_ner.py` / `ner_training_data.py` / `train_ner.py` — domain NER and training
- `web/` — storefront and admin UI
- `data/dataset.csv` — customer-review knowledge base
- `data/aspect_test_set.csv` — starter aspect-classification test set
- `data/retrieval_test_set.csv` — query-to-review relevance judgements
