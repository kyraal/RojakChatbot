# RojakChatbot — Malaysian Rojak Product Enquiry Assistant

A local e-commerce customer-support prototype for answering product-experience questions using a customer-review knowledge base. Users can type or record questions in English, Bahasa Melayu or mixed Malaysian Rojak. The system retrieves supporting reviews and displays the original evidence rather than inventing seller policies.

## Run locally

Use Python 3.11:

```powershell
# Windows PowerShell, from this extracted project folder
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe web_app.py
```

On macOS/Linux:

```bash
python3 -m venv venv311
source venv311/bin/activate
python3 -m pip install -r requirements.txt
python3 web_app.py
```

Open `http://127.0.0.1:8765` and choose Guest or Admin. The server prints a fresh admin password in the terminal at startup. To use your own password, set `ROJAK_ADMIN_PASSWORD` before starting the server (for example, `$env:ROJAK_ADMIN_PASSWORD = "your-password"` in PowerShell). The admin dashboard and its APIs require sign-in; **Back to login** signs out.

The first voice transcription downloads the Malaysian Whisper model from Hugging Face. A working internet connection is required for that first download.

## User workflow

1. Browse the women's Baju Kurung and kurta collection; select a listed colour.
2. Ask a question by typing or recording it.
3. For voice input, review and edit the transcript in the message box, then press Send.
4. The chatbot confirms likely domain-word typos before answering, predicts the enquiry aspect, retrieves relevant customer reviews and displays evidence.
5. Users can submit corrections. Corrections remain pending until an admin reviews and approves them.

## Live NLP pipeline

- **Preprocessing and Rojak normalisation:** text cleaning, curated typo correction, approved vocabulary mappings and word/character features.
- **Spelling confirmation:** likely domain typos such as `sze` → `size` are shown to the customer before an answer; valid terms are left alone.
- **Aspect classification:** word- and character-level TF-IDF with Logistic Regression. The hybrid decision path uses confidence-aware rule/entity fallbacks.
- **Named Entity Recognition:** spaCy multilingual NER with an EntityRuler augmentation for domain entities (PRODUCT, COLOUR, SIZE, MATERIAL and PLATFORM). The statistical model must be trained locally with `python3 train_ner.py`; otherwise only the EntityRuler fallback is active.
- **Knowledge-based retrieval:** word and character TF-IDF vectors with cosine similarity rank the review corpus. Original review text and ratings are retained as evidence.
- **Human-in-the-loop learning:** pending feedback is not used for training. Only admin-approved aspect annotations and vocabulary mappings are incorporated.
- **Response generation:** controlled response templates summarise retrieved evidence. This is not an LLM and does not generate verified store-policy facts.
- **Catalogue colours:** the chatbot can list the colour options defined in the simulated product catalogue. The displayed photos show each product's default colour, and colour choices do not imply live stock.
- **Customer tone cues:** explicit complaint phrases in English/BM trigger an empathetic opening. This is a conservative keyword heuristic, not a trained emotion classifier.
- **Answer feedback:** a language-appropriate helpfulness prompt appears after an answer; choosing No opens the correction form. Topic alternatives appear only when the assistant asks for clarification.
- **Speech-to-text:** Hugging Face Transformers loads `mesolitica/malaysian-whisper-base`; PyAV decodes browser-recorded audio and resamples it to 16 kHz mono before transcription.
- **Supplementary review analysis:** sentiment is evaluated against star-rating-derived proxy labels; LDA topics are exploratory and require human interpretation. The dashboard uses bars and confusion-matrix heatmaps instead of raw JSON.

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
- The admin password protects this local classroom server. It is not a production account system; the server binds only to `127.0.0.1`.
- LDA uses additional mixed-language stopwords, normalized synonyms and representative reviews to improve topic readability. Its unsupervised topics still have no ground-truth accuracy score.

## Repository structure

- `web_app.py` — local HTTP server, chat API and Whisper endpoint
- `learning.py` — Rojak vocabulary, typo handling, aspect classifier, feedback approval and evaluation
- `nlp_engine.py` — review preprocessing, TF-IDF retrieval, sentiment and LDA
- `rojak_ner.py` / `ner_training_data.py` / `train_ner.py` — domain NER and training
- `web/` — storefront and admin UI
- `data/dataset.csv` — customer-review knowledge base
- `data/aspect_test_set.csv` — starter aspect-classification test set
- `data/retrieval_test_set.csv` — query-to-review relevance judgements
