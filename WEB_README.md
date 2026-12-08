# RojakChatbot HTML application

Run from the repository root with Python 3.11:

```bash
source venv311/bin/activate
python3 -m pip install -r requirements.txt
python3 web_app.py
```

Open `http://127.0.0.1:8765`. The admin dashboard is at `/admin`.
The terminal prints the password for that run. You can set `ROJAK_ADMIN_PASSWORD` before startup to choose one. Guest and Admin pages both have a route back to the login screen.

## Active application

- `web/index.html`, `web/styles.css` and `web/app.js` provide the storefront and chat UI.
- `web_app.py` serves the site and exposes the chat, feedback and speech transcription endpoints.
- `learning.py` provides Rojak normalization, aspect classification, approved vocabulary learning and classifier evaluation.
- `nlp_engine.py` provides TF-IDF review retrieval, sentiment analysis and LDA topic analysis.
- `rojak_ner.py` provides domain entity extraction through spaCy NER and EntityRuler patterns.
- Catalogue colour choices come from `web_app.py` and are separate from review evidence. Likely typos are confirmed before answering; helpfulness feedback appears after answers.

## Voice input

The browser records audio with MediaRecorder. The server decodes it with PyAV, resamples it to 16 kHz mono and sends it to `mesolitica/malaysian-whisper-base` through Hugging Face Transformers. Language is not forced. The transcript is placed in the message box for review/editing; the user must press Send.

The first transcription downloads the model from Hugging Face. A working internet connection is required for the initial download. Code-switched English/BM/Rojak accuracy must be measured using manually corrected reference transcripts; do not assume perfect transcription.
The mic panel shows sound-responsive bars while recording, an animated processing state while Whisper works, and the editable transcript once ready.

## Data and simulation limits

The 450-review dataset describes a Baju Melayu collection and is not tagged to each simulated storefront product. Product cards, prices and the two order records are classroom demo data. The chatbot must not present review evidence as verified product-specific specifications, seller policy, refunds or real-world tracking information.
