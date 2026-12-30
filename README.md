# AutoFlow.AI — Local LLM & Self-Healing RPA Email Triage

AutoFlow.AI is a local-first email triage and automated unsubscription tool built with **Python**, **Streamlit**, **Ollama (`phi4-mini:latest`)**, **Playwright**, and the **Google Gmail API**.

Instead of relying on brittle keyword rules or sending email content to third-party cloud LLM APIs, AutoFlow.AI classifies messages locally and runs an AI-guided Playwright browser worker (with nested iFrame traversal and self-healing fallback selectors) to handle inconsistent unsubscribe pages.

## Key Features
- **Secure Gmail Ingestion (Read-Only):** Authenticates locally via Google OAuth 2.0 (`gmail.readonly`), filters messages by an inclusive date range (defaulting to the last 30 days) and scan depth (`1–100`), and decodes plain-text multipart bodies.
- **Local Semantic Classification:** Runs Microsoft's `phi4-mini:latest` model locally through Ollama to classify emails into 9 categories (`OFFICIAL`, `PROMOTIONAL`, `JUNK`, `FINANCIAL`, `SECURITY`, `SYSTEM`, `TRANSACTIONAL`, `SOCIAL`, `OTHER`) with a normalized `0.0–1.0` confidence score.
- **Confidence-Gated Adaptive RPA:** Launches `unsub_worker.py` only when an email matches the selected target categories and meets the confidence threshold (default `0.70`). Passes target URLs as JSON, checks HTTP 404 responses and visible page text, asks the local LLM for the opt-out button text, inspects nested iFrames, and falls back to pattern-based self-healing selectors (`Unsubscribe`) when needed.
- **Audit Logging & Visual Analytics:** Persists every decision to SQLite (`autoflow_metrics.db`), appends worker outcomes with headers to daily CSV logs (`logs/log_YYYY-MM-DD.csv`), and generates four Matplotlib/Seaborn charts in `reports/`:
  - `reports/intent_distribution.png`
  - `reports/model_confidence.png`
  - `reports/top_senders.png`
  - `reports/rpa_governance.png`

## Project Structure
```text
├── main.py              # Streamlit UI, Gmail API client, Ollama triage, SQLite logger & charts
├── unsub_worker.py      # Async Playwright + Ollama browser worker with self-healing fallbacks
├── requirements.txt     # Python dependencies
├── .gitignore           # Excludes credentials, tokens, database, logs & generated charts
└── README.md
```

## Tech Stack
- **Language:** Python 3.10+
- **UI & Analytics:** Streamlit, Pandas, Matplotlib, Seaborn
- **Local LLM:** Ollama (`phi4-mini:latest`)
- **Browser Automation:** Playwright (Chromium)
- **Email Integration:** Google Gmail API (OAuth 2.0)
- **Storage & Logging:** SQLite (`autoflow_metrics.db`) & CSV (`logs/`)

## Configuration (Optional Environment Variables)
All runtime defaults work out of the box and can be overridden without editing code:

| Variable | Default | Used In | Description |
| :--- | :--- | :--- | :--- |
| `OLLAMA_MODEL` | `phi4-mini:latest` | `main.py`, `unsub_worker.py` | Local Ollama model tag |
| `OLLAMA_HOST` | `http://localhost:11434` | `main.py`, `unsub_worker.py` | Ollama server base URL |
| `CONFIDENCE_THRESHOLD` | `0.70` | `main.py` | Minimum score (`0.0–1.0`) to trigger RPA |
| `PLAYWRIGHT_HEADLESS` | `false` | `unsub_worker.py` | Set to `true` to hide the Chromium window |

## Setup Instructions

### 1. Clone the Repository & Create a Virtual Environment
```bash
git clone [https://github.com/Abinand-Shaji/AutoFlow-AI.git](https://github.com/Abinand-Shaji/AutoFlow-AI.git)
cd AutoFlow-AI
python -m venv venv

# Windows (PowerShell)
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2. Install Python Dependencies & Chromium
```bash
pip install -r requirements.txt
playwright install chromium
```

### 3. Install Ollama & Pull the Local Model
Install [Ollama](https://ollama.com/), make sure the service is running locally on `http://localhost:11434`, and download the model (model weights are not stored in this repository):
```bash
ollama pull phi4-mini:latest
ollama list
```

### 4. Add Your Own Gmail API Credentials (`credentials.json`)
1. Open the [Google Cloud Console](https://console.cloud.google.com/) and create a project.
2. Enable the **Gmail API** in the API Library.
3. Under **Google Auth platform > Branding**, configure the OAuth consent screen, then add your Gmail address as a test user under **Audience**.
4. Under **Google Auth platform > Clients > Create Client**, choose **Desktop app**, and download the JSON file.
5. Rename it to `credentials.json` and place it next to `main.py`.

### 5. Run the Application
```bash
streamlit run main.py
```
On the first run (or after clicking **Login to Gmail**), a browser tab opens to approve read-only Gmail access. Once authorized, `token.json` and `autoflow_metrics.db` are created automatically in your local directory.

## Manual Worker CLI Usage
You can also invoke the Playwright worker directly for debugging a single URL or semicolon-delimited list:
```bash
python unsub_worker.py process_unsub "[https://example.com/unsubscribe](https://example.com/unsubscribe)"
```

## Privacy & Operational Limits
- **Local-only runtime files:** `credentials.json`, `token.json`, `autoflow_metrics.db`, `logs/`, and `reports/` are excluded via `.gitignore`—never commit them to a public repository.
- **Security walls:** The worker does not bypass CAPTCHAs, multi-factor login screens, or authentication portals; those links are logged for manual review.
- **Scope:** Designed for a single local Gmail profile using `gmail.readonly`.

## License
MIT License (add a `LICENSE` file if you want to publish the full license text).