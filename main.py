import base64
import json
import logging
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import ollama
import pandas as pd
import seaborn as sns
import streamlit as st
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

# ==============================================================================
# 1. SYSTEM CONFIGURATION & LOGGING
# ==============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "autoflow_metrics.db"
CREDENTIALS_PATH = BASE_DIR / "credentials.json"
TOKEN_PATH = BASE_DIR / "token.json"
WORKER_SCRIPT = BASE_DIR / "unsub_worker.py"
CHARTS_DIR = BASE_DIR / "reports"

# AI Engine Parameters (overridable via environment variables)
LLM_MODEL = os.getenv("OLLAMA_MODEL", "phi4-mini:latest")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.70"))

# Gmail Access Permissions
SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]

# Taxonomy Rules & Classification Guidelines
ALLOWED_CATEGORIES = [
    "OFFICIAL",
    "PROMOTIONAL",
    "JUNK",
    "FINANCIAL",
    "SECURITY",
    "SYSTEM",
    "TRANSACTIONAL",
    "SOCIAL",
    "OTHER",
]

UNSUB_URL_KEYWORDS = (
    "unsubscribe",
    "opt-out",
    "optout",
    "manage-preferences",
    "email-preferences",
)

SYSTEM_PROMPT = (
    "You are a professional email classifier. "
    "Respond strictly in the requested format with no preamble."
)


def build_classification_prompt(subject, sender, clean_context):
    """Builds the structured prompt for local LLM classification."""
    return (
        f"Classify this email:\n"
        f"Subject: {subject}\n"
        f"From: {sender}\n"
        f"Snippet: {clean_context}\n"
        f"Rules:\n"
        f" - OFFICIAL = work, client, HR, meetings, business communication\n"
        f" - PROMOTIONAL = newsletters, marketing, offers, onboarding, learning platforms, "
        f"social media notifications, app/platform emails, webinars, feature updates\n"
        f"ALLOWED CATEGORIES: {json.dumps(ALLOWED_CATEGORIES)}\n"
        f"IMPORTANT: Most social media emails and app/platform emails are PROMOTIONAL "
        f"unless clearly SECURITY or TRANSACTIONAL.\n"
        f"FORMAT: [CATEGORY] | [SCORE 0.0-1.0]\n"
    )


st.set_page_config(page_title="AutoFlow.AI | Smart Triage", layout="wide")


# ==============================================================================
# 2. STORAGE & AUDIT LOGGING LAYER (SQLITE)
# ==============================================================================
def init_db():
    """Creates the local SQLite schema if it does not already exist."""
    with closing(sqlite3.connect(DB_PATH)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS email_logs (
                    email_id TEXT PRIMARY KEY,
                    sender TEXT,
                    subject TEXT,
                    category TEXT,
                    confidence REAL,
                    unsub_link TEXT,
                    status TEXT,
                    timestamp TEXT
                )
                """
            )


def log_to_db(email_id, sender, subject, category, confidence, unsub_link, status):
    """Persists each email triage decision and RPA execution outcome."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with closing(sqlite3.connect(DB_PATH)) as conn:
        with conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO email_logs
                (email_id, sender, subject, category, confidence, unsub_link, status, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (email_id, sender, subject, category, confidence, unsub_link or "N/A", status, now),
            )


def query_historical_logs(limit=10):
    """Fetches recent audit entries from the local SQLite database."""
    try:
        with closing(sqlite3.connect(DB_PATH)) as conn:
            cursor = conn.execute(
                "SELECT timestamp, sender, subject, category, status "
                "FROM email_logs ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            )
            return cursor.fetchall()
    except Exception as exc:
        logger.error("Database fetch failed: %s", exc)
        return []


init_db()


# ==============================================================================
# 3. LOCAL LLM INFERENCE LAYER (OLLAMA)
# ==============================================================================
def execute_llm_inference(prompt_text):
    """Sends a classification prompt to the local Ollama service."""
    try:
        client = ollama.Client(host=OLLAMA_HOST)
        response = client.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt_text},
            ],
        )
        return response["message"]["content"]
    except Exception as exc:
        logger.error("Local LLM inference failed: %s", exc)
        return "OTHER | 0.0"


def parse_ai_response(response_text: str):
    """Parses raw LLM output into a validated (category, confidence) tuple."""
    try:
        parts = response_text.strip().split("|")
        raw_cat = parts[0].strip().upper() if len(parts) > 0 else "OTHER"
        category = "".join(filter(str.isalpha, raw_cat))

        if category not in ALLOWED_CATEGORIES:
            category = "OTHER"

        score_match = re.search(r"(\d+\.\d+|\d+)", parts[1]) if len(parts) > 1 else None
        conf = float(score_match.group(1)) if score_match else 0.0

        # Normalize score to 0.0 - 1.0
        if 1.0 < conf <= 10.0:
            conf /= 10.0
        elif conf > 10.0:
            conf /= 100.0

        return category, min(conf, 1.0)
    except Exception:
        return "OTHER", 0.0


# ==============================================================================
# 4. GMAIL INGESTION & PLAYWRIGHT RPA DISPATCHER
# ==============================================================================
def get_gmail_service():
    """Creates an authenticated Gmail API client via local OAuth 2.0 credentials."""
    creds = None
    if TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not CREDENTIALS_PATH.exists():
                raise FileNotFoundError(
                    "Missing credentials.json in the project root folder. "
                    "See README.md for Google Cloud OAuth 2.0 setup steps."
                )
            flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_PATH), SCOPES)
            creds = flow.run_local_server(port=0)

        TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")

    return build("gmail", "v1", credentials=creds)


def get_header_value(headers, target_name, default=""):
    """Looks up an email header value case-insensitively."""
    target_lower = target_name.lower()
    return next((h["value"] for h in headers if h["name"].lower() == target_lower), default)


def get_full_body(msg):
    """Decodes plain-text content from multipart base64 email payloads."""
    try:
        payload = msg.get("payload", {})
        parts = payload.get("parts", [])
        data = None

        if not parts:
            data = payload.get("body", {}).get("data")
        else:
            for part in parts:
                if part.get("mimeType") == "text/plain":
                    data = part.get("body", {}).get("data")
                    break

        if data:
            return base64.urlsafe_b64decode(data).decode("utf-8", errors="replace")
        return msg.get("snippet", "")
    except Exception:
        return msg.get("snippet", "")


def extract_unsubscribe_link(headers, snippet):
    """Extracts an opt-out URL from List-Unsubscribe headers or matching snippet links."""
    list_unsub = get_header_value(headers, "List-Unsubscribe")
    if list_unsub:
        links = re.findall(r"<(https?://[^>]+)>", list_unsub)
        if links:
            return links[0]

    if "unsubscribe" in snippet.lower():
        urls = re.findall(r'(https?://[^\s<>")]+)', snippet)
        for url in urls:
            if any(keyword in url.lower() for keyword in UNSUB_URL_KEYWORDS):
                return url

    return None


def run_rpa_task(url):
    """Runs the Playwright Chromium worker (visible by default; set PLAYWRIGHT_HEADLESS=true for headless)."""
    try:
        payload = json.dumps([url])
        process = subprocess.run(
            [sys.executable, str(WORKER_SCRIPT), "process_unsub", payload],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        output = process.stdout or ""
        if process.stderr:
            logger.warning("Worker stderr: %s", process.stderr.strip()[:500])

        for line in output.splitlines():
            if line.startswith("RESULT_SUCCESS"):
                return "SUCCESS"
            if line.startswith("RESULT_ALREADY_UNSUBSCRIBED"):
                return "ALREADY_UNSUBSCRIBED"
            if line.startswith("RESULT_BUTTON_NOT_FOUND"):
                return "BUTTON_NOT_FOUND"
            if line.startswith("RESULT_ERROR"):
                logger.error("Worker reported error: %s", line)
                return "ERROR"

        logger.error("Unexpected worker output for %s: %s", url, output.strip()[:500])
        return "FAILED"

    except subprocess.TimeoutExpired:
        logger.error("Worker timed out for %s", url)
        return "TIMEOUT"
    except Exception as exc:
        logger.error("Failed to run RPA worker: %s", exc)
        return "FAILED"


# ==============================================================================
# 5. ANALYTICS & VISUALIZATION ENGINE
# ==============================================================================
def generate_analytics_visuals(df_triage):
    """Generates and saves Matplotlib/Seaborn performance charts in reports/."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    st.divider()
    st.header("Multi-Dimensional Data Analysis")

    col1, col2 = st.columns(2)

    # Intent Distribution
    dist_path = CHARTS_DIR / "intent_distribution.png"
    plt.figure(figsize=(10, 6))
    sns.countplot(
        data=df_triage,
        x="Category",
        hue="Category",
        palette="viridis",
        order=ALLOWED_CATEGORIES,
        legend=False,
    )
    plt.title(f"Intent Distribution Analysis (N={len(df_triage)})", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45)
    plt.savefig(dist_path, bbox_inches="tight")
    col1.image(str(dist_path), caption="Inbox Composition and Load Analysis")
    plt.close()

    # Model Confidence
    conf_path = CHARTS_DIR / "model_confidence.png"
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df_triage, x="Category", y="Confidence", hue="Category", palette="magma", legend=False)
    plt.title("Model Certainty & Reliability Metrics", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45)
    plt.ylim(0.0, 1.05)
    plt.savefig(conf_path, bbox_inches="tight")
    col2.image(str(conf_path), caption="Local LLM Inference Stability Analysis")
    plt.close()

    st.divider()
    col3, col4 = st.columns(2)

    # Top Senders
    senders_path = CHARTS_DIR / "top_senders.png"
    plt.figure(figsize=(10, 6))
    top_senders = df_triage["Sender"].value_counts().head(7)
    sns.barplot(x=top_senders.values, y=top_senders.index, hue=top_senders.index, palette="rocket", legend=False)
    plt.title("Top Source Identification (Email Noise)", fontsize=14, fontweight="bold")
    plt.savefig(senders_path, bbox_inches="tight")
    col3.image(str(senders_path), caption="Root Cause Analysis of Inbox Clutter")
    plt.close()

    # RPA Governance Gate Ratios
    gates_path = CHARTS_DIR / "rpa_governance.png"
    plt.figure(figsize=(10, 6))
    df_triage["Gate"] = df_triage["Confidence"].apply(
        lambda score: "Automated" if score >= CONFIDENCE_THRESHOLD else "Manual Review"
    )
    sns.countplot(data=df_triage, x="Gate", palette="coolwarm", hue="Gate", legend=False)
    plt.title("RPA Governance & Security Gates", fontsize=14, fontweight="bold")
    plt.savefig(gates_path, bbox_inches="tight")
    col4.image(str(gates_path), caption="Autonomous Decision-Making Ratios")
    plt.close()


# ==============================================================================
# 6. STREAMLIT UI & ORCHESTRATION LOOP
# ==============================================================================
st.sidebar.title("Agent Settings")
if st.sidebar.button("Login to Gmail"):
    try:
        get_gmail_service()
        st.sidebar.success("Gmail Connected!")
    except Exception as exc:
        st.sidebar.error(str(exc))

st.sidebar.divider()
today = datetime.now().date()
max_emails = st.sidebar.slider("Scan Depth (Emails):", 1, 100, 10)
date_start = st.sidebar.date_input("From Date:", today - timedelta(days=30))
date_end = st.sidebar.date_input("To Date:", today)

categories_to_unsub = st.sidebar.multiselect(
    "Automatic Unsubscribe Targets:",
    ALLOWED_CATEGORIES,
    default=["PROMOTIONAL", "JUNK"],
)

st.title("AutoFlow.AI: Intelligent Email Triage")
st.markdown(f"**Filtering Period:** {date_start} to {date_end} (inclusive)")
st.markdown("---")

if st.button("Start AI Analysis"):
    try:
        service = get_gmail_service()
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    # Gmail's `before:` operator is exclusive, so add 1 day to include `date_end`.
    query_end = date_end + timedelta(days=1)
    query = f"after:{date_start.strftime('%Y/%m/%d')} before:{query_end.strftime('%Y/%m/%d')}"

    summary = {
        "total_scanned": 0,
        "unsub_queued": 0,
        "unsub_success": [],
        "unsub_failed": [],
        **{cat: 0 for cat in ALLOWED_CATEGORIES},
    }
    collected_records = []

    with st.spinner("AI Agent is performing deep-body analysis..."):
        results = service.users().messages().list(userId="me", maxResults=max_emails, q=query).execute()
        messages = results.get("messages", [])

        if not messages:
            st.warning("No messages found for the selected date range.")
        else:
            st.subheader("Live Triage Board")

            for m in messages:
                msg = service.users().messages().get(userId="me", id=m["id"]).execute()
                headers = msg.get("payload", {}).get("headers", [])
                subject = get_header_value(headers, "Subject", "No Subject")
                sender = get_header_value(headers, "From", "Unknown")

                full_body = get_full_body(msg)
                snippet = msg.get("snippet", "")
                unsub_link = extract_unsubscribe_link(headers, snippet)

                clean_context = full_body[:300].replace("\n", " ")
                prompt = build_classification_prompt(subject, sender, clean_context)
                raw_response = execute_llm_inference(prompt)
                category, confidence = parse_ai_response(raw_response)
                logger.info("Classified '%s' -> %s (%.2f)", subject[:50], category, confidence)

                summary["total_scanned"] += 1
                summary[category] += 1

                execution_status = "SAFE_IN_INBOX"
                if category in categories_to_unsub and confidence >= CONFIDENCE_THRESHOLD:
                    if unsub_link:
                        summary["unsub_queued"] += 1
                        execution_status = run_rpa_task(unsub_link)

                        if execution_status in {"SUCCESS", "ALREADY_UNSUBSCRIBED"}:
                            summary["unsub_success"].append(f"{subject} ({sender})")
                        else:
                            summary["unsub_failed"].append(f"{subject} ({sender})")
                    else:
                        execution_status = "LINK_NOT_FOUND"
                        summary["unsub_failed"].append(f"{subject} ({sender})")

                collected_records.append(
                    {
                        "Category": category,
                        "Confidence": confidence,
                        "Sender": sender,
                        "Subject": subject,
                    }
                )
                log_to_db(m["id"], sender, subject, category, confidence, unsub_link, execution_status)

                with st.container(border=True):
                    c1, c2, c3 = st.columns([0.2, 0.6, 0.2])
                    c1.write(f"**{category}**")
                    c2.markdown(f"**{subject}**")
                    c2.caption(f"From: {sender}")
                    c3.metric("Confidence", f"{int(confidence * 100)}%")

                    if execution_status == "SUCCESS":
                        st.success("Unsubscribed successfully via RPA worker pipeline.")
                    elif execution_status == "ALREADY_UNSUBSCRIBED":
                        st.info("Already Unsubscribed: External page reports no active subscription.")
                    elif execution_status == "LINK_NOT_FOUND":
                        st.warning("Automation Boundary: Target identified, but no valid unsubscribe URL was found.")
                    elif execution_status == "BUTTON_NOT_FOUND":
                        st.error("RPA Exception: Page loaded, but no actionable opt-out element was found.")
                    elif execution_status == "TIMEOUT":
                        st.error("System Exception: Background worker timed out after 120 seconds.")
                    elif execution_status == "ERROR":
                        st.error("Worker Exception: Unhandled error during page processing. Check logs for details.")
                    elif execution_status == "FAILED":
                        st.error("RPA Exception: Automated unsubscription worker failed.")
                    else:
                        st.info("Flagged Secure: Item kept inside workspace.")

        if collected_records:
            df_triage = pd.DataFrame(collected_records)
            generate_analytics_visuals(df_triage)

        st.divider()
        st.header("Final Impact Report")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Emails Scanned", summary["total_scanned"])
        m2.metric("Targeted Junk", summary["unsub_queued"])
        m3.metric("Successful Unsub", len(summary["unsub_success"]))
        m4.metric(
            "Action Failed",
            len(summary["unsub_failed"]),
            delta=f"-{len(summary['unsub_failed'])}" if summary["unsub_failed"] else None,
            delta_color="inverse",
        )

        st.subheader("Classification Statistics Table")
        max_cols_per_row = 5
        for i in range(0, len(ALLOWED_CATEGORIES), max_cols_per_row):
            row_categories = ALLOWED_CATEGORIES[i : i + max_cols_per_row]
            stat_cols = st.columns(len(row_categories))
            for idx, cat in enumerate(row_categories):
                stat_cols[idx].markdown(f"**{cat}**")
                stat_cols[idx].title(str(summary.get(cat, 0)))

        tab1, tab2, tab3 = st.tabs(["Successful Actions", "Required Manual Review", "Historical DB State"])
        with tab1:
            if summary["unsub_success"]:
                for entry in summary["unsub_success"]:
                    st.write(f"Success: {entry}")
            else:
                st.write("No unsubscriptions were necessary for this runtime range.")

        with tab2:
            if summary["unsub_failed"]:
                for entry in summary["unsub_failed"]:
                    st.warning(f"Unable to process unsubscription workflow: {entry}")
            else:
                st.write("No system failures encountered during operations.")

        with tab3:
            st.markdown("##### Recent records logged in autoflow_metrics.db:")
            db_logs = query_historical_logs(limit=10)
            if db_logs:
                for row in db_logs:
                    st.text(f"[{row[0]}] | Cat: {row[3]} | Status: {row[4]} | Subj: {row[2][:50]}")
            else:
                st.info("Database initialized but contains no entries yet.")