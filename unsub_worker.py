import asyncio
import csv
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import ollama
from playwright.async_api import async_playwright

# ==============================================================================
# CONFIGURATION & LOGGING
# ==============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"

LLM_MODEL = os.getenv("OLLAMA_MODEL", "phi4-mini:latest")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
HEADLESS = os.getenv("PLAYWRIGHT_HEADLESS", "false").lower() == "true"

SLOW_MO_MS = 400
PAGE_TIMEOUT_MS = 20000
NETWORK_IDLE_TIMEOUT_MS = 3000
ACTION_TIMEOUT_MS = 3000
CLICK_TIMEOUT_MS = 4000
MAX_PAGE_TEXT_CHARS = 1200

NOT_FOUND_PHRASES = ("404 not found", "page not found", '{"statuscode":404')
HEAL_SELECTOR = (
    "button:has-text('Unsubscribe'), "
    "a:has-text('Unsubscribe'), "
    "[role='button']:has-text('Unsubscribe'), "
    "input[type='submit'][value*='Unsubscribe']"
)


def append_log(log_path: Path, url: str, status: str, action_taken: str):
    """Appends an execution record to the daily CSV audit log, adding headers on creation."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists()
    with open(log_path, mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if write_header:
            writer.writerow(["timestamp", "url", "status", "action_taken"])
        writer.writerow([datetime.now().isoformat(), url, status, action_taken])


def emit_result(log_path: Path, url: str, status: str, action_taken: str):
    """Prints a single-line status message for the parent process and logs it to CSV."""
    safe_action = str(action_taken).replace("\n", " ").replace("\r", " ").strip()[:200]
    print(f"RESULT_{status}|{url}|{safe_action}")
    append_log(log_path, url, status, safe_action)


async def unsubscribe_batch(url_list):
    log_path = LOGS_DIR / f"log_{datetime.now().strftime('%Y-%m-%d')}.csv"

    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=HEADLESS,
            slow_mo=SLOW_MO_MS,
            args=["--disable-blink-features=AutomationControlled"],
        )
        # Use Playwright's matching bundled Chromium user-agent instead of a hardcoded version
        context = await browser.new_context()
        page = await context.new_page()
        client = ollama.Client(host=OLLAMA_HOST)

        for url in url_list:
            if not url or "http" not in url:
                continue

            status = "FAILED"
            action_taken = "NONE"
            clicked_successfully = False

            try:
                # 1. Navigate to target URL
                http_response = None
                try:
                    http_response = await page.goto(url, wait_until="load", timeout=PAGE_TIMEOUT_MS)
                except Exception as nav_exc:
                    logger.warning("Navigation warning for %s: %s", url, nav_exc)

                # 2. Check HTTP status and visible text for 404 errors (avoids scanning raw HTML/JS)
                is_http_404 = http_response is not None and http_response.status == 404
                initial_text = await page.evaluate("() => document.body ? document.body.innerText : ''")
                is_text_404 = any(phrase in initial_text.lower() for phrase in NOT_FOUND_PHRASES)

                if is_http_404 or is_text_404:
                    emit_result(log_path, url, "BUTTON_NOT_FOUND", "Error 404 / Page Not Found")
                    continue

                # 3. Scroll and allow dynamic content hydration to settle
                await page.evaluate("window.scrollTo(0, document.body.scrollHeight / 2)")
                try:
                    await page.wait_for_load_state("networkidle", timeout=NETWORK_IDLE_TIMEOUT_MS)
                except Exception:
                    pass

                page_text = await page.evaluate("() => document.body ? document.body.innerText : ''")

                # 4. Ask local LLM for the exact button text to click
                prompt = (
                    "Analyze this page content and provide the exact text of the button to click for unsubscription.\n"
                    "RULES:\n"
                    "1. If you see 'already unsubscribed' or a 'Resubscribe' button, output ONLY: ALREADY_UNSUBSCRIBED\n"
                    "2. If no unsubscribe, opt-out, or email preference button is found, output ONLY: NOT_FOUND\n"
                    "3. Otherwise, output ONLY the button text (e.g., 'Confirm', 'Update Preferences', 'Stop Emails').\n"
                    f"CONTENT: {page_text[:MAX_PAGE_TEXT_CHARS]}"
                )

                response = client.chat(
                    model=LLM_MODEL,
                    messages=[
                        {"role": "system", "content": "You are a precise RPA logic engine."},
                        {"role": "user", "content": prompt},
                    ],
                )
                target = response["message"]["content"].strip().strip('"').strip("'")

                # 5. Primary click execution (main document + nested iFrames)
                if "ALREADY_UNSUBSCRIBED" in target.upper():
                    status, action_taken = "ALREADY_UNSUBSCRIBED", "Site reports user already unsubscribed"

                elif "NOT_FOUND" not in target.upper() and target:
                    try:
                        btn = page.get_by_text(target, exact=False).first
                        await btn.scroll_into_view_if_needed()
                        await btn.wait_for(state="visible", timeout=ACTION_TIMEOUT_MS)
                        await btn.click(timeout=CLICK_TIMEOUT_MS)
                        status, action_taken = "SUCCESS", f"Clicked: {target}"
                        clicked_successfully = True
                    except Exception:
                        pass

                    if not clicked_successfully:
                        for frame in page.frames:
                            if frame == page.main_frame:
                                continue
                            try:
                                iframe_btn = frame.get_by_text(target, exact=False).first
                                await iframe_btn.scroll_into_view_if_needed()
                                await iframe_btn.click(timeout=ACTION_TIMEOUT_MS)
                                status, action_taken = "SUCCESS", f"Clicked inside Frame: {target}"
                                clicked_successfully = True
                                break
                            except Exception:
                                continue

                # 6. Self-healing fallback selector matrix
                if not clicked_successfully and status != "ALREADY_UNSUBSCRIBED":
                    try:
                        heal_btn = page.locator(HEAL_SELECTOR).first
                        await heal_btn.scroll_into_view_if_needed()
                        await heal_btn.wait_for(state="visible", timeout=ACTION_TIMEOUT_MS)
                        await heal_btn.click(timeout=ACTION_TIMEOUT_MS)
                        status, action_taken = "SUCCESS", "Healed via common pattern context selector"
                        clicked_successfully = True
                    except Exception:
                        status, action_taken = "BUTTON_NOT_FOUND", "All automation recovery pathways exhausted"

                emit_result(log_path, url, status, action_taken)

            except Exception as exc:
                logger.error("Unhandled error processing %s: %s", url, exc)
                emit_result(log_path, url, "ERROR", str(exc))

        await browser.close()


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(1)

    mode, raw_arg = sys.argv[1], sys.argv[2]
    if mode == "process_unsub":
        try:
            parsed = json.loads(raw_arg)
            urls = parsed if isinstance(parsed, list) else [str(parsed)]
        except json.JSONDecodeError:
            # Fallback for plain or semicolon-delimited URLs passed manually via CLI
            urls = [u.strip() for u in raw_arg.split(";") if u.strip()]

        asyncio.run(unsubscribe_batch(urls))