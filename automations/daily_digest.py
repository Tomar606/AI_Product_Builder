"""Daily AI digest — runs on a schedule, calls the /ask endpoint, logs the answer.

Demo mode: runs every 30 seconds so you can watch it fire.
Real mode: swap the schedule line for `schedule.every().day.at("09:00").do(...)`.
"""
import os
import time
import httpx
import schedule
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

# .env is one level up from this file
load_dotenv(Path(__file__).parent.parent / ".env")

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8081")
API_KEY = os.environ["API_KEY"]
LOG_FILE = Path(__file__).parent / "digest_log.md"

DAILY_QUESTION = "What is pgvector and why is it useful for AI applications?"


def call_agent(question: str) -> dict:
    """Call the /ask endpoint. Returns {answer, sources}."""
    r = httpx.post(
        f"{API_URL}/ask",
        headers={"X-API-Key": API_KEY, "Content-Type": "application/json"},
        json={"question": question},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def daily_digest_job():
    """The scheduled job — trigger fires → this runs."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[{ts}] Running digest job...")

    try:
        result = call_agent(DAILY_QUESTION)
    except Exception as e:
        print(f"  ✗ Error calling agent: {e}")
        return

    # DELIVERY: append to a markdown log file
    entry = (
        f"\n---\n## {ts}\n"
        f"**Q:** {DAILY_QUESTION}\n\n"
        f"**A:** {result['answer']}\n\n"
        f"**Sources:** {result['sources']}\n"
    )
    with open(LOG_FILE, "a") as f:
        f.write(entry)

    print(f"  ✓ Answer: {result['answer'][:100]}...")
    print(f"  ✓ Appended to {LOG_FILE.name}")


def main():
    # Demo: fire every 30 seconds so you see it work
    # Production: schedule.every().day.at("09:00").do(daily_digest_job)
    schedule.every(30).seconds.do(daily_digest_job)

    print(f"Scheduler started. Fires every 30s. Ctrl+C to stop.")
    print(f"Log file: {LOG_FILE}")

    daily_digest_job()  # run once immediately, then on schedule

    while True:
        schedule.run_pending()
        time.sleep(1)


if __name__ == "__main__":
    main()
