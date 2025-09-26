import argparse
import json
import os
import sys
from datetime import datetime
from typing import List, Dict, Any, Callable

from dotenv import load_dotenv

# Load environment from .env (if present)
load_dotenv()

REQUIRED_ENV_VARS = [
    "OPENAI_API_KEY",
    "CHROMA_DB_PATH",
    "COLLECTION_NAME",
]


QUESTIONS: List[str] = [
     "What is the company's full name?",
    "What is the IRD number for the company?",
    "What tax year does this income tax return cover?",
    "On what date was this amended tax return received by Inland Revenue?",
    "What is the company's Business Industry Classification (BIC) Code?",
    "What is the postcode for the company's physical address?",
    "Is the company considered a non-resident for tax purposes?",
    "What was the total income for the period as per the tax return summary?",
    "How much net business or other rental income was declared?",
    "What was the amount of tax loss brought forward from previous years?",
    "How much of the brought-forward loss was claimed against this year's income?",
    "What is the total loss to be carried forward to the next year?",
    "What is the total tax payable for this period?",
    "What is the lowest economic interest percentage held by the shareholders?",
    "What was the opening balance of the imputation account as at 01-Apr-2022?",
    "According to the financial statements, what was the gross income from sales/services?",
    "What was the company's gross profit?",
    "How much was recorded for accounting depreciation and amortisation?",
    "What was the value of 'Other expenses' in the financial statements?",
    "What were the total expenses for the period?",
    "What was the net profit before tax?",
    "What was the current year's taxable profit/loss according to the financial statements?",
    "From the balance sheet, what is the value of the company's plant and machinery?",
    "What is the value of cash and deposits held by the company?",
    "What is the total value of the company's assets?",
    "What is the value of 'Other current liabilities'?",
    "What is the total amount for all liabilities?",
    "What is the final owners' equity?",
    "How much was paid out in dividends during this period?",
    "What was the value of additions to fixed assets?"
]


def run_checks(questions: List[str], query_fn: Callable[[str], str]) -> Dict[str, Any]:
    results: List[Dict[str, str]] = []

    for i, q in enumerate(questions, start=1):
        try:
            answer = query_fn(q)
        except Exception as e:
            answer = f"ERROR: {e}"
        results.append({
            "question": q,
            "answer": answer,
        })
        # Optional: print progress to console
        print(f"[{i}/{len(questions)}] Done: {q}")

    return {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "count": len(results),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Run RAG checks and save answers to JSON")
    parser.add_argument("output", nargs="?", default="rag_answers.json", help="Output JSON filepath")
    parser.add_argument("--use-http", action="store_true", help="Call FastAPI /query endpoint instead of in-process function")
    parser.add_argument("--base-url", default=os.getenv("CHECKRAG_BASE_URL", "http://127.0.0.1:8000"), help="Base URL for the FastAPI server")
    args = parser.parse_args()

    if args.use_http:
        # Use HTTP requester (no local env validation needed here; server must be configured)
        try:
            import httpx
        except ImportError:
            sys.stderr.write("httpx is required for --use-http mode. Install with: pip install httpx\n")
            sys.exit(1)

        def query_via_http(question: str) -> str:
            url = args.base_url.rstrip("/") + "/query"
            resp = httpx.post(url, json={"question": question}, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            if "answer" in data:
                return data["answer"]
            return f"ERROR: {data.get('error', 'unknown error')}"

        payload = run_checks(QUESTIONS, query_via_http)
    else:
        # In-process mode: validate env and import services
        missing = [k for k in REQUIRED_ENV_VARS if not os.getenv(k)]
        if missing:
            missing_str = ", ".join(missing)
            sys.stderr.write(
                f"Missing required environment variables: {missing_str}.\n"
                "Create a .env file or set them in your shell.\n"
                "Required keys: OPENAI_API_KEY, CHROMA_DB_PATH, COLLECTION_NAME\n"
            )
            sys.exit(1)

        from services import query_rag as query_inproc

        payload = run_checks(QUESTIONS, query_inproc)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
