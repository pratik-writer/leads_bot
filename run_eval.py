"""Evaluation harness for the Pulse Fitness bot.

Runs a bot over conversations.jsonl, records every AI call, scores the replies
and saves everything to results/.

Usage:
    python run_eval.py --bot baseline
    python run_eval.py --bot baseline --runs 3
    python run_eval.py --bot baseline --limit 5
"""

import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"

# Every AI call made while answering the current message is appended here.
calls = []


def load_env():
    """Put KEY=value lines from .env into the environment (API key, model)."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def load_labels(corrected=False):
    """The 60 labelled messages. With corrected=True, our label fixes replace the original fields."""
    lines = (ROOT / "conversations.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]

    if corrected:
        fixes = json.loads((ROOT / "label_corrections.json").read_text(encoding="utf-8"))
        for record in records:
            fix = fixes.get(record["id"], {})
            record.update({field: value for field, value in fix.items() if field != "reason"})

    return records


# ---------------------------------------------------------------- baseline bot

# The baseline does not say which step made an AI call, so we tell the steps
# apart by the first words of each prompt template in baseline.py.
BASELINE_STEPS = {
    "You are a data extraction": "extract_fields",
    "You are a helpful customer support": "reply",
    "What language is this": "detect_language",
    "Translate the reply": "translate",
    "Rewrite the reply": "shorten",
}


def baseline_step_name(prompt):
    for start, step in BASELINE_STEPS.items():
        if prompt.startswith(start):
            return step
    return "unknown"


def make_baseline_bot():
    """Return a function that answers one message with baseline.py, unchanged.

    The only addition: we wrap the OpenAI call so each call's step and token
    counts get recorded. The baseline's own logic is untouched.
    """
    import baseline

    provider = baseline.Provider()
    kb = baseline.load_kb()
    if provider.name != "openai":
        raise SystemExit("run_eval.py records tokens for OpenAI only. Set PROVIDER=openai.")

    original_create = provider._client.chat.completions.create

    def create_and_record(**kwargs):
        response = original_create(**kwargs)
        calls.append({
            "step": baseline_step_name(kwargs["messages"][0]["content"]),
            "model": kwargs["model"],
            "input_tokens": response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
        })
        return response

    provider._client.chat.completions.create = create_and_record

    def answer(record):
        conversation = baseline.Conversation(history=list(record["history"]))
        result = baseline.handle_message(provider, kb, conversation, record["message"])
        return {
            "reply": result["reply"],
            "lead_fields": result["lead_fields"],
            # retrieve() has no randomness, so this is exactly the text the bot was shown.
            "evidence": baseline.retrieve(record["message"], kb),
        }

    return answer, provider.model


# ---------------------------------------------------------------- running

def run_bot(answer, records):
    """Answer every message, timing it and keeping its AI calls. Errors are recorded, not hidden."""
    outputs = []
    for number, record in enumerate(records, 1):
        calls.clear()
        start = time.perf_counter()
        try:
            result = answer(record)
            error = None
        except Exception as exc:
            result = {"reply": "", "lead_fields": {}, "evidence": []}
            error = repr(exc)
        seconds = time.perf_counter() - start

        outputs.append({"id": record["id"], **result, "latency_s": round(seconds, 3),
                        "calls": list(calls), "error": error})
        print(f"[{number}/{len(records)}] {record['id']}  calls={len(calls)}  {seconds:.1f}s",
              f"ERROR: {error}" if error else "")
    return outputs


# ---------------------------------------------------------------- scoring: lead fields

LEAD_FIELDS = ["name", "phone", "preferred_branch"]


def clean_lead_value(field, value):
    """Make equal values look equal: phones as plain digits, names without case or extra spaces."""
    if not value:
        return None
    value = str(value)
    if field == "phone":
        return "".join(ch for ch in value if ch.isdigit())
    return " ".join(value.split()).lower()


def percent(part, whole):
    return round(100 * part / whole, 1) if whole else None  # None = nothing to measure


def score_leads(outputs, labels):
    """Per field: how many saved values were correct, wrong, or missed."""
    labels_by_id = {record["id"]: record for record in labels}
    scores = {}
    for field in LEAD_FIELDS:
        correct = wrong = missed = 0
        for output in outputs:
            saved = clean_lead_value(field, (output["lead_fields"] or {}).get(field))
            expected = clean_lead_value(field, labels_by_id[output["id"]]["expected_lead_fields"][field])
            if saved and saved == expected:
                correct += 1
            elif saved:
                wrong += 1
            elif expected:
                missed += 1
        scores[field] = {
            "correct": correct, "wrong": wrong, "missed": missed,
            "precision": percent(correct, correct + wrong),
            "recall": percent(correct, correct + missed),
        }
    return scores


# ---------------------------------------------------------------- saving

def save_jsonl(path, rows):
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bot", choices=["baseline"], required=True)
    parser.add_argument("--runs", type=int, default=1, help="answer the whole set this many times")
    parser.add_argument("--limit", type=int, default=0, help="only the first N messages (for quick checks)")
    args = parser.parse_args()

    load_env()
    records = load_labels()
    if args.limit:
        records = records[:args.limit]

    answer, model = make_baseline_bot()
    for run in range(1, args.runs + 1):
        print(f"\n=== {args.bot} ({model}), run {run} of {args.runs}")
        outputs = run_bot(answer, records)
        path = RESULTS / f"{args.bot}_run{run}_outputs.jsonl"
        save_jsonl(path, outputs)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
