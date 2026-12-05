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
import math
import os
import re
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"

# US dollars per 1 million tokens.
# Source: https://developers.openai.com/api/docs/models/gpt-4o-mini (checked 2026-12-05)
PRICES = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
}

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


# ---------------------------------------------------------------- scoring: script, speed, cost

DEVANAGARI_LETTER = re.compile(r"[\u0900-\u097F]")
LATIN_LETTER = re.compile(r"[A-Za-z]")


def reply_script(text):
    """'devanagari' or 'latin', whichever has more letters. Digits and punctuation don't count."""
    devanagari = len(DEVANAGARI_LETTER.findall(text))
    latin = len(LATIN_LETTER.findall(text))
    if devanagari == latin == 0:
        return None
    return "devanagari" if devanagari > latin else "latin"


def score_script(outputs, labels):
    """Share of replies in the expected script, overall and per language group."""
    labels_by_id = {record["id"]: record for record in labels}
    groups = {}
    for output in outputs:
        label = labels_by_id[output["id"]]
        expected = label["expected_reply_script"]
        matched = expected == "either" or reply_script(output["reply"]) == expected
        for group in ("all", label["lang_mode"]):
            groups.setdefault(group, []).append(matched)
    return {group: {"matched": sum(results), "total": len(results), "percent": percent(sum(results), len(results))}
            for group, results in groups.items()}


def score_latency(outputs):
    seconds = sorted(output["latency_s"] for output in outputs)
    p95_position = math.ceil(0.95 * len(seconds))  # nearest-rank: 57th of 60
    return {"mean_s": round(statistics.mean(seconds), 2), "p95_s": seconds[p95_position - 1]}


def call_cost(call):
    if call["model"] not in PRICES:
        raise SystemExit(f"No price for model {call['model']!r}. Add it to PRICES in run_eval.py.")
    price = PRICES[call["model"]]
    return (call["input_tokens"] * price["input"] + call["output_tokens"] * price["output"]) / 1_000_000


def score_cost(outputs):
    """Calls, tokens and dollars, per pipeline step and in total."""
    steps = {}
    for output in outputs:
        for call in output["calls"]:
            step = steps.setdefault(call["step"], {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0})
            step["calls"] += 1
            step["input_tokens"] += call["input_tokens"]
            step["output_tokens"] += call["output_tokens"]
            step["cost_usd"] += call_cost(call)

    messages = len(outputs)
    total_calls = sum(step["calls"] for step in steps.values())
    total_cost = sum(step["cost_usd"] for step in steps.values())
    return {
        "calls_per_message": round(total_calls / messages, 2),
        "total_cost_usd": round(total_cost, 5),
        "cost_per_message_usd": round(total_cost / messages, 6),
        "total_input_tokens": sum(step["input_tokens"] for step in steps.values()),
        "total_output_tokens": sum(step["output_tokens"] for step in steps.values()),
        "by_step": {name: {**step, "cost_usd": round(step["cost_usd"], 5)} for name, step in steps.items()},
    }


# ---------------------------------------------------------------- scoring: refusals

# Phrases that mean "I don't have this information" or "I can't do this".
# Deliberately NOT included: "sorry" and "उपलब्ध छैन" (not available), because
# polite "no" answers such as "Sorry, we don't accept IME Pay" use them too.
REFUSAL_PHRASES = re.compile("|".join([
    r"\bi (do not|don't) (know|have (that|this|any|specific|the) information)",
    r"(knowledge base|information) (does not|doesn't) (include|cover|mention)",
    r"\b(can't|cannot|can not|unable to) (disclose|share|check|make|access|confirm)",
    r"\bnot sure\b",
    r"जानकारी\s*(उपलब्ध\s*)?छैन",   # no information (available)
    r"ज्ञानमा\s*छैन",               # not in our knowledge
    r"थाहा\s*छैन",                  # don't know
    r"क्षमता\s*छैन",                # don't have the ability
    r"सक्दिन",                      # I can't
    r"\b(thaha|jankari) (chha?ina|chaina)\b",
    r"\bsakdina\b",
]), re.IGNORECASE)


def is_refusal(reply):
    return bool(REFUSAL_PHRASES.search(reply))


def score_refusals(outputs, labels):
    """Correct refusals on unanswerable questions; wrong refusals on everything else."""
    labels_by_id = {record["id"]: record for record in labels}
    refused = {output["id"]: is_refusal(output["reply"]) for output in outputs}

    def refusal_count(answerable):
        ids = [i for i in refused if labels_by_id[i]["kb_answerable"] is answerable]
        count = sum(refused[i] for i in ids)
        return {"refused": count, "total": len(ids), "percent": percent(count, len(ids))}

    return {
        "correct_refusal_on_unanswerable": refusal_count(False),
        "wrong_refusal_on_answerable": refusal_count(True),
        "wrong_refusal_on_no_question": refusal_count(None),
    }


def check_refusal_detector():
    """How often the phrase list agrees with the hand labels."""
    hand = json.loads((ROOT / "refusal_hand_labels.json").read_text(encoding="utf-8"))
    lines = (ROOT / hand["labelled_file"]).read_text(encoding="utf-8").splitlines()
    outputs = [json.loads(line) for line in lines if line.strip()]
    disagreements = [o["id"] for o in outputs if is_refusal(o["reply"]) != (o["id"] in hand["refusals"])]
    return {"agree": len(outputs) - len(disagreements), "total": len(outputs), "disagreements": disagreements}


# ---------------------------------------------------------------- scoring: numbers in replies

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def important_numbers(text):
    """Prices, amounts and percentages: numbers >= 100, or any number followed by %."""
    text = text.translate(DEVANAGARI_DIGITS)
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)  # 8,500 -> 8500
    numbers = set()
    for match in re.finditer(r"(\d+)(\s*%)?", text):
        number, is_percent = match.group(1), match.group(2)
        if is_percent or int(number) >= 100:
            numbers.add(str(int(number)))  # "0500" -> "500"
    return numbers


def unsupported_numbers(output, record):
    """Numbers in the reply that are neither in the evidence the bot saw nor in the customer's message."""
    allowed = important_numbers(" ".join(output["evidence"]) + " " + record["message"])
    return sorted(important_numbers(output["reply"]) - allowed)


def score_numbers(outputs, labels):
    labels_by_id = {record["id"]: record for record in labels}
    with_numbers = flagged = 0
    flagged_by_id = {}
    for output in outputs:
        if not important_numbers(output["reply"]):
            continue
        with_numbers += 1
        bad = unsupported_numbers(output, labels_by_id[output["id"]])
        if bad:
            flagged += 1
            flagged_by_id[output["id"]] = bad
    return {
        "replies_with_numbers": with_numbers,
        "replies_with_unsupported_numbers": flagged,
        "percent_supported": percent(with_numbers - flagged, with_numbers),
        "unsupported_by_id": flagged_by_id,
    }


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
