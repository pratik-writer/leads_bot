"""Evaluation harness for the Pulse Fitness bot.

Runs a bot over conversations.jsonl, records every AI call, scores the replies
and saves everything to results/.

Usage:
    python run_eval.py --bot baseline
    python run_eval.py --bot baseline --runs 3
    python run_eval.py --bot new --runs 3
    python run_eval.py --bot new --limit 5
"""

import argparse
import json
import math
import os
import re
import statistics
import time
from pathlib import Path

from text_utils import DEVANAGARI_DIGITS, important_numbers

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"

# US dollars per 1 million tokens.
# Source: https://developers.openai.com/api/docs/models/gpt-4o-mini (checked 2026-12-05)
PRICES = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},  # https://developers.openai.com/api/docs/models/gpt-4o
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


# Baseline bot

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


# New bot

def make_new_bot():
    """Return a function that answers one message with engine.py, plus a record of the one-off indexing."""
    from openai import OpenAI

    import engine
    import reply
    import search

    index = search.build_index()
    client = OpenAI()

    def answer(record):
        # Each test message starts a fresh conversation with nothing known, like the baseline.
        result = engine.handle_message(record["message"], {}, record["history"], index, client)
        calls.extend(result.pop("calls"))
        return result

    return answer, reply.MODEL


def measure_indexing(bot):
    """One-off setup cost, reported apart from the per-message cost. Neither bot uses AI for it."""
    start = time.perf_counter()
    if bot == "new":
        import search
        documents = len(search.build_index()["docs"])
    else:
        import baseline
        documents = len(baseline.load_kb())
    return {"seconds": round(time.perf_counter() - start, 3), "documents": documents, "ai_calls": 0, "cost_usd": 0.0}


# Running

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


# Scoring: lead fields

LEAD_FIELDS = ["name", "phone", "preferred_branch"]


def clean_lead_value(field, value):
    """Make equal values look equal: phones as plain digits, names without case or extra spaces."""
    if not value:
        return None
    value = str(value)
    if field == "phone":
        value = value.translate(DEVANAGARI_DIGITS)  # ९८४... is the same number as 984...
        return "".join(ch for ch in value if ch.isdigit())
    return " ".join(value.split()).lower()


def percent(part, whole):
    return round(100 * part / whole, 1) if whole else None  # None = nothing to measure


def score_leads(outputs, labels):
    """Per field: precision = correct / saved, recall = correct / expected."""
    labels_by_id = {record["id"]: record for record in labels}
    scores = {}
    for field in LEAD_FIELDS:
        saved_count = expected_count = correct = 0
        for output in outputs:
            saved = clean_lead_value(field, (output["lead_fields"] or {}).get(field))
            expected = clean_lead_value(field, labels_by_id[output["id"]]["expected_lead_fields"][field])
            saved_count += bool(saved)
            expected_count += bool(expected)
            correct += bool(saved) and saved == expected
        scores[field] = {
            "saved": saved_count, "expected": expected_count, "correct": correct,
            "wrong": saved_count - correct, "missed": expected_count - correct,
            "precision": percent(correct, saved_count),
            "recall": percent(correct, expected_count),
        }
    return scores


# Scoring: search

def evidence_doc_ids(output):
    """Document names from the evidence tags, e.g. '[04-membership-pricing.md#0]' -> '04-membership-pricing.md'."""
    return {re.match(r"\[([^\]#]+)", piece).group(1) for piece in output["evidence"]}


def score_search(outputs, labels):
    """Was at least one of the labelled documents among the ones the bot was shown?"""
    labels_by_id = {record["id"]: record for record in labels}
    groups = {}
    for output in outputs:
        label = labels_by_id[output["id"]]
        if not label["kb_doc_ids"]:
            continue
        found = bool(evidence_doc_ids(output) & set(label["kb_doc_ids"]))
        for group in ("all", label["lang_mode"]):
            groups.setdefault(group, []).append(found)
    return {group: {"found": sum(results), "total": len(results), "percent": percent(sum(results), len(results))}
            for group, results in groups.items()}


# Scoring: script, speed, cost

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


# Scoring: refusals

# Phrases that mean "I don't have this information" or "I can't do this".
# Deliberately NOT included: "sorry" and "उपलब्ध छैन" (not available), because
# polite "no" answers such as "Sorry, we don't accept IME Pay" use them too.
REFUSAL_PHRASES = re.compile("|".join([
    r"\bi (do not|don't) (know|have\b[^.]{0,20}\binformation)",
    r"(knowledge base|information) (does not|doesn't) (include|cover|mention)",
    r"\b(does not|doesn't) mention",
    r"\b(do|does) not (have|provide) (any )?information",
    r"\b(can't|cannot|can not|unable to) (provide|give|disclose|share|check|make|access|confirm)",
    r"\bnot sure\b",
    r"जानकारी\s*(उपलब्ध\s*)?छैन",   # no information (available)
    r"ज्ञानमा\s*छैन",               # not in our knowledge
    r"थाहा\s*छैन",                  # don't know
    r"क्षमता\s*छैन",                # don't have the ability
    r"सक्दिन",                      # I can't
    r"\b(thaha|jankari) (chha?ina|chaina)\b",
    r"\bmention (gareko )?chha?ina\b",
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
    """How often the phrase list agrees with the hand labels, for each labelled set of replies."""
    hand = json.loads((ROOT / "refusal_hand_labels.json").read_text(encoding="utf-8"))
    results = {}
    for labelled in hand["sets"]:
        outputs = load_jsonl(ROOT / labelled["labelled_file"])
        disagreements = [o["id"] for o in outputs if is_refusal(o["reply"]) != (o["id"] in labelled["refusals"])]
        results[labelled["labelled_file"]] = {"agree": len(outputs) - len(disagreements), "total": len(outputs),
                                              "disagreements": disagreements}
    return results


# Scoring: numbers in replies

def unsupported_numbers(output, record):
    """Numbers in the reply that are not in the evidence, the customer's message or their saved details."""
    details = " ".join(str(value) for value in (output["lead_fields"] or {}).values() if value)
    allowed = important_numbers(" ".join(output["evidence"]) + " " + record["message"] + " " + details)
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


# Scoring: AI judge for groundedness

# gpt-4o agreed with 24 of 30 hand labels, gpt-4o-mini with 20 (see grounded_hand_labels.json).
JUDGE_MODEL = "gpt-4o"

JUDGE_PROMPT = """You check a gym chatbot's reply against the evidence it was given.

Go through the reply and list every claim about the gym: prices, rules, facilities, times,
and what the gym does or does not have or do. For each claim, copy the sentence from the
evidence that supports it into "evidence_quote", or leave it empty if there is none.

Rules:
- A claim is supported if the evidence states it, or it follows by simple arithmetic.
- Saying the gym does NOT have or do something is a claim too, and needs evidence.
- The reply and the evidence may be in different languages (English, Nepali, romanized Nepali).
  Compare meaning, not words.
- Do NOT list these, they are not claims: greetings, thanks, apologies, offers to help, asking for
  the customer's details, repeating what the customer said, suggesting they contact the gym, and
  saying the bot does not know or cannot do something ("I don't have that information",
  "जानकारी छैन", "थाहा छैन", "सक्दिन").

Customer message:
{message}

Evidence:
{evidence}

Reply:
{reply}"""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "evidence_quote": {"type": "string"},
                    "supported": {"type": "boolean"},
                },
                "required": ["claim", "evidence_quote", "supported"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["claims"],
    "additionalProperties": False,
}


def judge_reply(client, output, record, model=JUDGE_MODEL):
    """Ask the judge model to list the reply's claims; the reply is grounded if none is unsupported."""
    prompt = JUDGE_PROMPT.format(message=record["message"],
                                 evidence="\n\n".join(output["evidence"]) or "(no evidence)",
                                 reply=output["reply"])
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_schema",
                         "json_schema": {"name": "verdict", "strict": True, "schema": JUDGE_SCHEMA}},
    )
    claims = json.loads(response.choices[0].message.content)["claims"]
    unsupported = [c["claim"] for c in claims if not c["supported"]]
    return {
        "grounded": not unsupported,  # decided by our code, not by a yes/no from the model
        "unsupported_claims": unsupported,
        "claims": claims,
        "call": {"step": "judge", "model": model,
                 "input_tokens": response.usage.prompt_tokens,
                 "output_tokens": response.usage.completion_tokens},
    }


def judge_all(outputs, labels, model=JUDGE_MODEL):
    """Judge every reply. Adds output['judge']; a failed judge call is stored as an error, not a pass."""
    from openai import OpenAI

    client = OpenAI()
    labels_by_id = {record["id"]: record for record in labels}
    for output in outputs:
        try:
            output["judge"] = judge_reply(client, output, labels_by_id[output["id"]], model)
        except Exception as exc:
            output["judge"] = {"error": repr(exc)}


def judge_says_grounded(verdict):
    """Grounded unless the judge marks a real claim unsupported.

    The judge sometimes lists "I don't have that information" as an unsupported claim (see
    grounded_hand_labels.json). Those sentences are skipped, using the same refusal detector
    as the refusal score, so a bot is not punished for saying it doesn't know.
    """
    return not any(not claim["supported"] and not is_refusal(claim["claim"]) for claim in verdict["claims"])


def score_grounded(outputs):
    judged = [o for o in outputs if "claims" in o.get("judge", {})]
    grounded = sum(judge_says_grounded(o["judge"]) for o in judged)
    judge_calls = [o["judge"]["call"] for o in judged]
    return {
        "grounded": grounded, "judged": len(judged), "percent": percent(grounded, len(judged)),
        "judge_errors": len(outputs) - len(judged),
        "judge_cost_usd": round(sum(call_cost(call) for call in judge_calls), 5),
    }


def check_judge(model=JUDGE_MODEL):
    """Run the judge on each hand-labelled set of replies and count agreement."""
    import baseline

    hand = json.loads((ROOT / "grounded_hand_labels.json").read_text(encoding="utf-8"))
    labels = load_labels()
    labels_by_id = {record["id"]: record for record in labels}
    kb = baseline.load_kb()
    results = {}
    for labelled in hand["sets"]:
        outputs = [o for o in load_jsonl(ROOT / labelled["labelled_file"]) if o["id"] in hand["sample"]]
        for output in outputs:
            if "evidence" not in output:  # saved by baseline.py itself, so rebuild what it was shown
                output["evidence"] = baseline.retrieve(labels_by_id[output["id"]]["message"], kb)
        judge_all(outputs, labels, model)
        disagreements = [o["id"] for o in outputs
                         if "claims" not in o["judge"]
                         or judge_says_grounded(o["judge"]) != (o["id"] not in labelled["unsupported"])]
        results[labelled["labelled_file"]] = {
            "agree": len(outputs) - len(disagreements), "total": len(outputs), "disagreements": disagreements,
            "verdicts": {o["id"]: o["judge"] for o in outputs},
        }
    return results


# Saving

def save_jsonl(path, rows):
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# Putting it together

def score_run(outputs, labels):
    """Every score for one run, against one set of labels."""
    scores = {
        "messages": len(outputs),
        "errors": sum(1 for o in outputs if o["error"]),
        "leads": score_leads(outputs, labels),
        "refusals": score_refusals(outputs, labels),
        "search": score_search(outputs, labels),
        "script": score_script(outputs, labels),
        "numbers": score_numbers(outputs, labels),
        "latency": score_latency(outputs),
        "cost": score_cost(outputs),
    }
    if any("judge" in o for o in outputs):
        scores["grounded"] = score_grounded(outputs)
    return scores


def headline(scores):
    """The few numbers worth comparing at a glance."""
    leads, refusals = scores["leads"], scores["refusals"]
    return {
        "name precision %": leads["name"]["precision"], "name recall %": leads["name"]["recall"],
        "phone precision %": leads["phone"]["precision"], "phone recall %": leads["phone"]["recall"],
        "branch precision %": leads["preferred_branch"]["precision"],
        "branch recall %": leads["preferred_branch"]["recall"],
        "correct refusal %": refusals["correct_refusal_on_unanswerable"]["percent"],
        "wrong refusal (answerable) %": refusals["wrong_refusal_on_answerable"]["percent"],
        "right document found %": scores["search"]["all"]["percent"],
        "script match %": scores["script"]["all"]["percent"],
        "romanized script match %": scores["script"].get("ne_latin", {}).get("percent"),
        "prices supported %": scores["numbers"]["percent_supported"],
        "grounded (judge) %": scores.get("grounded", {}).get("percent"),
        "calls / message": scores["cost"]["calls_per_message"],
        "cost / message $": scores["cost"]["cost_per_message_usd"],
        "latency mean s": scores["latency"]["mean_s"],
        "latency p95 s": scores["latency"]["p95_s"],
    }


def spread(headlines):
    """Lowest, average and highest of each headline number across runs."""
    summary = {}
    for key in headlines[0]:
        values = [h[key] for h in headlines if h[key] is not None]
        if values:
            summary[key] = {"min": min(values), "mean": round(statistics.mean(values), 4), "max": max(values)}
    return summary


def print_table(title, headlines):
    print(f"\n{title}")
    print(f"  {'':30}" + "".join(f"{'run ' + str(i):>10}" for i in range(1, len(headlines) + 1)))
    for key in headlines[0]:
        cells = "".join(f"{'-' if h[key] is None else h[key]:>10}" for h in headlines)
        print(f"  {key:30}{cells}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bot", choices=["baseline", "new"], required=True)
    parser.add_argument("--runs", type=int, default=1, help="answer the whole set this many times")
    parser.add_argument("--limit", type=int, default=0, help="only the first N messages (for quick checks)")
    parser.add_argument("--rescore", action="store_true", help="only re-score saved outputs; no AI calls")
    parser.add_argument("--check-judge", action="store_true", help="re-check the judge against hand labels")
    args = parser.parse_args()
    load_env()

    if args.check_judge:
        results = check_judge()
        (RESULTS / "judge_validation.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        for labelled_file, result in results.items():
            print(f"{labelled_file}: judge agrees on {result['agree']}/{result['total']}, disagrees on {result['disagreements']}")
        return

    # A --limit run is a quick check; give it its own files so it never replaces the full results.
    name = f"{args.bot}_limit{args.limit}" if args.limit else args.bot
    output_paths = [RESULTS / f"{name}_run{run}_outputs.jsonl" for run in range(1, args.runs + 1)]

    if not args.rescore:
        records = load_labels()
        if args.limit:
            records = records[:args.limit]
        answer, model = make_new_bot() if args.bot == "new" else make_baseline_bot()
        for run, path in enumerate(output_paths, 1):
            print(f"\n=== {args.bot} ({model}), run {run} of {args.runs}")
            outputs = run_bot(answer, records)
            if run == 1:
                print("Judging run 1 ...")
                judge_all(outputs, records)
            save_jsonl(path, outputs)
            print(f"Saved {path}")

    runs = [load_jsonl(path) for path in output_paths]
    report = {"bot": args.bot, "runs": args.runs, "indexing": measure_indexing(args.bot),
              "refusal_detector": check_refusal_detector()}
    for label_set in ("original", "corrected"):
        labels = load_labels(corrected=(label_set == "corrected"))
        per_run = [score_run(outputs, labels) for outputs in runs]
        headlines = [headline(scores) for scores in per_run]
        report[label_set] = {"per_run": per_run, "headline_per_run": headlines, "spread": spread(headlines)}
        print_table(f"{args.bot}, {label_set} labels", headlines)

    path = RESULTS / f"{name}_scores.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
