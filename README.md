# Pulse Fitness Nepal: lead capture and reply bot

A chatbot that answers customer questions only from the knowledge base in `kb/` and captures lead details
(name, phone, preferred branch), in English, Nepali (Devanagari) and romanized Nepali.
It makes **one AI call per message**. Lead capture, language detection, search and checks are plain Python.

The assignment is in [TASK.md](TASK.md). Decisions, results and limitations are in [NOTES.md](NOTES.md).

## Architecture

```mermaid
flowchart TD
    MSG([Customer message]) --> LEADS & LANG & SEARCH

    subgraph CODE [Plain Python: no AI calls]
        LEADS[Lead capture<br/>leads.py]
        LANG[Reply language<br/>text_utils.py]
        SEARCH[Search: BM25<br/>search.py]
    end

    KB[(Knowledge base<br/>indexed once)] --> SEARCH

    LEADS & LANG & SEARCH --> LLM[One AI call<br/>gpt-4o-mini · reply.py]
    LLM --> CHECKS[Checks: retry, price guard<br/>reply.py]
    CHECKS --> OUT([Reply + updated lead])
```

Per message: **1 AI call** (the baseline makes 4–5). Indexing: 0 AI calls.

## Setup

Python 3.10+ and an OpenAI API key.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # put OPENAI_API_KEY in .env (never commit it)
```

## Run the evaluation (the one command)

```bash
python run_eval.py --bot new --runs 3         # the new bot
python run_eval.py --bot baseline --runs 3    # the original baseline.py, unchanged
```

Each run prints a score table and saves to `results/`:

- `<bot>_run<N>_outputs.jsonl`: every reply, captured lead, evidence shown and AI call (tokens per step)
- `<bot>_scores.json`: all scores, under the original and the corrected labels

Other options:

```bash
python run_eval.py --bot new --runs 3 --rescore   # re-score saved outputs, no API calls
python run_eval.py --bot new --limit 5            # quick check on 5 messages
python run_eval.py --bot new --check-judge        # re-check the AI judge against hand labels
```

One run of the new bot takes about 2 minutes and costs about $0.02, plus about $0.34 for the AI judge on run 1.

## Chat with the bot

```bash
python chat.py
```

Shows each reply with the lead captured so far, the documents used, tokens, cost and time.

## Files

| File | What it does |
|---|---|
| `engine.py` | Handles one message: leads → reply language → search → reply |
| `leads.py` | Phone, branch and name extraction (no AI) |
| `search.py` | BM25 search over the 25 documents (no AI) |
| `text_utils.py` | Cleaning, script and language detection, Nepali → Latin letters |
| `reply.py` | The one AI call: prompt, JSON schema, retry, price guard |
| `run_eval.py` | Evaluation harness for both bots |
| `chat.py` | Interactive chat in the terminal |
| `label_corrections.json` | Fixes for 4 wrong labels; `conversations.jsonl` is left untouched |
| `refusal_hand_labels.json`, `grounded_hand_labels.json` | Hand labels used to validate the refusal detector and the AI judge |
| `baseline.py` | The original bot, unchanged |
