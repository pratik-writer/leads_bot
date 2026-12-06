# NOTES: Pulse Fitness lead capture and grounded reply

**In short:** the bot makes **1 AI call per message instead of 4**, is **3× faster**, captures every lead
field in the test set with **no wrong values**, and makes up fewer answers. Everything except writing
the reply is plain Python.

```bash
python run_eval.py --bot new --runs 3        # also: --bot baseline, --rescore (no API calls)
```

All numbers come from `results/*_scores.json`: the same harness and 60 messages for both bots, both on
gpt-4o-mini, 3 runs each (shown as min–max), scored against the corrected labels (section 4).

---

## 1. Results

| | Baseline | New |
|---|---|---|
| AI calls per message | 4.0–4.1 | **1.0** |
| Cost per message | $0.000310 | **$0.000285** (−8%) |
| Latency, mean / p95 | 5.2 s / 7.7–8.8 s | **1.5 s / 1.9–2.1 s** |
| Name, precision / recall | 100% / 0–29% | **100% / 100%** |
| Phone, precision / recall | 25–67% / 0–29% | **100% / 100%** |
| Branch, precision / recall | 100% / 7–29% | **100% / 100%** |
| Right document retrieved | 75% | **97.5%** |
| Says "I don't know" when it should (14) | 36–50% | **64–71%** |
| Says "I don't know" when it shouldn't (40) | 5% | **0%** |
| Reply in the customer's script | 75% (romanized 0/15) | **95–97%** (romanized 12–13/15) |
| Prices found in the evidence | 70–75% | **95%** |
| Grounded, per the AI judge (run 1) | 78% | **92%** |

- **Indexing** (one-off): 0 AI calls, 0.03 s. Only needs rebuilding when `kb/` changes.
- **The judge** (gpt-4o, ~$0.34 per 60 replies) is for evaluation only, outside the per-message budget.

---

## 2. Architecture

```
message ─► lead capture ─► reply language ─► search (BM25, top 4 docs) ─► 1 AI call ─► checks ─► reply
           leads.py        text_utils.py     search.py                   reply.py
```

- **One gpt-4o-mini call**, temperature 0, strict JSON output (reply, status, documents used, name).
- **Compact input:** the message, 4 documents, the lead fields already known and the previous exchange
  (one customer message + one bot reply). Never the whole conversation.

---

## 3. What I did not use a model for, and why

| Step | How it's done in code | Evidence |
|---|---|---|
| **Phone** | Regex for digit runs (spaces, dashes, emoji, Devanagari digits, 7+ number words); Nepali number rules; rejects the gym's own numbers and numbers after "order / id / friend" | 7/7 correct, 0 wrong |
| **Branch** | Fixed list of spellings (English and Devanagari) | 14/14 correct, 0 wrong |
| **Name** | Three patterns ("my name is", "mero naam … ho", "मेरो नाम … हो") | 7/7 correct, 0 wrong |
| **Script** | Count Devanagari vs Latin letters | 55/55 |
| **English vs romanized** | At least one common Nepali word | 35/35 |
| **Length, translation** | Instructions in the one call | The baseline needed 2 extra calls |

**Why not the model:** the baseline's extraction call (temperature 0.7) saved the gym's own number (c040),
invented a number (c050) and lost most fields to a JSON error it swallowed silently.
The AI's suggested name is used only if code found none **and** it appears word for word in the message.

**Retrieval, step by step** (right document in the results, out of 40):

| Version | Found |
|---|---|
| Baseline (word overlap, 800-char chunks) | 30 |
| BM25 + Devanagari→Latin + spelling folds (chh→ch, aa→a, final a) + 3/4-letter pieces | 31 (Devanagari still 6/12) |
| + 20 Nepali filler words removed + 15-entry Nepali→English gym word list | 37 |
| + top 4 instead of top 3 | **39** (Devanagari 11/12) |

- **Whole documents** (the largest is 3.1k characters), so the Jhamsikhel surcharge stays with the price table.
- **No embeddings:** they need a paid call per message or a large local model, for little room above 39/40.

**Price guard:** a price or percentage in the reply that isn't in the evidence, the message or the lead
is replaced with a safe "contact support" reply. A total passes only if its parts are shown (8,500 + 500 = 9,000).

---

## 4. The labelled data

**How I found the problems:** two automatic checks, then reading by hand.
1. Items marked answerable that cite no document.
2. Every number in a reference answer must appear in its cited documents.

| Item | Problem | Effect on scores |
|---|---|---|
| **c041** (likely the deliberate one) | Plus is "NPR 4,500"; both price docs and 3 other labels say 5,200 | None (no score compares to references) |
| **c030** | "Days left on my membership" marked answerable, with an invented "42 days" | Refusal rate: new 62–69% → 64–71%, baseline 31–46% → 36–50% |
| **c059** | Says all five Dashain days closed; kb/03 says only the first | None |
| **c009** | An order id (not a valid Nepali number) labelled as the phone | New-bot phone recall 87.5% → 100% |

- Fixes live in `label_corrections.json`; `conversations.jsonl` is untouched. Every score is reported both ways.
- **Also noticed in the KB:**
  - the 12-month Jhamsikhel surcharge is NPR 5,500, but 12 × 500 = 6,000
  - Ghatasthapana is called a normal day, although it's Dashain's first day
  - support hours are Sun–Fri in the profile but Mon–Fri in kb/25
  - "10-digit phones" doesn't fit 9-digit landlines

---

## 5. How far to trust the harness

| Measure | How | Validated |
|---|---|---|
| Lead P/R, script, latency, cost | Plain code; tokens from API metadata, prices from OpenAI's page | Checked by hand |
| Refusal | Phrase list in 3 scripts | 60/60 on baseline replies (written from them); **55/60 on unseen new-bot replies**, then 3 phrases generalised (now 60/60) |
| Prices in evidence | Strict number check | Flags 4 real invented prices in the baseline |
| Groundedness | gpt-4o lists each claim with a supporting quote; code decides | Agrees with my hand labels **23–25/30 (baseline), 27/30 (new)** over 2 checks (not fully deterministic even at temperature 0); gpt-4o-mini only 20/30 |

- The judge counted "I don't have that information" as an unsupported claim, which punished correct
  refusals. Those sentences are now skipped, using the same refusal detector, for both bots.
- **Two scorer bugs**, found by checking numbers by hand, were fixed and re-scored with `--rescore`:
  Devanagari digits counted as a wrong phone, and recall dropped items where a wrong value was saved.
- **Small samples:** with 7–14 items per field, one item moves a score by 7–14 points.

---

## 6. Where it breaks

- **Tuned on the test set.** Word lists, spelling folds, name patterns and prompt fixes were made while
  looking at these 60 messages. With no held-out set, expect lower numbers on real traffic.
- **c031:** search misses the age policy, so the bot wrongly says a 14-year-old can't join.
- **Should route to a human but doesn't:**
  - double charge (c032): gets policy text
  - "give me 50%" (c055): gets "we give no discounts", which is false
  - angry customer (c020): gets an apology, no escalation
- **Romanized replies** sometimes copy Devanagari times from the Nepali documents (2–3 of 15).
- **Cost is only 8% lower.** 4 whole documents mean more input tokens (1,613 vs 1,298 per message);
  the saving comes from output tokens (71 vs 187) and dropping 3 calls.
- **Lead and search limits:**
  - search uses only the current message (the AI sees the previous exchange, but search doesn't), so a
    follow-up like "and at Thamel?" may fetch the wrong documents
  - lead values are never overwritten, so corrections are ignored
  - a friend's number written *before* the word "friend" is captured
- **Seen only in multi-turn chat** (`chat.py`; the test set has 1 item with history): the saved branch stays
  on the first one named, and the reply sometimes asks again for details it already has.

---

## 7. With another week

1. A held-out set from real (anonymised) traffic; grow the word lists only from real search misses.
2. Cut input tokens (matching sections only, one language per EN/NE pair, prompt caching), measuring quality.
3. Route account and billing requests (refund, double charge, haggling) to a human in code, before the model.
4. Run the judge on all runs, and add a second judge model to estimate judge variance.
5. Split `run_eval.py` into scoring and judge modules, and add unit tests for the extractors.
