# NOTES — Pulse Fitness lead capture and grounded reply

Run the evaluation: `python run_eval.py --bot new --runs 3` (and `--bot baseline --runs 3`).
`--rescore` re-scores saved outputs without API calls. Numbers: `results/*_scores.json`, same harness and
60 messages, both bots on gpt-4o-mini, 3 runs each (min–max), corrected labels (section 4).

## 1. Result

| | Baseline | New |
|---|---|---|
| Provider calls / message | 4.0–4.1 | **1.0** |
| Cost / message | $0.000310 | **$0.000285** (−8%) |
| Latency mean / p95 | 5.2 s / 7.7–8.8 s | **1.5 s / 1.9–2.1 s** |
| Name P / R | 100 / 0–29 % | **100 / 100 %** |
| Phone P / R | 25–67 / 0–29 % | **100 / 100 %** |
| Branch P / R | 100 / 7–29 % | **100 / 100 %** |
| Right KB document retrieved | 75 % | **97.5 %** |
| Refuses when KB can't answer (14) | 36–50 % | **64–71 %** |
| Refuses when KB can answer (40) | 5 % | **0 %** |
| Reply in customer's script | 75 % (romanized 0/15) | **95–97 %** (romanized 12–13/15) |
| Prices/amounts found in evidence | 70–75 % | **95 %** |
| Grounded, LLM judge (run 1) | 78 % | **92 %** |

Indexing: 0 provider calls, 0.03 s, rebuilt only when `kb/` changes. The judge (gpt-4o, ~$0.34 per 60
replies) is evaluation-only, outside the per-message budget.

## 2. Architecture: one call, everything else is code

`leads.py` (phone, branch, name) → `text_utils.py` (reply language) → `search.py` (BM25, top 4 whole
documents) → `reply.py` (one gpt-4o-mini call, temperature 0, strict JSON schema) → checks in code.
The prompt gets the message, 4 documents, the known lead fields and the last 2 turns, never the whole conversation.

## 3. What I deliberately did not use a model for, and the numbers behind it

- **Lead fields.** Phone: regex for digit runs (spaces, dashes, emoji, Devanagari digits, number words in
  runs of 7 or more), Nepali number rules, the business's own numbers rejected, and numbers after "order/id/
  friend" rejected. Branch: a fixed spelling list. Name: three patterns. Result: 28/28 correct, 0 wrong. The
  baseline's model (temperature 0.7) saved the gym's own number (c040), invented one (c050) and lost most
  fields to a swallowed JSON error. An AI-proposed name is used only if code found none and it appears
  verbatim in the message.
- **Language detection.** Script is counted by Unicode range (55/55 correct). English vs romanized Nepali
  by "at least one common Nepali word" (35/35). The baseline spent a call on this, then translated every
  romanized reply into Devanagari.
- **Shortening and translation calls** were removed. Length and script are instructions in the one call.
- **Retrieval.** BM25 over words plus 3/4-letter pieces after Devanagari→Latin transliteration and three
  spelling folds (chh→ch, aa→a, final a). Measured: baseline 30/40, plain BM25 31/40 (Devanagari still 6/12),
  plus 20 Nepali filler words and a 15-entry Nepali→English gym word list 37/40, top 4 39/40 (Devanagari
  11/12). Whole documents (the largest is 3.1k characters), so the Jhamsikhel surcharge stays with the price
  table. No embeddings: a paid call per message or a large local model, for little headroom over 39/40.
- **Price guard.** Any price or percentage in the reply that is not in the evidence, the message or the lead
  is blocked and replaced with a safe "contact support" reply. A total passes only if its two different parts
  are shown (8,500 + 500 = 9,000).

## 4. The labelled data

Found by two mechanical checks, then read by hand: (a) answerable items with no source document,
(b) every number in a reference answer must occur in its cited documents. Corrections are in
`label_corrections.json`. `conversations.jsonl` is untouched, and every score is reported both ways.

- **c041 (most likely the deliberate one):** Plus is "NPR 4,500"; kb/04, kb/05 and three other labels say 5,200.
- **c030:** "days left on my membership" is labelled answerable, with an invented "42 days" reference.
- **c059:** the reference says all five Dashain days are closed; kb/03 says only the first day.
- **c009:** an order id (7781920334, not a valid Nepali number) is labelled as the customer's phone.

Effect: no automatic score compares replies with reference answers, so c041 and c059 change no number. They
would mislead a reference-matching judge. c009 moves new-bot phone recall from 87.5% to 100%. c030 moves one
item from answerable to unanswerable: the new bot's correct-refusal rate goes 62–69% → 64–71%, the
baseline's 31–46% → 36–50%. Also noticed: the 12-month Jhamsikhel surcharge is NPR 5,500 (12 × 500 = 6,000);
Ghatasthapana is called a normal day although it is Dashain's first day; support hours are Sun–Fri in the
profile but Mon–Fri in kb/25; "10-digit phones" doesn't fit 9-digit landlines.

## 5. How the harness measures, and how far to trust it

- **Refusal:** a phrase list in three scripts. Hand labels agree 60/60 on baseline replies (written from
  them, so optimistic) but only **55/60 on unseen new-bot replies**. It missed new phrasings, so three
  phrases were generalised; both sets now agree 60/60.
- **Groundedness:** (1) the strict number check above. (2) A gpt-4o judge lists each claim with a supporting
  quote; code decides "grounded". Against 30 hand-labelled replies per bot, gpt-4o-mini agreed 20/30, so I
  used gpt-4o: **25/30 (baseline), 27/30 (new)**, errors in both directions (`results/judge_validation.json`).
  It flagged "I don't have that information" as a claim, punishing correct refusals; such sentences are
  now filtered with the same refusal detector, for both bots.
- **Scorer bugs** were found by checking numbers by hand: Devanagari digits counted as a wrong phone, and
  recall dropped items where a wrong value was saved. Both were fixed and re-scored with `--rescore`.
- With 7–14 items per field, one item moves a score by 7–14 points.

## 6. Where it breaks

- **Tuned on the test set.** Word lists, spelling folds, name patterns and prompt fixes were made while
  looking at these 60 messages. With no held-out set, expect lower numbers on real traffic.
- **c031:** search misses the age policy, so the bot wrongly says a 14-year-old can't join.
- **Requests it should route but doesn't:** a double charge (c032) gets policy text, "give me 50%" (c055) gets
  "we give no discounts" (false), and an angry customer (c020) gets an apology without escalation.
- **Romanized replies** sometimes copy Devanagari times from Nepali documents (2–3 of 15).
- **Cost is only 8% lower.** Four whole documents mean more input tokens than the baseline (1,613 vs 1,298
  per message). The saving comes from output tokens (71 vs 187) and from dropping 3 calls.
- Only the current message is searched (follow-ups like "and at Thamel?" can miss); lead values are never
  overwritten (corrections are ignored); a friend's number written before the word "friend" is captured.
- Seen in multi-turn use (`chat.py`), invisible to the test set (only 1 of 60 items has history): the saved
  branch stays on the first one named even when interest moves to another, and the reply sometimes asks
  again for details already in KNOWN DETAILS.

## 7. With another week

1. A held-out set from real (anonymised) traffic; grow the word lists only from real search misses.
2. Cut input tokens (matching sections only, one language per EN/NE pair, prompt caching), measuring quality.
3. Route account and billing requests (refund, double charge, haggling) to a human in code, before the model.
4. Run the judge on all runs, and add a second judge model to estimate judge variance.
5. Split `run_eval.py` into scoring and judge modules, and add unit tests for the extractors.
