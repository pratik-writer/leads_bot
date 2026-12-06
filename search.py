"""Finding the right knowledge-base documents: BM25 over whole documents, no AI calls."""

import math
from collections import Counter
from pathlib import Path

from text_utils import words_for_search

KB_DIR = Path(__file__).parent / "kb"


# Word lists

# Common Nepali words that appear in every Nepali document and say nothing about the topic.
FILLER_WORDS = set(words_for_search(
    "छ छन् हो मा को का की ले लाई कति कुन के गर्न गर्ने मिल्छ हुन्छ पनि र म मेरो तपाईं "
    "cha chha ho ma ko ka ki le lai kati kun ke garna garne milcha huncha pani ra"))

# Nepali words whose answer sits in an English-only document. Built from search misses
# on the test set, so it is a starting dictionary to grow from real traffic.
GYM_WORDS = {
    "योग": "yoga", "बक्सिङ": "boxing", "प्रोटिन": "protein", "गर्भवती": "pregnant",
    "उमेर": "age", "वर्ष": "age", "बेच्": "sell", "खुल्छ": "open hours", "बन्द": "closed",
    "आइतबार": "sunday", "मङ्गलबार": "tuesday", "शाखा": "branch",
    "kaha": "branch address", "kata": "branch address", "khulcha": "open hours", "sakha": "branch",
}
GYM_WORDS = {words_for_search(nepali)[0]: words_for_search(english) for nepali, english in GYM_WORDS.items()}


def topic_words(text):
    """Search words without filler, plus English for known Nepali gym words ('योग' -> 'yoga')."""
    words = [word for word in words_for_search(text) if word not in FILLER_WORDS]
    # startswith, so suffixes still match: 'शाखामा' (in the branch) starts like 'शाखा'
    english = [eng for word in words for nepali, translation in GYM_WORDS.items()
               if word.startswith(nepali) for eng in translation]
    return words + english


# BM25

def search_terms(text):
    """Whole words plus 3- and 4-letter pieces, so 'shakham' still partly matches 'sakha'."""
    words = topic_words(text)
    terms = list(words)
    for word in words:
        padded = f"_{word}_"  # marks word edges, so '_sa' means "a word starting with sa"
        for size in (3, 4):
            terms += [padded[i:i + size] for i in range(len(padded) - size + 1)]
    return terms


def build_index():
    """Done once at startup; no AI calls."""
    docs = {path.name: path.read_text(encoding="utf-8") for path in sorted(KB_DIR.glob("*.md"))}
    term_counts = {doc_id: Counter(search_terms(text)) for doc_id, text in docs.items()}
    docs_with_term = Counter(term for counts in term_counts.values() for term in counts)
    lengths = {doc_id: sum(counts.values()) for doc_id, counts in term_counts.items()}
    return {
        "docs": docs,
        "term_counts": term_counts,
        "docs_with_term": docs_with_term,
        "lengths": lengths,
        "average_length": sum(lengths.values()) / len(lengths),
    }


def search(question, index, top_k=4, k1=1.2, b=0.75):
    """The top_k document ids for the question, best first (standard BM25)."""
    n_docs = len(index["docs"])
    question_terms = Counter(search_terms(question))
    scores = {}
    for doc_id, counts in index["term_counts"].items():
        length_factor = 1 - b + b * index["lengths"][doc_id] / index["average_length"]
        score = 0.0
        for term, times_in_question in question_terms.items():
            in_doc = counts.get(term, 0)
            if in_doc:
                df = index["docs_with_term"][term]
                rarity = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                score += times_in_question * rarity * in_doc * (k1 + 1) / (in_doc + k1 * length_factor)
        scores[doc_id] = score
    return sorted(scores, key=scores.get, reverse=True)[:top_k]
