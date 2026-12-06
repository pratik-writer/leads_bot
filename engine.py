"""Pulse Fitness reply engine.

One AI call per message. Cleaning, lead capture, search and checks are plain code.
"""

import re
import unicodedata

# ---------------------------------------------------------------- 1. cleaning

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
DEVANAGARI_LETTER = re.compile(r"[\u0900-\u097F]")
LATIN_LETTER = re.compile(r"[A-Za-z]")


def clean_text(text):
    """Same text, one form: NFC Unicode, ASCII digits, single spaces."""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(DEVANAGARI_DIGITS)
    return " ".join(text.split())


def detect_script(text):
    """'devanagari' or 'latin', whichever has more letters (mixed messages included)."""
    devanagari = len(DEVANAGARI_LETTER.findall(text))
    latin = len(LATIN_LETTER.findall(text))
    return "devanagari" if devanagari > latin else "latin"


def reply_script_instruction(script):
    if script == "devanagari":
        return "Reply in Nepali, written in Devanagari script."
    return ("Reply in the customer's language using Latin letters: English if they wrote English, "
            "romanized Nepali (Nepali in English letters, e.g. 'sauna Baluwatar ma chha') if they "
            "wrote Nepali in English letters. Never use Devanagari.")
