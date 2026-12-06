"""Text helpers shared by lead capture and search: cleaning, script detection, Nepali to Latin."""

import re
import unicodedata


# Cleaning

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


# Turning every script into the same simple letters

VOWELS = {"अ": "a", "आ": "aa", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri",
          "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au"}
VOWEL_SIGNS = {"ा": "aa", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri",
               "े": "e", "ै": "ai", "ो": "o", "ौ": "au"}
CONSONANTS = dict(zip(
    "क ख ग घ ङ च छ ज झ ञ ट ठ ड ढ ण त थ द ध न प फ ब भ म य र ल व श ष स ह".split(),
    "k kh g gh ng ch chh j jh n t th d dh n t th d dh n p ph b bh m y r l w sh sh s h".split()))
HALANT = "्"  # removes a consonant's built-in "a" sound
MARKS = {"ं": "n", "ँ": "n", "ः": "h", "़": ""}


def to_latin(text):
    """Nepali script to plain English letters: 'सौना' -> 'sauna'. Latin text passes through."""
    letters = []
    for i, char in enumerate(text):
        if char in CONSONANTS:
            next_char = text[i + 1] if i + 1 < len(text) else ""
            silent_a = next_char in VOWEL_SIGNS or next_char == HALANT
            letters.append(CONSONANTS[char] + ("" if silent_a else "a"))
        elif char == HALANT:
            continue
        else:
            letters.append(VOWELS.get(char) or VOWEL_SIGNS.get(char) or MARKS.get(char, char))
    return "".join(letters)


def even_out_spelling(word):
    """Spelling differences seen in the test messages: chha/cha, aaitabar/aitabar, thamela/thamel."""
    word = word.replace("chh", "ch").replace("aa", "a")
    return word[:-1] if len(word) > 2 and word.endswith("a") else word


def words_for_search(text):
    latin = to_latin(clean_text(text).lower())
    return [even_out_spelling(word) for word in re.findall(r"[a-z0-9]+", latin)]
