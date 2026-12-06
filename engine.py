"""Pulse Fitness reply engine.

One AI call per message. Cleaning, lead capture, search and checks are plain code.
"""

import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).parent
PROFILE = json.loads((ROOT / "business_profile.json").read_text(encoding="utf-8"))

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


# Lead capture: phone

DIGIT_WORDS = {
    # romanized Nepali
    "sunya": "0", "ek": "1", "dui": "2", "do": "2", "tin": "3", "teen": "3", "char": "4",
    "panch": "5", "paanch": "5", "chha": "6", "cha": "6", "sat": "7", "saat": "7", "aath": "8", "nau": "9",
    # Nepali (Devanagari)
    "शून्य": "0", "एक": "1", "दुई": "2", "तीन": "3", "चार": "4", "पाँच": "5", "छ": "6",
    "सात": "7", "आठ": "8", "नौ": "9",
    # English
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9",
}

# Digits, with up to 3 separator characters (space, dash, dot, emoji...) between them.
DIGIT_RUN = re.compile(r"\d(?:[^\w\n]{0,3}\d)+")

# A number right after one of these words is an order id or someone else's number.
NOT_THEIR_NUMBER = re.compile(r"\b(order|id|invoice|ref|friend|sathi)\b|साथी", re.IGNORECASE)

GYM_NUMBERS = {re.sub(r"\D", "", number) for number in PROFILE["business_contact_numbers"]}


def spelled_digits_to_numbers(text):
    """'nau aath char ek do teen char panch chha sat' -> '9841234567'.

    Only runs of 7 or more number words are converted, because single words like
    'chha' (= "is") and 'do' appear in normal sentences.
    """
    words = text.split(" ")
    result, run = [], []
    for word in words + [""]:  # the empty word at the end flushes the last run
        bare = word.strip(".,!?।").lower()
        if bare in DIGIT_WORDS:
            run.append(word)
            continue
        if len(run) >= 7:
            result.append("".join(DIGIT_WORDS[w.strip(".,!?।").lower()] for w in run))
        else:
            result.extend(run)
        run = []
        result.append(word)
    return " ".join(result).strip()


def valid_nepali_phone(digits):
    """Return the 10-digit mobile or 9-digit landline, or None. Gym's own numbers are rejected."""
    if digits.startswith("977") and len(digits) in (12, 13):
        digits = digits[3:]
    is_mobile = re.fullmatch(r"9[78]\d{8}", digits)
    is_landline = re.fullmatch(r"01\d{7}", digits)
    if (is_mobile or is_landline) and digits not in GYM_NUMBERS:
        return digits
    return None


def extract_phone(message):
    """The customer's phone number, or None if there is none or it is ambiguous."""
    text = spelled_digits_to_numbers(clean_text(message))
    phones = set()
    for match in DIGIT_RUN.finditer(text):
        just_before = text[max(0, match.start() - 25):match.start()]
        if NOT_THEIR_NUMBER.search(just_before):
            continue
        phone = valid_nepali_phone(re.sub(r"\D", "", match.group()))
        if phone:
            phones.add(phone)
    return phones.pop() if len(phones) == 1 else None


# Lead capture: branch

# Official names, spellings seen in the test messages, and misspellings the
# baseline's own replies produced (बलुवाटर, थामेल, झम्सिकेल).
BRANCH_SPELLINGS = {
    "Thamel": ["thamel", "थमेल", "थामेल"],
    "Baluwatar": ["baluwatar", "baluatar", "बालुवाटार", "बलुवाटार", "बलुवाटर"],
    "Jhamsikhel": ["jhamsikhel", "jhamshikhel", "jhamsikel", "झम्सिखेल", "झम्सिकेल"],
}


def extract_branch(message):
    """The one branch named in the message, or None if none or more than one."""
    text = clean_text(message).lower()
    found = {branch for branch, spellings in BRANCH_SPELLINGS.items()
             if any(spelling in text for spelling in spellings)}
    return found.pop() if len(found) == 1 else None


# Lead capture: name

NAME_PATTERNS = [
    # "My name is Sabina Rai", "I'm Prakash": up to 3 capitalised words
    re.compile(r"\b(?i:my name is|i am|i'm)\s+((?:[A-Z][a-z]+ ?){1,3})"),
    # "mero naam Bikash Karki ho"
    re.compile(r"\bnaam\s+([a-zA-Z]+(?: [a-zA-Z]+){0,2}?)\s*(?:\bho\b|[.,]|$)", re.IGNORECASE),
    # "मेरो नाम सुमन थापा हो" / "मेरो नाम अनिता गुरुङ।"
    re.compile(r"नाम\s+([\u0900-\u097F]+(?: [\u0900-\u097F]+){0,2}?)\s*(?:हो|।|,|$)"),
]

# Capitalised words people write after "I'm" that are not names.
NOT_NAMES = {"Looking", "Interested", "Here", "Sorry", "Fine", "Good", "Not", "Just", "From", "New", "Sure"}


def extract_name(message):
    text = clean_text(message)
    for pattern in NAME_PATTERNS:
        match = pattern.search(text)
        if match and match.group(1).split()[0] not in NOT_NAMES:
            return match.group(1).strip()
    return None


def update_lead(lead, message):
    """Add what this message tells us. A value we already have is never replaced."""
    found = {
        "name": extract_name(message),
        "phone": extract_phone(message),
        "preferred_branch": extract_branch(message),
    }
    return {field: lead.get(field) or found[field] for field in found}


# Search: turning every script into the same simple letters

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
