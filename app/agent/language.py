"""Which language the rider wrote in, so the reply can match it.

Models drift back to English when the system prompt and tool results are all
English, so the reply language is detected in code and restated in a short
instruction placed after the rider's message, where it is followed reliably.
"""

import re
from typing import Literal

Language = Literal["english", "urdu", "roman_urdu"]

_URDU_SCRIPT = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
_WORDS = re.compile(r"[a-z]+")
# Common Roman Urdu words that are not also everyday English words
# ("me", "to", "main", "par", "hum" are left out on purpose).
_ROMAN_URDU = frozenset(
    """
    hai hain ho hoga hogi hoon tha thi thay kal aaj parson subha subah sham shaam raat dopahar
    baje bajay bajey se ka ki ke ko mein mujhe mujhko mera meri mere hamara hamari humein aap tum
    kya kyun kaise kesay kahan kab kitna kitni nahi nahin haan theek thik acha accha achha
    jana jaana chalna chalo chalein karna karo karein krna kro krdo kardo banao bana
    banana batao bataein btao bhai yaar yar wala wali walay liye sath saath abhi phir chahiye
    chahta chahti dekho raha rahi rahe gaya gayi apna apni jao jayen jaen safar zara agla agle
    pichla shukriya meharbani jaldi dair masla
    """.split()
)

INSTRUCTIONS: dict[str, str] = {
    "roman_urdu": (
        "Language: the rider is writing in Roman Urdu (Urdu in Latin letters). Write your whole reply in "
        "natural Roman Urdu, e.g. \"Theek hai bhai, Saturday 21 Nov subha 06:30 baje Islamabad se Naran ka plan "
        "tayyar hai. Confirm dabayein.\" Keep place names, dates and 24-hour times as they are. Write the "
        "suggestion chips in Roman Urdu too."
    ),
    "urdu": (
        "Language: the rider is writing in Urdu script. Write your whole reply in Urdu script (place names, "
        "dates and 24-hour times may stay as they are). Write the suggestion chips in Urdu script too."
    ),
}


def detect_language(text: str) -> Language:
    letters = [ch for ch in text if ch.isalpha()]
    if letters and sum(1 for ch in letters if _URDU_SCRIPT.match(ch)) / len(letters) >= 0.3:
        return "urdu"
    words = _WORDS.findall(text.lower())
    hits = sum(1 for word in words if word in _ROMAN_URDU)
    if hits >= 2 or (hits == 1 and len(words) <= 3):
        return "roman_urdu"
    return "english"


def language_instruction(text: str) -> str | None:
    """A short system note for non-English messages; None for English."""
    return INSTRUCTIONS.get(detect_language(text))


# --- Multi-day requests ---------------------------------------------------------------
# Same technique as the language note: the rule is in the system prompt, but the
# model only follows it reliably when restated right after the rider's message.

_COUNT = r"(?:\d{1,2}|two|three|four|five|six|seven|eight|nine|ten|multi|several|a few)"
_MULTI_DAY = re.compile(
    "|".join(
        (
            rf"\b{_COUNT}[\s-]*days?[\s-]*(?:long\s+)?(?:tour|trip|ride|journey|safar|plan|road\s?trip)\b",
            rf"\bfor\s+{_COUNT}\s+days\b",
            r"\b(?:\d{1,2}|do|teen|char|chaar|paanch|panch)\s+din\b",
            r"\bsplit\s+(?:it\s+)?into\s+(?:\d+|two|three)\s+(?:days|stages)\b",
            r"\b(?:week[\s-]*long|one[\s-]*week|1[\s-]*week)\s+(?:tour|trip|ride)\b",
        )
    ),
    re.IGNORECASE,
)

MULTI_DAY_INSTRUCTION = (
    "Multi-day request: the rider wants a tour of several days (or to split a long ride). A Carvaan trip is one "
    "day's ride, so: (1) in one round, search the start and the first overnight town (about 7 hours of riding or "
    "less from the start; e.g. for Lahore → Hunza: Islamabad); (2) call update_trip_draft for day 1 only, with "
    "the first overnight town as end_place_id, never the tour's final destination; (3) in your reply, list all "
    "the daily stages with their overnight towns (e.g. Day 1 Lahore → Islamabad, Day 2 Islamabad → Besham, "
    "Day 3 Besham → Chilas, Day 4 Chilas → Hunza) and say the next days can be added after day 1 is confirmed."
)


def multi_day_instruction(text: str) -> str | None:
    return MULTI_DAY_INSTRUCTION if _MULTI_DAY.search(text) else None
