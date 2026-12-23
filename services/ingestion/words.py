"""A book's words, reduced to the form its word record keys on, and which of them are names.

Ingestion records how a book uses each word (book_words); retrieval checks text written for a
reader against that record for names they have not reached yet. Both must read and reduce a
word the same way, or a name would never match its record, so identical copies live in
services/ingestion and services/retrieval (tests/test_words.py fails if they drift).
"""

import re

LETTER = r"[^\W\d_]"
# Latin, Greek and Cyrillic capitals with their accented forms: re has no class for them
CAPITAL = "".join(c for c in map(chr, [*range(0x530), *range(0x1E00, 0x1F00)]) if c.isupper())

WORD = re.compile(rf"{LETTER}+(?:['\u2019]{LETTER}+)*")
# What could be a name: a capitalized word of two letters or more ("Xu", "Bj\u00f6rn", "Garcia"),
# which is neither a form of address nor the pronoun in "I'm"
CAPITALIZED = re.compile(rf"\b(?!I['\u2019]|(?:Mr|Mrs|Ms|Dr|St)\b)[{CAPITAL}](?:['\u2019]?{LETTER})+")
# What stands before a word that is capitalized whatever it is: one opening a sentence, a line,
# a quotation or a bracket
_OPENING = re.compile(r"(?:^|[.!?:;\n\u2026\u2014\[(\"\u201c\u2018'-])\W*$")

# A name is a word the book writes as one at least this many times as often as in lowercase.
# It used to be a word never written in lowercase, so one typo in 3,000 chapters switched the
# check off for a character: 31% of the most used names after chapter 1291 of Shadow Slave got
# through it, against 15% now. Any value from 1 to 20 gives the same results on both books.
NAME_RATIO = 3


def stem(word: str) -> str:
    """Lowercased, with plurals and possessives folded: "Baskervilles" and "Baskerville's"
    both become "baskerville", "Memories" becomes "memory". The possessive goes first, so that
    a name ending in s stays one word: "Nephis" and "Nephis's" are both "nephi"."""
    word = word.replace("\u2019", "'").strip("'").lower().removesuffix("'s")
    if word.endswith("ies") and len(word) > 5:
        return word[:-3] + "y"
    return word[:-1] if word.endswith("s") and len(word) > 3 else word


def word_uses(text: str) -> dict[str, tuple[int, int]]:
    """How often `text` uses each word, reduced, as a name and in lowercase. A capital counts
    only where nothing else explains it: not in a word that opens a sentence or a quotation,
    nor in one written all in capitals."""
    uses: dict[str, tuple[int, int]] = {}
    for match in WORD.finditer(text):
        word = match.group()
        key = stem(word)
        names, lowercase = uses.get(key, (0, 0))
        if word[0].islower():
            lowercase += 1
        elif not word.isupper() and not _OPENING.search(text[max(0, match.start() - 12):match.start()]):
            names += 1
        uses[key] = (names, lowercase)
    return uses


def is_name(name_uses: int, lowercase_uses: int) -> bool:
    return name_uses > 0 and name_uses >= NAME_RATIO * lowercase_uses
