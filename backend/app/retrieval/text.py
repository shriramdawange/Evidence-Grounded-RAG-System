"""Shared text utilities: tokenisation, light stemming, numbers and negation detection."""
from __future__ import annotations

import re
from functools import lru_cache

from nltk.stem import PorterStemmer

STOPWORDS = frozenset("""
a an the and or but if then else of to in on at by for from with as is are was were be been being
it its this that these those there here which who whom whose what when where why how do does did
doing have has had having i you he she we they them their our your his her my me us can could should
would will shall may might must about into over under than so such also any all each both more most
very just only other another some own same too s t
many much get gets got give take long must need needs know tell say make made like want wants
""".split())

NEGATION_WORDS = frozenset({"not", "no", "never", "none", "cannot", "without", "neither", "nor",
                            "nothing", "nobody", "prohibited", "forbidden", "unless"})

_WORD = re.compile(r"[a-z0-9]+(?:[.,'][0-9]+)?")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def normalise(text: str) -> str:
    text = text.lower().replace("\u2019", "'")
    text = re.sub(r"n't\b", " not", text)
    return text


_porter = PorterStemmer()


@lru_cache(maxsize=65536)
def stem(word: str) -> str:
    """Porter stemming (approval/approved -> approv, passwords -> password)."""
    return _porter.stem(word)


def tokens(text: str) -> list[str]:
    """Lower-cased word tokens (numbers kept), without stopwords, stemmed."""
    words = re.findall(r"[a-z0-9]+", normalise(text))
    return [stem(w) for w in words if w not in STOPWORDS and w not in NEGATION_WORDS]


def all_tokens(text: str) -> list[str]:
    """Like tokens() but keeps stopwords. Used for bigram features."""
    return [stem(w) for w in re.findall(r"[a-z0-9]+", normalise(text))]


def content_set(text: str) -> set[str]:
    return set(tokens(text))


def numbers(text: str) -> set[str]:
    return {m.replace(",", "") for m in _NUMBER.findall(text)}


def has_negation(text: str) -> bool:
    return any(w in NEGATION_WORDS for w in re.findall(r"[a-z]+", normalise(text)))
