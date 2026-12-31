"""Turn free-text intake notes into numbers: TF-IDF plus 20 rule-based signals."""

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

MONTHLY_INCOME_CAP = 5000
INCOME = re.compile(r"(?:earn(?:ing)?|making|make|benefits of|income of)\D{0,15}\$\s?([\d,]+)", re.I)
RENT = re.compile(r"rent\w*\b[^.$]*\$\s?([\d,]+)", re.I)
CHILD_COUNT = re.compile(r"(\d+)\s+(?:children|kids)|children ages ([\d, and]+)", re.I)

# Order matters: tests and saved models refer to these positions.
FLAGS = [
    ("unemployed", r"unemployed|lost my job|no outside income|looking for work"),      # 0
    ("part_time", r"part[- ]time|hours a week"),                                       # 1
    ("self_employed", r"self[- ]employed|freelance"),                                  # 2
    ("disability", r"disab"),                                                          # 3
    ("caregiver", r"caregiver|caring for"),                                            # 4
    ("student", r"student"),                                                           # 5
    ("renting", r"\brent(?:ing)?\b"),                                                  # 6
    ("unhoused", r"unhoused|homeless|shelter|evicted"),                                # 7
    ("owns_home", r"own my home|mortgage"),                                            # 8
    ("staying_with_family", r"staying with (?:family|friends)"),                       # 9
    ("has_children", r"\bchild(?:ren)?\b|\bkids?\b"),                                  # 10
    ("single_parent", r"single parent"),                                               # 11
    ("uninsured", r"no health insurance|uninsured|lost my employer-sponsored"),        # 12
    ("has_utilities", r"electricity|heating|utility|utilities|gas service|shutoff"),   # 13
    ("no_legal_status", r"do not have legal immigration status|undocumented"),         # 14
    ("permanent_resident", r"permanent resident"),                                     # 15
    ("health_need", r"chronic|medication|pregnant|medical care"),                      # 16
]
_COMPILED = [re.compile(p, re.I) for _, p in FLAGS]
N_STRUCTURED = len(FLAGS) + 3


def _amount(match):
    return float(match.group(1).replace(",", "")) if match and match.group(1).strip(",") else None


def extract_income_signal(text):
    """Monthly income scaled to 0-1 (capped at $5,000). 0.5 when no income is stated."""
    value = _amount(INCOME.search(text))
    return 0.5 if value is None else min(value / MONTHLY_INCOME_CAP, 1.0)


def _children(text):
    m = CHILD_COUNT.search(text)
    if not m:
        return 0
    return int(m.group(1)) if m.group(1) else len(re.findall(r"\d+", m.group(2)))


def extract_structured_features(texts):
    rows = []
    for text in texts:
        rent = _amount(RENT.search(text))
        rows.append([float(bool(p.search(text))) for p in _COMPILED]
                    + [extract_income_signal(text), min((rent or 0) / 2000, 1.0), min(_children(text), 6) / 6])
    return np.array(rows, dtype=float)


class FeaturePipeline:
    def __init__(self):
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=3, sublinear_tf=True)

    def fit(self, texts):
        self.tfidf.fit(texts)
        return self

    def transform(self, texts):
        return np.hstack([self.tfidf.transform(texts).toarray(), extract_structured_features(texts)])
