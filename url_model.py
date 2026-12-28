"""Evaluate the existing path classifier on distinct, labeled URLs."""

import re
from urllib.parse import urlparse

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

DATA = "current-output-homepage_with_coded_hard_soft.csv"


def labeled_urls(path=DATA):
    rows = pd.read_csv(path, usecols=["url", "hard_soft"])
    rows = rows.dropna(subset=["hard_soft"])
    if not rows["hard_soft"].isin([0, 1]).all():
        raise ValueError("Expected binary hard_soft labels")
    if rows["url"].isna().any():
        raise ValueError("A labeled row is missing its URL")
    pairs = rows.drop_duplicates()
    if pairs["url"].duplicated().any():
        raise ValueError("Conflicting labels for the same URL")
    return pairs.reset_index(drop=True)


def path_text(url):
    tokens = re.split(r"[/\-]", urlparse(url).path)
    return " ".join(token.lower() for token in tokens if token)


def classifier():
    return make_pipeline(
        TfidfVectorizer(preprocessor=path_text), LogisticRegression()
    )


def evaluate(urls, labels, splits):
    """Predict each held-out URL once per pass, pooling hits across folds."""
    if not urls.index.equals(labels.index):
        raise ValueError("URL and label indexes must align")
    labels = labels.reset_index(drop=True)
    urls = urls.reset_index(drop=True)
    if urls.duplicated().any():
        raise ValueError("Use one observation per URL")
    predictions = pd.DataFrame(
        index=urls.index, columns=["Majority", "URL path"], dtype=float
    )
    for train, test in splits:
        if not predictions.iloc[test].isna().all().all():
            raise ValueError("Some URLs were tested twice")
        if urls.iloc[test].isin(urls.iloc[train]).any():
            raise ValueError("Training and test URLs overlap")
        for name, model in [
            ("Majority", DummyClassifier(strategy="most_frequent")),
            ("URL path", classifier()),
        ]:
            model.fit(urls.iloc[train], labels.iloc[train])
            predictions.loc[test, name] = model.predict(urls.iloc[test])
    if predictions.isna().any().any():
        raise ValueError("Some URLs were never tested")
    return predictions


def url_rule(urls, fallback):
    """US patterns, notnews/notnews 8dc831e, src/notnews/classifiers.py."""
    hard = urls.str.contains(
        "politi|usnews|world|national|state|elect|vote|govern|campaign|war|"
        "polic|econ|unemploy|racis|energy|abortion|"
        "educa|healthcare|immigration"
    )
    soft = urls.str.contains(
        "sport|entertainment|arts|fashion|style|lifestyle|leisure|celeb|"
        "movie|music|gossip|food|travel|horoscope|weather|gadget"
    )
    return hard.astype(int).where(hard != soft, fallback)
