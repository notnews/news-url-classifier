"""Checks for the notebook's evaluation contract."""

import tempfile
import unittest
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold

from url_model import classifier, evaluate, labeled_urls, path_text, url_rule


class URLTest(unittest.TestCase):
    def test_corpus(self):
        pairs = labeled_urls()
        self.assertEqual(len(pairs), 292)
        self.assertEqual(pairs.url.nunique(), 292)
        self.assertEqual(
            pairs.hard_soft.value_counts().to_dict(), {1: 174, 0: 118}
        )

    def test_conflicting_labels(self):
        with tempfile.TemporaryDirectory() as d:
            csv = Path(d) / "toy.csv"
            csv.write_text(
                "url,hard_soft\nhttps://x/post,0\nhttps://x/post,1\n"
            )
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                labeled_urls(csv)

    def test_vocabulary(self):
        model = classifier()
        model.fit(["https://a/polls", "https://b/arts"], [1, 0])
        model.predict(["https://c/unseen"])
        self.assertEqual(set(model[0].vocabulary_), {"polls", "arts"})
        self.assertEqual(
            path_text("https://a/US/New-York?polls#arts"), "us new york"
        )

    def test_comparison(self):
        urls = pd.Series([f"https://a/{i}" for i in range(8)])
        with self.assertRaisesRegex(ValueError, "overlap"):
            evaluate(urls, pd.Series([0, 1] * 4), [([0, 1], [1, 2])])
        labels = pd.Series([0, 1] * 4)
        urls = urls + labels.map({0: "/arts", 1: "/polls"})
        pred = evaluate(urls, labels, StratifiedKFold(2).split(urls, labels))
        scores = pred.eq(labels, axis=0).mean()
        self.assertEqual(scores.to_dict(), {"Majority": 0.5, "URL path": 1.0})

    def test_swapped_label_index(self):
        urls = pd.Series(["https://a/arts", "https://b/polls"])
        labels = pd.Series([1, 0], index=[1, 0])
        with self.assertRaisesRegex(ValueError, "align"):
            evaluate(urls, labels, [])

    def test_rule_falls_back_for_ambiguous_urls(self):
        keys = pd.Series(["/politics", "/sports", "/politics/sports", "/us"])
        self.assertEqual(
            url_rule(keys, pd.Series([0, 1, 0, 1])).tolist(), [1, 0, 0, 1]
        )

    def test_hostname_counts(self):
        data = labeled_urls()
        urls = data.url
        y = data.hard_soft
        hosts = urls.map(lambda url: urlparse(url).hostname)
        self.assertEqual(hosts.nunique(), 60)
        splits = LeaveOneGroupOut().split(urls, y, groups=hosts)
        pred = evaluate(urls, y, splits)
        pred["Rule"] = url_rule(urls, pred["Majority"])
        hits = pred.eq(y, axis=0).groupby(y).sum()
        self.assertEqual(hits.loc[0].tolist(), [0, 28, 36])
        self.assertEqual(hits.loc[1].tolist(), [174, 170, 171])
