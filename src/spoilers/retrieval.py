"""TF-IDF retrieval of synopsis passages for review sentences (Lecture 10).

One vectorizer is fit on every movie's passages, so IDF reflects how
distinctive a term is across plots. Queries only score passages from the
review's own movie.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class Hit:
    passage_idx: int
    score: float
    text: str


class PassageIndex:
    def __init__(self, movies: dict[str, dict], **vectorizer_kwargs):
        self.passages: dict[str, list[str]] = {mid: m["passages"] for mid, m in movies.items() if m["passages"]}
        corpus = [p for ps in self.passages.values() for p in ps]
        # min_df=2 drops one-off typos on the real corpus; tiny test corpora need min_df=1.
        kwargs = dict(stop_words="english", sublinear_tf=True, min_df=2 if len(corpus) >= 100 else 1)
        kwargs.update(vectorizer_kwargs)
        self.vectorizer = TfidfVectorizer(**kwargs)
        matrix = self.vectorizer.fit_transform(corpus)
        self.matrices = {}
        start = 0
        for mid, ps in self.passages.items():
            self.matrices[mid] = matrix[start : start + len(ps)]
            start += len(ps)

    def scores(self, movie_id: str, sentences: list[str]) -> np.ndarray:
        """Cosine similarity, shape (len(sentences), n_passages). Rows are L2-normalised by TF-IDF."""
        if movie_id not in self.matrices or not sentences:
            return np.zeros((len(sentences), 0))
        q = self.vectorizer.transform(sentences)
        return (q @ self.matrices[movie_id].T).toarray()

    def max_scores(self, movie_id: str, sentences: list[str]) -> np.ndarray:
        s = self.scores(movie_id, sentences)
        return s.max(axis=1) if s.shape[1] else np.zeros(len(sentences))

    def top_k(self, movie_id: str, sentence: str, k: int = 1) -> list[Hit]:
        s = self.scores(movie_id, [sentence])
        if s.shape[1] == 0:
            return []
        row = s[0]
        order = np.argsort(-row)[:k]
        return [Hit(int(i), float(row[i]), self.passages[movie_id][i]) for i in order]
