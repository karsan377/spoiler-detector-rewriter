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


class DensePassageIndex:
    """Bi-encoder retrieval (Lecture 10, "approach 2"): passages and review sentences are embedded
    separately with a small sentence-embedding model and scored by cosine similarity.

    Same interface as PassageIndex (passages, scores). Passage vectors are computed lazily per
    movie, so only the movies actually queried are encoded.
    """

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # BGE convention

    def __init__(self, movies: dict[str, dict], model_name: str = "BAAI/bge-small-en-v1.5", device: str | None = None,
                 batch_size: int = 64):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.passages: dict[str, list[str]] = {mid: m["passages"] for mid, m in movies.items() if m["passages"]}
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        self.batch_size = batch_size
        self._cache: dict[str, np.ndarray] = {}

    def _embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch_size):
            enc = self.tokenizer(texts[i : i + self.batch_size], padding=True, truncation=True, max_length=512,
                                 return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                cls = self.model(**enc).last_hidden_state[:, 0]  # BGE uses the [CLS] vector
            out.append(self.torch.nn.functional.normalize(cls, dim=-1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0))

    def scores(self, movie_id: str, sentences: list[str]) -> np.ndarray:
        if movie_id not in self.passages or not sentences:
            return np.zeros((len(sentences), 0))
        if movie_id not in self._cache:
            self._cache[movie_id] = self._embed(self.passages[movie_id])
        q = self._embed([self.QUERY_PREFIX + s for s in sentences])
        return q @ self._cache[movie_id].T


def build_index(kind: str, movies: dict[str, dict]):
    """kind: "tfidf" (default in all reported runs) or "dense"."""
    if kind == "tfidf":
        return PassageIndex(movies)
    if kind == "dense":
        return DensePassageIndex(movies)
    raise ValueError(f"unknown retriever: {kind}")
