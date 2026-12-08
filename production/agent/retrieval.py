"""RAG retrieval over the project reports (TF-IDF; no extra model in RAM)."""
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

ROOT = Path(__file__).resolve().parents[2]


def _chunks(path, size=900):
    heading, buf = "", ""
    for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")):
        block = block.strip()
        if not block:
            continue
        starts_section = block.startswith("#")
        if buf and (starts_section or len(buf) + len(block) > size):
            yield heading, buf
            buf = ""
        if starts_section:
            heading = block.splitlines()[0].lstrip("# ").strip()
        buf = f"{buf}\n\n{block}".strip()
    if buf:
        yield heading, buf


class ReportIndex:
    def __init__(self, root=ROOT):
        files = sorted((root / "reports").glob("*.md")) + [root / "README.md"]
        self.docs = [dict(source=str(f.relative_to(root)), section=h,
                          text=t[:900])
                     for f in files if f.exists() for h, t in _chunks(f)]
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                   sublinear_tf=True)
        self.matrix = (self.vec.fit_transform(
            [f"{d['section']}\n{d['text']}" for d in self.docs])
            if self.docs else None)

    def search(self, query, k=3):
        if self.matrix is None:
            return []
        scores = linear_kernel(self.vec.transform([query]), self.matrix)[0]
        best = scores.argsort()[::-1][:k]
        return [dict(self.docs[i], score=round(float(scores[i]), 3))
                for i in best if scores[i] > 0]
