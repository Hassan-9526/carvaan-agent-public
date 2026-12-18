"""Small keyword search over Carvaan help articles (the `rag_search` tool).

Articles are Markdown files in KNOWLEDGE_DIR. Each `#`/`##` section becomes
one searchable chunk. This is deliberately dependency-free; it can be swapped
for embeddings + a vector store later without changing the tool contract.
"""

import math
import re
from collections import Counter
from pathlib import Path

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "can", "do", "does", "for", "from",
    "how", "i", "in", "is", "it", "me", "my", "of", "on", "or", "the", "to", "what",
    "when", "where", "which", "with", "you", "your",
}


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


def _slug(text: str) -> str:
    return "-".join(_TOKEN.findall(text.lower()))[:60] or "section"


class KnowledgeBase:
    def __init__(self, directory: str | Path) -> None:
        self._chunks: list[dict] = []
        self._load(Path(directory))
        self._doc_freq: Counter[str] = Counter()
        for chunk in self._chunks:
            self._doc_freq.update(set(chunk["tokens"]))
        self._avg_len = (
            sum(len(c["tokens"]) for c in self._chunks) / len(self._chunks) if self._chunks else 0
        )

    @property
    def is_empty(self) -> bool:
        return not self._chunks

    def _load(self, directory: Path) -> None:
        if not directory.is_dir():
            return
        for path in sorted(directory.glob("*.md")):
            if path.name.lower() == "readme.md":
                continue
            text = path.read_text(encoding="utf-8")
            doc_title = path.stem.replace("_", " ").replace("-", " ").title()
            sections: list[tuple[str, list[str]]] = []
            current_title, current_lines = doc_title, []
            for line in text.splitlines():
                heading = re.match(r"^#{1,3}\s+(.*)", line)
                if heading:
                    if any(l.strip() for l in current_lines):
                        sections.append((current_title, current_lines))
                    current_title, current_lines = heading.group(1).strip(), []
                else:
                    current_lines.append(line)
            if any(l.strip() for l in current_lines):
                sections.append((current_title, current_lines))

            for index, (title, lines) in enumerate(sections):
                body = "\n".join(lines).strip()
                doc_id = path.stem if len(sections) == 1 else f"{path.stem}#{_slug(title)}"
                self._chunks.append(
                    {
                        "doc_id": doc_id,
                        "title": title,
                        "text": body,
                        "tokens": _tokens(f"{title} {title} {body}"),
                    }
                )

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        """BM25 ranking. Returns chunks with a 0..1 relative score."""
        terms = _tokens(query)
        if not terms or not self._chunks:
            return []

        n = len(self._chunks)
        k1, b = 1.5, 0.75
        scored = []
        for chunk in self._chunks:
            counts = Counter(chunk["tokens"])
            length = len(chunk["tokens"]) or 1
            score = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if not tf:
                    continue
                df = self._doc_freq[term]
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / self._avg_len))
            if score > 0:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        best = scored[0][0] if scored else 1.0
        return [
            {
                "doc_id": chunk["doc_id"],
                "title": chunk["title"],
                "score": round(score / best, 2),
                "text": chunk["text"],
            }
            for score, chunk in scored[:top_k]
        ]
