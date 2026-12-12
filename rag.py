"""
rag.py – Retrieval (the R in RAG) for the Kurinji Tiffin Service support agent.

Provides:
  - STOPWORDS      : set of 34 common words to ignore during tokenisation
  - tokenize(text) : lowercases, extracts alphanumeric tokens, drops stopwords
  - load_chunks()  : reads every .md file in docs/, splits on blank lines,
                     returns a list of chunk dicts
  - PolicySearch   : BM25-based search over the chunks
  - main()         : CLI entry point
"""

import math
import os
import re
import sys


# ---------------------------------------------------------------------------
# STOPWORDS – exactly 34 words as specified in the assessment
# ---------------------------------------------------------------------------
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "to", "of", "and", "or",
    "in", "on", "for", "my", "i", "me", "you", "your", "we", "our",
    "it", "this", "that", "do", "does", "what", "how", "can", "with",
    "be", "if", "at", "by", "from",
}


# ---------------------------------------------------------------------------
# tokenize(text)
# ---------------------------------------------------------------------------
def tokenize(text):
    """
    Convert text to a list of lowercase alphanumeric tokens, excluding
    any token that appears in STOPWORDS.

    Steps:
      1. Lowercase the entire text.
      2. Extract every sequence of [a-z0-9]+ using re.findall.
      3. Keep only tokens NOT in STOPWORDS.

    Example:
      tokenize("What is the price of Millet Meals?")
      → ["price", "millet", "meals"]
    """
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


# ---------------------------------------------------------------------------
# load_chunks(docs_dir)
# ---------------------------------------------------------------------------
def load_chunks(docs_dir="docs"):
    """
    Read every .md file in docs_dir (sorted alphabetically by file name),
    split each file into paragraphs on blank lines, and return a flat list
    of chunk dicts.

    Each chunk dict has:
      - "id"     : "<filename>#<chunk_number>"  e.g. "refund_policy.md#2"
                   Chunk numbers start at 1 and reset for each file.
      - "source" : the file name (without directory path)
      - "text"   : the stripped paragraph text

    Skipped blocks:
      - Empty blocks (only whitespace after strip)
      - Blocks whose first character is "#" (Markdown headings)

    Encoding: UTF-8.
    """
    chunks = []

    # Sort file names so the order is deterministic (alphabetical)
    file_names = sorted(
        f for f in os.listdir(docs_dir) if f.endswith(".md")
    )

    for file_name in file_names:
        file_path = os.path.join(docs_dir, file_name)
        with open(file_path, encoding="utf-8") as fh:
            text = fh.read()

        # Split on one or more blank lines (a blank line = \n followed by
        # optional spaces/tabs and another \n)
        raw_blocks = re.split(r"\n\s*\n", text)

        chunk_number = 0
        for block in raw_blocks:
            block = block.strip()

            # Skip empty blocks and Markdown headings
            if not block or block.startswith("#"):
                continue

            chunk_number += 1
            chunks.append({
                "id": f"{file_name}#{chunk_number}",
                "source": file_name,
                "text": block,
            })

    return chunks


# ---------------------------------------------------------------------------
# PolicySearch – BM25 retrieval over the loaded chunks
# ---------------------------------------------------------------------------
# AI-assisted (Kiro), checked by me
class PolicySearch:
    """
    BM25-based search over all chunks in docs_dir.

    BM25 parameters (fixed as specified by the assessment):
      k1 = 1.5   – term-frequency saturation; higher → tf counts more
      b  = 0.75  – length normalisation; 1.0 = full normalisation

    BM25 score of a chunk for a query:
      For each DIFFERENT word w in tokenize(query) that appears in the chunk:
        tf  = count of w in the chunk's tokenized words
        df  = number of chunks that contain w
        N   = total number of chunks
        idf = ln(1 + (N - df + 0.5) / (df + 0.5))          [math.log]
        dl  = len(tokenize(chunk.text))
        avgdl = average dl across all chunks
        score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
    """

    K1 = 1.5
    B  = 0.75

    def __init__(self, docs_dir="docs"):
        self.chunks = load_chunks(docs_dir)

        # Pre-tokenise every chunk once; store as a list of tokens per chunk
        self._tokens = [tokenize(c["text"]) for c in self.chunks]

        # Document lengths (number of tokens after tokenise)
        self._dl = [len(t) for t in self._tokens]

        # Average document length across all chunks
        self._avgdl = sum(self._dl) / len(self._dl) if self._dl else 1.0

        # Inverted index: word → set of chunk indices that contain it
        # Used to compute df (document frequency) efficiently
        self._df: dict[str, int] = {}
        for tokens in self._tokens:
            for word in set(tokens):          # set: count each doc once
                self._df[word] = self._df.get(word, 0) + 1

    # ------------------------------------------------------------------
    def search(self, query, k=3):
        """
        Score every chunk against the query using BM25 and return up to k
        results as a list of dicts: {id, source, text, score}.

        Ordering rules (from the assessment):
          1. Highest score first.
          2. Equal scores: sort by id alphabetically (A–Z).
          3. Never return a chunk with score 0.
        """
        N      = len(self.chunks)
        k1     = self.K1
        b      = self.B
        avgdl  = self._avgdl

        # Unique query words (each distinct word contributes once to idf)
        query_words = set(tokenize(query))

        scores = []
        for idx, chunk in enumerate(self.chunks):
            tokens = self._tokens[idx]
            dl     = self._dl[idx]

            # Build term-frequency map for this chunk
            tf_map: dict[str, int] = {}
            for word in tokens:
                tf_map[word] = tf_map.get(word, 0) + 1

            score = 0.0
            for word in query_words:
                tf = tf_map.get(word, 0)
                if tf == 0:
                    continue          # word not in this chunk → no contribution

                df  = self._df.get(word, 0)
                idf = math.log(1 + (N - df + 0.5) / (df + 0.5))

                score += idf * tf * (k1 + 1) / (
                    tf + k1 * (1 - b + b * dl / avgdl)
                )

            if score > 0:
                scores.append((score, chunk["id"], idx))

        # Sort: highest score first; ties broken by id A–Z
        scores.sort(key=lambda x: (-x[0], x[1]))

        results = []
        for score, _id, idx in scores[:k]:
            chunk = self.chunks[idx]
            results.append({
                "id":     chunk["id"],
                "source": chunk["source"],
                "text":   chunk["text"],
                "score":  round(score, 3),
            })

        return results


# ---------------------------------------------------------------------------
# main() – CLI: python rag.py "<question>"
# ---------------------------------------------------------------------------
# AI-assisted (Kiro), checked by me
def main(argv=None):
    """
    Command-line interface for the policy search.

    Usage:
      python rag.py "<question>"

    Prints one line per result:
      <score>  <id>  <first 70 characters of text>

    With no question: prints a usage message to stderr and returns 1.
    """
    if argv is None:
        argv = sys.argv[1:]

    if not argv:
        print(
            "Usage: python rag.py \"<question>\"",
            file=sys.stderr,
        )
        return 1

    query = argv[0]
    ps = PolicySearch()
    results = ps.search(query, k=3)

    for r in results:
        preview = r["text"][:70]
        print(f"{r['score']:.3f}  {r['id']}  {preview}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
