# Phase 8 — Text Chunker
# Mirrors: vector<string> chunkText(text, chunkWords=250, overlapWords=30)

from __future__ import annotations
from typing import List


def chunk_text(
    text: str, chunk_words: int = 250, overlap_words: int = 30
) -> List[str]:
    """
    Split text into overlapping word-level chunks.

    Mirrors (exactly):
      vector<string> chunkText(const string& text, int chunkWords=250, int overlapWords=30)
      {
          words = split(text);
          if words.size() <= chunkWords: return {text};
          step = chunkWords - overlapWords;
          for i in 0..words.size() step: chunks.push_back(join words[i..i+chunkWords]);
      }
    """
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [text]

    step   = chunk_words - overlap_words
    chunks = []
    i = 0
    while i < len(words):
        end = min(i + chunk_words, len(words))
        chunks.append(" ".join(words[i:end]))
        if end == len(words):
            break
        i += step
    return chunks
