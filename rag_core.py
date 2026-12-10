"""Core RAG logic: dataset loading, indexing, retrieval and grounded generation."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import faiss
import numpy as np
import pandas as pd
import requests
from sentence_transformers import SentenceTransformer

try:  # optional: load GROQ_API_KEY from a .env file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

REFUSAL = "I could not find this information in the provided dataset."
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"  # check console.groq.com/docs/models if unavailable
DEFAULT_OLLAMA_MODEL = "llama3.2"

SYSTEM_PROMPT = f"""You are a question-answering assistant for a fixed dataset.
Answer using only the retrieved context. If the context does not contain the answer, say: "{REFUSAL}" Do not invent facts.

Rules:
- Never use outside or general knowledge, even if you know the answer.
- Quote numbers, dates, names and amounts exactly as written in the context.
- Be concise (1-3 sentences).
- If the context answers only part of the question, give the supported part and say the rest was not found in the dataset.
- If the question is unrelated to the context, reply with exactly: {REFUSAL}"""


# ----------------------------------------------------------------- data ----
def load_dataset(source, filename: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Load CSV/JSON, normalise columns, drop missing + duplicate records.

    The dataset must contain 'question' and 'answer' columns (case-insensitive).
    An optional 'category' column is used if present.
    """
    name = (filename or str(source)).lower()
    df = pd.read_json(source) if name.endswith(".json") else pd.read_csv(source)
    stats = {"raw_rows": len(df)}

    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = {"question", "answer"} - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required column(s): {sorted(missing)}. "
                         f"Found: {list(df.columns)}")
    if "category" not in df.columns:
        df["category"] = "General"

    for col in ("question", "answer", "category"):
        df[col] = df[col].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)

    df = df.replace({"": pd.NA}).dropna(subset=["question", "answer"])
    stats["after_dropping_missing"] = len(df)

    key = df["question"].str.lower() + "||" + df["answer"].str.lower()
    df = df.loc[~key.duplicated()].reset_index(drop=True)
    stats["after_dropping_duplicates"] = len(df)
    stats["clean_rows"] = len(df)
    df["category"] = df["category"].fillna("General")
    if "id" not in df.columns:
        df["id"] = range(1, len(df) + 1)
    return df, stats


def build_documents(df: pd.DataFrame) -> list[str]:
    """One searchable text chunk per record."""
    return [f"Category: {r.category}\nQuestion: {r.question}\nAnswer: {r.answer}"
            for r in df.itertuples()]


# ------------------------------------------------------------ retrieval ----
@dataclass
class Hit:
    rank: int
    score: float
    row_id: int
    category: str
    question: str
    answer: str
    text: str


@dataclass
class Result:
    answer: str
    hits: list[Hit] = field(default_factory=list)   # everything retrieved
    used: list[Hit] = field(default_factory=list)   # what was sent to the LLM
    llm_called: bool = False


class RAGEngine:
    def __init__(self, df: pd.DataFrame, embed_model: str = EMBED_MODEL):
        self.df = df.reset_index(drop=True)
        self.docs = build_documents(self.df)
        self.embedder = SentenceTransformer(embed_model)
        emb = self.embedder.encode(self.docs, normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False)
        self.index = faiss.IndexFlatIP(emb.shape[1])   # inner product == cosine (normalised)
        self.index.add(emb.astype(np.float32))

    def retrieve(self, query: str, k: int = 4) -> list[Hit]:
        q = self.embedder.encode([query], normalize_embeddings=True,
                                 convert_to_numpy=True).astype(np.float32)
        scores, idx = self.index.search(q, min(k, len(self.docs)))
        hits = []
        for rank, (s, i) in enumerate(zip(scores[0], idx[0]), 1):
            if i < 0:
                continue
            r = self.df.iloc[int(i)]
            hits.append(Hit(rank, float(s), int(r["id"]), str(r["category"]),
                            str(r["question"]), str(r["answer"]), self.docs[int(i)]))
        return hits

    # ----------------------------------------------------------- answer ----
    def answer(self, question: str, k: int = 4, min_score: float = 0.30,
               provider: str = "groq", model: str | None = None,
               api_key: str | None = None) -> Result:
        hits = self.retrieve(question, k)
        used = [h for h in hits if h.score >= min_score]
        if not used:  # nothing relevant: refuse without calling the LLM
            return Result(REFUSAL, hits, [], False)
        text = generate(question, used, provider, model, api_key)
        return Result(text, hits, used, True)


# ----------------------------------------------------------- generation ----
def build_user_prompt(question: str, hits: list[Hit]) -> str:
    ctx = "\n\n".join(f"[{i}] {h.text}" for i, h in enumerate(hits, 1))
    return f"Context:\n{ctx}\n\nQuestion: {question}\n\nAnswer (using only the context above):"


def generate(question: str, hits: list[Hit], provider: str = "groq",
             model: str | None = None, api_key: str | None = None) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(question, hits)}]
    if provider == "groq":
        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY not set. Add it to .env or the sidebar.")
        from groq import Groq
        try:
            resp = Groq(api_key=key).chat.completions.create(
                model=model or DEFAULT_GROQ_MODEL, messages=messages,
                temperature=0, max_tokens=1500)
        except Exception as e:
            raise RuntimeError(f"Groq request failed: {e}") from e
        return (resp.choices[0].message.content or "").strip() or REFUSAL
    if provider == "ollama":
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        try:
            r = requests.post(f"{host}/api/chat", timeout=120, json={
                "model": model or DEFAULT_OLLAMA_MODEL, "messages": messages,
                "stream": False, "options": {"temperature": 0}})
            r.raise_for_status()
        except Exception as e:
            raise RuntimeError(f"Ollama request failed (is `ollama serve` running "
                               f"and the model pulled?): {e}") from e
        return r.json()["message"]["content"].strip()
    raise ValueError(f"Unknown provider: {provider}")