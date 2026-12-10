# RAG-Based Dataset Chatbot

A Retrieval-Augmented Generation chatbot that answers **only** from a supplied dataset
(a fictional "Sunrise Institute of Technology" college FAQ). If the answer is not in the data it replies:

> I could not find this information in the provided dataset.

## Architecture

```
User question → Sentence-Transformers embedding → FAISS (cosine) → top-k records
   → similarity gate → grounded prompt + context → LLM (Groq / Ollama) → Streamlit UI
```

| Step | Implementation |
|---|---|
| Load + clean | `load_dataset()` in `rag_core.py` (Pandas): normalises columns/whitespace, drops missing and duplicate records |
| Documents | One chunk per row: `Category / Question / Answer` |
| Embeddings | `all-MiniLM-L6-v2` (Sentence Transformers), L2-normalised |
| Vector index | FAISS `IndexFlatIP` (inner product = cosine similarity) |
| Retrieval | top-k records with similarity scores |
| Generation | Groq (default) or Ollama, temperature 0 |
| Grounding | (1) system prompt forces context-only answers and the exact refusal sentence; (2) a **similarity threshold** refuses *without calling the LLM* when nothing relevant is retrieved |
| UI | Streamlit chat with history, source rows, similarity scores, upload-your-own-dataset, provider/model choice |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then put your free Groq key in .env (https://console.groq.com)
streamlit run app.py
```

**Using Ollama instead (no API key):** install Ollama, run `ollama pull llama3.2`, then choose
`ollama` in the sidebar.

## Run the evaluation

```bash
python evaluate.py --provider groq --model openai/gpt-oss-120b
```

Runs the 13 questions in `data/test_questions.json` (factual, paraphrased, out-of-dataset) and writes
`test_report.md` and `test_report.csv`.

## Project layout

```
app.py               Streamlit UI
rag_core.py          loading, embeddings, FAISS, retrieval, generation
evaluate.py          automated test report
data/college_faq.csv source dataset (42 rows incl. 1 duplicate + 1 empty answer to demo cleaning)
data/test_questions.json
requirements.txt
```

## Dataset format

CSV or JSON with columns `question`, `answer` and optionally `category`/`id`. You can upload your own in the sidebar.

## Design notes and limitations

- The threshold (default 0.30) is tunable in the sidebar. Too high → refuses valid paraphrases; too low → the LLM sees irrelevant context (the prompt still tells it to refuse).
- Groq's model catalogue changes; if a model name is rejected, pick a current one from the Groq docs and enter it in the sidebar.
- Small datasets use exact search (`IndexFlatIP`); switch to an IVF/HNSW index for large data.

## Screenshots
![Factual](screenshots/1_factual.png)
![Paraphrased](screenshots/2_paraphrase.png)
![Out-of-dataset refusal](screenshots/3_refusal.png)
