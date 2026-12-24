"""RAG demo: input.txt -> chunking -> BM25 + fake semantic search -> LLM."""

import os
import re
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi

# CONFIG

INPUT_FILE = Path(__file__).parent / "input.txt"
CHUNK_SIZE = 180  # words per chunk
TOP_K = 3  # chunks each search returns
CONTEXT_K = 2  # chunks from each search that go to the LLM
EMBEDDING_DIM = 256

MODEL = "gpt-6-luna"  # the course uses Claude here
MAX_TOKENS = 4000  # reasoning tokens count too, so the course's 300 is too low


# 1. LOADING

def load_input_file():
    if not INPUT_FILE.exists():
        raise FileNotFoundError("input.txt not found. Please add it in the project folder.")

    text = INPUT_FILE.read_text(encoding="utf-8")
    print(f"Loaded 'input.txt' successfully ({len(text.split())} words)\n")
    return text


# 2. CHUNKING

def chunk_text(text, size=CHUNK_SIZE):
    words = text.split()
    chunks = [" ".join(words[i:i + size]) for i in range(0, len(words), size)]
    print(f"Created {len(chunks)} chunks\n")
    return chunks


# 3. TOKENIZATION FOR BM25

def tokenize(text):
    """Lowercase and split into words. Keeps only a-z and 0-9, so English text only."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


# 4. BM25 RETRIEVER

def top_chunks(scores, chunks, k):
    idx = np.argsort(scores)[::-1][:k]
    return [{"chunk": chunks[i], "score": float(scores[i])} for i in idx]


def build_bm25(chunks):
    return BM25Okapi([tokenize(c) for c in chunks])


def bm25_search(query, bm25, chunks, k=TOP_K):
    return top_chunks(bm25.get_scores(tokenize(query)), chunks, k)


# 5. FAKE SEMANTIC SEARCH (placeholder: random vectors, so the results are random)

def fake_embeddings(chunks):
    return np.random.rand(len(chunks), EMBEDDING_DIM)


def semantic_search(query, chunks, embedding_matrix, k=TOP_K):
    q_vec = np.random.rand(EMBEDDING_DIM)  # a real version would embed the query here
    return top_chunks(embedding_matrix @ q_vec, chunks, k)


# 6. LLM ANSWER USING CONTEXT

def build_llm_client():
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set (use the shell environment or .env)")
    return OpenAI(api_key=key)


def llm_answer(client, query, context):
    prompt = f"""
You are a helpful assistant.
Use ONLY the context below to answer the question.
If the answer is not in the context, say: "Not enough information."

Context:
{context}

Question: {query}

Answer:
"""

    response = client.chat.completions.create(
        model=MODEL,
        max_completion_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


# 7. MAIN APP

def print_results(title, results):
    print(f"\n{title}:")
    for r in results:
        print(f"  • Score {r['score']:.4f}\n    {r['chunk'][:200]}...\n")


def main():
    load_dotenv()  # Optional: OPENAI_API_KEY can also come from the shell
    print("\n====== RAG DEMO: input.txt → Chunking → BM25 → LLM ======\n")

    chunks = chunk_text(load_input_file())
    bm25 = build_bm25(chunks)
    embeddings = fake_embeddings(chunks)
    client = build_llm_client()
    print(f"Using model: {MODEL}\n")

    while True:
        query = input("Enter your question (or press Enter to exit): ").strip()
        if not query:
            print("Exiting...")
            break

        bm25_results = bm25_search(query, bm25, chunks)
        print_results("BM25 Results", bm25_results)

        sem_results = semantic_search(query, chunks, embeddings)
        print_results("Semantic Results", sem_results)

        context = "\n\n".join(r["chunk"] for r in bm25_results[:CONTEXT_K] + sem_results[:CONTEXT_K])

        print("\nLLM Answer:")
        print(llm_answer(client, query, context))
        print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()
