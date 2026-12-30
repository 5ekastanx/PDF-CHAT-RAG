from pathlib import Path

import chromadb
import numpy as np
from openai import OpenAI
from pypdf import PdfReader

BASE = Path(__file__).parent
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
db = chromadb.PersistentClient(path=str(BASE / "chroma_db"))
collection = db.get_or_create_collection("documents")


def read_pdf(path):
    text = " ".join(page.extract_text() for page in PdfReader(path).pages)
    return " ".join(text.split())


def split_text(text, size=500, overlap=100):
    return [text[i:i + size] for i in range(0, len(text), size - overlap)]


def embed(texts):
    response = client.embeddings.create(model="bge-m3", input=texts)
    vectors = np.array([item.embedding for item in response.data])
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def index_pdf(path):
    """Обновляет базу, если PDF изменился."""
    chunks = split_text(read_pdf(path))
    if not chunks:
        raise ValueError("В PDF нет текста. Возможно, это скан")

    saved = collection.get()
    if set(saved["documents"]) == set(chunks):
        return
    if saved["ids"]:
        collection.delete(ids=saved["ids"])
    ids = [str(i) for i in range(len(chunks))]
    collection.add(ids=ids, documents=chunks, embeddings=embed(chunks))


def ask(question):
    """Возвращает ответ и куски, по которым он составлен."""
    result = collection.query(query_embeddings=embed([question]), n_results=3)
    sources = result["documents"][0]
    context = "\n\n".join(sources)
    prompt = f"""Ответь на вопрос по тексту ниже. Кратко и по-русски.
Ничего не выдумывай. Если ответа в тексте нет, напиши: Не знаю.

Текст: {context}
Вопрос: {question}"""
    response = client.chat.completions.create(
        model="gemma3:4b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return {"answer": response.choices[0].message.content, "sources": sources}