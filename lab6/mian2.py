import os
import re
import chromadb
import gradio as gr
from google import genai
from google.genai import types

try:
    from pypdf import PdfReader
    HAS_PDF = True
except ImportError:
    HAS_PDF = False

API_KEY = "AQ.Ab8RN6JMEdpV4KEwPP90H6byyq4kcMg5q77R7cDOM4AtT0xXBQ"
MODEL = "gemini-3.6-flash"
EMBEDDING_MODELS = ["gemini-embedding-001", "text-embedding-004"]

temperature = 0.2
top_p = 0.95
max_tokens = 2000
SYSTEM_INSTRUCTION = "Відповідай стисло, структуровано та лише по суті, без зайвої води."

chroma_client = chromadb.Client()


def get_client(api_key: str):
    key = (api_key or "").strip() or API_KEY
    return genai.Client(api_key=key)


def get_config(temp: float = None, p: float = None, tokens: int = None) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        temperature=temperature if temp is None else temp,
        top_p=top_p if p is None else p,
        max_output_tokens=max_tokens if tokens is None else int(tokens),
        system_instruction=SYSTEM_INSTRUCTION,
    )


def split_chunks(text: str, size: int = 400) -> list[str]:
    size = max(1, int(size))
    cleaned = re.sub(r"\s+", " ", text).strip()
    return [cleaned[i : i + size] for i in range(0, len(cleaned), size)] if cleaned else []


def read_uploaded_file(file_obj) -> tuple[str, str]:
    path = file_obj if isinstance(file_obj, str) else file_obj.name
    filename = os.path.basename(path)
    if os.path.splitext(filename)[1].lower() == ".pdf":
        reader = PdfReader(path)
        return filename, "\n".join(page.extract_text() or "" for page in reader.pages)

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return filename, f.read()


def create_embedding(client, text: str) -> list[float]:
    last_err = None
    for emb_model in EMBEDDING_MODELS:
        try:
            res = client.models.embed_content(model=emb_model, contents=text)
            return list(res.embeddings[0].values)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Не вдалося створити embedding: {last_err}")


def answer_with_rag(client, question: str, top_k: int, temp: float, p: float, tokens: int):
    try:
        collection = chroma_client.get_collection("rag_docs")
    except Exception:
        raise ValueError("Сховище Chroma порожнє")

    if collection.count() == 0:
        raise ValueError("Сховище Chroma порожнє")

    q_emb = create_embedding(client, question)
    res = collection.query(
        query_embeddings=[q_emb],
        n_results=min(int(top_k), collection.count()),
    )

    retrieved = []
    for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
        retrieved.append({
            "chunk_id": cid,
            "source": meta["source"],
            "text": doc,
            "score": 1.0 - dist,
        })

    retrieved_context = "\n\n".join(
        f"[{item['chunk_id']} | Джерело: {item['source']} | Схожість: {item['score']:.3f}]\n{item['text']}"
        for item in retrieved
    )
    prompt = (
        "Використовуючи наведений контекст, дай відповідь на запитання користувача.\n"
        f"Контекст:\n{retrieved_context}\n\n"
        f"Запитання:\n{question}\n\n"
        "Якщо відповіді на запитання немає в контексті, повідом про це."
    )

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=get_config(temp=temp, p=p, tokens=tokens),
    )
    return retrieved, response.text.strip()


def build_index_ui(api_key, files, chunk_size):
    if not files:
        return "Спочатку завантажте файли", []
    try:
        client = get_client(api_key)

        try:
            chroma_client.delete_collection("rag_docs")
        except Exception:
            pass
        collection = chroma_client.create_collection(name="rag_docs", metadata={"hnsw:space": "cosine"})

        ids, embeddings, documents, metadatas, chunk_rows = [], [], [], [], []
        counter, doc_count = 1, 0

        for f in files:
            fname, text = read_uploaded_file(f)
            if not text.strip():
                continue
            doc_count += 1
            for ch_text in split_chunks(text, size=int(chunk_size)):
                cid = f"chunk_{counter:02d}"
                emb = create_embedding(client, ch_text)

                ids.append(cid)
                embeddings.append(emb)
                documents.append(ch_text)
                metadatas.append({"source": fname})

                vec_str = "[" + ", ".join(f"{v:.4f}" for v in emb[:5]) + ", ...]"
                chunk_rows.append([cid, fname, ch_text, vec_str])
                counter += 1

        if not ids:
            return "Не вдалося зчитати текст із вибраних файлів.", []

        collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)

        status = (
            f"Готово! Проіндексовано документів: {doc_count}.\n"
            f"Створено фрагментів: {len(ids)}.\n"
            f"Розмірність embedding-вектора: {len(embeddings[0])}.\n"
        )
        return status, chunk_rows
    except Exception as e:
        return f"Помилка: {e}", []


def single_query_ui(api_key, question, top_k, temp, p, tokens):
    if not question.strip():
        return [], "Введіть запитання."
    try:
        client = get_client(api_key)
        retrieved, answer = answer_with_rag(client, question, top_k, temp, p, tokens)
        ret_rows = [
            [i, item["chunk_id"], item["source"], round(item["score"], 4), item["text"]]
            for i, item in enumerate(retrieved, 1)
        ]
        return ret_rows, answer
    except Exception as e:
        return [], f"Помилка: {e}"


def direct_chat_ui(api_key, prompt_text, temp, p, tokens):
    if not prompt_text.strip():
        return "Введіть запит."
    try:
        client = get_client(api_key)
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt_text,
            config=get_config(temp=temp, p=p, tokens=tokens),
        )
        return response.text.strip()
    except Exception as e:
        return f"Помилка: {e}"


with gr.Blocks(title="lab5") as demo:

    with gr.Accordion("Параметри API та генерації LLM", open=False):
        with gr.Row():
            api_key_box = gr.Textbox(label="Gemini API Key", value=API_KEY, type="password")
            temp_slider = gr.Slider(0.0, 1.0, value=0.2, step=0.1, label="temperature")
            top_p_slider = gr.Slider(0.1, 1.0, value=0.95, step=0.05, label="top_p")
            tokens_slider = gr.Slider(100, 4000, value=2000, step=100, label="max_output_tokens")

    with gr.Tabs():
        with gr.Tab("1"):
            gr.Markdown("Завантажити документи")
            with gr.Row():
                files_input = gr.File(
                    label="Завантажити документи (TXT, PDF)",
                    file_count="multiple",
                    file_types=[".txt", ".pdf"],
                )
                with gr.Column():
                    chunk_size_input = gr.Number(value=400, label="Розмір фрагмента (символів)", precision=0)
                    index_btn = gr.Button("1. Розбити на chunks та створити Embeddings", variant="primary")

            index_status = gr.Textbox(label="Статус", lines=4, interactive=False)
            chunks_table = gr.Dataframe(
                headers=["Chunk ID", "Джерело (документ)", "Текст фрагмента", "Embedding-вектор"],
                datatype=["str", "str", "str", "str"],
                wrap=True,
            )
            index_btn.click(
                build_index_ui,
                inputs=[api_key_box, files_input, chunk_size_input],
                outputs=[index_status, chunks_table],
            )

        with gr.Tab("2"):
            with gr.Row():
                query_input = gr.Textbox(
                    label="Запит користувача",
                    placeholder="",
                    lines=2,
                    scale=4,
                )
                topk_slider = gr.Slider(1, 5, value=2, step=1, label="Top-K фрагментів", scale=1)

            ask_btn = gr.Button("Виконати пошук та сформувати відповідь", variant="primary")

            gr.Markdown("### Знайдені релевантні фрагменти (Retrieval)")
            retrieved_table = gr.Dataframe(
                headers=["Ранг", "Chunk ID", "Джерело", "Косинусна подібність", "Текст фрагмента"],
                datatype=["number", "str", "str", "number", "str"],
                wrap=True,
            )

            gr.Markdown("### Відповідь")
            llm_answer_box = gr.Textbox(label="Відповідь моделі", lines=5, interactive=False)

            ask_btn.click(
                single_query_ui,
                inputs=[api_key_box, query_input, topk_slider, temp_slider, top_p_slider, tokens_slider],
                outputs=[retrieved_table, llm_answer_box],
            )

        with gr.Tab("3"):
            chat_input = gr.Textbox(
                label="Промпт для моделі (без RAG)",
                placeholder="Вставте промпт та текст для класифікації...",
                lines=6,
            )
            chat_btn = gr.Button("Надіслати запит до LLM", variant="primary")
            chat_output = gr.Textbox(label="Відповідь моделі", lines=5, interactive=False)

            chat_btn.click(
                direct_chat_ui,
                inputs=[api_key_box, chat_input, temp_slider, top_p_slider, tokens_slider],
                outputs=[chat_output],
            )

if __name__ == "__main__":
    demo.launch()