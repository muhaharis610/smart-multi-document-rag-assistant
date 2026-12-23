"""Smart Multi-Document RAG Assistant.

A modern chat interface over multiple PDF documents. Answers come only from
the documents, with the exact source file and page number shown for every
answer. Search is hybrid: semantic cosine similarity plus BM25 keyword
search, merged with Reciprocal Rank Fusion.
"""

import os
import time

import gradio as gr
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from src.retriever import HybridRetriever

load_dotenv()

CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")

retriever = HybridRetriever()
llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0)

DOCUMENTS = [
    ("NIST AI 600-1", "Generative AI Profile", "64 pages", "#7c3aed"),
    ("OSHA 3885", "Safety and Health Programs", "40 pages", "#0ea5e9"),
    ("IRS Publication 583", "Starting a Business and Keeping Records", "28 pages", "#f59e0b"),
]

SAMPLE_QUESTIONS = [
    "What is confabulation in generative AI?",
    "What are the core elements of a safety and health program?",
    "How long should I keep business records?",
    "What is an EIN?",
    "What is the capital of France?",
]

CUSTOM_CSS = """
.gradio-container {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 45%, #0c2a3a 100%) !important;
    min-height: 100vh;
    font-family: 'Segoe UI', system-ui, sans-serif !important;
}
.hero { text-align: center; padding: 34px 20px 10px 20px; }
.hero-badge {
    display: inline-block;
    background: rgba(124, 58, 237, 0.18);
    border: 1px solid rgba(167, 139, 250, 0.55);
    color: #c4b5fd;
    border-radius: 999px;
    padding: 5px 16px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}
.hero h1 {
    font-size: 44px;
    font-weight: 800;
    margin: 16px 0 8px 0;
    background: linear-gradient(90deg, #a78bfa, #38bdf8, #34d399);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero p { color: #cbd5e1; font-size: 16px; max-width: 760px; margin: 0 auto; line-height: 1.6; }
.stat-row { display: flex; gap: 14px; justify-content: center; flex-wrap: wrap; padding: 20px 10px 6px 10px; }
.stat-card {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 16px;
    padding: 16px 26px;
    text-align: center;
    min-width: 150px;
    backdrop-filter: blur(8px);
}
.stat-card .num { font-size: 28px; font-weight: 800; color: #ffffff; }
.stat-card .label { font-size: 12px; color: #94a3b8; text-transform: uppercase; letter-spacing: 1.5px; margin-top: 2px; }
.doc-card {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-left: 5px solid;
    border-radius: 14px;
    padding: 14px 18px;
    margin-bottom: 12px;
}
.doc-card .doc-name { color: #ffffff; font-weight: 700; font-size: 15px; }
.doc-card .doc-sub { color: #94a3b8; font-size: 13px; margin-top: 2px; }
.panel-title { color: #e2e8f0; font-size: 13px; font-weight: 700; letter-spacing: 2px; text-transform: uppercase; margin: 8px 0 14px 0; }
.how-box {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 14px;
    padding: 16px 18px;
    color: #cbd5e1;
    font-size: 13.5px;
    line-height: 1.75;
}
.how-box b { color: #ffffff; }
#chatbot {
    border-radius: 20px !important;
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    background: rgba(15, 23, 42, 0.72) !important;
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45) !important;
}
#question-box textarea { border-radius: 16px !important; font-size: 16px !important; padding: 16px !important; }
#ask-btn {
    background: linear-gradient(90deg, #7c3aed, #2563eb) !important;
    border: none !important;
    border-radius: 16px !important;
    font-size: 16px !important;
    font-weight: 700 !important;
    min-height: 58px;
}
#ask-btn:hover { background: linear-gradient(90deg, #8b5cf6, #3b82f6) !important; }
#clear-btn { border-radius: 16px !important; min-height: 58px; font-weight: 600 !important; }
.sample-btn {
    border-radius: 999px !important;
    font-size: 13px !important;
    background: rgba(255, 255, 255, 0.07) !important;
    border: 1px solid rgba(255, 255, 255, 0.2) !important;
    color: #e2e8f0 !important;
}
.sample-btn:hover { background: rgba(124, 58, 237, 0.35) !important; }
#sources-panel {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 16px;
    padding: 18px 20px;
    color: #e2e8f0;
}
.footer-note { text-align: center; color: #64748b; font-size: 13px; padding: 22px 10px 30px 10px; }
footer { display: none !important; }
"""

HERO_HTML = """
<div class="hero">
  <span class="hero-badge">Hybrid Search &middot; Page Citations</span>
  <h1>Smart Multi-Document RAG Assistant</h1>
  <p>Ask questions across three documents and get answers grounded only in
  their content, with the exact source file and page number for every answer.
  If the documents do not contain the answer, the assistant says so instead
  of guessing.</p>
</div>
<div class="stat-row">
  <div class="stat-card"><div class="num">3</div><div class="label">Documents</div></div>
  <div class="stat-card"><div class="num">132</div><div class="label">Pages</div></div>
  <div class="stat-card"><div class="num">473</div><div class="label">Chunks Indexed</div></div>
  <div class="stat-card"><div class="num">2-in-1</div><div class="label">Hybrid Search</div></div>
</div>
"""

DOCUMENTS_HTML = '<div class="panel-title">Knowledge Base</div>' + "".join(
    f'<div class="doc-card" style="border-left-color:{color}">'
    f'<div class="doc-name">{name}</div>'
    f'<div class="doc-sub">{subtitle} &middot; {pages}</div></div>'
    for name, subtitle, pages, color in DOCUMENTS
)

HOW_IT_WORKS_HTML = """
<div class="panel-title">How It Works</div>
<div class="how-box">
  <b>1. Chunking</b> &mdash; pages split into 1000 character chunks with page metadata.<br>
  <b>2. Embeddings</b> &mdash; Gemini turns every chunk into 3072 numbers carrying its meaning.<br>
  <b>3. Hybrid search</b> &mdash; cosine similarity finds similar meaning, BM25 finds exact keywords.<br>
  <b>4. Rank fusion</b> &mdash; both rankings merge into one best list.<br>
  <b>5. Grounded answer</b> &mdash; Gemini answers only from the top chunks, with citations.
</div>
"""

WELCOME_MESSAGE = (
    "Hello. I answer questions from three documents: **NIST AI 600-1** on "
    "generative AI, **OSHA 3885** on safety and health programs, and **IRS "
    "Publication 583** on starting a business. Every answer includes its "
    "source page. Try one of the sample questions below, or ask your own."
)


def build_prompt(question, docs):
    context = "\n\n".join(
        f"[{doc.metadata['source']}, page {doc.metadata['page']}]\n{doc.page_content}"
        for doc in docs
    )
    return (
        "You are a document assistant. Answer the question using ONLY the "
        "document excerpts below. If the answer is not in the excerpts, say "
        "clearly that the documents do not contain this information. "
        "Keep the answer short, clear and well structured. Use bullet points "
        "when listing items.\n\n"
        f"DOCUMENT EXCERPTS:\n{context}\n\n"
        f"QUESTION: {question}\n\nANSWER:"
    )


def extract_text(response):
    content = response.content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ).strip()
    return str(content).strip()


def format_sources(docs):
    seen = []
    for doc in docs:
        label = (doc.metadata["source"], doc.metadata["page"])
        if label not in seen:
            seen.append(label)
    lines = ["**Sources used for the last answer**", ""]
    for source, page in seen:
        lines.append(f"- `{source}` &mdash; page **{page}**")
    return "\n".join(lines)


def respond(question, history):
    question = (question or "").strip()
    history = history or []
    if not question:
        yield history, "", gr.update()
        return

    history = history + [{"role": "user", "content": question}]
    history = history + [{"role": "assistant", "content": "Searching the documents..."}]
    yield history, "", gr.update()

    try:
        docs = retriever.search(question, k=4)
    except Exception as error:
        history[-1]["content"] = f"Search ran into a problem: {error}"
        yield history, "", gr.update()
        return

    try:
        answer = extract_text(llm.invoke(build_prompt(question, docs)))
    except Exception as error:
        history[-1]["content"] = (
            "The model did not respond. If this is a quota error, wait a "
            f"minute and try again.\n\nError: {error}"
        )
        yield history, "", gr.update()
        return

    # Typewriter effect so the answer feels alive.
    words = answer.split(" ")
    shown = ""
    for index, word in enumerate(words):
        shown = f"{shown} {word}".strip()
        if index % 4 == 0 or index == len(words) - 1:
            history[-1]["content"] = shown
            yield history, "", gr.update()
            time.sleep(0.02)

    history[-1]["content"] = answer
    yield history, "", format_sources(docs)


def clear_chat():
    return (
        [{"role": "assistant", "content": WELCOME_MESSAGE}],
        "",
        "**Sources used for the last answer**\n\nAsk a question and the source pages will appear here.",
    )


with gr.Blocks(title="Smart Multi-Document RAG Assistant", css=CUSTOM_CSS) as demo:
    gr.HTML(HERO_HTML)

    with gr.Row():
        with gr.Column(scale=1, min_width=300):
            gr.HTML(DOCUMENTS_HTML)
            gr.HTML(HOW_IT_WORKS_HTML)
            sources_panel = gr.Markdown(
                "**Sources used for the last answer**\n\n"
                "Ask a question and the source pages will appear here.",
                elem_id="sources-panel",
            )

        with gr.Column(scale=2, min_width=520):
            chatbot = gr.Chatbot(
                value=[{"role": "assistant", "content": WELCOME_MESSAGE}],
                height=520,
                elem_id="chatbot",
                show_label=False,
                avatar_images=(None, None),
            )
            with gr.Row():
                question_box = gr.Textbox(
                    placeholder="Ask anything about the three documents...",
                    show_label=False,
                    lines=1,
                    scale=5,
                    elem_id="question-box",
                    autofocus=True,
                )
                ask_button = gr.Button("Ask", scale=1, elem_id="ask-btn")
                clear_button = gr.Button("Clear", scale=1, elem_id="clear-btn")

            gr.HTML('<div class="panel-title">Try a sample question</div>')
            with gr.Row():
                sample_buttons = [
                    gr.Button(q, elem_classes="sample-btn")
                    for q in SAMPLE_QUESTIONS[:3]
                ]
            with gr.Row():
                sample_buttons += [
                    gr.Button(q, elem_classes="sample-btn")
                    for q in SAMPLE_QUESTIONS[3:]
                ]


    gr.HTML(
        '<div class="footer-note">Built with Python, LangChain, Gemini '
        "embeddings, BM25 and Gradio. Answers are grounded in the documents "
        "above and always carry page citations.</div>"
    )

    ask_button.click(
        respond,
        inputs=[question_box, chatbot],
        outputs=[chatbot, question_box, sources_panel],
    )
    question_box.submit(
        respond,
        inputs=[question_box, chatbot],
        outputs=[chatbot, question_box, sources_panel],
    )
    clear_button.click(
        clear_chat,
        inputs=None,
        outputs=[chatbot, question_box, sources_panel],
    )
    for button, sample in zip(sample_buttons, SAMPLE_QUESTIONS):
        button.click(
            respond,
            inputs=[gr.State(sample), chatbot],
            outputs=[chatbot, question_box, sources_panel],
        )


if __name__ == "__main__":
    demo.launch()
