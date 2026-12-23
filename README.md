# Smart Multi-Document RAG Assistant

A question answering assistant that answers from multiple PDF documents and shows the exact source file and page number for every answer. If the answer is not in the documents, it says so instead of making one up.

Built as Project 1 of my AI and Automation Engineer portfolio roadmap. This is a demo project using public documents, not a client system.

## What it does

- Loads three public PDFs, 132 pages in total
- Splits pages into chunks of 1000 characters with 200 characters of overlap
- Keeps the file name and page number with every chunk as metadata
- Embeds all 473 chunks with Gemini embeddings
- Searches with a hybrid method: cosine similarity for meaning, BM25 for exact keywords, combined with Reciprocal Rank Fusion
- Answers with Gemini using only the retrieved excerpts
- Shows sources with page numbers under every answer
- Refuses questions whose answer is not in the documents

## Demo documents

The sample PDFs are public documents. They are not included in this repository. Download them from the official sources and place them in `data/sample_pdfs/`:

- NIST AI 600-1, Generative AI Profile, 64 pages: https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf
- OSHA 3885, Recommended Practices for Safety and Health Programs, 40 pages: http://www.osha.gov/sites/default/files/publications/OSHA3885.pdf
- IRS Publication 583, Starting a Business and Keeping Records, 28 pages: https://www.irs.gov/pub/irs-pdf/p583.pdf

You can also drop in your own PDFs. The assistant indexes every PDF in that folder.

## Architecture

```mermaid
flowchart LR
    A[PDF files] --> B[Page loading with pypdf]
    B --> C[Chunking, 1000 chars, 200 overlap]
    C --> D[Gemini embeddings]
    D --> E[Saved index]
    F[User question] --> G[Cosine search, meaning]
    F --> H[BM25 search, exact keywords]
    E --> G
    E --> H
    G --> I[Rank fusion]
    H --> I
    I --> J[Top chunks with page metadata]
    J --> K[Gemini answer from excerpts only]
    K --> L[Answer with page citations]
```

## Tech stack

- Python 3.13
- LangChain Core and LangChain Google GenAI
- Gemini embeddings, model `gemini-embedding-001`
- Gemini chat model, configurable with `GEMINI_CHAT_MODEL`
- NumPy cosine similarity for semantic search
- rank_bm25 for keyword search
- pypdf for PDF loading
- Gradio for the web interface

## Setup

1. Create and activate a virtual environment with Python 3.13.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root with your Gemini API key from Google AI Studio:

```text
GOOGLE_API_KEY=your_key_here
```

4. Put PDF files in `data/sample_pdfs/`.
5. Run the app:

```bash
python app.py
```

Open the local link Gradio prints, usually http://127.0.0.1:7860.

The first run embeds every chunk and saves the index in `data/index/`. Later runs load the saved index, so embeddings are not rebuilt. On the Gemini free tier, embedding requests are limited to 100 per minute, so the first indexing run sends batches of 80 chunks with a pause between batches and can take a few minutes for 473 chunks.

## Example questions

- What is confabulation in generative AI?
- What are the core elements of a safety and health program?
- How long should I keep business records?
- What is an EIN?

An out of scope question such as "What is the capital of France?" returns a clear message that the documents do not contain this information.

## Project structure

```text
app.py                  Gradio interface and answer generation
src/ingestion.py        PDF loading and chunking with page metadata
src/retriever.py        Hybrid search, cosine plus BM25 with rank fusion
data/sample_pdfs/       Your PDF files, not tracked in git
data/index/             Saved embeddings index, not tracked in git
docs/                   Demo script and launch drafts
```

## Limitations

- Semantic search uses NumPy cosine similarity over all chunks. This is fast and simple for hundreds of chunks. A large corpus would need a dedicated vector database.
- Answers depend on the retrieved excerpts. Weak retrieval means a weak answer, which is why hybrid search is used.
- The Gemini free tier has request limits, so heavy use can hit quota errors.
- PDF text extraction quality varies. Scanned PDFs without a text layer will not work without OCR.

## Author

Muhammad Haris, AI Automation Developer. I build AI voice agents, GoHighLevel CRM automations, n8n workflows and document assistants for local service businesses.
