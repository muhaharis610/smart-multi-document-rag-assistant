"""PDF ingestion and chunking with page metadata."""

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

SAMPLE_PDF_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_pdfs"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def load_pdf_pages(pdf_path):
    """Load one PDF page by page, keeping file name and page number."""
    reader = PdfReader(str(pdf_path))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            continue
        pages.append(
            Document(
                page_content=text,
                metadata={"source": Path(pdf_path).name, "page": page_number},
            )
        )
    return pages


def chunk_pages(pages):
    """Split pages into overlapping chunks. Metadata stays with each chunk."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(pages)


if __name__ == "__main__":
    all_pages = []
    for pdf in sorted(SAMPLE_PDF_DIR.glob("*.pdf")):
        pages = load_pdf_pages(pdf)
        print(pdf.name, len(pages), "pages")
        all_pages.extend(pages)
    chunks = chunk_pages(all_pages)
    print("Total pages:", len(all_pages))
    print("Total chunks:", len(chunks))
    print("Sample metadata:", chunks[10].metadata)
    print(chunks[10].page_content[:300])
