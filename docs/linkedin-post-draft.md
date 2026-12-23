# LinkedIn Post Draft, Project 1

Status: draft only. Publish after Muhammad verifies the exact text on WhatsApp.

---

Most chatbots answer from memory. Mine answers from your documents, and shows its source.

I built a Smart Multi-Document RAG Assistant that reads three PDFs, 132 pages in total, and answers questions with the exact file name and page number under every answer.

How it works:
- Pages are split into chunks, each keeping its file name and page number
- Gemini embeddings turn every chunk into numbers that carry its meaning
- Hybrid search combines meaning based search with BM25 exact keyword search
- Gemini answers using only the retrieved excerpts
- If the answer is not in the documents, it says so instead of guessing

That last part matters. I tested it with a question outside the documents and it refused cleanly rather than inventing an answer.

For a local service business, this is the same pattern behind an assistant that answers from your price list, your policies and your service documents, with proof for every answer.

Project 1 of my AI automation portfolio. Code and demo in the comments.

#AIAutomation #RAG #LangChain #Gemini #Python #BuildInPublic

---

## LinkedIn Projects entry draft

Title: Smart Multi-Document RAG Assistant with Hybrid Search

Description: A document question answering assistant built with Python, LangChain, Gemini and Gradio. It indexes 132 pages across three PDFs into 473 chunks with page metadata, searches with hybrid cosine and BM25 retrieval combined by rank fusion, and answers only from retrieved excerpts with page level citations. It refuses out of scope questions instead of hallucinating.
