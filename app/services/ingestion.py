import os
import logging
from typing import List

from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_openai import OpenAIEmbeddings
from langchain.docstore.document import Document

from app.config.settings import settings
from app.services.llamaparse_helper import parse_url_to_markdown, parse_file_to_markdown

logger = logging.getLogger(__name__)

# NOTE: We assume user supplies LlamaParse functionality externally.
# Here we only expect .md files in processed_md_dir. PDFs should be converted
# to markdown via LlamaParse before running build_index.

def load_markdown_documents(md_root_dir: str) -> List[Document]:
    docs: List[Document] = []
    for root, _, files in os.walk(md_root_dir):
        for fname in files:
            if fname.lower().endswith(".md"):
                path = os.path.join(root, fname)
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        text = f.read()
                    docs.append(Document(page_content=text, metadata={"source": path}))
                except Exception as e:
                    logger.warning("Failed reading markdown file %s: %s", path, e)
                    continue
    return docs


def chunk_documents(documents: List[Document]) -> List[Document]:
    logger.info("Starting chunking: %d document(s). chunk_size=%d overlap=%d", len(documents), settings.chunk_size, settings.chunk_overlap)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    logger.info("Chunking complete: produced %d chunk(s)", len(chunks))
    return chunks


def build_faiss_index() -> None:
    logger.info("Build FAISS index: start")
    os.makedirs(settings.faiss_index_dir, exist_ok=True)

    # 1) Convert any local PDFs in knowledge_base_dir to markdown files in processed_md_dir
    try:
        os.makedirs(settings.processed_md_dir, exist_ok=True)
        if os.path.isdir(settings.knowledge_base_dir):
            pdf_candidates = []
            for root, _, files in os.walk(settings.knowledge_base_dir):
                for fname in files:
                    lower = fname.lower()
                    if lower.endswith(".pdf"):
                        pdf_candidates.append(os.path.join(root, fname))
            logger.info("Found %d PDF(s) for conversion", len(pdf_candidates))
            for idx, pdf_path in enumerate(sorted(pdf_candidates), start=1):
                logger.info("Converting PDF to markdown: %s", pdf_path)
                md_text = parse_file_to_markdown(pdf_path)
                safe_idx = str(idx).zfill(3)
                base = os.path.splitext(os.path.basename(pdf_path))[0]
                out_path = os.path.join(settings.processed_md_dir, f"{base}_{safe_idx}.md")
                try:
                    with open(out_path, "w", encoding="utf-8") as outf:
                        outf.write(md_text)
                    logger.info("Wrote markdown: %s (chars=%d)", out_path, len(md_text))
                except Exception as e:
                    logger.warning("Failed writing markdown file %s: %s", out_path, e)
    except Exception as e:
        logger.exception("PDF conversion stage failed: %s", e)

    # 2) Load markdown docs from both knowledge_base_dir (direct .md) and processed_md_dir
    kb_md_docs = load_markdown_documents(settings.knowledge_base_dir) if os.path.isdir(settings.knowledge_base_dir) else []
    proc_md_docs = load_markdown_documents(settings.processed_md_dir)
    raw_docs = kb_md_docs + proc_md_docs
    logger.info("Loaded markdown docs: kb=%d, processed=%d, total=%d", len(kb_md_docs), len(proc_md_docs), len(raw_docs))
    if not raw_docs:
        logger.warning("No markdown documents found to index at %s", settings.processed_md_dir)
        return

    chunks = chunk_documents(raw_docs)
    logger.info("Initializing OpenAIEmbeddings with model=%s", settings.openai_embedding_model)
    embeddings = OpenAIEmbeddings(api_key=settings.openai_api_key, model=settings.openai_embedding_model)

    logger.info("Indexing %d chunk(s) into FAISS", len(chunks))
    vectorstore = FAISS.from_documents(chunks, embedding=embeddings)
    vectorstore.save_local(settings.faiss_index_dir)
    logger.info("Saved FAISS index to %s", settings.faiss_index_dir)
    logger.info("Build FAISS index: complete")


def load_faiss() -> FAISS | None:
    if not os.path.isdir(settings.faiss_index_dir):
        return None
    try:
        embeddings = OpenAIEmbeddings(api_key=settings.openai_api_key, model=settings.openai_embedding_model)
        store = FAISS.load_local(settings.faiss_index_dir, embeddings, allow_dangerous_deserialization=True)
        logger.info("Loaded FAISS index from %s", settings.faiss_index_dir)
        return store
    except Exception as e:
        logger.exception("Failed loading FAISS index: %s", e)
        return None
