from typing import List, Optional
import logging

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

from app.config.settings import settings
from app.services.ingestion import load_faiss

logger = logging.getLogger(__name__)


def rag_search(query: str, k: int | None = None) -> dict:
    k = k or settings.k
    logger.info("RAG search query len=%d", len(query or ""))
    store: Optional[FAISS] = load_faiss()
    if store is None:
        logger.warning("FAISS store not available")
        return {"answer": None, "contexts": []}

    # Use MMR retriever for better diversity
    fetch_k = max(12, k * 2)
    retriever = store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": fetch_k, "lambda_mult": 0.5},
    )
    # Use the modern Runnable interface (invoke) instead of deprecated get_relevant_documents
    docs = retriever.invoke(query)
    contexts: List[str] = [d.page_content for d in docs]
    logger.info("RAG retrieved %d context chunk(s) via MMR (k=%d, fetch_k=%d)", len(contexts), k, fetch_k)

    if not contexts:
        logger.info("No contexts retrieved for query")
        return {"answer": None, "contexts": []}

    # Simple approach: ask the LLM to answer using contexts
    from langchain_openai import ChatOpenAI
    from langchain.prompts import ChatPromptTemplate

    llm = ChatOpenAI(api_key=settings.openai_api_key, model=settings.openai_chat_model, temperature=0)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You answer strictly from the provided context. If unknown, say 'I do not know'."),
        ("human", "Context:\n{context}\n\nQuestion: {question}")
    ])

    rendered = prompt.format_messages(context="\n\n---\n\n".join(contexts), question=query)
    resp = llm.invoke(rendered)
    answer_text = "" if resp.content is None else str(resp.content)
    logger.info("RAG LLM answer len=%d", len(answer_text))
    logger.info("RAG LLM answer (truncated): %s", (answer_text[:400] + ("..." if len(answer_text) > 400 else "")))
    return {"answer": answer_text, "contexts": contexts}
