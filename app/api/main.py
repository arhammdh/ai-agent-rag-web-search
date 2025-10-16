import logging
import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.agent.graph import build_graph
from app.services.rag import rag_search
from app.services.tavily_search import web_search
from app.config.settings import settings
from langchain_openai import ChatOpenAI
from app.services.ingestion import build_faiss_index, load_faiss

load_dotenv()  # Load variables from .env so helpers using os.getenv can access them
app = FastAPI(title="RAG + Web Search Agent")
_graph = build_graph()

# Basic logging setup if not already configured by runtime
if not logging.getLogger().handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

@app.on_event("startup")
def ensure_faiss_index() -> None:
    try:
        index_file = os.path.join(settings.faiss_index_dir, "index.faiss")
        if not os.path.isfile(index_file):
            logger.info("FAISS index not found at %s. Building now...", index_file)
            build_faiss_index()
        # Try loading to validate availability
        store = load_faiss()
        if store is None:
            logger.warning("FAISS index could not be loaded after build attempt.")
        else:
            logger.info("FAISS index is available.")
    except Exception as e:
        logger.exception("Startup FAISS check failed: %s", e)



class ChatRequest(BaseModel):
    query: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/chat")
def chat(req: ChatRequest):
    try:
        logger.info("/chat called with query length=%d", len(req.query or ""))
        # Use the proper LangGraph agent
        result = _graph.invoke({"messages": [("user", req.query)]})
        answer = result.get("messages", [])[-1].content if result.get("messages") else "No response from agent"
        logger.info("/chat completed via LangGraph agent")
        return {"answer": answer, "source": "agent"}
    except Exception as e:
        logger.exception("/chat failed: %s", e)
        raise HTTPException(status_code=500, detail="Internal Server Error")
