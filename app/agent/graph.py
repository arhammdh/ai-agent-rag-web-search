from typing import Any, Dict, List
import logging

from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI
from langchain.tools import tool

from app.config.settings import settings
from app.services.rag import rag_search
from app.services.tavily_search import web_search

logger = logging.getLogger(__name__)


@tool
def rag_search_tool(query: str) -> str:
    """Search the knowledge base using RAG.

    IMPORTANT: Pass the user's full, verbatim question as input. Do not shorten or paraphrase.
    """
    logger.info("Agent using RAG tool for query: %s", query)
    result = rag_search(query)
    answer = result.get("answer", "")
    if answer and "I do not know" not in answer:
        return f"RAG Answer: {answer}"
    return "RAG could not find relevant information in the knowledge base."


@tool
def web_search_tool(query: str) -> str:
    """Search the web for current information.

    IMPORTANT: Pass the user's full, verbatim question as input. Do not shorten or paraphrase.
    """
    logger.info("Agent using web search tool for query: %s", query)
    results = web_search(query)
    if not results:
        return "No web search results found."
    
    snippets = []
    for item in results[:3]:  # Limit to top 3 results
        title = item.get("title", "")
        content = item.get("content", "") or item.get("snippet", "")
        url = item.get("url", "")
        snippets.append(f"Title: {title}\nContent: {content}\nURL: {url}")
    
    return f"Web Search Results:\n" + "\n\n---\n\n".join(snippets)


def build_graph():
    """Build a LangGraph agent with RAG and web search tools."""
    llm = ChatOpenAI(api_key=settings.openai_api_key, model=settings.openai_chat_model, temperature=0)
    
    tools = [rag_search_tool, web_search_tool]
    
    agent = create_react_agent(
        llm,
        tools,
        state_modifier=(
            "You are a helpful AI assistant. First try to answer using the knowledge base (RAG). "
            "If RAG is not enough, then use web search. When calling tools, ALWAYS pass the user's "
            "full, verbatim question as the tool input without paraphrasing or truncating."
        ),
    )
    
    return agent