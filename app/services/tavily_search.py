from typing import List
from tavily import TavilyClient

from app.config.settings import settings


def web_search(query: str, max_results: int = 5) -> List[dict]:
    client = TavilyClient(api_key=settings.tavily_api_key)
    try:
        result = client.search(query=query, max_results=max_results)
        items = result.get("results", []) if isinstance(result, dict) else []
        return items
    except Exception:
        return []
