"""
Search tools for the M3 graded lab (from the lab's research_tools.py).

Each tool has a Python function and a hand-written JSON schema (*_tool_def) for
OpenAI tool calling. Changes from the lab:
  * no load_dotenv() on import (the main script loads .env);
  * Tavily goes straight to api.tavily.com unless DLAI_TAVILY_BASE_URL is set
    (the course's proxy only exists inside the lab).
"""

import os
import xml.etree.ElementTree as ET

import requests
from tavily import TavilyClient

_session = requests.Session()
_session.headers.update({"User-Agent": "agentic-ai-course-lab/1.0"})


def arxiv_search_tool(query: str, max_results: int = 5) -> list[dict]:
    """
    Searches arXiv for research papers matching the given query.
    """
    url = "https://export.arxiv.org/api/query"
    params = {"search_query": f"all:{query}", "start": 0, "max_results": max_results}

    try:
        response = _session.get(url, params=params, timeout=30)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        return [{"error": str(e)}]

    try:
        root = ET.fromstring(response.content)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        results = []
        for entry in root.findall("atom:entry", ns):
            link_pdf = next(
                (link.attrib.get("href") for link in entry.findall("atom:link", ns) if link.attrib.get("title") == "pdf"),
                None,
            )
            results.append(
                {
                    "title": entry.find("atom:title", ns).text.strip(),
                    "authors": [a.find("atom:name", ns).text for a in entry.findall("atom:author", ns)],
                    "published": entry.find("atom:published", ns).text[:10],
                    "url": entry.find("atom:id", ns).text,
                    "summary": entry.find("atom:summary", ns).text.strip(),
                    "link_pdf": link_pdf,
                }
            )
        return results
    except Exception as e:
        return [{"error": f"Parsing failed: {e}"}]


arxiv_tool_def = {
    "type": "function",
    "function": {
        "name": "arxiv_search_tool",
        "description": "Searches for research papers on arXiv by query string.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search keywords for research papers."},
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of results to return.",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
}


def tavily_search_tool(query: str, max_results: int = 5, include_images: bool = False) -> list[dict]:
    """
    Perform a search using the Tavily API.

    Args:
        query (str): The search query.
        max_results (int): Number of results to return (default 5).
        include_images (bool): Whether to include image results.

    Returns:
        list[dict]: A list of dictionaries with keys like 'title', 'content', and 'url'.
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("TAVILY_API_KEY not found in environment variables.")
    client = TavilyClient(api_key=api_key, api_base_url=os.getenv("DLAI_TAVILY_BASE_URL"))

    try:
        response = client.search(query=query, max_results=max_results, include_images=include_images)
    except Exception as e:
        return [{"error": str(e)}]  # LLM-friendly: the model sees the error instead of a crash

    results = [
        {"title": r.get("title", ""), "content": r.get("content", ""), "url": r.get("url", "")}
        for r in response.get("results", [])
    ]
    if include_images:
        results += [{"image_url": img_url} for img_url in response.get("images", [])]
    return results


tavily_tool_def = {
    "type": "function",
    "function": {
        "name": "tavily_search_tool",
        "description": "Performs a general-purpose web search using the Tavily API.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search keywords for retrieving information from the web."},
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of results to return.",
                    "default": 5,
                },
                "include_images": {
                    "type": "boolean",
                    "description": "Whether to include image results.",
                    "default": False,
                },
            },
            "required": ["query"],
        },
    },
}

# Name the model uses -> function we run. The schemas the model sees.
TOOL_MAPPING = {
    "tavily_search_tool": tavily_search_tool,
    "arxiv_search_tool": arxiv_search_tool,
}
TOOL_DEFS = [arxiv_tool_def, tavily_tool_def]


def parse_input(text_or_messages) -> str:
    """Accept a report as plain text or as a messages list (takes the last assistant text)."""
    if not isinstance(text_or_messages, list):
        return str(text_or_messages)

    for m in reversed(text_or_messages):
        role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
        content = m.get("content") if isinstance(m, dict) else getattr(m, "content", None)
        if role == "assistant" and content:
            return content
    raise ValueError("No assistant text found in messages.")
