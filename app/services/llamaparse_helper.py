import os
from urllib.parse import urlparse
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def parse_url_to_markdown(file_url: str) -> str:
    """Convert a public file URL to Markdown using LlamaParse cloud API.

    Requires environment variable LLAMA_CLOUD_API_KEY.
    Supported inputs include public URLs to PDFs, DOCX, TXT, CSV, JSON, etc.
    Returns a markdown string (may be empty on failure).
    """
    api_key = os.getenv("LLAMA_CLOUD_API_KEY")
    if not api_key:
        return f"Error: LLAMA_CLOUD_API_KEY not set. Cannot use LlamaParse for URL: {file_url}"

    try:
        from llama_cloud_services import LlamaParse  # type: ignore

        parser = LlamaParse(
            api_key=api_key,
            num_workers=4,  # Reduce workers to avoid validation issues
            verbose=True,  # Reduce verbosity
            # The parsing mode
            parse_mode="parse_page_with_agent",
            # Whether to try to extract outlined tables
            outlined_table_extraction=True,
            # language="en",
        )

        logger.info("LlamaParse(parse_url) starting for: %s", file_url)
        result = parser.parse(file_url)

        logger.info("LlamaParse(parse_url) completed for: %s", file_url)

        # Preferred: use get_markdown_documents; fallback to pages[].md/text
        markdown_content = ""
        try:
            md_docs = result.get_markdown_documents(split_by_page=True)
            if md_docs:
                markdown_content = "\n\n".join([getattr(d, "text", str(d)) or "" for d in md_docs]).strip()
        except Exception as parse_error:
            logger.warning(f"LlamaParse get_markdown_documents failed: {parse_error}")
            markdown_content = ""

        if not markdown_content:
            try:
                pages = getattr(result, "pages", []) or []
                parts = []
                for p in pages:
                    md = getattr(p, "md", None)
                    if md:
                        parts.append(md)
                    else:
                        txt = getattr(p, "text", None)
                        if txt:
                            parts.append(txt)
                markdown_content = "\n\n".join(parts).strip()
            except Exception as parse_error:
                logger.warning(f"LlamaParse pages fallback failed: {parse_error}")
                markdown_content = getattr(result, "markdown", None) or str(result)

        # Fallback to raw string if nothing accumulated
        markdown_content = markdown_content.strip() or f"Error: No content extracted from {file_url}"

        logger.info("LlamaParse(parse_url) extracted markdown length=%d", len(markdown_content))
        return markdown_content

    except Exception as e:
        return f"Error processing URL {file_url} with LlamaParse: {str(e)}"


def parse_file_to_markdown(file_path: str) -> str:
    """Convert a local file path (e.g., PDF/DOCX) to Markdown using LlamaParse cloud API.

    Requires environment variable LLAMA_CLOUD_API_KEY.
    Returns a markdown string (may be empty on failure).
    """
    api_key = os.getenv("LLAMA_CLOUD_API_KEY")
    if not api_key:
        return f"Error: LLAMA_CLOUD_API_KEY not set. Cannot use LlamaParse for file: {file_path}"

    try:
        from llama_cloud_services import LlamaParse  # type: ignore

        parser = LlamaParse(
            api_key=api_key,
            num_workers=4,
            verbose=True,
            parse_mode="parse_page_with_agent",
            outlined_table_extraction=True,
        )

        logger.info("LlamaParse(parse_file) starting for: %s", file_path)
        result = parser.parse(file_path)

        logger.info("LlamaParse(parse_file) completed for: %s", file_path)

        markdown_content = ""
        try:
            md_docs = result.get_markdown_documents(split_by_page=True)
            if md_docs:
                markdown_content = "\n\n".join([getattr(d, "text", str(d)) or "" for d in md_docs]).strip()
        except Exception as parse_error:
            logger.warning(f"LlamaParse get_markdown_documents failed: {parse_error}")
            markdown_content = ""

        if not markdown_content:
            try:
                pages = getattr(result, "pages", []) or []
                parts = []
                for p in pages:
                    md = getattr(p, "md", None)
                    if md:
                        parts.append(md)
                    else:
                        txt = getattr(p, "text", None)
                        if txt:
                            parts.append(txt)
                markdown_content = "\n\n".join(parts).strip()
            except Exception as parse_error:
                logger.warning(f"LlamaParse pages fallback failed: {parse_error}")
                markdown_content = getattr(result, "markdown", None) or str(result)

        markdown_content = markdown_content.strip() or f"Error: No content extracted from {file_path}"
        logger.info("LlamaParse(parse_file) extracted markdown length=%d", len(markdown_content))
        return markdown_content

    except Exception as e:
        return f"Error processing file {file_path} with LlamaParse: {str(e)}"


