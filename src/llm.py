"""
LLM Client Factory

Creates clients for two Ollama backends:
- ollama-local: Local Ollama server at localhost:11434
- ollama-cloud: Ollama Cloud API (requires OLLAMA_API_KEY)
"""

import json
import os

import httpx
from ollama import Client

OLLAMA_LOCAL_URL = 'http://localhost:11434'
OLLAMA_CLOUD_URL = 'https://ollama.com'

# Per-request timeout for Ollama calls. Generous read timeout so slow local
# CPU inference (large models under memory pressure) is not cut off, but a
# short connect timeout so a stopped server fails fast instead of hanging
# forever. Override the read timeout (seconds) via the OLLAMA_TIMEOUT env var.
_REQUEST_TIMEOUT = httpx.Timeout(float(os.getenv('OLLAMA_TIMEOUT', '900')), connect=10.0)


def create_client(llm_mode: str, api_key: str = None):
    """Create an Ollama client based on mode.

    Args:
        llm_mode: Backend mode - 'ollama-local' or 'ollama-cloud'
        api_key: API key (required for ollama-cloud mode)

    Returns:
        Ollama Client for the requested backend

    Raises:
        ValueError: If the mode is unknown or a required api_key is missing
    """
    if llm_mode == 'ollama-cloud':
        if not api_key:
            raise ValueError("API key required for ollama-cloud mode")
        return Client(
            host=OLLAMA_CLOUD_URL,
            headers={'Authorization': f"Bearer {api_key}"},
            timeout=_REQUEST_TIMEOUT,
        )
    elif llm_mode == 'ollama-local':
        return Client(host=OLLAMA_LOCAL_URL, timeout=_REQUEST_TIMEOUT)
    else:
        raise ValueError(
            f"Unsupported llm_mode: {llm_mode!r}. Use 'ollama-local' or 'ollama-cloud'."
        )


def is_ollama_mode(llm_mode: str) -> bool:
    """Check if the mode is an Ollama-based backend.

    Args:
        llm_mode: Backend mode

    Returns:
        True if ollama-cloud or ollama-local
    """
    return llm_mode in ('ollama-cloud', 'ollama-local')


def is_ollama_client(llm_mode: str) -> bool:
    """Check if the mode uses native Ollama Python client.

    Args:
        llm_mode: Backend mode

    Returns:
        True if ollama-cloud or ollama-local
    """
    return llm_mode in ('ollama-cloud', 'ollama-local')


def is_ollama_cloud(llm_mode: str) -> bool:
    """Check if the mode is ollama-cloud (uses Ollama Python client).

    Args:
        llm_mode: Backend mode

    Returns:
        True if ollama-cloud
    """
    return llm_mode == 'ollama-cloud'


def coerce_to_text(content) -> str:
    """Coerce LLM message content of unknown shape into a string.

    Both backends normally return message content as a plain string, but some
    models and structured-output paths hand back a dict or list (parsed JSON or
    multi-part content blocks). Returning those unchanged breaks the downstream
    pipeline, which calls ``.strip()`` / ``json.loads()`` and expects a string.
    Non-string content is serialized to a JSON string instead of raising
    AttributeError on a dict.

    Args:
        content: Raw message content (str, dict, list, None, or other)

    Returns:
        String representation of the content ('' for None)
    """
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    if isinstance(content, (dict, list)):
        try:
            return json.dumps(content, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(content)
    return str(content)


def extract_content(response) -> str:
    """Extract message text from an Ollama chat response as a string.

    Guarantees a string return via :func:`coerce_to_text`, so callers can
    safely ``.strip()`` or ``json.loads()`` the result regardless of which
    model produced it.
    """
    return coerce_to_text(response['message']['content'])
