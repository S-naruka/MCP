"""Optional Gemini wrapper used only when remote summaries are enabled."""

from __future__ import annotations

import os

import google.generativeai as genai


def generate(prompt: str, model: str = "gemini-1.5-flash") -> str:
    """Generate text with Gemini, requiring an explicitly configured API key."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY must be set when USE_REMOTE_SUMMARIES=true.")
    genai.configure(api_key=api_key)
    response = genai.GenerativeModel(model).generate_content(prompt)
    if not response.text:
        raise RuntimeError(f"Gemini returned an empty response for model '{model}'.")
    return response.text.strip()
