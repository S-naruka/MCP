"""Small synchronous wrapper around the local Ollama chat API."""

from __future__ import annotations

import ollama


def generate(prompt: str, model: str, host: str, json_mode: bool = False) -> str:
    """Generate a non-streaming text response from Ollama, optionally constrained to JSON."""
    response = ollama.Client(host=host).chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        format="json" if json_mode else None,
    )
    content = response.message.content
    if not content:
        raise RuntimeError(f"Ollama returned an empty response for model '{model}'.")
    return content.strip()
