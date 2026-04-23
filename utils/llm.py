"""Gemini LLM utility functions."""

import os
import warnings

from dotenv import load_dotenv

try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import google.generativeai as genai
except ImportError:
    genai = None

load_dotenv()


def generate_response(prompt: str) -> str:
    """Generate a response using Gemini 1.5 Flash."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or genai is None:
        return ""

    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(prompt)
        return (response.text or "").strip()
    except Exception:
        return ""
