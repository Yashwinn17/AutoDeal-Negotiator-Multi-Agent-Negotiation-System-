"""
llm_provider.py — LLM Provider Factory (Ollama primary, Gemini fallback)
No OpenAI/Anthropic keys required. $0 budget stack.
"""
import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite-preview")


def get_llm(
    model_type: str = "primary",
    temperature: float = 0.3,
    provider: str = "auto",
    gemini_model: str | None = None,
):
    """
    Returns LLM instance based on availability.
    
    model_type:
        "primary"   → llama3.1:8b (best reasoning)
        "fast"      → qwen2.5:7b (quick turns)
        "creative"  → mistral:7b (creative negotiation)
    
    provider: "auto" | "ollama" | "gemini"
    """
    model_map = {
        "primary": "llama3.1:8b",
        "fast": "qwen2.5:7b",
        "creative": "mistral:7b",
    }
    
    ollama_model = model_map.get(model_type, "llama3.1:8b")
    
    if provider == "gemini" or (provider == "auto" and os.getenv("GOOGLE_API_KEY")):
        resolved_gemini_model = gemini_model or DEFAULT_GEMINI_MODEL
        try:
            return ChatGoogleGenerativeAI(
                model=resolved_gemini_model,
                temperature=temperature,
                google_api_key=os.getenv("GOOGLE_API_KEY")
            )
        except Exception as e:
            print(f"[LLM Factory] Gemini failed ({e}), falling back to Ollama")
    
    # Default: Ollama local
    return ChatOllama(
        model=ollama_model,
        temperature=temperature,
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )


def get_agent_llm(
    agent_role: str,
    provider: str = "auto",
    gemini_model: str | None = None,
):
    """
    Assigns specific LLM configs per agent role.
    Buyer → creative/empathetic, Seller → strategic, Finance → precise
    """
    role_config = {
        "buyer":   ("creative", 0.5),   # More varied, human-like
        "seller":  ("primary", 0.2),    # Strategic, lower temp
        "finance": ("fast",    0.1),    # Precise, deterministic
        "judge":   ("primary", 0.1),    # Evaluation consistency
    }
    model_type, temperature = role_config.get(agent_role, ("primary", 0.3))
    return get_llm(
        model_type=model_type,
        temperature=temperature,
        provider=provider,
        gemini_model=gemini_model,
    )
