import os

# Any OpenAI-compatible chat-completions endpoint: vLLM (the default, served locally),
# OpenAI, Groq, Together, Ollama. Switching providers is a matter of these settings.
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:8004/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "mistralai/Ministral-3-8B-Instruct-2512")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "180"))
# Answers that cite their passages ("... on the moor [2]."). Off by default while it is measured
# against the standard prompt (eval/run_eval.py records which one a run used).
ANSWER_CITATIONS = os.environ.get("ANSWER_CITATIONS", "0") == "1"
