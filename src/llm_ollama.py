import os, requests

OLLAMA_URL = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "mistral")

def stream_chat(messages, temperature=0.2):
    """
    Stream response from Ollama using /api/generate.
    Ollama expects a single 'prompt' string instead of messages.
    """
    # Convert messages into one string
    prompt = "\n".join([f"{m['role']}: {m['content']}" for m in messages])

    url = f"{OLLAMA_URL}/api/generate"
    r = requests.post(
        url,
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "options": {"temperature": temperature},
            "stream": True
        },
        stream=True
    )
    r.raise_for_status()

    for line in r.iter_lines():
        if line:
            data = line.decode("utf-8")
            # Ollama streams JSON lines, parse only "response" field
            if data.startswith("{"):
                import json
                try:
                    obj = json.loads(data)
                    if "response" in obj:
                        yield obj["response"]
                except Exception:
                    continue
