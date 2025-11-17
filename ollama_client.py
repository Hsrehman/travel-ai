"""
Ollama LLM Client - Local LLM Integration with Streaming
Fast, local LLM calls using Ollama with streaming support
"""
import requests
import json
import os
from typing import List, Dict, Optional, Callable, Generator


def get_ollama_url():
    """Get Ollama API URL (defaults to localhost:11434)"""
    return os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")


def stream_ollama(
    prompt: str,
    model: str = "llama3.2:3b",
    max_tokens: int = 100,
    temperature: float = 0.2,
    callback: Optional[Callable[[str], None]] = None
) -> Generator[str, None, None]:
    """
    Stream tokens from Ollama LLM
    
    Args:
        prompt: The input prompt/question
        model: Ollama model name
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        callback: Optional callback function called with each token
    
    Yields:
        str: Each token as it's generated
    """
    url = f"{get_ollama_url()}/api/generate"
    headers = {"Content-Type": "application/json"}
    
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "num_predict": max_tokens,
            "temperature": temperature
        }
    }
    
    try:
        with requests.post(url, json=payload, headers=headers, stream=True, timeout=60) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line.decode("utf-8"))
                    token = data.get("response", "")
                    if token:
                        if callback:
                            callback(token)
                        yield token
                    # Check if done
                    if data.get("done", False):
                        break
                except json.JSONDecodeError:
                    continue
    except requests.exceptions.RequestException as e:
        raise Exception(f"Ollama API error: {e}")


def stream_ollama_chat(
    messages: List[Dict],
    model: str = "llama3.2:3b",
    max_tokens: int = 100,
    temperature: float = 0.2,
    callback: Optional[Callable[[str], None]] = None
) -> Generator[str, None, None]:
    """
    Stream tokens from Ollama chat API with conversation history
    
    Args:
        messages: List of message dicts [{"role": "user", "content": "..."}, ...]
        model: Ollama model name
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        callback: Optional callback function called with each token
    
    Yields:
        str: Each token as it's generated
    """
    url = f"{get_ollama_url()}/api/chat"
    headers = {"Content-Type": "application/json"}
    
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {
            "num_predict": max_tokens,
            "temperature": temperature
        }
    }
    
    try:
        with requests.post(url, json=payload, headers=headers, stream=True, timeout=60) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line.decode("utf-8"))
                    token = data.get("message", {}).get("content", "")
                    if token:
                        if callback:
                            callback(token)
                        yield token
                    # Check if done
                    if data.get("done", False):
                        break
                except (json.JSONDecodeError, KeyError):
                    continue
    except requests.exceptions.RequestException as e:
        raise Exception(f"Ollama API error: {e}")


def generate_single(prompt: str, model: str = "llama3.2:3b", max_tokens: int = 100, temperature: float = 0.2):
    """
    Generate complete response from single prompt (non-streaming)
    
    Args:
        prompt: The input prompt/question
        model: Ollama model name
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
    
    Returns:
        dict: {"role": "assistant", "content": "..."}
    """
    url = f"{get_ollama_url()}/api/generate"
    headers = {"Content-Type": "application/json"}
    
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": max_tokens,
            "temperature": temperature
        }
    }
    
    response = requests.post(url, json=payload, headers=headers, timeout=60)
    if not response.ok:
        raise Exception(f"Ollama API error: {response.text}")
    
    result = response.json()
    return {
        "role": "assistant",
        "content": result.get("response", "")
    }


def generate_with_history(messages: List[Dict], model: str = "llama3.2:3b", max_tokens: int = 100, temperature: float = 0.2):
    """
    Generate complete response with conversation history (non-streaming)
    
    Args:
        messages: List of message dicts [{"role": "user", "content": "..."}, ...]
        model: Ollama model name
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
    
    Returns:
        dict: {"role": "assistant", "content": "..."}
    """
    url = f"{get_ollama_url()}/api/chat"
    headers = {"Content-Type": "application/json"}
    
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "num_predict": max_tokens,
            "temperature": temperature
        }
    }
    
    response = requests.post(url, json=payload, headers=headers, timeout=60)
    if not response.ok:
        raise Exception(f"Ollama API error: {response.text}")
    
    result = response.json()
    return {
        "role": "assistant",
        "content": result.get("message", {}).get("content", "")
    }


def warmup_model(model: str = "llama3.2:3b"):
    """
    Warm up the model by making a dummy call to load it into memory
    
    Args:
        model: Ollama model name
    """
    try:
        print(f"🔥 Warming up model {model}...")
        generate_single("Hi", model=model, max_tokens=5, temperature=0.2)
        print("✅ Model warmed up")
    except Exception as e:
        print(f"⚠️  Warmup failed: {e}")
