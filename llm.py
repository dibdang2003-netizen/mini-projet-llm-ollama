"""Communication avec Ollama via son API HTTP."""
import json
from typing import Dict, Generator, List, Optional

import requests

import config


class OllamaError(Exception):
    """Erreur générique liée à Ollama."""


class OllamaConnectionError(OllamaError):
    """Le serveur Ollama est injoignable."""


def _url(path: str) -> str:
    return f"{config.OLLAMA_HOST.rstrip('/')}{path}"


def list_models() -> List[str]:
    """Retourne la liste des modèles installés localement."""
    try:
        r = requests.get(_url("/api/tags"), timeout=10)
        r.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise OllamaConnectionError(
            f"Impossible de joindre Ollama sur {config.OLLAMA_HOST}. "
            "Vérifiez qu'il est lancé (`ollama serve`)."
        ) from e
    except requests.exceptions.RequestException as e:
        raise OllamaError(f"Erreur lors de la récupération des modèles : {e}") from e
    return sorted(m["name"] for m in r.json().get("models", []))


def _payload(messages: List[Dict], model: str, temperature: float, stream: bool) -> Dict:
    return {
        "model": model,
        "messages": messages,
        "stream": stream,
        "options": {"temperature": temperature},
    }


def _handle_http_error(r: requests.Response, model: str) -> None:
    if r.status_code == 404:
        raise OllamaError(
            f"Modèle '{model}' introuvable. Installez-le avec : ollama pull {model}"
        )
    try:
        detail = r.json().get("error", r.text)
    except ValueError:
        detail = r.text
    raise OllamaError(f"Erreur Ollama ({r.status_code}) : {detail}")


def chat(messages: List[Dict], model: str = config.DEFAULT_MODEL,
         temperature: float = config.DEFAULT_TEMPERATURE) -> str:
    """Envoie la conversation au modèle et retourne la réponse complète."""
    try:
        r = requests.post(
            _url("/api/chat"),
            json=_payload(messages, model, temperature, stream=False),
            timeout=config.REQUEST_TIMEOUT,
        )
    except requests.exceptions.ConnectionError as e:
        raise OllamaConnectionError(
            f"Impossible de joindre Ollama sur {config.OLLAMA_HOST}."
        ) from e
    except requests.exceptions.Timeout as e:
        raise OllamaError("Délai dépassé : le modèle met trop de temps à répondre.") from e
    except requests.exceptions.RequestException as e:
        raise OllamaError(f"Erreur de communication : {e}") from e

    if not r.ok:
        _handle_http_error(r, model)
    return r.json()["message"]["content"]


def chat_stream(messages: List[Dict], model: str = config.DEFAULT_MODEL,
                temperature: float = config.DEFAULT_TEMPERATURE,
                stats: Optional[Dict] = None) -> Generator[str, None, None]:
    """Génère la réponse morceau par morceau (streaming).

    Si `stats` est fourni (dict), il est rempli à la fin avec le nombre de
    tokens et la durée de génération.
    """
    try:
        with requests.post(
            _url("/api/chat"),
            json=_payload(messages, model, temperature, stream=True),
            stream=True,
            timeout=config.REQUEST_TIMEOUT,
        ) as r:
            if not r.ok:
                _handle_http_error(r, model)
            for line in r.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                if "error" in data:
                    raise OllamaError(data["error"])
                yield data.get("message", {}).get("content", "")
                if data.get("done"):
                    if stats is not None:
                        stats.update(
                            prompt_tokens=data.get("prompt_eval_count", 0),
                            completion_tokens=data.get("eval_count", 0),
                            duration_s=data.get("total_duration", 0) / 1e9,
                        )
                    break
    except requests.exceptions.ConnectionError as e:
        raise OllamaConnectionError(
            f"Impossible de joindre Ollama sur {config.OLLAMA_HOST}."
        ) from e
    except requests.exceptions.Timeout as e:
        raise OllamaError("Délai dépassé : le modèle met trop de temps à répondre.") from e
    except requests.exceptions.RequestException as e:
        raise OllamaError(f"Erreur de communication : {e}") from e


def embed(texts: List[str], model: str = config.EMBED_MODEL, batch_size: int = 32) -> List[List[float]]:
    """Calcule les embeddings de textes (utilisé par le RAG)."""
    vectors: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        try:
            r = requests.post(
                _url("/api/embed"),
                json={"model": model, "input": batch},
                timeout=config.REQUEST_TIMEOUT,
            )
        except requests.exceptions.ConnectionError as e:
            raise OllamaConnectionError(
                f"Impossible de joindre Ollama sur {config.OLLAMA_HOST}."
            ) from e
        except requests.exceptions.RequestException as e:
            raise OllamaError(f"Erreur de communication : {e}") from e
        if not r.ok:
            _handle_http_error(r, model)
        vectors.extend(r.json()["embeddings"])
    return vectors
