"""Gestion de l'historique d'une conversation."""
from datetime import datetime
from typing import Dict, List

Message = Dict[str, str]


def add_message(history: List[Message], role: str, content: str) -> None:
    """Ajoute un message ('user' ou 'assistant') à l'historique."""
    history.append({"role": role, "content": content})


def build_messages(system_prompt: str, history: List[Message]) -> List[Message]:
    """Construit la liste envoyée au modèle : prompt système + historique."""
    messages: List[Message] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    return messages + history


def reset(history: List[Message]) -> None:
    """Réinitialise la conversation."""
    history.clear()


def export_txt(history: List[Message], model: str) -> str:
    """Exporte la conversation au format texte."""
    lines = [f"Conversation exportée le {datetime.now():%d/%m/%Y %H:%M} — modèle : {model}", ""]
    for m in history:
        who = "Utilisateur" if m["role"] == "user" else "Assistant"
        lines.append(f"[{who}] {m['content']}\n")
    return "\n".join(lines)
