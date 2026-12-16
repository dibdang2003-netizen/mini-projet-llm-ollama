"""Configuration centrale de l'application."""
import os

# URL du serveur Ollama (modifiable via variable d'environnement)
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# Modèle utilisé par défaut (doit avoir été téléchargé : `ollama pull llama3.2`)
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# Paramètres de génération
DEFAULT_TEMPERATURE = 0.7
REQUEST_TIMEOUT = 120  # secondes

# Prompt système : définit le comportement de l'assistant
DEFAULT_SYSTEM_PROMPT = (
    "Tu es un assistant conversationnel utile, clair et concis. "
    "Tu réponds en français sauf si l'utilisateur écrit dans une autre langue. "
    "Si tu ne connais pas la réponse, dis-le honnêtement."
)

# --- Bonus : persistance, RAG ---
DB_PATH = os.getenv("DB_PATH", "conversations.db")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")  # ollama pull nomic-embed-text
CHUNK_SIZE = 800      # caractères par extrait
CHUNK_OVERLAP = 150
RAG_TOP_K = 3
