# mini-projet-llm-ollama

Assistant conversationnel intelligent utilisant un **LLM local** exécuté avec **Ollama**, avec une interface **Streamlit**.

## Fonctionnalités
- Dialogue multi-tours avec conservation de l'historique
- Choix du modèle parmi ceux installés dans Ollama
- Prompt système modifiable
- Nouvelle conversation (réinitialisation)
- Gestion des erreurs (Ollama éteint, modèle absent, timeout)
- **Bonus implémentés** :
  - Streaming des réponses (affichage progressif)
  - Réglage de la température
  - Sauvegarde des conversations dans **SQLite** (recharger / supprimer une conversation)
  - Export des conversations en **TXT** et **PDF**
  - **Statistiques d'utilisation** (conversations, questions, tokens générés, tokens/s, requêtes par modèle)
  - **RAG** : interrogation d'un document PDF (extraction, découpage, embeddings Ollama, similarité cosinus)

## Structure
```
app.py            Interface Streamlit
cli.py            Version terminal
llm.py            Client HTTP pour l'API Ollama
config.py         Paramètres (URL, modèle, prompt système)
utils/history.py  Gestion de l'historique + export TXT
utils/database.py Persistance SQLite et statistiques
utils/export.py   Export PDF
utils/rag.py      RAG sur documents PDF
tests/test_all.py Tests (faux serveur Ollama, pas besoin de modèle)
```

## Installation
1. Installer Ollama : https://ollama.com/download
2. Télécharger un modèle :
   ```bash
   ollama pull llama3.2
   ollama run llama3.2        # test dans le terminal (quitter avec /bye)
   ollama pull nomic-embed-text   # uniquement pour le RAG (embeddings)
   ```
3. Cloner le dépôt et installer les dépendances :
   ```bash
   git clone https://github.com/dibdang2003-netizen/mini-projet-llm-ollama.git
   cd mini-projet-llm-ollama
   python -m venv .venv
   source .venv/bin/activate      # Windows : .venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Exécution
```bash
python -m streamlit run app.py     # interface graphique
python cli.py            # version terminal
```
Tests : `python tests/test_all.py`

Utilisation du RAG : dans la barre latérale, déposer un PDF ; une fois indexé, chaque question est enrichie avec les 3 extraits les plus pertinents. Retirer le fichier désactive le RAG.

Variables optionnelles : `OLLAMA_HOST` (défaut `http://localhost:11434`), `OLLAMA_MODEL` (défaut `llama3.2`), `OLLAMA_EMBED_MODEL` (défaut `nomic-embed-text`), `DB_PATH` (défaut `conversations.db`).

## Modèle utilisé : Llama 3.2 (3B)
| Caractéristique | Valeur |
|---|---|
| Éditeur | Meta |
| Paramètres | ≈ 3 milliards |
| Architecture | Transformer (décodeur uniquement) |
| Fenêtre de contexte | 128 000 tokens (théorique) |
| Quantification (Ollama) | Q4_K_M, ≈ 2 Go |
| Langues | Multilingue dont le français |

Pour afficher les caractéristiques du modèle installé : `ollama show llama3.2`.
Compléter cette section avec vos propres observations (qualité, vitesse, limites) issues de vos essais.

## Captures d'écran
Ajouter vos captures dans `screenshots/` (ex. `interface.png`) :

![Interface](screenshots/interface.png)

## API utilisée
- `GET  /api/tags` : liste des modèles
- `POST /api/chat` : génération (avec `stream: true` pour le streaming)
- `POST /api/embed` : embeddings pour le RAG
