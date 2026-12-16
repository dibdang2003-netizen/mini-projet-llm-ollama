"""Interface Streamlit de l'assistant conversationnel (LLM local via Ollama)."""
import streamlit as st

import config
import llm
from utils import database as db
from utils import export, rag
from utils import history as hist

st.set_page_config(page_title="Assistant LLM local", page_icon="🤖")
st.title("🤖 Assistant conversationnel")

db.init_db()

# --- État de session -------------------------------------------------------
st.session_state.setdefault("history", [])
st.session_state.setdefault("conv_id", None)
st.session_state.setdefault("rag", None)  # {"name", "chunks", "index"}


def new_conversation() -> None:
    hist.reset(st.session_state.history)
    st.session_state.conv_id = None


# --- Barre latérale --------------------------------------------------------
with st.sidebar:
    st.header("Paramètres")

    try:
        models = llm.list_models()
    except llm.OllamaError as e:
        models = []
        st.error(str(e))

    if models:
        index = models.index(config.DEFAULT_MODEL) if config.DEFAULT_MODEL in models else 0
        model = st.selectbox("Modèle", models, index=index)
    else:
        model = st.text_input("Modèle", value=config.DEFAULT_MODEL)
        st.caption("Aucun modèle détecté. Installez-en un : `ollama pull llama3.2`")

    temperature = st.slider("Température", 0.0, 1.5, config.DEFAULT_TEMPERATURE, 0.1)
    system_prompt = st.text_area("Prompt système", value=config.DEFAULT_SYSTEM_PROMPT, height=130)

    st.divider()
    st.subheader("Conversations")
    if st.button("➕ Nouvelle conversation", use_container_width=True):
        new_conversation()
        st.rerun()

    convs = db.list_conversations()
    ids = [None] + [c["id"] for c in convs]
    labels = {None: "— conversation en cours —"}
    labels.update({c["id"]: f"{c['title']} ({c['created_at'][:10]})" for c in convs})
    current = st.session_state.conv_id
    choice = st.selectbox(
        "Conversations enregistrées", ids, format_func=labels.get,
        index=ids.index(current) if current in ids else 0,
    )
    if choice is not None and choice != current:
        st.session_state.conv_id = choice
        st.session_state.history = db.load_messages(choice)
        st.rerun()

    if st.session_state.conv_id is not None and st.button("🗑️ Supprimer cette conversation",
                                                          use_container_width=True):
        db.delete_conversation(st.session_state.conv_id)
        new_conversation()
        st.rerun()

    if st.session_state.history:
        st.download_button("💾 Exporter en TXT",
                           data=hist.export_txt(st.session_state.history, model),
                           file_name="conversation.txt", mime="text/plain",
                           use_container_width=True)
        st.download_button("📄 Exporter en PDF",
                           data=export.export_pdf(st.session_state.history, model),
                           file_name="conversation.pdf", mime="application/pdf",
                           use_container_width=True)

    st.divider()
    st.subheader("📚 RAG (documents PDF)")
    uploaded = st.file_uploader("Interroger un PDF", type="pdf")
    rag_state = st.session_state.rag
    if uploaded is not None and (rag_state is None or rag_state["name"] != uploaded.name):
        try:
            with st.spinner("Indexation du document..."):
                text = rag.extract_text(uploaded)
                if not text:
                    raise ValueError("Aucun texte extractible (PDF scanné ?).")
                chunks = rag.chunk_text(text)
                st.session_state.rag = {
                    "name": uploaded.name, "chunks": chunks, "index": rag.build_index(chunks),
                }
        except llm.OllamaError as e:
            st.session_state.rag = None
            st.error(str(e))
        except Exception as e:  # PDF illisible, texte vide...
            st.session_state.rag = None
            st.error(f"Impossible de lire le PDF : {e}")
    if uploaded is None:
        st.session_state.rag = None
    if st.session_state.rag:
        st.success(f"{st.session_state.rag['name']} : {len(st.session_state.rag['chunks'])} extraits")

    st.divider()
    with st.expander("📊 Statistiques d'utilisation"):
        s = db.get_stats()
        c1, c2 = st.columns(2)
        c1.metric("Conversations", s["conversations"])
        c2.metric("Questions", s["questions"])
        c1.metric("Tokens générés", s["completion_tokens"])
        c2.metric("Tokens/s", s["tokens_per_s"])
        if s["per_model"]:
            st.table(s["per_model"])

# --- Affichage de l'historique ---------------------------------------------
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Saisie et réponse -----------------------------------------------------
if question := st.chat_input("Posez votre question..."):
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            system = system_prompt
            if st.session_state.rag:
                r = st.session_state.rag
                results = rag.retrieve(question, r["chunks"], r["index"])
                system = f"{system_prompt}\n\n{rag.format_context(results)}"
            pending = st.session_state.history + [{"role": "user", "content": question}]
            messages = hist.build_messages(system, pending)
            stats: dict = {}
            answer = st.write_stream(llm.chat_stream(messages, model, temperature, stats))
        except llm.OllamaError as e:
            st.error(f"❌ {e}")
        else:
            # Sauvegarde uniquement après une réponse réussie
            if st.session_state.conv_id is None:
                st.session_state.conv_id = db.create_conversation(question, model)
            cid = st.session_state.conv_id
            hist.add_message(st.session_state.history, "user", question)
            hist.add_message(st.session_state.history, "assistant", answer)
            db.add_message(cid, "user", question)
            db.add_message(cid, "assistant", answer)
            if stats:
                db.add_usage(cid, model, stats["prompt_tokens"], stats["completion_tokens"],
                             stats["duration_s"])
            st.rerun()
