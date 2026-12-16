import json, threading, os, tempfile, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config

# ---- faux serveur Ollama ----
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self._send(200, {"models": [{"name": "llama3.2:latest"}, {"name": "mistral:latest"}]})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/embed":
            if body["model"] == "absent": return self._send(404, {"error": "not found"})
            vecs = [[1.0, 0.0] if "chat" in t else [0.0, 1.0] for t in body["input"]]
            return self._send(200, {"embeddings": vecs})
        if body["model"] == "absent": return self._send(404, {"error": "not found"})
        if body["stream"]:
            self.send_response(200); self.end_headers()
            for w in ["Bon", "jour", " !"]:
                self.wfile.write((json.dumps({"message": {"content": w}, "done": False}) + "\n").encode())
            self.wfile.write((json.dumps({"message": {"content": ""}, "done": True,
                "prompt_eval_count": 10, "eval_count": 3, "total_duration": 1_500_000_000}) + "\n").encode())
        else:
            self._send(200, {"message": {"content": "Bonjour !"}})
srv = HTTPServer(("127.0.0.1", 18434), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
config.OLLAMA_HOST = "http://127.0.0.1:18434"
config.DB_PATH = tempfile.mktemp(suffix=".db")

import llm
assert llm.list_models() == ["llama3.2:latest", "mistral:latest"]
assert llm.chat([{"role":"user","content":"hi"}], "llama3.2") == "Bonjour !"
st = {}; out = "".join(llm.chat_stream([{"role":"user","content":"hi"}], "llama3.2", 0.7, st))
assert out == "Bonjour !" and st == {"prompt_tokens":10,"completion_tokens":3,"duration_s":1.5}, st
for fn in (lambda: llm.chat([], "absent"), lambda: "".join(llm.chat_stream([], "absent")), lambda: llm.embed(["x"], "absent")):
    try: fn(); assert False
    except llm.OllamaError as e: assert "ollama pull absent" in str(e)
config.OLLAMA_HOST = "http://127.0.0.1:1"
try: llm.list_models(); assert False
except llm.OllamaConnectionError: pass
config.OLLAMA_HOST = "http://127.0.0.1:18434"
print("llm OK")

# ---- DB ----
from utils import database as db
db.init_db()
cid = db.create_conversation("Ma question", "llama3.2")
db.add_message(cid, "user", "q"); db.add_message(cid, "assistant", "r")
db.add_usage(cid, "llama3.2", 10, 3, 1.5)
assert db.load_messages(cid) == [{"role":"user","content":"q"},{"role":"assistant","content":"r"}]
s = db.get_stats(); assert s["conversations"]==1 and s["questions"]==1 and s["tokens_per_s"]==2.0, s
db.delete_conversation(cid)
assert db.list_conversations() == [] and db.get_stats()["completion_tokens"] == 0
print("db OK")

# ---- PDF export + lecture PDF ----
from utils import export, rag
h = [{"role":"user","content":"Écris des accents é à ç, un emoji 😀 et "+"x"*300},
     {"role":"assistant","content":"Réponse\nmulti-ligne — avec “guillemets”"}]
pdf = export.export_pdf(h, "llama3.2"); assert pdf[:5] == b"%PDF-"
open(os.path.join(tempfile.gettempdir(), "export.pdf"),"wb").write(pdf)
from pypdf import PdfReader
assert "accents" in rag.extract_text(os.path.join(tempfile.gettempdir(), "export.pdf"))
print("pdf OK")

# ---- RAG ----
chunks = rag.chunk_text("a"*2000); assert len(chunks) >= 3 and all(len(c) <= 800 for c in chunks)
cs = ["le chat dort", "la voiture roule"]
idx = rag.build_index(cs)
res = rag.retrieve("parle du chat", cs, idx, k=1); assert res[0][0] == "le chat dort"
print("rag OK")

# ---- App Streamlit (AppTest) ----
from streamlit.testing.v1 import AppTest
at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=30).run()
assert not at.exception, at.exception
at.chat_input[0].set_value("Salut").run()
assert not at.exception, at.exception
msgs = [m.markdown[0].value for m in at.chat_message]
assert msgs == ["Salut", "Bonjour !"], msgs
assert db.get_stats()["questions"] == 1 and len(at.session_state["history"]) == 2
# nouvelle conversation
[b for b in at.sidebar.button if "Nouvelle" in b.label][0].click().run()
assert at.session_state["history"] == [] and at.session_state["conv_id"] is None
# recharge d'une conversation sauvegardée
at.sidebar.selectbox[1].select(db.list_conversations()[0]["id"]).run()
assert len(at.session_state["history"]) == 2, at.session_state["history"]
# erreur Ollama : message d'erreur, rien de sauvegardé
config.OLLAMA_HOST = "http://127.0.0.1:1"
at2 = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=30).run()
at2.chat_input[0].set_value("test").run()
assert any("Impossible" in e.value for e in at2.error) and at2.session_state["history"] == []
print("app OK")
