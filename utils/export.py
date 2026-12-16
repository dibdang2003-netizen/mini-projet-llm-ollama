"""Exportation d'une conversation au format PDF (fpdf2)."""
import re
from datetime import datetime
from typing import Dict, List

from fpdf import FPDF


def _clean(text: str) -> str:
    """Les polices PDF de base ne gèrent que le latin-1 : on remplace le reste.
    On coupe aussi les mots très longs pour éviter les débordements."""
    text = text.replace("’", "'").replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")
    text = text.encode("latin-1", "replace").decode("latin-1")
    return re.sub(r"(\S{60})(?=\S)", r"\1 ", text)


def export_pdf(history: List[Dict[str, str]], model: str) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Conversation avec l'assistant LLM", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, _clean(f"Modele : {model} - exporte le {datetime.now():%d/%m/%Y %H:%M}"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    for m in history:
        user = m["role"] == "user"
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(30, 80, 160) if user else pdf.set_text_color(20, 120, 60)
        pdf.cell(0, 7, "Utilisateur" if user else "Assistant", new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(0, 0, 0)
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, _clean(m["content"]), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

    return bytes(pdf.output())
