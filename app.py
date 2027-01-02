"""Démonstration locale. Lancer avec python app.py."""
import os
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import gradio as gr
from src.anonymizer import NAMES, anonymize, available

EXAMPLE = ("Bonjour, je suis Sara Amrani de Rabat.\n"
           "Merci de confirmer le rendez-vous à sara.amrani@example.org.")
CSS = """
.gradio-container {max-width:1120px!important; margin:auto!important}
#hero {background:#11384a; border-radius:18px; padding:26px 30px; margin:10px 0}
#hero h1 {font-size:34px; color:#fff; margin:6px 0; letter-spacing:-1px}
#hero p {color:#d7f3ef; margin:0; font-size:15px}
#hero small {color:#7ce3c9; font-weight:700; letter-spacing:2px}
#masked textarea {font-weight:500; line-height:1.65}
#status {padding:6px 0}
"""


def analyze(text, key):
    if not text or not text.strip():
        return "", [], "Saisissez un texte ou chargez l’exemple fictif.", []
    if len(text) > 50000:
        raise gr.Error("Limite de 50 000 caractères. Divisez le texte en plusieurs passages.")
    if key not in available():
        raise gr.Error("Modèle indisponible. Relancez après installation des poids.")
    output, spans = anonymize(text, key)
    details = [[text[a:b], label, a, b] for a, b, label in spans]
    counts = {c: sum(label == c for _, _, label in spans) for c in sorted({s[2] for s in spans})}
    status = f"**{len(spans)} détection(s)**  " + " · ".join(f"{c} × {n}" for c, n in counts.items())
    return output, details, status, []


def compare(text):
    if not text or not text.strip() or len(text) > 50000:
        raise gr.Error("Saisissez un texte de 1 à 50 000 caractères.")
    rows = []
    for key in available():
        output, spans = anonymize(text, key)
        rows.append([NAMES[key], len(spans), output])
    return rows


def build():
    keys = available()
    with gr.Blocks(title="AnonymAI · Masquage de texte", analytics_enabled=False) as ui:
        gr.HTML("""<div id="hero"><small>GI3 &nbsp; / &nbsp; TRAITEMENT DU LANGAGE</small>
        <h1>AnonymAI</h1><p>Repérez et masquez les données personnelles d’un texte en français.</p></div>""")
        if len(keys) < 3:
            gr.Markdown("**Modèles à installer** — " + ", ".join(NAMES[k] for k in NAMES if k not in keys)
                        + ". Consultez le guide d’installation pour activer ces modèles.")
        selector = gr.Radio([(NAMES[k], k) for k in keys], value=keys[-1], label="Méthode")
        with gr.Row():
            with gr.Column():
                source = gr.Textbox(label="Texte original", lines=8, max_lines=14,
                                    placeholder="Saisissez un exemple fictif…")
                with gr.Row():
                    sample = gr.Button("Charger l’exemple")
                    clear = gr.Button("Effacer")
            with gr.Column():
                output = gr.Textbox(label="Texte masqué", lines=8, max_lines=14, interactive=False,
                                    buttons=["copy"], elem_id="masked")
                submit = gr.Button("Masquer les données", variant="primary")
        gr.Markdown("Le masquage peut laisser des informations identifiantes. Relisez le texte avant tout partage.")
        status = gr.Markdown(elem_id="status")
        with gr.Accordion("Entités détectées · contient les valeurs originales", open=False):
            table = gr.Dataframe(headers=["Valeur", "Classe", "Début", "Fin exclue"],
                                 datatype=["str", "str", "number", "number"], interactive=False, wrap=True)
        with gr.Accordion("Comparaison des méthodes", open=False, visible=len(keys)>1):
            compare_btn = gr.Button("Comparer sur ce texte")
            comparison = gr.Dataframe(headers=["Méthode", "Détections", "Texte masqué"],
                                       datatype=["str", "number", "str"], interactive=False, wrap=True)
        outputs = [output, table, status, comparison]
        submit.click(analyze, [source, selector], outputs)
        compare_btn.click(compare, source, comparison)
        for component in (source, selector):
            component.input(lambda: ("", [], "", []), outputs=outputs, queue=False)
        sample.click(lambda: (EXAMPLE, "", [], "", []), outputs=[source, *outputs])
        clear.click(lambda: ("", "", [], "", []), outputs=[source, *outputs])
    return ui


if __name__ == "__main__":
    # 127.0.0.1 en local ; 0.0.0.0 dans Docker, sur Render (PORT/RENDER) ou HF Spaces
    is_cloud = bool(os.getenv("SPACE_ID") or os.getenv("RENDER") or os.getenv("PORT"))
    server_name = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0" if is_cloud else "127.0.0.1")
    server_port = int(os.getenv("GRADIO_SERVER_PORT") or os.getenv("PORT") or "7860")
    build().launch(server_name=server_name, server_port=server_port, share=False, footer_links=[],
                   theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"), css=CSS)
