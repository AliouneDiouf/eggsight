"""Web interface: chat with the agent, check the doubtful images and correct the counts.

    uv run streamlit run app.py
"""

from uuid import uuid4

import streamlit as st
from langgraph.types import Command

import history
from graph import available_batches, graph

st.set_page_config(page_title="Viabilité des œufs", page_icon="🐟", layout="wide")
st.title("🐟 Viabilité des œufs de zebrafish")

state = st.session_state
state.setdefault("messages", [])
state.setdefault("pending", None)  # graph paused for review: {"config": ..., "payload": ...}


def handle(result: dict, config: dict) -> None:
    """Store the graph's output: a pause for review, or the final report / answer."""
    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        state.pending = {"config": config, "payload": payload}
        n = len(payload["flagged"])
        state.messages.append({
            "role": "assistant",
            "content": f"Analyse du lot **{payload['batch']}** : {n} image(s) à vérifier ci-dessous "
            "avant de calculer les statistiques.",
        })
    else:
        state.pending = None
        state.messages.append({
            "role": "assistant",
            "content": result.get("report") or result.get("answer") or "(pas de réponse)",
        })


def ask(request: str) -> None:
    state.messages.append({"role": "user", "content": request})
    config = {"configurable": {"thread_id": str(uuid4())}}  # one thread per request
    try:
        with st.spinner("Analyse en cours…"):
            handle(graph.invoke({"request": request}, config), config)
    except Exception as exc:
        state.messages.append({"role": "assistant", "content": f"❌ Erreur : {exc}"})


def review_form(pending: dict) -> None:
    """One row per doubtful image: the annotated image and the counts to confirm or correct."""
    payload = pending["payload"]
    st.subheader(f"🔎 Vérification — lot {payload['batch']}")
    st.caption("Les boîtes montrent toutes les détections avec leur confiance. "
               "Corrigez les comptes si besoin, puis validez.")
    with st.form("review"):
        counts = {}
        for item in payload["flagged"]:
            image, text = st.columns([3, 1])
            image.image(item["annotated"], caption=item["image"], width="stretch")
            if item["uncertain"]:
                text.warning(f"{item['uncertain']} détection(s) incertaine(s)")
            else:
                text.warning("Aucun œuf détecté")
            alive = text.number_input("Vivants", min_value=0, value=item["alive"], key=f"a-{item['image']}")
            dead = text.number_input("Morts", min_value=0, value=item["dead"], key=f"d-{item['image']}")
            counts[item["image"]] = (item, int(alive), int(dead))
            st.divider()
        note = st.text_area("Note pour le rapport (facultatif)")
        submitted = st.form_submit_button("Valider et calculer les statistiques", type="primary")

    if submitted:
        corrections = {
            name: {"alive": alive, "dead": dead}
            for name, (item, alive, dead) in counts.items()
            if (alive, dead) != (item["alive"], item["dead"])
        }
        config = pending["config"]
        with st.spinner("Calcul des statistiques et rédaction du rapport…"):
            handle(graph.invoke(Command(resume={"corrections": corrections, "note": note}), config), config)
        st.rerun()


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.header("Lots disponibles")
    batches = available_batches()
    if not batches:
        st.info("Aucun dossier dans data/. Ajoutez un dossier par ponte, par exemple data/2026-11-28/.")
    for batch in batches:
        if st.button(f"Analyser {batch}", key=f"run-{batch}", disabled=state.pending is not None,
                     width="stretch"):
            ask(f"Analyse le lot {batch}")
            st.rerun()

    st.header("Historique")
    rows = history.list_latest()
    if rows:
        st.dataframe(
            [{"Lot": r["batch"], "Viabilité %": r["viability"], "Vivants": r["alive"], "Morts": r["dead"]}
             for r in rows],
            hide_index=True, width="stretch",
        )
    else:
        st.caption("Aucun lot analysé pour l'instant.")

    if st.button("Effacer la conversation", width="stretch"):
        state.messages, state.pending = [], None
        st.rerun()

# ---------------------------------------------------------------- chat

for message in state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if state.pending:
    review_form(state.pending)

placeholder = "Validez d'abord la vérification ci-dessus" if state.pending else \
    "Ex. : Analyse la ponte du 28 novembre · Quelle ponte a eu la pire viabilité ?"
if request := st.chat_input(placeholder, disabled=state.pending is not None):
    ask(request)
    st.rerun()
