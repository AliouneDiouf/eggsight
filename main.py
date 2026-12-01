"""Terminal chat with the egg viability agent.

    uv run main.py
    > Analyse la ponte du 28 novembre
    > Quel lot a eu la pire viabilité en novembre ?
"""

import os
import re
from uuid import uuid4

from langgraph.types import Command

from graph import graph

CORRECTION = re.compile(r"^(\S+)\s+vivants\s*=\s*(\d+)\s+morts\s*=\s*(\d+)$", re.IGNORECASE)


def ask_operator(payload: dict) -> dict:
    """Show the doubtful images and collect the operator's corrections."""
    flagged = payload["flagged"]
    print(f"\n🔎 {len(flagged)} image(s) à vérifier dans le lot {payload['batch']} :")
    for i in flagged:
        reason = f"{i['uncertain']} détection(s) incertaine(s)" if i["uncertain"] else "aucun œuf détecté"
        print(f"  - {i['image']} : {i['alive']} vivants, {i['dead']} morts, {reason}")
        print(f"    image annotée : {i['annotated']}")

    if hasattr(os, "startfile") and input("Ouvrir les images annotées ? (o/n) ").strip().lower() == "o":
        for i in flagged:
            os.startfile(i["annotated"])  # Windows only

    print("\nEntrée pour valider les comptes. Sinon, une ligne par image à corriger :")
    print("  <image> vivants=<n> morts=<n>      (ligne vide pour terminer)")
    names = {i["image"] for i in flagged}
    corrections = {}
    while line := input("  correction> ").strip():
        match = CORRECTION.match(line)
        if not match or match.group(1) not in names:
            print("  Format : img_03.png vivants=12 morts=3 (image de la liste ci-dessus)")
            continue
        corrections[match.group(1)] = {"alive": int(match.group(2)), "dead": int(match.group(3))}
    note = input("Note pour le rapport (facultatif) : ").strip()
    return {"corrections": corrections, "note": note}


def run(request: str) -> str:
    # One thread per request: the checkpointer keeps its state during the review pause
    config = {"configurable": {"thread_id": str(uuid4())}}
    result = graph.invoke({"request": request}, config)
    while "__interrupt__" in result:
        decision = ask_operator(result["__interrupt__"][0].value)
        result = graph.invoke(Command(resume=decision), config)
    return result.get("report") or result.get("answer") or "(pas de réponse)"


if __name__ == "__main__":
    print("Agent de viabilité des œufs de zebrafish. Tapez 'quit' pour sortir.")
    while (request := input("\n> ").strip()).lower() not in {"quit", "exit", "q"}:
        if request:
            try:
                print("\n" + run(request))
            except Exception as exc:  # keep the session alive
                print(f"Erreur : {exc}")
