"""Surveille des kernels Kaggle jusqu'à un état terminal.

Le watcher shell précédent testait "le statut ne contient pas RUNNING", ce qui déclenche un faux
"terminé" dès que l'appel API échoue transitoirement (erreurs de fork observées sous Git Bash).
On exige donc ici un état terminal EXPLICITE (COMPLETE / ERROR / CANCEL*), et toute réponse
inattendue est traitée comme "encore en cours".

BUG CORRIGE (observe en session) : la premiere version cherchait le sous-texte "ERROR" dans
stdout+stderr concatenes. Une erreur reseau TRANSITOIRE sur l'appel `kaggle kernels status`
(ex. `requests.exceptions.ConnectionError`, `SSLError`) contient elle-meme la sous-chaine
"Error" -> faux "[TERMINE] ... -> ERROR" alors que le kernel etait toujours RUNNING (confirme
en interrogeant `kaggle kernels status` juste apres : le vrai statut etait RUNNING). On exige
maintenant le format EXACT `KernelWorkerStatus.<ETAT>` imprime par la commande, et on ignore
tout appel qui n'a pas reussi proprement (returncode != 0).
"""
import os
import re
import subprocess
import sys
import time

TERMINAL = ("COMPLETE", "ERROR", "CANCELACKNOWLEDGED", "CANCELLED", "CANCELREQUESTED")
QWEN_TOKEN = os.environ.get("ARTHUR_KAGGLE_TOKEN", "")
STATUS_RE = re.compile(r"KernelWorkerStatus\.([A-Za-z]+)")


def status(slug, token=None):
    env = dict(os.environ)
    if token:
        env["KAGGLE_API_TOKEN"] = token
    else:
        env.pop("KAGGLE_API_TOKEN", None)
    try:
        r = subprocess.run(["kaggle", "kernels", "status", slug], capture_output=True,
                            text=True, env=env, timeout=120)
    except Exception as e:
        return None, f"appel echoue: {e}"
    if r.returncode != 0:
        # appel API rate (reseau, throttling, etc.) -- ne JAMAIS interpreter comme terminal
        return None, f"appel en erreur (code {r.returncode}): {(r.stderr or '').strip()[:200]}"
    out = (r.stdout or "") + (r.stderr or "")
    m = STATUS_RE.search(out)
    if not m:
        return None, out.strip()
    state = m.group(1).upper()
    return (state if state in TERMINAL else None), out.strip()


def main():
    targets = []
    for arg in sys.argv[1:]:
        slug, _, who = arg.partition("@")
        targets.append((slug, QWEN_TOKEN if who == "arthur" else None))

    pending = dict(targets)
    while pending:
        for slug, token in list(pending.items()):
            state, raw = status(slug, token)
            if state:
                print(f"[TERMINE] {slug} -> {state}", flush=True)
                pending.pop(slug)
        if pending:
            time.sleep(180)
    print("tous les kernels surveilles sont termines", flush=True)


if __name__ == "__main__":
    main()
