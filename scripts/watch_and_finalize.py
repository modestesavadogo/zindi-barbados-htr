"""Surveille un kernel Kaggle (jeton dans la variable d'environnement KAGGLE_API_TOKEN, jamais ecrit dans un fichier) ; a la fin :
telecharge les sorties puis lance scripts/finalize_multicentury2.py. Journal : scratchpad_watcher.log (lignes 'STATUT', 'FIN', 'ERREUR')."""
import datetime
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNEL = "arthurawi/barbados-multicentury-ft2"
OUT = ROOT / "notebooks/kaggle_output_multicentury_ft2"
LOG = ROOT / "scratchpad_watcher.log"
POLL_S = 600
MAX_H = 14


def log(m):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {m}\n")


def main():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi(); api.authenticate()
    log(f"DEBUT surveillance de {KERNEL} (toutes les {POLL_S}s, max {MAX_H} h)")
    t0, last = time.time(), None
    while (time.time() - t0) / 3600 < MAX_H:
        try:
            st = str(api.kernels_status(KERNEL))
        except Exception as e:                       # erreur reseau transitoire : on continue
            log(f"STATUT indisponible ({str(e)[:80]})"); time.sleep(POLL_S); continue
        s = "COMPLETE" if "COMPLETE" in st else "ERROR" if "ERROR" in st else "CANCEL" if "CANCEL" in st else "RUNNING"
        if s != last:
            log(f"STATUT {s} : {st[:120]}"); last = s
        if s == "RUNNING":
            time.sleep(POLL_S); continue
        if s != "COMPLETE":
            log(f"ERREUR le kernel s'est termine en {s} : intervention necessaire"); return 1
        OUT.mkdir(parents=True, exist_ok=True)
        try:
            api.kernels_output(KERNEL, path=str(OUT))
        except Exception as e:                       # l'erreur 'charmap' d'ecriture du journal est cosmetique
            log(f"telechargement : {str(e)[:100]}")
        need = [OUT / "mc2_val_preds.csv", OUT / "mc2_test_preds.csv"]
        if not all(p.exists() for p in need):
            log("ERREUR sorties manquantes apres telechargement : " + ", ".join(p.name for p in need if not p.exists())); return 1
        log("FIN telechargement OK ; lancement de finalize_multicentury2.py")
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        r = subprocess.run([sys.executable, str(ROOT / "scripts/finalize_multicentury2.py")], cwd=str(ROOT), env=env,
                           capture_output=True, text=True)
        for line in (r.stdout + r.stderr).splitlines()[-25:]:
            log("FINALISATION " + line)
        log(f"FIN finalisation code {r.returncode}"); return r.returncode
    log("ERREUR delai depasse (14 h)"); return 1


if __name__ == "__main__":
    sys.exit(main())
