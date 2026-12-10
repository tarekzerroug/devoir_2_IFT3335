"""Point d'entrée — FOURNI, à ne pas modifier.

    python src/main.py S1        # votre modèle sur le scénario S1
    python src/main.py S2
    python src/main.py S3

Le modèle exécuté est celui que vous avez inscrit dans choix.py.
Résultats et figures sont écrits dans le dossier sortie/.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import visualisation as vis
from donnees import SCENARIOS, charger_scenario
from evaluation import exactitude, exactitude_par_classe
from modeles import MODELES, entrainer, hyperparametres

SORTIE = Path(__file__).resolve().parent.parent / "sortie"


def lire_choix():
    from choix import CHOIX
    if sorted(CHOIX) != SCENARIOS:
        sys.exit(f"choix.py : les clés de CHOIX doivent être {SCENARIOS}.")
    manquants = [s for s in SCENARIOS if CHOIX[s] is None]
    if manquants:
        sys.exit(f"choix.py : aucun modèle inscrit pour {', '.join(manquants)}.")
    invalides = [v for v in CHOIX.values() if v not in MODELES]
    if invalides:
        sys.exit(f"choix.py : modèle inconnu {invalides[0]!r}. Choix possibles : {MODELES}")
    if sorted(CHOIX.values()) != sorted(MODELES):
        sys.exit("choix.py : chaque modèle doit être utilisé exactement une fois.")
    return CHOIX


def executer(sc, modele):
    h = hyperparametres(modele, sc.nom)
    print(f"\n{sc.nom} — {sc.titre}")
    print(f"  modèle : {modele}    hyperparamètres : {h}")
    print(f"  entraînement {sc.X_train.shape}, validation {sc.X_val.shape}, test {sc.X_test.shape}")
    predire, infos = entrainer(modele, sc)

    resultats = {"scenario": sc.nom, "modele": modele, "hyperparametres": h}
    print()
    for partie, nom in (("train", "entraînement"), ("val", "validation"), ("test", "test")):
        y = getattr(sc, f"y_{partie}")
        y_pred = predire(getattr(sc, f"X_{partie}"))
        resultats[f"exactitude_{partie}"] = round(exactitude(y, y_pred), 4)
        print(f"  exactitude en {nom:13s} {resultats[f'exactitude_{partie}']:.4f}")

    par_classe = exactitude_par_classe(sc.y_test, predire(sc.X_test), sc.n_classes)
    resultats["exactitude_par_classe_test"] = [round(float(v), 4) for v in par_classe]
    print("\n  exactitude par classe, en test (part des exemples de la classe qui sont bien classés)")
    for nom, valeur, effectif in zip(sc.noms_classes, par_classe, np.bincount(sc.y_test, minlength=sc.n_classes)):
        print(f"    {nom:<12s} {valeur:.4f}   ({effectif} exemples)")

    print("\n  Ce que le modèle a appris")
    if modele == "decision_tree":
        noeuds, feuilles, profondeur = vis.taille_arbre(infos["arbre"])
        resultats["arbre"] = {"noeuds": noeuds, "feuilles": feuilles, "profondeur": profondeur}
        print(f"  arbre : {noeuds} nœuds, {feuilles} feuilles, profondeur {profondeur}\n")
        print(vis.afficher_arbre(infos["arbre"], sc.noms_attributs, sc.noms_classes,
                                 binaire=sc.type_attributs == "binaires"))
    elif modele == "naive_bayes" and infos["variante"] == "multinomiale":
        print(vis.attributs_discriminants(infos["log_likelihood"], sc.noms_attributs, sc.noms_classes))
    elif modele == "naive_bayes":
        print(vis.resume_gaussien(infos["mean"], infos["var"], sc.noms_attributs, sc.noms_classes))
    else:
        historique = infos["historique"]
        resultats["perte_finale"] = {"train": round(historique["train_loss"][-1], 4),
                                     "val": round(historique["val_loss"][-1], 4)}
        print(f"  perte finale : entraînement {historique['train_loss'][-1]:.4f}, "
              f"validation {historique['val_loss'][-1]:.4f}")
        chemin = SORTIE / f"courbes_{sc.nom}.png"
        vis.courbes_apprentissage(historique, chemin, f"{sc.nom} — MLP")
        print(f"  figure : {chemin.relative_to(SORTIE.parent)}")

    if sc.nom == "S3":
        chemin = SORTIE / "frontiere_S3.png"
        vis.frontiere_decision(predire, sc, chemin, f"S3 — {modele}")
        print(f"  figure : {chemin.relative_to(SORTIE.parent)}")

    chemin = SORTIE / f"resultats_{sc.nom}.json"
    chemin.write_text(json.dumps(resultats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  résultats enregistrés : {chemin.relative_to(SORTIE.parent)}")


def main():
    p = argparse.ArgumentParser(description="Exécute votre modèle sur un scénario.")
    p.add_argument("scenario", choices=SCENARIOS)
    args = p.parse_args()

    for flux in (sys.stdout, sys.stderr):
        if hasattr(flux, "reconfigure"):
            flux.reconfigure(encoding="utf-8")
    np.set_printoptions(precision=3, suppress=True)

    modele = lire_choix()[args.scenario]
    sc = charger_scenario(args.scenario)
    SORTIE.mkdir(exist_ok=True)
    try:
        executer(sc, modele)
    except NotImplementedError as e:
        sys.exit(f"\nFonction pas encore écrite : {e}() — voir src/{modele}.py")


if __name__ == "__main__":
    main()
