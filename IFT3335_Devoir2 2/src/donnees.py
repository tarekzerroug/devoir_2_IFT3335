"""Chargement et préparation des trois scénarios — FOURNI, à ne pas modifier.

    from donnees import charger_scenario
    sc = charger_scenario("S1")
    sc.X_train, sc.y_train      # entraînement
    sc.X_val,   sc.y_val        # validation (choix des hyperparamètres)
    sc.X_test,  sc.y_test       # test (résultats finaux seulement)
    sc.noms_attributs           # une étiquette par colonne de X
    sc.noms_classes             # noms_classes[k] est le nom de la classe k

Les étiquettes y sont toujours des entiers 0, 1, ..., n_classes - 1.
Le découpage est fait avec une graine fixe : il est identique à chaque appel.
"""

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
GRAINE = 3335

# Scénario 1 : volontairement peu d'exemples étiquetés.
S1_N_TRAIN = 300
S1_N_VAL = 500
S1_TAILLE_VOCABULAIRE = 800


@dataclass
class Scenario:
    nom: str
    titre: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    noms_attributs: list
    noms_classes: list
    type_attributs: str          # "comptes", "binaires" ou "continus"

    @property
    def n_classes(self):
        return len(self.noms_classes)


def _lire_csv(nom_fichier):
    with open(DATA / nom_fichier, encoding="utf-8", newline="") as f:
        lignes = list(csv.reader(f))
    return lignes[0], lignes[1:]


def _decouper(n, n_train, n_val, rng):
    ordre = rng.permutation(n)
    return ordre[:n_train], ordre[n_train:n_train + n_val], ordre[n_train + n_val:]


def decouper_en_mots(message):
    """Minuscules, puis suites de lettres, chiffres ou apostrophes."""
    return re.findall(r"[a-z0-9']+", message.lower())


def _charger_s1():
    _, lignes = _lire_csv("s1_sms.csv")
    noms_classes = ["ham", "spam"]
    y = np.array([noms_classes.index(l[0]) for l in lignes])
    messages = [decouper_en_mots(l[1]) for l in lignes]
    rng = np.random.default_rng(GRAINE)
    i_train, i_val, i_test = _decouper(len(lignes), S1_N_TRAIN, S1_N_VAL, rng)

    # Le vocabulaire est construit sur l'entraînement SEULEMENT.
    frequences = {}
    for i in i_train:
        for mot in messages[i]:
            frequences[mot] = frequences.get(mot, 0) + 1
    vocabulaire = sorted(frequences, key=lambda m: (-frequences[m], m))[:S1_TAILLE_VOCABULAIRE]
    position = {mot: j for j, mot in enumerate(vocabulaire)}

    X = np.zeros((len(lignes), len(vocabulaire)), dtype=int)
    for i, mots in enumerate(messages):
        for mot in mots:
            j = position.get(mot)
            if j is not None:
                X[i, j] += 1
    return Scenario("S1", "Filtre de pourriels SMS",
                    X[i_train], y[i_train], X[i_val], y[i_val], X[i_test], y[i_test],
                    vocabulaire, noms_classes, "comptes")


def _charger_s2():
    entete, lignes = _lire_csv("s2_nursery.csv")
    noms_classes = ["not_recom", "priority", "spec_prior", "very_recom"]
    y = np.array([noms_classes.index(l[-1]) for l in lignes])
    colonnes, noms = [], []
    for j, attribut in enumerate(entete[:-1]):
        valeurs = []
        for l in lignes:                      # ordre d'apparition dans le fichier
            if l[j] not in valeurs:
                valeurs.append(l[j])
        for v in valeurs:
            colonnes.append([1 if l[j] == v else 0 for l in lignes])
            noms.append(f"{attribut}={v}")
    X = np.array(colonnes, dtype=int).T
    rng = np.random.default_rng(GRAINE)
    n = len(lignes)
    i_train, i_val, i_test = _decouper(n, int(0.6 * n), int(0.2 * n), rng)
    return Scenario("S2", "Demandes d'admission en garderie",
                    X[i_train], y[i_train], X[i_val], y[i_val], X[i_test], y[i_test],
                    noms, noms_classes, "binaires")


def _charger_s3():
    entete, lignes = _lire_csv("s3_capteurs.csv")
    noms_classes = ["conforme", "defaut_A", "defaut_B"]
    y = np.array([noms_classes.index(l[-1]) for l in lignes])
    X = np.array([[float(v) for v in l[:-1]] for l in lignes])
    rng = np.random.default_rng(GRAINE)
    n = len(lignes)
    i_train, i_val, i_test = _decouper(n, int(0.6 * n), int(0.2 * n), rng)
    return Scenario("S3", "Contrôle de qualité par capteurs",
                    X[i_train], y[i_train], X[i_val], y[i_val], X[i_test], y[i_test],
                    entete[:-1], noms_classes, "continus")


_CHARGEURS = {"S1": _charger_s1, "S2": _charger_s2, "S3": _charger_s3}
SCENARIOS = list(_CHARGEURS)


def charger_scenario(nom):
    """Renvoie le Scenario "S1", "S2" ou "S3"."""
    if nom not in _CHARGEURS:
        raise ValueError(f"Scénario inconnu : {nom!r}. Choix possibles : {SCENARIOS}")
    return _CHARGEURS[nom]()


def normaliser(X_train, *autres):
    """Centre et réduit chaque colonne avec la moyenne et l'écart-type de
    X_train (et d'eux seuls), puis applique la même transformation aux autres.
    """
    moyenne = X_train.mean(axis=0)
    ecart = X_train.std(axis=0)
    ecart[ecart == 0] = 1.0
    return tuple((np.asarray(X, dtype=float) - moyenne) / ecart for X in (X_train, *autres))
