"""Mesures de performance — FOURNI, à ne pas modifier."""

import numpy as np


def exactitude(y_vrai, y_pred):
    """Proportion de prédictions correctes."""
    return float(np.mean(np.asarray(y_vrai) == np.asarray(y_pred)))


def exactitude_par_classe(y_vrai, y_pred, n_classes):
    """Pour chaque classe, proportion de SES exemples qui sont bien classés.

    Résultat [0.99, 0.82] : 99 % des exemples de la classe 0 sont reconnus,
    mais seulement 82 % de ceux de la classe 1. Vaut 0 pour une classe absente.
    """
    y_vrai, y_pred = np.asarray(y_vrai), np.asarray(y_pred)
    resultat = np.zeros(n_classes)
    for c in range(n_classes):
        de_la_classe = y_vrai == c
        if de_la_classe.any():
            resultat[c] = np.mean(y_pred[de_la_classe] == c)
    return resultat


def matrice_confusion(y_vrai, y_pred, n_classes):
    """M[i, j] = nombre d'exemples de vraie classe i prédits dans la classe j."""
    M = np.zeros((n_classes, n_classes), dtype=int)
    for v, p in zip(y_vrai, y_pred):
        M[int(v), int(p)] += 1
    return M


def f1_par_classe(y_vrai, y_pred, n_classes):
    """Score F1 de chaque classe (0 si la classe n'est jamais prédite ni présente)."""
    M = matrice_confusion(y_vrai, y_pred, n_classes)
    vrais_positifs = np.diag(M).astype(float)
    predits = M.sum(axis=0)
    reels = M.sum(axis=1)
    denominateur = predits + reels
    return np.where(denominateur > 0, 2 * vrais_positifs / np.maximum(denominateur, 1), 0.0)


def f1_macro(y_vrai, y_pred, n_classes):
    """Moyenne non pondérée des F1 par classe : chaque classe compte autant,
    même si elle est rare."""
    return float(f1_par_classe(y_vrai, y_pred, n_classes).mean())
