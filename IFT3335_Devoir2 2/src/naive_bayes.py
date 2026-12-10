"""Naive Bayes — À COMPLÉTER.

Le classifieur choisit la classe c qui maximise  log P(c) + somme_j log P(x_j | c).
Tout se calcule en logarithmes.

Vous n'implémentez QUE la variante du scénario où vous utilisez Naive Bayes :

    S1 ou S2 (comptes, colonnes 0/1)  ->  variante MULTINOMIALE
    S3 (attributs continus)           ->  variante GAUSSIENNE

predict et predict_proba sont communes aux deux et toujours à faire.

Notation : n exemples, d attributs, n_c exemples de la classe c.
Seul NumPy est permis. Ne changez ni les noms ni les paramètres des fonctions.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Variante multinomiale  (si Naive Bayes est votre choix pour S1 ou S2)
# SINON NE MODIFIEZ PAS fit_multinomial et joint_log_likelihood_multinomial
# ---------------------------------------------------------------------------

def fit_multinomial(X, y, n_classes, alpha=1.0):
    """Paramètres du modèle multinomial, avec lissage de Laplace alpha.

    X : comptes (n, d).  y : classes (n,), entiers de 0 à n_classes - 1.

    Renvoie (log_prior, log_likelihood), de formes (n_classes,) et (n_classes, d) :

      log_prior[c]         = log( n_c / n )
      log_likelihood[c, j] = log( (N_cj + alpha) / (N_c + alpha * d) )

    N_cj : somme de la colonne j sur les exemples de la classe c.
    N_c  : somme de toutes les colonnes sur ces mêmes exemples.
    """
    n, n_features = X.shape
    class_counts = np.bincount(y, minlength=n_classes)
    with np.errstate(divide="ignore"):
        log_prior = np.log(class_counts / n)

    log_likelihood = np.empty((n_classes, n_features), dtype=float)
    for c in range(n_classes):
        feature_counts = np.sum(X[y == c], axis=0)
        total = np.sum(feature_counts)
        log_likelihood[c] = np.log(
            (feature_counts + alpha) / (total + alpha * n_features)
        )
    return log_prior, log_likelihood


def joint_log_likelihood_multinomial(X, log_prior, log_likelihood):
    """Score de chaque classe pour chaque exemple, de forme (n, n_classes).

      jll[i, c] = log_prior[c] + somme_j X[i, j] * log_likelihood[c, j]
    """
    return X @ log_likelihood.T + log_prior


# ---------------------------------------------------------------------------
# Variante gaussienne  (si Naive Bayes est votre choix pour S3)
# SINON NE MODIFIEZ PAS fit_gaussian et joint_log_likelihood_gaussian
# ---------------------------------------------------------------------------

def fit_gaussian(X, y, n_classes, var_smoothing=1e-9):
    """Une gaussienne par classe et par attribut.

    X : réels (n, d).  y : classes (n,), entiers de 0 à n_classes - 1.

    Renvoie (log_prior, mean, var), de formes (n_classes,), (n_classes, d)
    et (n_classes, d) :

      log_prior[c] = log( n_c / n )
      mean[c, j]   = moyenne de l'attribut j dans la classe c
      var[c, j]    = variance de l'attribut j dans la classe c (division
                     par n_c)  +  epsilon

      epsilon = var_smoothing * (plus grande variance d'une colonne de X)
    """
    n, n_features = X.shape
    class_counts = np.bincount(y, minlength=n_classes)
    with np.errstate(divide="ignore"):
        log_prior = np.log(class_counts / n)

    mean = np.empty((n_classes, n_features), dtype=float)
    var = np.empty((n_classes, n_features), dtype=float)
    epsilon = var_smoothing * np.max(np.var(X, axis=0))
    for c in range(n_classes):
        X_c = X[y == c]
        mean[c] = np.mean(X_c, axis=0)
        var[c] = np.var(X_c, axis=0) + epsilon
    return log_prior, mean, var


def joint_log_likelihood_gaussian(X, log_prior, mean, var):
    """Score de chaque classe pour chaque exemple, de forme (n, n_classes).

      jll[i, c] = log_prior[c] + somme_j log N( X[i, j] ; mean[c, j], var[c, j] )

      log N(x ; m, v) = -0.5 * ( log(2 * pi * v) + (x - m)**2 / v )
    """
    differences = X[:, None, :] - mean[None, :, :]
    log_density = -0.5 * (
        np.log(2.0 * np.pi * var)[None, :, :]
        + differences ** 2 / var[None, :, :]
    )
    return log_prior + np.sum(log_density, axis=2)


# ---------------------------------------------------------------------------
# Commun aux deux variantes  (toujours à faire)
# ---------------------------------------------------------------------------

def predict(jll):
    """Classe de score maximal pour chaque exemple. Tableau (n,) d'entiers."""
    return np.argmax(jll, axis=1)


def predict_proba(jll):
    """Probabilités a posteriori P(c | x), de forme (n, n_classes).

      proba[i, c] = exp(jll[i, c]) / somme_k exp(jll[i, k])

    ATTENTION : le résultat doit rester juste pour des scores de l'ordre de
    -2000, où np.exp vaut 0.0.
    """
    shifted = jll - np.max(jll, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)
