"""Perceptron multicouche (MLP) — À COMPLÉTER.

Couches cachées ReLU, sortie softmax, perte d'entropie croisée, descente de
gradient stochastique par mini-lots.

Conventions :

  * params : liste de couples (W, b), un par couche.
    W a la forme (n_entrees, n_sorties), b la forme (n_sorties,).
  * Une couche calcule  Z = A @ W + b,  où A est la sortie de la couche
    précédente (X pour la première). Chaque ligne est un exemple.

Seul NumPy est permis. Ne changez ni les noms ni les paramètres des fonctions.
"""

import numpy as np


def init_params(layer_sizes, rng):
    """FOURNIE — poids initiaux aléatoires, biais nuls.

    layer_sizes : p. ex. [6, 64, 64, 3] = 6 attributs, deux couches cachées
                  de 64 neurones, 3 classes.
    """
    params = []
    for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
        W = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out))
        b = np.zeros(n_out)
        params.append((W, b))
    return params


def relu(Z):
    """Activation des couches cachées : max(0, z) pour chaque élément de Z."""
    raise NotImplementedError("relu")


def softmax(Z):
    """Activation de la sortie : chaque ligne de Z (n, K) devient des probabilités.

      softmax(z)_k = exp(z_k) / somme_m exp(z_m)

    ATTENTION : le résultat doit rester juste pour des valeurs de l'ordre de
    1000, où np.exp déborde.
    """
    raise NotImplementedError("softmax")


def forward(params, X):
    """Propagation avant. Renvoie (probs, cache).

      probs : sortie du réseau, forme (n, n_classes).
      cache : {"A": [...], "Z": [...]}, réutilisé par backward.
          cache["A"][0] = X ;  cache["A"][i + 1] = sortie de la couche i
          cache["Z"][i] = Z de la couche i, avant activation
    """
    raise NotImplementedError("forward")


def cross_entropy(probs, y):
    """Entropie croisée moyenne sur le lot. Renvoie un float.

      perte = - moyenne_i  log( probs[i, y[i]] )

    y : vraie classe de chaque exemple, tableau (n,) d'entiers.
    Une probabilité inférieure à 1e-12 compte comme 1e-12 (jamais de log(0)).
    """
    raise NotImplementedError("cross_entropy")


def backward(params, cache, y):
    """Rétropropagation : gradient de la perte moyenne par rapport à chaque
    paramètre. Renvoie une liste de couples (dW, db), de mêmes formes que params.

    Point de départ, à la couche de sortie :  delta = (probs - Y) / n
    (n : taille du lot, Y : encodage « one-hot » de y).

    Ne modifie ni cache ni params.
    """
    raise NotImplementedError("backward")


def train(params, X, y, lr, epochs, batch_size, rng, X_val=None, y_val=None):
    """Entraînement par descente de gradient stochastique : à chaque époque,
    une mise à jour des paramètres par lot. Ne modifie pas la liste params reçue.

    Lots imposés, pour des résultats comparables à ceux des tests :
      * ordre = rng.permutation(n), une fois par époque (seul usage de rng) ;
      * les lots sont les tranches successives de batch_size indices de ordre.

    Renvoie (params, history) :
      history["train_loss"] : perte sur tout (X, y) à la fin de chaque époque
      history["val_loss"]   : idem sur (X_val, y_val) ; vide si X_val est None
    """
    raise NotImplementedError("train")


def predict(params, X):
    """Classe la plus probable pour chaque ligne de X. Tableau (n,) d'entiers."""
    raise NotImplementedError("predict")
