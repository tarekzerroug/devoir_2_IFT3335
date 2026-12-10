"""Branche vos fonctions sur un scénario — FOURNI, à ne pas modifier.

    from modeles import entrainer
    predire, infos = entrainer("mlp", sc)
    y_pred = predire(sc.X_test)

entrainer() appelle VOS fonctions (decision_tree.py, naive_bayes.py, mlp.py)
avec les hyperparamètres ci-dessous, qui sont aussi ceux de la correction.
"""

import numpy as np

from donnees import normaliser

MODELES = ["naive_bayes", "decision_tree", "mlp"]

HYPER_DEFAUT = {
    ("naive_bayes", "S1"): {"alpha": 1.0},
    ("naive_bayes", "S2"): {"alpha": 1.0},
    ("naive_bayes", "S3"): {"var_smoothing": 1e-9},
    ("decision_tree", "S1"): {"max_depth": 8, "min_samples_split": 2},
    ("decision_tree", "S2"): {"max_depth": 12, "min_samples_split": 2},
    ("decision_tree", "S3"): {"max_depth": 10, "min_samples_split": 2},
    ("mlp", "S1"): {"hidden": [32], "lr": 0.05, "epochs": 40, "batch_size": 32, "seed": 0},
    ("mlp", "S2"): {"hidden": [32], "lr": 0.1, "epochs": 30, "batch_size": 64, "seed": 0},
    ("mlp", "S3"): {"hidden": [64, 64], "lr": 0.03, "epochs": 300, "batch_size": 32, "seed": 0},
}


def hyperparametres(modele, scenario, hyper=None):
    h = dict(HYPER_DEFAUT[(modele, scenario)])
    inconnus = set(hyper or {}) - set(h)
    if inconnus:
        raise ValueError(f"Hyperparamètres inconnus pour {modele} : {sorted(inconnus)}. "
                         f"Possibles : {sorted(h)}")
    h.update(hyper or {})
    return h


def entrainer(modele, sc, hyper=None):
    """Entraîne `modele` sur le scénario `sc`.

    Renvoie (predire, infos) : predire(X) donne les classes prédites,
    infos contient ce que le modèle a appris (pour l'analyse).
    """
    if modele not in MODELES:
        raise ValueError(f"Modèle inconnu : {modele!r}. Choix possibles : {MODELES}")
    h = hyperparametres(modele, sc.nom, hyper)
    K = sc.n_classes

    if modele == "naive_bayes":
        import naive_bayes as nb
        if sc.type_attributs == "continus":
            log_prior, mean, var = nb.fit_gaussian(sc.X_train, sc.y_train, K, h["var_smoothing"])
            jll = lambda X: nb.joint_log_likelihood_gaussian(X, log_prior, mean, var)
            infos = {"variante": "gaussienne", "log_prior": log_prior, "mean": mean, "var": var}
        else:
            log_prior, log_lik = nb.fit_multinomial(sc.X_train, sc.y_train, K, h["alpha"])
            jll = lambda X: nb.joint_log_likelihood_multinomial(X, log_prior, log_lik)
            infos = {"variante": "multinomiale", "log_prior": log_prior, "log_likelihood": log_lik}
        infos["proba"] = lambda X: nb.predict_proba(jll(X))
        return (lambda X: nb.predict(jll(X))), infos

    if modele == "decision_tree":
        import decision_tree as dt
        arbre = dt.build_tree(sc.X_train, sc.y_train, K, h["max_depth"], h["min_samples_split"])
        return (lambda X: dt.predict(arbre, X)), {"arbre": arbre}

    import mlp
    X_train, X_val = normaliser(sc.X_train, sc.X_val)
    rng = np.random.default_rng(h["seed"])
    params = mlp.init_params([X_train.shape[1], *h["hidden"], K], rng)
    params, historique = mlp.train(params, X_train, sc.y_train, h["lr"], h["epochs"],
                                   h["batch_size"], rng, X_val, sc.y_val)

    def predire(X):
        return mlp.predict(params, normaliser(sc.X_train, X)[1])

    return predire, {"params": params, "historique": historique}
