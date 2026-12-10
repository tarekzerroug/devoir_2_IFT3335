"""Tests publics — pour vérifier votre code au fur et à mesure.

    python tests/test_public.py                  # tout
    python tests/test_public.py naive_bayes      # un seul modèle
    python tests/test_public.py decision_tree
    python tests/test_public.py mlp

Ces tests sont un SOUS-ENSEMBLE de ceux de la correction : les réussir tous
est nécessaire, pas suffisant. La correction ajoute des entrées aléatoires
comparées à une solution de référence, et des cas limites.

Pour Naive Bayes, seule la variante que vous avez écrite est testée.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def proche(a, b, tol=1e-8):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, f"forme {a.shape}, attendu {b.shape}"
    assert np.all(np.isfinite(a)), "valeurs non finies (nan ou inf)"
    assert np.allclose(a, b, rtol=1e-6, atol=tol), f"écart maximal {np.abs(a - b).max():.3g}"


# ---------------------------------------------------------------------------
# Naive Bayes
# ---------------------------------------------------------------------------

def tests_naive_bayes():
    import naive_bayes as nb

    def fit_multinomial():
        X = np.array([[2, 1, 0], [1, 0, 0], [0, 1, 3]])
        y = np.array([0, 0, 1])
        log_prior, log_lik = nb.fit_multinomial(X, y, 2, 1.0)
        proche(log_prior, np.log([2 / 3, 1 / 3]))
        # classe 0 : comptes [3, 1, 0], total 4 ; avec alpha = 1 et d = 3 -> /7
        proche(log_lik, np.log([[4 / 7, 2 / 7, 1 / 7], [1 / 7, 2 / 7, 4 / 7]]))

    def jll_multinomial():
        log_prior = np.log([0.5, 0.5])
        log_lik = np.log([[0.5, 0.5], [0.25, 0.75]])
        jll = nb.joint_log_likelihood_multinomial(np.array([[2, 0], [0, 1]]), log_prior, log_lik)
        proche(jll, np.log([[0.125, 0.03125], [0.25, 0.375]]))

    def fit_gaussian():
        X = np.array([[1.0, 0.0], [3.0, 2.0], [10.0, 5.0], [10.0, 7.0], [10.0, 9.0]])
        y = np.array([0, 0, 1, 1, 1])
        log_prior, mean, var = nb.fit_gaussian(X, y, 2, 0.0)
        proche(log_prior, np.log([0.4, 0.6]))
        proche(mean, [[2.0, 1.0], [10.0, 7.0]])
        proche(var, [[1.0, 1.0], [0.0, 8 / 3]])

    def jll_gaussian():
        jll = nb.joint_log_likelihood_gaussian(np.array([[0.0]]), np.log([0.5, 0.5]),
                                               np.array([[0.0], [2.0]]), np.array([[1.0], [4.0]]))
        proche(jll, [[np.log(0.5) - 0.5 * np.log(2 * np.pi),
                      np.log(0.5) - 0.5 * (np.log(8 * np.pi) + 1.0)]])

    def predict():
        jll = np.array([[-1.0, -2.0, -3.0], [-5.0, -0.5, -4.0], [-9.0, -8.0, -7.0]])
        p = np.asarray(nb.predict(jll))
        assert p.shape == (3,), f"forme {p.shape}, attendu (3,)"
        assert np.array_equal(p, [0, 1, 2])

    def predict_proba():
        p = nb.predict_proba(np.log(np.array([[0.1, 0.3], [0.2, 0.2]])))
        proche(p, [[0.25, 0.75], [0.5, 0.5]])

    def predict_proba_stable():
        p = np.asarray(nb.predict_proba(np.array([[-2000.0, -2000.0], [-900.0, -1500.0]])))
        proche(p, [[0.5, 0.5], [1.0, 0.0]])

    return [("fit_multinomial", fit_multinomial, "multinomiale"),
            ("joint_log_likelihood_multinomial", jll_multinomial, "multinomiale"),
            ("fit_gaussian", fit_gaussian, "gaussienne"),
            ("joint_log_likelihood_gaussian", jll_gaussian, "gaussienne"),
            ("predict", predict, None), ("predict_proba", predict_proba, None),
            ("predict_proba, scores de -2000", predict_proba_stable, None)]


# ---------------------------------------------------------------------------
# Arbre de décision
# ---------------------------------------------------------------------------

def tests_decision_tree():
    import decision_tree as dt

    def entropy():
        for y, K, attendu in [([1, 1, 1, 1], 2, 0.0), ([0, 1, 0, 1], 2, 1.0),
                              ([0, 1, 2], 3, np.log2(3)), ([0, 0, 0, 1], 2, 0.8112781244591328),
                              ([0, 0, 2, 2], 3, 1.0), ([], 2, 0.0)]:
            h = dt.entropy(np.array(y, dtype=int), K)
            assert abs(float(h) - attendu) < 1e-9, f"entropy({y}) = {h}, attendu {attendu}"

    def information_gain():
        for y, masque, attendu in [([0, 0, 1, 1], [1, 1, 0, 0], 1.0), ([0, 1, 0, 1], [1, 1, 0, 0], 0.0),
                                   ([0, 1, 1], [0, 0, 0], 0.0),
                                   ([0, 0, 0, 1, 1, 1], [1, 0, 0, 0, 0, 0], 0.19087450462110933)]:
            g = dt.information_gain(np.array(y), np.array(masque, dtype=bool), 2)
            assert abs(float(g) - attendu) < 1e-9, f"y = {y}, masque = {masque} : {g}, attendu {attendu}"

    def best_split():
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        j, t, g = dt.best_split(X, np.array([0, 1, 0, 1]), 2)
        assert (j, t) == (1, 0.5) and abs(g - 1.0) < 1e-9, f"obtenu {(j, t, g)}, attendu (1, 0.5, 1.0)"
        # deux attributs identiques : on garde le premier
        j, t, g = dt.best_split(np.array([[0, 0], [0, 0], [1, 1], [1, 1]]), np.array([0, 0, 1, 1]), 2)
        assert j == 0, f"égalité : attribut {j}, attendu 0"
        # rien à couper
        assert dt.best_split(np.ones((4, 2)), np.array([0, 1, 0, 1]), 2)[0] is None

    def build_tree():
        # y = 1 seulement si les deux attributs valent 1 (un ET logique)
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        y = np.array([0, 0, 0, 1])
        arbre = dt.build_tree(X, y, 2, max_depth=5)
        assert arbre["leaf"] is False and arbre["feature"] == 0 and arbre["threshold"] == 0.5
        assert arbre["left"]["leaf"] and arbre["left"]["label"] == 0
        droite = arbre["right"]
        assert not droite["leaf"] and droite["feature"] == 1
        assert droite["left"]["label"] == 0 and droite["right"]["label"] == 1
        assert np.array_equal(np.asarray(arbre["counts"]), [3, 1])
        # profondeur 0 : une seule feuille, classe majoritaire
        feuille = dt.build_tree(X, y, 2, max_depth=0)
        assert feuille["leaf"] and feuille["label"] == 0

    def predict():
        arbre = {"leaf": False, "feature": 1, "threshold": 0.5, "counts": np.array([3, 3]),
                 "left": {"leaf": True, "label": 0, "counts": np.array([3, 0])},
                 "right": {"leaf": False, "feature": 0, "threshold": 2.5, "counts": np.array([0, 3]),
                           "left": {"leaf": True, "label": 1, "counts": np.array([0, 2])},
                           "right": {"leaf": True, "label": 2, "counts": np.array([0, 1])}}}
        X = np.array([[9.0, 0.0], [1.0, 1.0], [3.0, 1.0], [2.5, 0.5]])
        p = np.asarray(dt.predict(arbre, X))
        assert p.shape == (4,), f"forme {p.shape}, attendu (4,)"
        assert np.array_equal(p, [0, 1, 2, 0]), f"obtenu {p.tolist()}, attendu [0, 1, 2, 0]"

    return [("entropy", entropy, None), ("information_gain", information_gain, None),
            ("best_split", best_split, None), ("build_tree", build_tree, None),
            ("predict", predict, None)]


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------

def tests_mlp():
    import mlp

    def petit_reseau():
        rng = np.random.default_rng(0)
        params = mlp.init_params([4, 5, 3], rng)
        params = [(W, rng.normal(0, 0.3, b.shape)) for W, b in params]
        return params, rng.normal(size=(6, 4)), rng.integers(0, 3, 6)

    def relu():
        proche(mlp.relu(np.array([[-2.0, 0.0, 3.5]])), [[0.0, 0.0, 3.5]])

    def softmax():
        proche(mlp.softmax(np.log(np.array([[1.0, 3.0], [2.0, 2.0]]))), [[0.25, 0.75], [0.5, 0.5]])
        proche(mlp.softmax(np.array([[1000.0, 1000.0]])), [[0.5, 0.5]])      # stabilité

    def forward():
        W1 = np.array([[1.0, -1.0], [0.0, 2.0]])
        b1 = np.array([0.0, -1.0])
        W2 = np.array([[1.0, 0.0], [0.0, 1.0]])
        b2 = np.zeros(2)
        probs, cache = mlp.forward([(W1, b1), (W2, b2)], np.array([[1.0, 1.0]]))
        # Z1 = [1, 0], A1 = relu = [1, 0], Z2 = [1, 0], probs = softmax([1, 0])
        e = np.exp(1.0)
        proche(probs, [[e / (e + 1), 1 / (e + 1)]])
        assert len(cache["A"]) == 3 and len(cache["Z"]) == 2, 'longueurs de cache["A"] et cache["Z"]'
        proche(cache["A"][0], [[1.0, 1.0]])
        proche(cache["Z"][0], [[1.0, 0.0]])
        proche(cache["A"][1], [[1.0, 0.0]])

    def cross_entropy():
        p = np.array([[0.5, 0.5], [0.25, 0.75], [0.9, 0.1]])
        attendu = -(np.log(0.5) + np.log(0.75) + np.log(0.9)) / 3
        assert abs(float(mlp.cross_entropy(p, np.array([0, 1, 0]))) - attendu) < 1e-9
        assert np.isfinite(mlp.cross_entropy(np.array([[1.0, 0.0]]), np.array([1]))), "log(0)"

    def backward():
        """Compare chaque dérivée à une différence finie : (perte(w+e) - perte(w-e)) / 2e."""
        params, X, y = petit_reseau()
        grads = mlp.backward(params, mlp.forward(params, X)[1], y)
        eps = 1e-6
        for i in range(len(params)):
            assert np.asarray(grads[i][0]).shape == params[i][0].shape, f"forme de dW, couche {i}"
            assert np.asarray(grads[i][1]).shape == params[i][1].shape, f"forme de db, couche {i}"
            for quoi in (0, 1):                       # 0 : W, 1 : b
                numerique = np.zeros_like(params[i][quoi])
                for indice in np.ndindex(*params[i][quoi].shape):
                    plus = [[W.copy(), b.copy()] for W, b in params]
                    moins = [[W.copy(), b.copy()] for W, b in params]
                    plus[i][quoi][indice] += eps
                    moins[i][quoi][indice] -= eps
                    numerique[indice] = (mlp.cross_entropy(mlp.forward(plus, X)[0], y)
                                         - mlp.cross_entropy(mlp.forward(moins, X)[0], y)) / (2 * eps)
                ecart = np.abs(np.asarray(grads[i][quoi]) - numerique).max()
                assert ecart < 1e-6, f"couche {i}, {'dW' if quoi == 0 else 'db'} : écart {ecart:.3g} " \
                                     f"avec la dérivée numérique"

    def train():
        params, X, y = petit_reseau()
        avant = [(W.copy(), b.copy()) for W, b in params]
        # une époque, un seul lot : exactement un pas de gradient
        nouveaux, historique = mlp.train(params, X, y, 0.1, 1, 6, np.random.default_rng(0))
        grads = mlp.backward(params, mlp.forward(params, X)[1], y)
        for (W, b), (W0, b0), (dW, db) in zip(nouveaux, avant, grads):
            proche(W, W0 - 0.1 * dW)
            proche(b, b0 - 0.1 * db)
        assert all(np.array_equal(W, W0) for (W, _), (W0, _) in zip(params, avant)), \
            "les paramètres reçus en argument ont été modifiés"
        assert len(historique["train_loss"]) == 1 and len(historique["val_loss"]) == 0
        # XOR : impossible sans couche cachée, facile avec
        rng = np.random.default_rng(5)
        X = rng.uniform(-1, 1, size=(400, 2))
        y = ((X[:, 0] * X[:, 1]) > 0).astype(int)
        p, h = mlp.train(mlp.init_params([2, 16, 2], np.random.default_rng(0)), X, y,
                         0.3, 150, 32, np.random.default_rng(0), X, y)
        exact = float(np.mean(np.asarray(mlp.predict(p, X)) == y))
        assert len(h["train_loss"]) == 150 and len(h["val_loss"]) == 150
        assert h["train_loss"][-1] < h["train_loss"][0], "la perte n'a pas diminué"
        assert exact >= 0.93, f"exactitude {exact:.3f} sur XOR, attendu au moins 0.93"

    return [("relu", relu, None), ("softmax", softmax, None), ("forward", forward, None),
            ("cross_entropy", cross_entropy, None), ("backward (dérivée numérique)", backward, None),
            ("train", train, None)]


# ---------------------------------------------------------------------------

GROUPES = {"naive_bayes": tests_naive_bayes, "decision_tree": tests_decision_tree, "mlp": tests_mlp}


def main():
    for flux in (sys.stdout, sys.stderr):
        if hasattr(flux, "reconfigure"):
            flux.reconfigure(encoding="utf-8")
    demandes = sys.argv[1:] or list(GROUPES)
    inconnus = [d for d in demandes if d not in GROUPES]
    if inconnus:
        sys.exit(f"Modèle inconnu : {inconnus[0]}. Choix possibles : {', '.join(GROUPES)}")
    reussis = echoues = a_faire = 0
    for nom in demandes:
        print(f"\n{nom}")
        tests = GROUPES[nom]()
        non_ecrites = set()
        resultats = []
        for titre, test, variante in tests:
            try:
                with np.errstate(all="ignore"):
                    test()
                resultats.append((titre, "ok", "", variante))
            except NotImplementedError:
                resultats.append((titre, "à faire", "", variante))
                non_ecrites.add(variante)
            except Exception as e:  # noqa: BLE001
                resultats.append((titre, "ÉCHEC", f"{type(e).__name__} : {e}"
                                  if not isinstance(e, AssertionError) else str(e), variante))
        # une variante de Naive Bayes entièrement non écrite est simplement ignorée
        ecrites = {v for _, etat, _, v in resultats if v and etat != "à faire"}
        for titre, etat, detail, variante in resultats:
            if variante and variante not in ecrites and len(ecrites) > 0:
                print(f"  --       {titre}  (variante {variante} non utilisée)")
                continue
            marque = {"ok": "ok      ", "à faire": "à faire ", "ÉCHEC": "ÉCHEC   "}[etat]
            print(f"  {marque} {titre}" + (f"\n             {detail}" if detail else ""))
            reussis += etat == "ok"
            echoues += etat == "ÉCHEC"
            a_faire += etat == "à faire"
    print(f"\n{reussis} réussis, {echoues} échoués, {a_faire} à faire")
    sys.exit(1 if echoues else 0)


if __name__ == "__main__":
    main()
