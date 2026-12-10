"""Affichages et figures pour l'analyse — FOURNI, à ne pas modifier.

Rien ici n'est évalué : ces fonctions servent à comprendre ce que votre
modèle a appris, pour la Partie 3.
"""

import matplotlib

matplotlib.use("Agg")           # on enregistre des fichiers, sans fenêtre
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COULEURS = ["#3b6fb6", "#d9773a", "#4a9c6d", "#8f5fb0"]


# ---------------------------------------------------------------------------
# Arbre de décision
# ---------------------------------------------------------------------------

def taille_arbre(arbre):
    """Renvoie (nombre de nœuds, nombre de feuilles, profondeur)."""
    if arbre["leaf"]:
        return 1, 1, 0
    ng, fg, pg = taille_arbre(arbre["left"])
    nd, fd, pd = taille_arbre(arbre["right"])
    return 1 + ng + nd, fg + fd, 1 + max(pg, pd)


def afficher_arbre(arbre, noms_attributs, noms_classes, profondeur_max=3, binaire=False):
    """Texte des premiers niveaux de l'arbre.

    Chaque ligne montre la question posée, puis entre crochets les effectifs
    d'entraînement par classe parvenus à ce nœud.
    """
    lignes = []

    def effectifs(noeud):
        return "[" + ", ".join(f"{nom}: {int(c)}" for nom, c in zip(noms_classes, noeud["counts"])) + "]"

    def visiter(noeud, retrait, prefixe):
        marge = "    " * retrait
        if noeud["leaf"]:
            lignes.append(f"{marge}{prefixe}=> {noms_classes[noeud['label']]}  {effectifs(noeud)}")
            return
        nom = noms_attributs[noeud["feature"]]
        if binaire:
            question, gauche, droite = f"{nom} ?", "non : ", "oui : "
        else:
            question = f"{nom} <= {noeud['threshold']:.3g} ?"
            gauche, droite = "oui : ", "non : "
        lignes.append(f"{marge}{prefixe}{question}  {effectifs(noeud)}")
        if retrait >= profondeur_max:
            lignes.append(f"{marge}    ... (sous-arbre non affiché)")
            return
        visiter(noeud["left"], retrait + 1, gauche)
        visiter(noeud["right"], retrait + 1, droite)

    visiter(arbre, 0, "")
    return "\n".join(lignes)


# ---------------------------------------------------------------------------
# Naive Bayes
# ---------------------------------------------------------------------------

def attributs_discriminants(log_likelihood, noms_attributs, noms_classes, k=12):
    """Pour chaque classe, les k attributs qui la favorisent le plus :
    ceux dont log P(attribut | classe) dépasse le plus la moyenne des autres
    classes. L'écart affiché est un rapport de vraisemblance en logarithme.
    """
    lignes = []
    K = log_likelihood.shape[0]
    for c in range(K):
        autres = np.delete(log_likelihood, c, axis=0).mean(axis=0)
        ecart = log_likelihood[c] - autres
        meilleurs = np.argsort(-ecart)[:k]
        lignes.append(f"  en faveur de « {noms_classes[c]} » :")
        lignes.append("    " + ", ".join(f"{noms_attributs[j]} ({ecart[j]:+.1f})" for j in meilleurs))
    return "\n".join(lignes)


def resume_gaussien(mean, var, noms_attributs, noms_classes):
    """Tableau moyenne ± écart-type de chaque attribut, par classe."""
    largeur = max(len(n) for n in noms_attributs) + 2
    lignes = [" " * largeur + "".join(f"{n:>18s}" for n in noms_classes)]
    for j, nom in enumerate(noms_attributs):
        cellules = "".join(f"{mean[c, j]:>9.2f} ± {np.sqrt(var[c, j]):<6.2f}" for c in range(len(noms_classes)))
        lignes.append(f"{nom:<{largeur}s}{cellules}")
    return "\n".join(lignes)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def courbes_apprentissage(historique, chemin, titre=""):
    """Perte d'entraînement et de validation à chaque époque (MLP)."""
    fig, ax = plt.subplots(figsize=(6.4, 4))
    epoques = np.arange(1, len(historique["train_loss"]) + 1)
    ax.plot(epoques, historique["train_loss"], color=COULEURS[0], label="entraînement")
    if historique.get("val_loss"):
        ax.plot(epoques, historique["val_loss"], color=COULEURS[1], label="validation")
    ax.set_xlabel("époque")
    ax.set_ylabel("perte (entropie croisée)")
    ax.set_title(titre)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(chemin, dpi=130)
    plt.close(fig)


def frontiere_decision(predire, sc, chemin, titre=""):
    """Régions de décision du modèle sur le scénario S3.

    Les 6 capteurs varient presque entièrement dans un plan : on le retrouve
    par analyse en composantes principales, on y trace une grille, on ramène
    chaque point de la grille dans l'espace des 6 capteurs et on demande au
    modèle sa prédiction. Les points sont les exemples de test.
    """
    moyenne = sc.X_train.mean(axis=0)
    _, _, Vt = np.linalg.svd(sc.X_train - moyenne, full_matrices=False)
    plan = Vt[:2]                                    # (2, d)
    Z_test = (sc.X_test - moyenne) @ plan.T
    borne = np.abs((sc.X_train - moyenne) @ plan.T).max() * 1.08
    axe = np.linspace(-borne, borne, 260)
    g1, g2 = np.meshgrid(axe, axe)
    grille = np.column_stack([g1.ravel(), g2.ravel()]) @ plan + moyenne
    regions = np.asarray(predire(grille)).reshape(g1.shape)

    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    K = sc.n_classes
    ax.contourf(g1, g2, regions, levels=np.arange(K + 1) - 0.5, colors=COULEURS[:K], alpha=0.25)
    for c in range(K):
        pts = Z_test[sc.y_test == c]
        ax.scatter(pts[:, 0], pts[:, 1], s=9, color=COULEURS[c], label=sc.noms_classes[c])
    ax.set_xlabel("composante principale 1")
    ax.set_ylabel("composante principale 2")
    ax.set_title(titre)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(chemin, dpi=130)
    plt.close(fig)
