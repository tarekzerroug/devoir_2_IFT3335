# IFT3335 — Devoir 2 : choisir, implémenter et analyser un classifieur

L'énoncé complet, avec la description des trois scénarios et le barème, est
dans **`enonce.pdf`**. Ce fichier-ci ne couvre que l'installation et les
commandes.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows ;  source .venv/bin/activate sous macOS/Linux
pip install -r requirements.txt
```

Python 3.10 ou plus récent.

## Ce que vous modifiez

| Fichier | Contenu |
|---|---|
| `src/decision_tree.py` | arbre de décision |
| `src/naive_bayes.py` | Naive Bayes (variante multinomiale **ou** gaussienne) |
| `src/mlp.py` | perceptron multicouche |
| `src/choix.py` | quel modèle pour quel scénario |
| `reponses.txt` | Parties 1 et 3 |

Ce sont aussi les **cinq fichiers à remettre**. Tous les autres sont fournis
et ne doivent pas être modifiés.

## Commandes

```bash
python tests/test_public.py                  # vérifie vos fonctions
python tests/test_public.py decision_tree    # un seul modèle : decision_tree, naive_bayes ou mlp

python src/main.py S1                        # votre modèle sur le scénario S1 (ou S2, S3)
```

`main.py` exécute le modèle inscrit dans `choix.py` pour ce scénario. Les
résultats et les figures sont écrits dans `sortie/`.

## Contenu du dépôt

```text
enonce.pdf               l'énoncé
reponses.txt             ← à compléter
data/
  s1_sms.csv             5 574 SMS (classe, message)
  s2_nursery.csv         12 958 demandes d'admission (8 attributs catégoriels, classe)
  s3_capteurs.csv        3 000 pièces (6 capteurs, classe)
src/
  decision_tree.py       ← à compléter
  naive_bayes.py         ← à compléter
  mlp.py                 ← à compléter
  choix.py               ← à compléter
  donnees.py             chargement, sac de mots, encodage, découpage (fourni)
  modeles.py             branche vos fonctions sur un scénario (fourni)
  evaluation.py          exactitude, exactitude par classe (fourni)
  visualisation.py       affichage de l'arbre, figures (fourni)
  main.py                point d'entrée (fourni)
tests/
  test_public.py         tests à exécuter pendant que vous codez
```

## Utiliser les données dans vos propres essais (Optionnel)

```python
import sys; sys.path.insert(0, "src")
from donnees import charger_scenario

sc = charger_scenario("S2")
print(sc.X_train.shape, sc.noms_attributs[:5], sc.noms_classes)
```

## Sources des données

- S1 : *SMS Spam Collection*, T. A. Almeida et J. M. Gómez Hidalgo, UCI Machine Learning Repository (CC BY 4.0).
- S2 : *Nursery*, V. Rajkovič, UCI Machine Learning Repository (CC BY 4.0). La classe `recommend` (2 dossiers) a été retirée.
- S3 : données simulées pour ce devoir.
