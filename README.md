# 🔊 Transformée de Fourier — DFT & FFT (1D / 2D)

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python) ![NumPy](https://img.shields.io/badge/NumPy-numpy-013243?logo=numpy) ![Matplotlib](https://img.shields.io/badge/Matplotlib-visualisation-11557c) ![Pillow](https://img.shields.io/badge/Pillow-image-blue)

Implémentation **from scratch** de la Transformée de Fourier Discrète (DFT) et de la FFT rapide (algorithme de Cooley-Tukey) en 1D et 2D, avec visualisation des spectres fréquentiels.

---

## Fonctionnalités

- **DFT 1D naïve** O(N²) et son inverse (IDFT)
- **FFT 1D rapide** O(N log N) via la méthode Cooley-Tukey récursive et son inverse (IFFT)
- **DFT 2D** et **FFT 2D** par séparation lignes/colonnes
- Comparaison visuelle DFT vs FFT (signal et spectre)
- Traitement d'images en niveaux de gris (chargement, analyse fréquentielle, reconstruction)

---

## Structure

```
PjOM/
└── prj.py      # Toutes les fonctions DFT/FFT + exemples d'utilisation
```

---

## Installation

```bash
pip install numpy matplotlib Pillow
```

## Lancement

```bash
python prj.py
```

Le script exécute automatiquement des exemples 1D et 2D et affiche les graphiques.

Pour analyser une image personnalisée, décommentez la section image en bas de `prj.py` :

```python
image = charger_image_niveaux_de_gris("mon_image.png")
afficher_dft_fft_2d(image)
```

---

## Concepts clés

| Algorithme | Complexité | Description |
|---|---|---|
| DFT naïve | O(N²) | Formule directe, somme sur tous les indices |
| FFT Cooley-Tukey | O(N log N) | Diviser pour régner, pairs/impairs |
| DFT/FFT 2D | O(N² log N) | DFT 1D appliquée sur lignes puis colonnes |

---

## Aperçu

```
Signal [1, 2, 3, 4]
DFT  : [10+0j, -2+2j, -2+0j, -2-2j]
FFT  : [10+0j, -2+2j, -2+0j, -2-2j]  ← résultats identiques, calcul plus rapide
```

---

## Contexte

Projet académique — Licence 3 Informatique, Université de Bourgogne (2025-2026).  
L'objectif était d'implémenter les algorithmes sans utiliser `numpy.fft`, pour comprendre la mécanique interne de la FFT.
