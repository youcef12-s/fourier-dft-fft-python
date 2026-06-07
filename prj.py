"""
Projet : Transformations de Fourier 1D / 2D
Langage : Python 3
Objectif : DFT (naïve) + FFT (rapide) en 1D et 2D
"""

import numpy as np
from math import pi
from PIL import Image
import matplotlib.pyplot as traceur


# ========================================================================
# 1. DFT 1D (version naïve, O(N²))
# ========================================================================

def dft1d(signal):
    """
    Transformée de Fourier discrète 1D (formule directe).
    signal : tableau de nombres (réels ou complexes)
    """

    signal = np.asarray(signal, dtype=complex)
    taille = signal.shape[0]
    spectre = np.zeros(taille, dtype=complex)

    for indice_frequence in range(taille):  # k
        somme_complexe = 0j
        for indice_temps in range(taille):  # n
            angle = -2j * pi * indice_frequence * indice_temps / taille
            somme_complexe += signal[indice_temps] * np.exp(angle)
        spectre[indice_frequence] = somme_complexe

    return spectre


def idft1d(spectre):
    """
    Transformée de Fourier discrète inverse 1D.
    spectre : tableau complexe X[k]
    """

    spectre = np.asarray(spectre, dtype=complex)
    taille = spectre.shape[0]
    signal_reconstruit = np.zeros(taille, dtype=complex)

    for indice_temps in range(taille):  # n
        somme_complexe = 0j
        for indice_frequence in range(taille):  # k
            angle = 2j * pi * indice_frequence * indice_temps / taille
            somme_complexe += spectre[indice_frequence] * np.exp(angle)
        signal_reconstruit[indice_temps] = somme_complexe / taille

    return signal_reconstruit


# ========================================================================
# 2. FFT 1D (rapide) — méthode Cooley–Tukey
# ========================================================================

def fft1d(signal):
    """
    FFT récursive 1D.
    Même résultat que dft1d, mais beaucoup plus rapide.
    """

    signal = np.asarray(signal, dtype=complex)
    taille = signal.shape[0]

    # Cas de base
    if taille <= 1:
        return signal

    # Si la taille n'est pas paire, on bascule sur la DFT naïve
    if taille % 2 != 0:
        return dft1d(signal)

    # Séparation indices pairs / indices impairs
    partie_paire = fft1d(signal[0::2])      # x[0], x[2], ...
    partie_impaire = fft1d(signal[1::2])    # x[1], x[3], ...

    # Facteur complexe : e^{-2 i pi k / N}
    facteur_complexe = np.exp(-2j * pi * np.arange(taille) / taille)

    spectre = np.zeros(taille, dtype=complex)
    moitie = taille // 2

    # Combinaison (diviser pour régner)
    spectre[:moitie] = partie_paire + facteur_complexe[:moitie] * partie_impaire
    spectre[moitie:] = partie_paire - facteur_complexe[:moitie] * partie_impaire

    return spectre


def ifft1d(spectre):
    """
    FFT inverse 1D grâce à la propriété :
        ifft(X) = conj( fft( conj(X) ) ) / N
    """

    spectre = np.asarray(spectre, dtype=complex)
    taille = spectre.shape[0]

    return np.conjugate(fft1d(np.conjugate(spectre))) / taille


# ========================================================================
# 3. DFT 2D : DFT 1D sur lignes puis sur colonnes (avec boucles)
# ========================================================================

def dft2d(matrice):
    """
    DFT 2D naïve.
    On applique d’abord la DFT 1D sur chaque ligne,
    puis sur chaque colonne du résultat.
    """

    matrice = np.asarray(matrice, dtype=complex)
    nb_lignes, nb_colonnes = matrice.shape

    # DFT sur les lignes
    intermediaire = np.zeros((nb_lignes, nb_colonnes), dtype=complex)
    for i in range(nb_lignes):
        intermediaire[i, :] = dft1d(matrice[i, :])

    # DFT sur les colonnes
    resultat = np.zeros((nb_lignes, nb_colonnes), dtype=complex)
    for j in range(nb_colonnes):
        resultat[:, j] = dft1d(intermediaire[:, j])

    return resultat


def idft2d(spectre_2d):
    """
    DFT inverse 2D :
      - IDFT sur colonnes
      - puis IDFT sur lignes
    """

    spectre_2d = np.asarray(spectre_2d, dtype=complex)
    nb_lignes, nb_colonnes = spectre_2d.shape

    # IDFT sur les colonnes
    intermediaire = np.zeros((nb_lignes, nb_colonnes), dtype=complex)
    for j in range(nb_colonnes):
        intermediaire[:, j] = idft1d(spectre_2d[:, j])

    # IDFT sur les lignes
    resultat = np.zeros((nb_lignes, nb_colonnes), dtype=complex)
    for i in range(nb_lignes):
        resultat[i, :] = idft1d(intermediaire[i, :])

    return resultat


# ========================================================================
# 4. FFT 2D : FFT 1D sur lignes puis colonnes (avec boucles)
# ========================================================================

def fft2d(matrice):
    """
    FFT 2D.
    On applique la FFT 1D sur les lignes puis sur les colonnes.
    """

    matrice = np.asarray(matrice, dtype=complex)
    nb_lignes, nb_colonnes = matrice.shape

    # FFT sur les lignes
    intermediaire = np.zeros((nb_lignes, nb_colonnes), dtype=complex)
    for i in range(nb_lignes):
        intermediaire[i, :] = fft1d(matrice[i, :])

    # FFT sur les colonnes
    resultat = np.zeros((nb_lignes, nb_colonnes), dtype=complex)
    for j in range(nb_colonnes):
        resultat[:, j] = fft1d(intermediaire[:, j])

    return resultat


def ifft2d(spectre_2d):
    """
    FFT inverse 2D :
      - IFFT sur colonnes
      - puis IFFT sur lignes
    """

    spectre_2d = np.asarray(spectre_2d, dtype=complex)
    nb_lignes, nb_colonnes = spectre_2d.shape

    # IFFT sur les colonnes
    intermediaire = np.zeros((nb_lignes, nb_colonnes), dtype=complex)
    for j in range(nb_colonnes):
        intermediaire[:, j] = ifft1d(spectre_2d[:, j])

    # IFFT sur les lignes
    resultat = np.zeros((nb_lignes, nb_colonnes), dtype=complex)
    for i in range(nb_lignes):
        resultat[i, :] = ifft1d(intermediaire[i, :])

    return resultat


# ========================================================================
# 5. Fonctions utilitaires pour les images
# ========================================================================

def charger_image_niveaux_de_gris(chemin):
    """
    Charge une image (PNG/JPG) en niveaux de gris.
    Retour : matrice 2D de flottants.
    """
    image = Image.open(chemin).convert("L")
    return np.array(image, dtype=float)


def sauver_image_niveaux_de_gris(matrice, chemin):
    """
    Sauvegarde une matrice réelle en image niveaux de gris.
    Les valeurs sont recadrées entre 0 et 255.
    """
    matrice = np.real(matrice)
    matrice -= matrice.min()

    max_valeur = matrice.max()
    if max_valeur != 0:
        matrice *= 255.0 / max_valeur

    image = Image.fromarray(matrice.astype(np.uint8), mode="L")
    image.save(chemin)


# ========================================================================
# 6. Affichages : DFT / FFT en 1D et 2D
# ========================================================================

def afficher_dft_fft_1d(signal):
    """
    Affiche :
      - le signal original
      - le module de la DFT naïve
      - le module de la FFT rapide
    """

    signal = np.asarray(signal, dtype=float)
    taille = signal.shape[0]
    indices = np.arange(taille)

    spectre_dft = dft1d(signal)
    spectre_fft = fft1d(signal)

    module_dft = np.abs(spectre_dft)
    module_fft = np.abs(spectre_fft)

    traceur.figure(figsize=(8, 6))

    # Signal original
    traceur.subplot(3, 1, 1)
    traceur.stem(indices, signal)
    traceur.title("Signal original (1D)")
    traceur.xlabel("Indice")
    traceur.ylabel("Amplitude")

    # Module DFT
    traceur.subplot(3, 1, 2)
    traceur.stem(indices, module_dft)
    traceur.title("Module de la DFT naïve")
    traceur.xlabel("Indice de fréquence")
    traceur.ylabel("|X(k)|")

    # Module FFT
    traceur.subplot(3, 1, 3)
    traceur.stem(indices, module_fft)
    traceur.title("Module de la FFT rapide")
    traceur.xlabel("Indice de fréquence")
    traceur.ylabel("|X(k)|")

    traceur.tight_layout()
    traceur.show()


def afficher_dft_fft_2d(matrice):
    """
    Affiche :
      - la matrice originale
      - le module du spectre DFT 2D (log)
      - le module du spectre FFT 2D (log)
    """

    matrice = np.asarray(matrice, dtype=float)

    spectre_dft_2d = dft2d(matrice)
    spectre_fft_2d = fft2d(matrice)

    module_dft = np.log(1 + np.abs(spectre_dft_2d))
    module_fft = np.log(1 + np.abs(spectre_fft_2d))

    traceur.figure(figsize=(9, 3))

    # Matrice originale
    traceur.subplot(1, 3, 1)
    traceur.imshow(matrice, cmap="gray")
    traceur.title("Matrice / image originale")
    traceur.axis("off")

    # Spectre DFT
    traceur.subplot(1, 3, 2)
    traceur.imshow(module_dft, cmap="gray")
    traceur.title("Spectre DFT (|.| en log)")
    traceur.axis("off")

    # Spectre FFT
    traceur.subplot(1, 3, 3)
    traceur.imshow(module_fft, cmap="gray")
    traceur.title("Spectre FFT (|.| en log)")
    traceur.axis("off")

    traceur.tight_layout()
    traceur.show()


# ========================================================================
# 7. EXEMPLES D'UTILISATION
# ========================================================================

if __name__ == "__main__":

    print("\n===== Exemple 1D =====")

    signal_exemple = [1, 2, 3, 4]

    spectre_dft = dft1d(signal_exemple)
    signal_reconstruit_dft = idft1d(spectre_dft)

    spectre_fft = fft1d(signal_exemple)
    signal_reconstruit_fft = ifft1d(spectre_fft)

    print("\nSignal d'origine :", signal_exemple)
    print("DFT naïve        :", spectre_dft)
    print("Reconstruction DFT   :", np.round(signal_reconstruit_dft, 10))
    print("FFT rapide       :", spectre_fft)
    print("Reconstruction FFT   :", np.round(signal_reconstruit_fft, 10))

    afficher_dft_fft_1d(signal_exemple)

    print("\n===== Exemple 2D =====")

    matrice_exemple = np.array([[1, 2, 3, 4],
                                [5, 6, 7, 8],
                                [9, 10, 11, 12],
                                [13, 14, 15, 16]], dtype=float)

    spectre_dft_2d = dft2d(matrice_exemple)
    matrice_reconstruite_dft = idft2d(spectre_dft_2d)

    spectre_fft_2d = fft2d(matrice_exemple)
    matrice_reconstruite_fft = ifft2d(spectre_fft_2d)

    print("\nMatrice originale :\n", matrice_exemple)
    print("\nDFT 2D :\n", spectre_dft_2d)
    print("\nReconstruction DFT 2D :\n", np.round(matrice_reconstruite_dft.real, 10))
    print("\nFFT 2D :\n", spectre_fft_2d)
    print("\nReconstruction FFT 2D :\n", np.round(matrice_reconstruite_fft.real, 10))

    afficher_dft_fft_2d(matrice_exemple)

    # Exemple image (décommenter si besoin)
    # image = charger_image_niveaux_de_gris("mon_image.png")
    # afficher_dft_fft_2d(image)
    # spectre_image = fft2d(image)
    # image_reconstruite = ifft2d(spectre_image)
    # sauver_image_niveaux_de_gris(image_reconstruite, "image_reconstruite.png")
