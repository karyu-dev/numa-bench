#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Benchmark NUMA d'algèbre linéaire dense pour investigation de régression.

Ce script autonome investigat l'anomalie de performance entre une machine de
test (AMD Ryzen 9 5900X, 1 socket) et un serveur de production NUMA multi-sockets
(Dual Xeon Gold 6154) sur des opérations d'algèbre linéaire denses de taille
~5500×5500 (`cov`, `sqrtm`, `inv`, `dot`).

Phases instrumentées (sélectionnables via `--phases`) :
    recon   — reconnaissance topologique CPU/NUMA/BLAS + auto-check SPD.
    threads — scaling du nombre de threads BLAS/LAPACK (threadpoolctl).
    numa    — modes d'affinité CPU : tous sockets / single-socket-local /
              cross-socket-remote (démonstration du coût NUMA).
    tech    — comparatif monolithique NumPy/SciPy vs Dask (chunked) vs Xarray.
    report  — synthèse riche + diagnostic automatique.

Contraintes respectées :
    * AUCUN sudo requis (espace utilisateur strict) ; l'affinité CPU passe par
      `os.sched_setaffinity` qui fonctionne sans root et tolère l'absence de
      `numactl`/`taskset`.
    * Matrices de test Symétriques Définies Positives (SPD) pour la stabilité
      numérique de `sqrtm` et `inv`.
    * First-touch NUMA : la matrice est générée APRÈS définition de l'affinité
      afin que les pages mémoire soient allouées sur le socket local (essentiel
      pour isoler l'effet NUMA).
    * Backend BLAS détecté dynamiquement via `threadpoolctl`, permettant un A/B
      OpenBLAS vs MKL en changeant simplement d'environnement conda.

Auteurs : généré pour l'investigation HPC de régression NUMA.
Licence : MIT.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import re
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import psutil
import threadpoolctl
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# SciPy : linéaire nécessaire (sqrtm, inv), géré explicitement.
try:
    from scipy import linalg as splinalg

    HAS_SCIPY = True
except ImportError:  # pragma: no cover - reported proprement au lancement
    HAS_SCIPY = False

# Dask / Xarray : optionnels (phase tech). Auto-skip avec avertissement si absents.
try:
    import dask
    import dask.array as da

    HAS_DASK = True
except ImportError:  # pragma: no cover
    HAS_DASK = False

try:
    import xarray as xr

    HAS_XARRAY = True
except ImportError:  # pragma: no cover
    HAS_XARRAY = False


# ============================================================================
# Constantes
# ============================================================================

console: Console = Console()
"""Console rich globale pour tout le rendu terminal."""

PHASES_VALIDES: tuple[str, ...] = ("recon", "threads", "numa", "tech", "report")
"""Noms de phases acceptés en CLI."""

OBLIGATOIRES: tuple[str, ...] = ("numpy", "scipy", "threadpoolctl", "psutil", "rich")
"""Dépendances non négociables (Dask/Xarray sont optionnels)."""

OPS_LIN: tuple[str, ...] = ("dot", "cov", "inv", "sqrtm")
"""Opérations d'algèbre linéaire benchmarkées."""

# Comptes FLOP approximatifs (en unités elementaires) pour GFLOP/s effectif.
# References usuelles : matmul 2n³ ; inv (getrf+getri) ~2.33n³ ; cov dominé par
# le produit X@X^T -> 2n³. sqrtm (Schur non-symétrique) n'a pas de compte simple.
FLOPS_PAR_OP: dict[str, float | None] = {
    "dot": 2.0,
    "cov": 2.0,
    "inv": 2.33,
    "sqrtm": None,
}


# ============================================================================
# Exceptions personnalisées
# ============================================================================


class BenchError(Exception):
    """Erreur de base pour le benchmark (racine commune)."""


class AllocationMemoireError(BenchError):
    """Levée quand l'allocation cible dépasse le budget mémoire prudent."""


class DependanceManquanteError(BenchError):
    """Levée quand une dépendance Python obligatoire est absente."""


class NonConvergenceError(BenchError):
    """Levée quand une opération numérique ne converge pas ou perd la propriété
    attendue (ex: `sqrtm` produit une racine dont le carré s'écarte trop)."""


# ============================================================================
# Types de données
# ============================================================================


@dataclass
class Topologie:
    """Instantané de la topologie matérielle détectée au lancement.

    Attributes
    ----------
    modele_cpu : str
        Chaîne marketing du modèle CPU (ex: "AMD Ryzen 9 5900X").
    cœurs_physiques : int
        Nombre de cœurs physiques disponibles dans l'affinité courante.
    cœurs_logiques : int
        Nombre de threads logiques accessibles (`os.cpu_count() borné par
        l'affinité`).
    n_sockets : int
        Nombre de nœuds NUMA (= nombre de sockets sur la plupart des systèmes).
    cpus_par_noeud : dict[int, list[int]]
        Mappage indice_noeud -> liste triée des CPU IDs de ce nœud NUMA.
    distances_numa : dict[int, list[int]]
        Mappage indice_noeud -> liste des distances NUMA (10 = local).
    backend_blas : str
        Nom du backend BLAS détecté (ex: "openblas", "mkl").
    version_blas : str
        Version du backend BLAS.
    clicher_blas : str
        Chemin de la bibliothèque BLAS utilisée.
    n_threads_blas : int
        Nombre de threads BLAS actifs à l'instant de la détection.
    ram_totale_mib : float
        RAM physique totale en MiB.
    ram_disponible_mib : float
        RAM disponible (libre + récupérable) en MiB.
    """

    modele_cpu: str = "inconnu"
    cœurs_physiques: int = 1
    cœurs_logiques: int = 1
    n_sockets: int = 1
    cpus_par_noeud: dict[int, list[int]] = field(default_factory=dict)
    distances_numa: dict[int, list[int]] = field(default_factory=dict)
    backend_blas: str = "inconnu"
    version_blas: str = "inconnu"
    clicher_blas: str = "inconnu"
    n_threads_blas: int = 1
    ram_totale_mib: float = 0.0
    ram_disponible_mib: float = 0.0


@dataclass
class ResultatMesure:
    """Résultat d'une mesure de timing pour une opération unique.

    Attributes
    ----------
    op : str
        Nom de l'opération (`dot`, `cov`, `inv`, `sqrtm`).
    dtype : str
        Nom du dtype numpy (`float32`/`float64`).
    n : int
        Dimension de la matrice carrée.
    mode : str
        Étiquette du mode/test (ex: "threads:36", "numa:single-socket-local").
    wall_s : float
        Temps écoulé réel médian (secondes).
    wall_iqr_s : float
        Écart interquartile du temps wall (secondes).
    cpu_s : float
        Temps CPU total (user+sys) médian (secondes).
    pic_rss_mib : float
        Pic de résident-set-size du processus (MiB).
    gflops : float | None
        Performance en GFLOP/s effectif, ou None si non applicable (sqrtm).
    speedup_vs_1thr : float | None
        Accélération relative au run à 1 thread (phase threads uniquement).
    efficacite_pct : float | None
        Efficacité parallèle = speedup / n_threads × 100 (%).
    n_threads : int | None
        Nombre de threads BLAS appliqués pendant la mesure.
    extra : dict[str, Any]
        Champs additionnels libres (ex: chunks Dask).
    """

    op: str
    dtype: str
    n: int
    mode: str
    wall_s: float = 0.0
    wall_iqr_s: float = 0.0
    cpu_s: float = 0.0
    pic_rss_mib: float = 0.0
    gflops: float | None = None
    speedup_vs_1thr: float | None = None
    efficacite_pct: float | None = None
    n_threads: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# ============================================================================
# Dépendances
# ============================================================================


def verifier_dependances() -> None:
    """Vérifie les dépendances obligatoires et lève une exception claire.

    Raises
    ------
    DependanceManquanteError
        Si une dépendance obligatoire n'est pas importable.
    """
    manquantes: list[str] = []
    for nom, dispo in (
        ("numpy", True),
        ("scipy", HAS_SCIPY),
        ("threadpoolctl", True),
        ("psutil", True),
        ("rich", True),
    ):
        if not dispo:
            manquantes.append(nom)
    if manquantes:
        raise DependanceManquanteError(
            "Dépendance(s) obligatoire(s) absente(s) : "
            + ", ".join(manquantes)
            + ". Installez-les dans le venv, ex : `mamba install "
            + " ".join(manquantes)
            + " -c conda-forge`."
        )


# ============================================================================
# Reconnaissance topologique (CPU / NUMA / BLAS)
# ============================================================================


def _parser_cpulist(chaine: str) -> list[int]:
    """Analyse une chaîne cpulist du style '0-3,8-11' en liste de CPU IDs.

    Parameters
    ----------
    chaine : str
        Contenu d'un fichier `/sys/devices/system/node/nodeX/cpulist`.

    Returns
    -------
    list[int]
        Liste triée croissante des identifiants CPU.
    """
    cpus: list[int] = []
    for bloc in chaine.strip().split(","):
        if not bloc:
            continue
        if "-" in bloc:
            debut, fin = bloc.split("-", 1)
            cpus.extend(range(int(debut), int(fin) + 1))
        else:
            cpus.append(int(bloc))
    return sorted(set(cpus))


def _lire_fichier_sys(chemin: str) -> str | None:
    """Lit un fichier /sys et renvoie son contenu textuel, ou None si absent."""
    try:
        with open(chemin, "r", encoding="utf-8") as desc:
            return desc.read()
    except OSError:
        return None


def detecter_topologie() -> Topologie:
    """Détecte la topologie CPU/NUMA/BLAS/RAM sans aucun privilège root.

    Reads `/sys/devices/system/node/...` pour le NUMA, `/proc/cpuinfo` pour le
    modèle CPU, `threadpoolctl` pour le backend BLAS, et `psutil` pour la RAM.

    Returns
    -------
    Topologie
        Instantané peuplé de la topologie détectée. Lève jamais (valeurs par
        défaut robustes).
    """
    topo = Topologie()

    # --- Modèle CPU (premier cœur suffit, hypothèse homogène)
    modele = _lire_fichier_sys("/proc/cpuinfo")
    if modele is not None:
        for ligne in modele.splitlines():
            if ligne.lower().startswith("model name"):
                topo.modele_cpu = ligne.split(":", 1)[1].strip()
                break

    # --- Cœurs physiques et logiques observables
    topo.cœurs_physiques = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    topo.cœurs_logiques = len(os.sched_getaffinity(0)) or os.cpu_count() or 1

    # --- Nœuds NUMA (dossiers /sys/devices/system/node/nodeN)
    base_numa = "/sys/devices/system/node"
    noeuds: list[int] = []
    if os.path.isdir(base_numa):
        for entree in sorted(os.listdir(base_numa)):
            m = re.match(r"node(\d+)$", entree)
            if m and os.path.isdir(os.path.join(base_numa, entree)):
                noeuds.append(int(m.group(1)))
    if not noeuds:
        # Pas d'info NUMA -> on suppose un seul nœud couvrant tous les cœurs.
        noeuds = [0]
        topo.cpus_par_noeud[0] = list(range(topo.cœurs_logiques))
        topo.distances_numa[0] = [10]
    else:
        for idx in noeuds:
            cps = _lire_fichier_sys(f"{base_numa}/node{idx}/cpulist")
            dist = _lire_fichier_sys(f"{base_numa}/node{idx}/distance")
            topo.cpus_par_noeud[idx] = _parser_cpulist(cps) if cps else []
            if dist:
                topo.distances_numa[idx] = [int(x) for x in dist.split()]
            else:
                topo.distances_numa[idx] = [10] * len(noeuds)
    topo.n_sockets = len(noeuds)

    # --- Backend BLAS via threadpoolctl (SOTA, officiel NumPy/SciPy)
    infos = threadpoolctl.threadpool_info()
    if infos:
        # On privilégie un BLAS ; sinon le premier pool rencontré.
        blas = next((i for i in infos if i.get("user_api") == "blas"), infos[0])
        topo.backend_blas = blas.get("internal_api", "inconnu")
        topo.version_blas = str(blas.get("version", "inconnu"))
        topo.clicher_blas = blas.get("filepath", "inconnu")
        topo.n_threads_blas = int(blas.get("num_threads", 1))
    else:
        topo.backend_blas = "aucun-detecté"
        topo.version_blas = "n/a"
        topo.clicher_blas = "n/a"
        topo.n_threads_blas = 1

    # --- RAM via psutil
    mem = psutil.virtual_memory()
    topo.ram_totale_mib = mem.total / (1024 * 1024)
    topo.ram_disponible_mib = mem.available / (1024 * 1024)

    return topo


def afficher_topologie(topo: Topologie) -> None:
    """Affiche un panneau rich résumant la topologie détectée."""
    lignes = Text()
    lignes.append(f"Modèle CPU        : {topo.modele_cpu}\n", style="bold")
    lignes.append(f"Cœurs physiques   : {topo.cœurs_physiques}\n")
    lignes.append(f"Cœurs logiques    : {topo.cœurs_logiques}  (affinité courante)\n")
    lignes.append(f"Sockets / NUMA    : {topo.n_sockets}\n", style="cyan")
    for idx, cps in topo.cpus_par_noeud.items():
        dist = topo.distances_numa.get(idx, [])
        premier = cps[0] if cps else "?"
        dernier = cps[-1] if cps else "?"
        lignes.append(
            f"  node{idx} : {len(cps):>3} cœurs  [{premier}..{dernier}]"
            f"  distances={dist}\n"
        )
    lignes.append("\n")
    lignes.append(f"Backend BLAS      : {topo.backend_blas}", style="bold green")
    lignes.append(f"  v{topo.version_blas}\n")
    lignes.append(f"Bibliothèque       : {topo.clicher_blas}\n", style="dim")
    lignes.append(f"Threads BLAS       : {topo.n_threads_blas}\n")
    lignes.append("\n")
    lignes.append(f"RAM totale         : {topo.ram_totale_mib:,.0f} MiB\n")
    lignes.append(
        f"RAM disponible     : {topo.ram_disponible_mib:,.0f} MiB\n", style="green"
    )
    console.print(
        Panel(
            lignes,
            title="[bold]Reconnaissance topologique[/bold]",
            box=box.ROUNDED,
            border_style="blue",
            expand=False,
        )
    )


# ============================================================================
# Affinité CPU (user-space, tolérant à l'absence de numactl/taskset)
# ============================================================================


@contextmanager
def masque_affinite(cpus: Iterable[int]):
    """Context manager qui restreint l'affinité du processus courant à un masque,
    puis restaure l'affinité précédente à la sortie.

    Parameters
    ----------
    cpus : Iterable[int]
        Identifiants CPU autorisés pendant le contexte.

    Yields
    ------
    None

    Notes
    -----
    Utilise `os.sched_setaffinity` qui ne nécessite AUCUN privilège root pour
    réduire l'ensemble autorisé (restreindre est toujours permis en user-space).
    """
    ancien = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, set(cpus))
        yield
    finally:
        os.sched_setaffinity(0, ancien)


# ============================================================================
# Génération de matrices SPD (Stabilité numérique + First-touch NUMA)
# ============================================================================


def generer_matrice_spd(n: int, dtype: np.dtype, graine: int = 42, alpha: float | None = None) -> np.ndarray:
    """Génère une matrice carrée Symétrique Définie Positive (SPD) de taille n.

    Construction : `M = A·Aᵀ + α·I` avec A aléatoire gaussien (standard normal),
    puis symétrisation explicite `M := (M + Mᵀ)/2` pour garantir une symétrie
    bit-à-bit (essentiel pour la stabilité de `scipy.linalg.sqrtm`). Le α par
    défaut est adaptatif (~1 % de la trace moyenne) afin de maintenir un
    conditionnement raisonnable (λ_min confortablement positif) quelque soit n.

    Le first-touch NUMA : cette fonction DOIT être appelée APRÈS avoir positionné
    l'affinité via `masque_affinite` (ou `os.sched_setaffinity`) : la création du
    tableau numpy et son remplissage aléatoire déclenchent l'allocation des pages
    mémoire sur le socket où s'exécutent les threads « first-touch ».

    Parameters
    ----------
    n : int
        Dimension de la matrice carrée (M ∈ ℝ^{n×n}).
    dtype : np.dtype
        Type de donnée cible (`np.float32` ou `np.float64`).
    graine : int, optional
        Graine du générateur aléatoire (reproductibilité), par défaut 42.
    alpha : float | None, optional
        Régularisation diagonale explicite. Si None, α adaptatif.

    Returns
    -------
    np.ndarray
        Matrice SPD de forme (n, n) dans le dtype demandé.

    Raises
    ------
    ValueError
        Si n <= 0 ou dtype non flottant.
    """
    if n <= 0:
        raise ValueError(f"La dimension n doit être > 0 ( reçu {n}).")
    if not np.issubdtype(dtype, np.floating):
        raise ValueError(f"Le dtype doit être flottant ( reçu {dtype}).")

    rng = np.random.default_rng(graine)
    # Génération en float64 puis cast : garantir une SPD de bonne qualité numérique
    # avant la perte de précision liée au cast float32.
    A = rng.standard_normal((n, n))  # float64
    M = A @ A.T  # SPD par construction (spectre ≥ 0)
    if alpha is None:
        # α adaptatif : ~1 % de la diagonale moyenne -> cond ~ quelques centaines.
        alpha = max(1.0, 0.01 * float(np.trace(M) / n))
    M = M + alpha * np.eye(n)
    M = (M + M.T) * 0.5  # symétrisation exacte (annule l'asymétrie numérique)
    return M.astype(dtype, copy=False)


def verifier_spd(M: np.ndarray, tol: float = 1e-6) -> None:
    """Vérifie qu'une matrice est bien SPD pour le reporting/préconditionnement.

    Calcule les valeurs propres (via `np.linalg.eigvalsh`, stable pour matrices
    symétriques) et lève si la plus petite valeur propre n'est pas nettement
    positive.

    Parameters
    ----------
    M : np.ndarray
        Matrice candidate.
    tol : float
        Seuil relatif sur λ_min / max(1, λ_max) en dessous duquel on rejette.

    Raises
    ------
    NonConvergenceError
        Si M n'est manifestement pas SPD (Δ numérique trop important).
    """
    try:
        eig = np.linalg.eigvalsh(M.astype(np.float64, copy=False))
    except np.linalg.LinAlgError as exc:
        raise NonConvergenceError(
            "Échec du calcul des valeurs propres pour la vérification SPD."
        ) from exc
    lam_min = float(eig[0])
    lam_max = float(eig[-1])
    if lam_min < tol * max(1.0, lam_max):
        raise NonConvergenceError(
            f"La matrice n'est pas suffisamment définie positive : "
            f"λ_min={lam_min:.3e}  λ_max={lam_max:.3e}  (λ_min/λ_max="
            f"{(lam_min / max(1e-300, lam_max)):.3e}). Augmentez α."
        )


def budget_memoire_estime(n: int, dtype: np.dtype, facteur_tampons: float = 4.0) -> float:
    """Estime le pic mémoire pour une opération d'algèbre linéaire sur une
    matrice n×n.

    Parameters
    ----------
    n : int
        Dimension de la matrice.
    dtype : np.dtype
        Précision de la matrice.
    facteur_tampons : float
        Multiplicateur de sécurité couvrant matrice d'entrée + sorties +
        temporaires internes (BLAS/LAPACK allouent des copies).

    Returns
    -------
    float
        Pic RSS estimé en MiB.
    """
    octets_par_elem = np.dtype(dtype).itemsize
    # Une matrice n×n + au moins une sortie + temporaires BLAS (ex: inv alloue
    # un pivot + une copie ; sqrtm une factorisation de Schur + complexe...).
    return (n * n * octets_par_elem * facteur_tampons) / (1024 * 1024)


def controler_memoire(topo: Topologie, n: int, dtype: np.dtype, facteur: float = 4.0, seuil_pct: float = 0.90) -> None:
    """Lève `AllocationMemoireError` si la consommation estimée dépasse le seuil
    prudent de la RAM disponible.

    Parameters
    ----------
    topo : Topologie
        Topologie détectée (utilise `ram_disponible_mib`).
    n : int
        Dimension de la matrice.
    dtype : np.dtype
        Précision.
    facteur : float
        Multiplicateur de tampons (cf. `budget_memoire_estime`).
    seuil_pct : float
        Fraction de la RAM disponible au-delà de laquelle on refuse (défaut 90%).

    Raises
    ------
    AllocationMemoireError
        Si le pic estimé dépasse `seuil_pct * ram_disponible`.
    """
    pic_estime = budget_memoire_estime(n, dtype, facteur)
    budget = topo.ram_disponible_mib * seuil_pct
    if pic_estime > budget:
        raise AllocationMemoireError(
            f"Pic mémoire estimé ~{pic_estime:,.0f} MiB > budget prudent "
            f"{budget:,.0f} MiB ({seuil_pct:.0%} de {topo.ram_disponible_mib:,.0f} "
            f"MiB disponibles). Réduisez n ou utilisez float32 / Dask."
        )


# ============================================================================
# Opérations d'algèbre linéaire (wrappers typés + contrôles)
# ============================================================================


def op_dot(M: np.ndarray) -> np.ndarray:
    """Produit matriciel dense `M @ M` (BLAS via numpy)."""
    return M @ M


def op_cov(M: np.ndarray) -> np.ndarray:
    """Matrice de covariance empirique `np.cov(M, rowvar=True)`.

    Notes
    -----
    Pour M (n,n) traite chaque ligne comme une variable et chaque colonne comme
    une observation -> O(n³) dominé par le produit `X·Xᵀ`.
    """
    return np.cov(M, rowvar=True)


def op_inv(M: np.ndarray) -> np.ndarray:
    """Inverse dense `scipy.linalg.inv(M)` (LAPACK getrf+getri)."""
    if not HAS_SCIPY:
        raise DependanceManquanteError("scipy.linalg requis pour op_inv().")
    return splinalg.inv(M, overwrite_a=False)


def op_sqrtm(M: np.ndarray) -> np.ndarray:
    """Racine matricielle principale `scipy.linalg.sqrtm(M)` (Schur).

    Raises
    ------
    NonConvergenceError
        Si la racine est complexe (spectre inattendu) ou si `||(sqrtm(M))² -
        M||/||M||` dépasse la tolérance (indicateur de divergence algorithmique).
    """
    if not HAS_SCIPY:
        raise DependanceManquanteError("scipy.linalg requis pour op_sqrtm().")
    R = splinalg.sqrtm(M)
    if np.iscomplexobj(R):
        if np.max(np.abs(R.imag)) > 1e-3 * max(1.0, np.max(np.abs(R))):
            # M censée être SPD => racine réelle. Écart imaginé = alerte.
            raise NonConvergenceError(
                "sqrtm a produit une matrice complexe significative (partie "
                f"imaginaire ~{np.max(np.abs(R.imag)):.3e}) : M n'est pas SPD."
            )
        R = R.real
    # Contrôle de cohérence : ||R² - M|| / ||M||
    err = float(np.linalg.norm(R @ R - M) / np.linalg.norm(M))
    if err > 1e-3:
        raise NonConvergenceError(
            f"sqrtm non convergé : ||R²-M||/||M|| = {err:.3e} > 1e-3."
        )
    return R


OP_FUNCS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "dot": op_dot,
    "cov": op_cov,
    "inv": op_inv,
    "sqrtm": op_sqrtm,
}


# ============================================================================
# Mesure de performance (timing + pic RSS via thread psutil)
# ============================================================================


class MoniteurMemoire:
    """Surveille en arrière-plan le pic de RSS du processus courant.

    Un thread daemon échantillonne `psutil.Process().memory_info().rss` à
    intervalle régulier et conserve le maximum. Faible coût, précision
    suffisante pour repérer les grosses allocations.

    Parameters
    ----------
    intervalle_s : float
        Période d'échantillonnage (s). Défaut 0.02 s (50 Hz).
    """

    def __init__(self, intervalle_s: float = 0.02) -> None:
        self._proc = psutil.Process()
        self._intervalle = intervalle_s
        self._pic = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def demarrer(self) -> "MoniteurMemoire":
        """Lance le thread de surveillance."""
        self._pic = self._proc.memory_info().rss
        self._thread = threading.Thread(target=self._boucler, daemon=True)
        self._thread.start()
        return self

    def _boucler(self) -> None:
        while not self._stop.is_set():
            try:
                rss = self._proc.memory_info().rss
            except psutil.NoSuchProcess:  # pragma: no cover
                break
            if rss > self._pic:
                self._pic = rss
            self._stop.wait(self._intervalle)

    def arreter(self) -> int:
        """Arrête le thread et renvoie le pic RSS en octets."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        return self._pic


def _evacuer_cache_memoire() -> None:
    """Éviction (légère) du cache entre deux runs pour la répétabilité.

    Touche un tableau de taille ~2× le LLC typique (~64 MiB conservateur). Pour
    n grand (≥ ~1000), la matrice (~ MiB→GiB) dépasse déjà largement le L3, donc
    la majorité des opérations sont memory-bound par construction ; cet appel
    vise surtout la cohérence des petites mesures (phase threads).
    """
    taille = 64 * 1024 * 1024  # 64 MiB -> ~2x L3 typique grand-serveur
    try:
        tampon = np.empty(taille, dtype=np.uint8)
        # Toucher une adresse par page (summation évite l'élimination dead-store)
        int(np.sum(tampon[::4096]))
    except MemoryError:
        # RAM tendue : on saute l'éviction (mesure légèrement optimistic).
        pass


def _mediane_iqr(valeurs: list[float]) -> tuple[float, float]:
    """Calcule (médiane, écart interquartile) d'une liste de réels."""
    if not valeurs:
        return 0.0, 0.0
    s = sorted(valeurs)
    n = len(s)
    med = s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    if n >= 4:
        q1 = s[n // 4]
        q3 = s[(3 * n) // 4]
        iqr = q3 - q1
    else:
        iqr = 0.0
    return med, iqr


def mesurer(
    fonction: Callable[[np.ndarray], np.ndarray],
    M: np.ndarray,
    repeats: int = 3,
    warmup: int = 1,
    evict_cache: bool = True,
    intervalle: float = 0.02,
) -> tuple[float, float, float, float]:
    """Mesure reproductible du temps wall, temps CPU et pic RSS d'une opération.

    Parameters
    ----------
    fonction : callable
        Opération à mesurer (ex: `op_dot`).
    M : np.ndarray
        Matrice d'entrée.
    repeats : int
        Nombre de runs chronométrés.
    warmup : int
        Executions préalables non chronométrées (稳定性 threadpool/cache).
    evict_cache : bool
        Évict le cache de données entre runs si True.
    intervalle : float
        Période d'échantillonnage RSS (s).

    Returns
    -------
    tuple[float, float, float, float]
        (wall_medianne_s, wall_iqr_s, cpu_medianne_s, pic_rss_mib)
    """
    for _ in range(max(0, warmup)):
        fonction(M)
    if evict_cache:
        _evacuer_cache_memoire()

    walls: list[float] = []
    cpus: list[float] = []
    moniteur = MoniteurMemoire(intervalle)
    moniteur.demarrer()
    try:
        for _ in range(max(1, repeats)):
            t0 = time.perf_counter()
            c0 = time.process_time()
            fonction(M)
            c1 = time.process_time()
            t1 = time.perf_counter()
            walls.append(t1 - t0)
            cpus.append(c1 - c0)
            if evict_cache:
                _evacuer_cache_memoire()
    finally:
        pic_octets = moniteur.arreter()
    med_wall, iqr_wall = _mediane_iqr(walls)
    med_cpu, _ = _mediane_iqr(cpus)
    return med_wall, iqr_wall, med_cpu, pic_octets / (1024 * 1024)


def gflops_effectif(op: str, n: int, wall_s: float) -> float | None:
    """Calcule le GFLOP/s effectif d'une opération connaissant son compte FLOP.

    Parameters
    ----------
    op : str
        Nom de l'opération.
    n : int
        Dimension de la matrice (carrée n×n).
    wall_s : float
        Temps wall (s) mesuré.

    Returns
    -------
    float | None
        GFLOP/s = (compte_flop × n³) / wall_s / 1e9, ou None si inapplicable
        (sqrtm) ou si wall_s ≤ 0.
    """
    coef = FLOPS_PAR_OP.get(op, None)
    if coef is None or wall_s is None or wall_s <= 0.0:
        return None
    return (coef * (n ** 3)) / wall_s / 1e9


# ============================================================================
# Liste de threads "auto" (pivots physiques/logiques + puissance de 2)
# ============================================================================


def liste_threads_auto(topo: Topologie) -> list[int]:
    """Génère une liste de compteurs de threads pertinente pour la machine.

    Stratégie : inclut les puissances de 2, le nombre de cœurs physiques, la
    moitié, et le nombre de threads logiques — borné par `cœurs_logiques`.

    Returns
    -------
    list[int]
        Liste triée croissante, dédoublonnée, d'entiers ≥ 1.
    """
    phys = max(1, topo.cœurs_physiques)
    logi = max(1, topo.cœurs_logiques)
    candidats: set[int] = {1, 2}
    candidats.update(2 ** k for k in range(1, 6) if (2 ** k) <= logi)
    candidats.add(phys)
    candidats.add(max(1, phys // 2))
    candidats.add(logi)
    return sorted(c for c in candidats if 1 <= c <= logi)


# ============================================================================
# Phase : reconnaissance (recon)
# ============================================================================


def phase_recon(n: int, dtype: np.dtype) -> tuple[Topologie, None]:
    """Phase de reconnaissance : détecte et affiche la topologie + valide que
    la matrice SPD cible tient en mémoire et est bien SPD.

    Parameters
    ----------
    n : int
        Dimension de la matrice cible.
    dtype : np.dtype
        Précision cible.

    Returns
    -------
    tuple[Topologie, None]
        La topologie détectée (pas de résultats mesurés dans cette phase).
    """
    verifier_dependances()
    topo = detecter_topologie()
    afficher_topologie(topo)
    controler_memoire(topo, n, dtype, facteur=4.0)
    # Auto-check SPD sur un sous-échantillon (n entier serait coûteux ici).
    n_check = min(n, 512)
    M_check = generer_matrice_spd(n_check, dtype)
    verifier_spd(M_check, tol=1e-6)
    console.print(
        f"[green]OK[/green] Matrice SPD de contrôle ({n_check}×{n_check}, "
        f"{np.dtype(dtype).name}) générée et vérifiée (λ_min/λ_max > tol)."
    )
    console.print(
        f"[green]OK[/green] Budget mémoire pour n={n} {np.dtype(dtype).name}: "
        f"~{budget_memoire_estime(n, dtype):,.0f} MiB (estimation prudente ×4)."
    )
    return topo, None


# ============================================================================
# Phase : scaling threads BLAS/LAPACK (threads)
# ============================================================================


def phase_threads(
    topo: Topologie,
    n: int,
    dtype: np.dtype,
    ops: list[str],
    threads_liste: list[int],
    repeats: int,
    warmup: int,
    evict_cache: bool = True,
) -> list[ResultatMesure]:
    """Phase de scaling du nombre de threads BLAS/LAPACK via `threadpoolctl`.

    Constraints numériques
    ----------------------
    * La matrice SPD est générée AVANT les runs, sur l'affinité courante (first-
      touch constant sur toute la phase -> on isole l'effet threads).
    * Pour chaque (op, n_threads), on fixe le pool BLAS avec
      `threadpoolctl.threadpool_limits(n_threads)` (SOTA, officiel NumPy/SciPy),
      supérieur aux variables d'environnement car il agit sur les pools déjà
      chargés et évite les conflits nested-OMP.

    Returns
    -------
    list[ResultatMesure]
        Résultats triés par (op, dtype, n_threads).
    """
    resultats: list[ResultatMesure] = []
    M = generer_matrice_spd(n, dtype)

    # Référence à 1 thread pour calculer speedup / efficacité.
    ref_wall: dict[str, float] = {}

    console.print(
        Panel.fit(
            "[bold]Scaling des threads BLAS/LAPACK[/bold]\n"
            f"n={n}  dtype={np.dtype(dtype).name}  ops={ops}\n"
            f"threads testés : {threads_liste}",
            border_style="magenta",
        )
    )

    for op in ops:
        if op not in OP_FUNCS:
            continue
        for nt in threads_liste:
            with threadpoolctl.threadpool_limits(limits=nt):
                wall, iqr, cpu, pic = mesurer(
                    OP_FUNCS[op], M, repeats=repeats, warmup=warmup,
                    evict_cache=evict_cache,
                )
            gf = gflops_effectif(op, n, wall)
            if nt == 1:
                ref_wall[op] = wall
            speedup = (ref_wall.get(op, wall) / wall) if op in ref_wall else None
            eff = (speedup / nt * 100.0) if (speedup is not None and nt > 0) else None
            r = ResultatMesure(
                op=op,
                dtype=np.dtype(dtype).name,
                n=n,
                mode=f"threads:{nt}",
                wall_s=wall,
                wall_iqr_s=iqr,
                cpu_s=cpu,
                pic_rss_mib=pic,
                gflops=gf,
                speedup_vs_1thr=speedup,
                efficacite_pct=eff,
                n_threads=nt,
                extra={"backend": topo.backend_blas},
            )
            resultats.append(r)
            gf_str = f"{gf:6.2f}" if gf is not None else "     —"
            console.print(
                f"  {op:<6} thr={nt:>3}  wall={wall:7.3f}s ±{iqr:.3f}  "
                f"cpu={cpu:7.3f}s  GF:{gf_str}"
                + (f"  speedup={speedup:.2f}x (eff {eff:.0f}%)" if speedup else "")
            )
    return resultats


# ============================================================================
# Phase : affinité NUMA (numa)
# ============================================================================


def _cœurs_noeud(topo: Topologie, idx: int) -> list[int]:
    """Renvoie la liste des cœurs d'un nœud NUMA, ou [] si absent."""
    return list(topo.cpus_par_noeud.get(idx, []))


def phase_numa(
    topo: Topologie,
    n: int,
    dtype: np.dtype,
    ops: list[str],
    n_threads_opt: int | None,
    repeats: int,
    warmup: int,
    evict_cache: bool = True,
) -> list[ResultatMesure]:
    """Phase d'affinité NUMA : démontre le coût d'accès cross-socket.

    Modes testés (si topologie multi-socket) :
        all-sockets         : aucune restriction (exécution par défaut).
        single-socket-local : first-touch + exécution sur le nœud 0.
        cross-socket-remote : first-touch sur le nœud 0, exécution sur le nœud 1
                              -> la matrice est entièrement « distante » (pire cas).

    Sur une machine mono-socket, les modes single/cross sont équivalents à
    all-sockets ; le mode cross est sauté avec un avertissement (aucun socket
    distant).

    Parameters
    ----------
    n_threads_opt : int | None
        Nombre de threads BLAS appliqué pendant la phase (ex: meilleur de la
        phase threads). Si None, on garde le défaut courant.

    Returns
    -------
    list[ResultatMesure]
    """
    resultats: list[ResultatMesure] = []
    multi = topo.n_sockets >= 2

    console.print(
        Panel.fit(
            "[bold]Affinité NUMA[/bold]\n"
            f"sockets={topo.n_sockets}  n={n}  dtype={np.dtype(dtype).name}\n"
            + ("Machine multi-sockets : 3 modes comparés." if multi else
               "Machine mono-socket : seul 'all-sockets' est pertinent."),
            border_style="yellow",
        )
    )

    if n_threads_opt is None:
        n_threads_opt = topo.cœurs_physiques
    limites_threads = threadpoolctl.threadpool_limits(limits=n_threads_opt)

    # --- Mode (a) all-sockets
    with limites_threads:
        M_all = generer_matrice_spd(n, dtype)  # first-touch sur affinité courante
        for op in ops:
            if op not in OP_FUNCS:
                continue
            wall, iqr, cpu, pic = mesurer(
                OP_FUNCS[op], M_all, repeats=repeats, warmup=warmup,
                evict_cache=evict_cache,
            )
            resultats.append(ResultatMesure(
                op=op, dtype=np.dtype(dtype).name, n=n,
                mode="numa:all-sockets", wall_s=wall, wall_iqr_s=iqr,
                cpu_s=cpu, pic_rss_mib=pic, gflops=gflops_effectif(op, n, wall),
                n_threads=n_threads_opt, extra={"backend": topo.backend_blas},
            ))
        console.print(f"  [green]all-sockets[/green] : {len(ops)} ops mesurées.")

    if not multi:
        console.print(
            "  [yellow]skip[/yellow] single/cross-socket : machine mono-socket."
        )
        return resultats

    noeud0 = _cœurs_noeud(topo, 0)
    noeud1 = _cœurs_noeud(topo, 1)
    if not noeud0 or not noeud1:
        console.print("  [red]skip[/red] : mapping nœud(s) illisible.")
        return resultats

    # --- Mode (b) single-socket-local : first-touch + run sur nœud 0
    with masque_affinite(noeud0), threadpoolctl.threadpool_limits(limits=n_threads_opt):
        M_loc = generer_matrice_spd(n, dtype)  # first-touch sur nœud 0
        for op in ops:
            if op not in OP_FUNCS:
                continue
            wall, iqr, cpu, pic = mesurer(
                OP_FUNCS[op], M_loc, repeats=repeats, warmup=warmup,
                evict_cache=evict_cache,
            )
            resultats.append(ResultatMesure(
                op=op, dtype=np.dtype(dtype).name, n=n,
                mode="numa:single-socket-local", wall_s=wall, wall_iqr_s=iqr,
                cpu_s=cpu, pic_rss_mib=pic, gflops=gflops_effectif(op, n, wall),
                n_threads=n_threads_opt, extra={"backend": topo.backend_blas},
            ))
        console.print(
            f"  [green]single-socket-local[/green] (node0, {len(noeud0)} cœurs) "
            f": {len(ops)} ops mesurées."
        )

    # --- Mode (c) cross-socket-remote : first-touch sur nœud 0, run sur nœud 1
    # On génère d'abord sur nœud 0 (first-touch local), puis on bascule
    # l'affinité vers le nœud 1 pour la mesure : la matrice résidant sur la
    # mémoire du nœud 0, tous les accès proviennent du nœud 1 via l'interconnect
    # (UPI/QPI) -> démontre la pénalité NUMA pure.
    with masque_affinite(noeud0):
        M_rmt = generer_matrice_spd(n, dtype)  # first-touch nœud 0
    with masque_affinite(noeud1), threadpoolctl.threadpool_limits(limits=n_threads_opt):
        for op in ops:
            if op not in OP_FUNCS:
                continue
            wall, iqr, cpu, pic = mesurer(
                OP_FUNCS[op], M_rmt, repeats=repeats, warmup=warmup,
                evict_cache=evict_cache,
            )
            resultats.append(ResultatMesure(
                op=op, dtype=np.dtype(dtype).name, n=n,
                mode="numa:cross-socket-remote", wall_s=wall, wall_iqr_s=iqr,
                cpu_s=cpu, pic_rss_mib=pic, gflops=gflops_effectif(op, n, wall),
                n_threads=n_threads_opt, extra={"backend": topo.backend_blas},
            ))
        console.print(
            f"  [green]cross-socket-remote[/green] (run sur node1, données sur "
            f"node0) : {len(ops)} ops mesurées."
        )
    return resultats


# ============================================================================
# Phase : comparatif technologique monolithique vs Dask/Xarray (tech)
# ============================================================================


def _dask_dot(M: np.ndarray, chunks: int, workers: int) -> np.ndarray:
    """Produit matriciel via dask.array (scheduler threads in-process)."""
    D = da.from_array(M, chunks=(chunks, chunks))
    P = D @ D
    return P.compute(scheduler="threads", num_workers=workers)


def _dask_cov(M: np.ndarray, chunks: int, workers: int) -> np.ndarray:
    """Covariance via dask : recentrage par blocs puis produit `X@Xᵀ`."""
    D = da.from_array(M, chunks=(chunks, chunks))
    # recentrage par ligne (axis=1 = observations)
    mu = D.mean(axis=1, keepdims=True)
    Xc = D - mu
    C = (Xc @ Xc.T) / max(1, (M.shape[1] - 1))
    return C.compute(scheduler="threads", num_workers=workers)


def _xarray_dot(M: np.ndarray, chunks: int, workers: int) -> np.ndarray:
    """Produit matriciel via xarray (wrappant dask)."""
    if not HAS_XARRAY:
        raise DependanceManquanteError("xarray requis pour le mode tech xarray.")
    da_x = xr.DataArray(M, dims=("i", "j")).chunk({"i": chunks, "j": chunks})
    P = da_x.dot(da_x)
    return P.compute(scheduler="threads", num_workers=workers)  # type: ignore[attr-defined]


def phase_tech(
    topo: Topologie,
    n: int,
    dtype: np.dtype,
    n_threads_opt: int | None,
    dask_chunks: list[int],
    repeats: int,
    warmup: int,
    evict_cache: bool = True,
) -> list[ResultatMesure]:
    """Comparatif monolithique NumPy/SciPy vs Dask (chunked) vs Xarray-wrap.

    Notes
    -----
    * `dot` et `cov` sont parallélisables par blocs (Dask exploitable). En
      revanche `inv` et `sqrtm` ne sont pas parallélisables en chunks : elles
      exigent la matrice complète (factorisation globale). Le rapport le note
      explicitement : pour ces opérations, l'approche monolithique reste la
      SOTA.
    * Scheduler : `threads` in-process (pas de scheduler distribué, non utile
      sur une seule machine et ajoute un overhead de démarrage).

    Returns
    -------
    list[ResultatMesure]
    """
    resultats: list[ResultatMesure] = []
    if n_threads_opt is None:
        n_threads_opt = topo.cœurs_physiques

    console.print(
        Panel.fit(
            "[bold]Comparatif technologique NumPy vs Dask vs Xarray[/bold]\n"
            f"n={n}  dtype={np.dtype(dtype).name}  threads_blas={n_threads_opt}\n"
            f"dask chunks : {dask_chunks}",
            border_style="cyan",
        )
    )

    # Matrice partagée (SPD), first-touch sur l'affinité courante.
    M = generer_matrice_spd(n, dtype)

    # --- NumPy/SciPy monolithique (référence) — dot + cov seulement ici
    # (inv/sqrtm déjà couverts par les phases threads/numa)
    with threadpoolctl.threadpool_limits(limits=n_threads_opt):
        for op in ("dot", "cov"):
            wall, iqr, cpu, pic = mesurer(
                OP_FUNCS[op], M, repeats=repeats, warmup=warmup,
                evict_cache=evict_cache,
            )
            resultats.append(ResultatMesure(
                op=op, dtype=np.dtype(dtype).name, n=n, mode="tech:numpy",
                wall_s=wall, wall_iqr_s=iqr, cpu_s=cpu, pic_rss_mib=pic,
                gflops=gflops_effectif(op, n, wall), n_threads=n_threads_opt,
                extra={"backend": topo.backend_blas},
            ))
            console.print(
                f"  numpy  {op:<4}  wall={wall:7.3f}s  GF={gflops_effectif(op, n, wall):.2f}"
            )

    # --- Dask
    if not HAS_DASK:
        console.print(
            "  [yellow]skip[/yellow] dask/xarray : paquets absents "
            "(installer `dask`/`xarray` pour cette phase)."
        )
        return resultats

    for chunks in dask_chunks:
        # Taille de chunk bornée par n.
        c = min(chunks, n)
        for op in ("dot", "cov"):
            func = _dask_dot if op == "dot" else _dask_cov
            with threadpoolctl.threadpool_limits(limits=n_threads_opt):
                wall, iqr, cpu, pic = mesurer(
                    lambda Mloc, f=func, cc=c, w=n_threads_opt: f(Mloc, cc, w),
                    M, repeats=repeats, warmup=warmup,
                    evict_cache=evict_cache,
                )
            resultats.append(ResultatMesure(
                op=op, dtype=np.dtype(dtype).name, n=n, mode=f"tech:dask/chunk={c}",
                wall_s=wall, wall_iqr_s=iqr, cpu_s=cpu, pic_rss_mib=pic,
                gflops=gflops_effectif(op, n, wall), n_threads=n_threads_opt,
                extra={"backend": topo.backend_blas, "chunk": c},
            ))
            console.print(
                f"  dask   {op:<4} chunk={c:<5} wall={wall:7.3f}s  "
                f"GF={gflops_effectif(op, n, wall):.2f}"
            )

    # --- Xarray (wrap dask)
    if HAS_XARRAY:
        c = min(dask_chunks[0], n) if dask_chunks else n
        with threadpoolctl.threadpool_limits(limits=n_threads_opt):
            wall, iqr, cpu, pic = mesurer(
                lambda Mloc, f=_xarray_dot, cc=c, w=n_threads_opt: f(Mloc, cc, w),
                M, repeats=repeats, warmup=warmup,
                evict_cache=evict_cache,
            )
        resultats.append(ResultatMesure(
            op="dot", dtype=np.dtype(dtype).name, n=n, mode="tech:xarray",
            wall_s=wall, wall_iqr_s=iqr, cpu_s=cpu, pic_rss_mib=pic,
            gflops=gflops_effectif("dot", n, wall), n_threads=n_threads_opt,
            extra={"backend": topo.backend_blas, "chunk": c},
        ))
        console.print(
            f"  xarray dot    chunk={c:<5} wall={wall:7.3f}s  "
            f"GF={gflops_effectif('dot', n, wall):.2f}"
        )

    # Note applicative : inv/sqrtm non chunkables
    console.print(
        "  [dim]note : `inv` et `sqrtm` ne sont pas parallélisables par blocs "
        "(factorisation globale) -> monolithique SciPy reste SOTA pour ces ops."
    )
    return resultats


# ============================================================================
# Rapport (rich) + diagnostic automatique + export
# ============================================================================


def afficher_table_threads(resultats: list[ResultatMesure]) -> None:
    """Affiche le tableau rich de la phase threads (speedup + efficacité)."""
    if not resultats:
        return
    table = Table(
        title="[bold]Phase threads — scaling BLAS[/bold]",
        box=box.SIMPLE_HEAVY, header_style="bold magenta", expand=False,
    )
    for col in ("op", "dtype", "thr", "wall (s)", "±IQR", "CPU (s)",
                "GF/s", "speedup", "eff%",):
        table.add_column(col)
    # Meilleur speedup par op (pour surligner)
    meilleur_par_op: dict[str, float] = {}
    for r in resultats:
        if r.speedup_vs_1thr is not None:
            meilleur_par_op.setdefault(r.op, 0.0)
            meilleur_par_op[r.op] = max(meilleur_par_op[r.op], r.speedup_vs_1thr)
    for r in resultats:
        style = "bold green" if (
            r.speedup_vs_1thr is not None
            and abs(r.speedup_vs_1thr - meilleur_par_op.get(r.op, 0)) < 1e-6
            and r.speedup_vs_1thr > 1.0
        ) else ""
        table.add_row(
            r.op, r.dtype, str(r.n_threads or ""),
            f"{r.wall_s:.3f}", f"{r.wall_iqr_s:.3f}", f"{r.cpu_s:.3f}",
            f"{r.gflops:.2f}" if r.gflops is not None else "—",
            f"{r.speedup_vs_1thr:.2f}x" if r.speedup_vs_1thr is not None else "—",
            f"{r.efficacite_pct:.0f}" if r.efficacite_pct is not None else "—",
            style=style,
        )
    console.print(table)


def afficher_table_numa(resultats: list[ResultatMesure]) -> None:
    """Affiche le tableau rich de la phase NUMA."""
    if not resultats:
        return
    table = Table(
        title="[bold]Phase NUMA — affinité CPU[/bold]",
        box=box.SIMPLE_HEAVY, header_style="bold yellow", expand=False,
    )
    for col in ("op", "mode", "wall (s)", "CPU (s)", "GF/s", "pic RSS (MiB)"):
        table.add_column(col)
    for r in resultats:
        table.add_row(
            r.op, r.mode.replace("numa:", ""), f"{r.wall_s:.3f}",
            f"{r.cpu_s:.3f}", f"{r.gflops:.2f}" if r.gflops is not None else "—",
            f"{r.pic_rss_mib:,.0f}",
        )
    console.print(table)


def afficher_table_tech(resultats: list[ResultatMesure]) -> None:
    """Affiche le tableau rich de la phase techno."""
    if not resultats:
        return
    table = Table(
        title="[bold]Phase techno — NumPy / Dask / Xarray[/bold]",
        box=box.SIMPLE_HEAVY, header_style="bold cyan", expand=False,
    )
    for col in ("op", "mode", "wall (s)", "CPU (s)", "GF/s", "pic RSS (MiB)"):
        table.add_column(col)
    for r in resultats:
        table.add_row(
            r.op, r.mode.replace("tech:", ""), f"{r.wall_s:.3f}",
            f"{r.cpu_s:.3f}", f"{r.gflops:.2f}" if r.gflops is not None else "—",
            f"{r.pic_rss_mib:,.0f}",
        )
    console.print(table)


def _diag_threads(resultats: list[ResultatMesure]) -> list[str]:
    """Produit les constats de la phase threads : meilleur thread count."""
    if not resultats:
        return []
    constats: list[str] = []
    # Meilleur wall par op
    meilleurs: dict[str, tuple[float, int]] = {}
    for r in resultats:
        if r.n_threads is None:
            continue
        val = min(meilleurs.get(r.op, (float("inf"), 0))[0], r.wall_s)
        if val >= r.wall_s:
            meilleurs[r.op] = (r.wall_s, r.n_threads)
    for op, (wall, nt) in meilleurs.items():
        constats.append(
            f"• [cyan]{op}[/cyan] : optimum à {nt} threads ({wall:.3f}s)."
        )
    # Détection d'oversubscription : si l'optimum < threads_logiques
    return constats


def _diag_numa(resultats: list[ResultatMesure]) -> list[str]:
    """Produit les constats de la phase NUMA : surcoût cross-socket."""
    if not resultats:
        return []
    constats: list[str] = []
    # Regroupement op -> {mode: wall}
    par_op: dict[str, dict[str, float]] = {}
    for r in resultats:
        par_op.setdefault(r.op, {})[r.mode] = r.wall_s
    for op, d in par_op.items():
        local = d.get("numa:single-socket-local")
        rmt = d.get("numa:cross-socket-remote")
        allt = d.get("numa:all-sockets")
        if local and rmt and local > 0:
            ratio = rmt / local
            constats.append(
                f"• [cyan]{op}[/cyan] : cross-socket est ~{ratio:.1f}x plus lent "
                f"que single-socket-local (régime NUMA pénalisant)."
            )
        elif allt and local:
            ratio = allt / local
            if ratio > 1.05:
                constats.append(
                    f"• [cyan]{op}[/cyan] : exécution multi-sockets 'all' "
                    f"~{ratio:.2f}x vs single-socket (first-touch mal maîtrisé ?)."
                )
    return constats


def _diag_tech(resultats: list[ResultatMesure]) -> list[str]:
    """Produit les constats de la phase techno."""
    if not resultats:
        return []
    constats: list[str] = []
    base: dict[str, float] = {}
    dask_best: dict[str, float] = {}
    for r in resultats:
        if r.mode == "tech:numpy":
            base[r.op] = r.wall_s
    for r in resultats:
        if r.mode.startswith("tech:dask"):
            dask_best[r.op] = min(dask_best.get(r.op, float("inf")), r.wall_s)
    for op, bw in base.items():
        dw = dask_best.get(op)
        if dw is None:
            continue
        ratio = dw / bw
        if ratio > 1.1:
            constats.append(
                f"• [cyan]{op}[/cyan] : Dask {ratio:.2f}x plus lent que NumPy "
                f"monolithique -> le chunking ne paie PAS à cette taille (overhead > gain)."
            )
        elif ratio < 0.95:
            constats.append(
                f"• [cyan]{op}[/cyan] : Dak {ratio:.2f}x vs NumPy -> léger gain "
                f"(chunking exploitable)."
            )
        else:
            constats.append(
                f"• [cyan]{op}[/cyan] : Dask ≈ NumPy (~{ratio:.2f}x)."
            )
    return constats


def phase_rapport(
    resultats: list[ResultatMesure],
    topo: Topologie,
    export_path: str | None,
    tag: str,
) -> None:
    """Phase de synthèse : tableaux + panneau de diagnostic automatique + export.

    Parameters
    ----------
    resultats : list[ResultatMesure]
        Tous les résultats mesurés (toutes phases confondues).
    topo : Topologie
        Topologie (pour le diagnostic).
    export_path : str | None
        Répertoire d'export JSON+CSV, ou None.
    tag : str
        Étiquette de run ajoutée aux exports (ex: "openblas", "mkl").
    """
    # Dispatch par phase
    threads_res = [r for r in resultats if r.mode.startswith("threads:")]
    numa_res = [r for r in resultats if r.mode.startswith("numa:")]
    tech_res = [r for r in resultats if r.mode.startswith("tech:")]

    if threads_res:
        afficher_table_threads(threads_res)
    if numa_res:
        afficher_table_numa(numa_res)
    if tech_res:
        afficher_table_tech(tech_res)

    # --- Diagnostic automatique
    diag: list[str] = []
    diag.append(f"Backend BLAS détecté : [bold green]{topo.backend_blas}[/bold green] "
                f"(v{topo.version_blas}, {topo.n_threads_blas} threads défaut).")
    if threads_res:
        diag += _diag_threads(threads_res)
    if numa_res:
        diag += _diag_numa(numa_res)
    if tech_res:
        diag += _diag_tech(tech_res)
    if not diag:
        diag.append("Aucune mesure disponible pour le diagnostic (run partiel).")

    console.print(
        Panel(
            "\n".join(diag),
            title="[bold]Diagnostic automatique & recommandations[/bold]",
            box=box.DOUBLE,
            border_style="red",
            expand=False,
        )
    )

    # --- Export
    if export_path:
        exporter(resultats, topo, export_path, tag)


def exporter(resultats: list[ResultatMesure], topo: Topologie, chemin: str, tag: str) -> None:
    """Exporte les résultats en JSON (complet) et CSV (plat) taggés.

    Parameters
    ----------
    resultats : list[ResultatMesure]
    topo : Topologie
    chemin : str
        Répertoire de destination (créé si nécessaire).
    tag : str
        Préfixe de nom de fichier.
    """
    base = Path(chemin)
    base.mkdir(parents=True, exist_ok=True)

    # --- JSON
    payload = {
        "tag": tag,
        "horodatage": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "topologie": asdict(topo),
        "resultats": [asdict(r) for r in resultats],
    }
    fichier_json = base / f"{tag}_resultats.json"
    with open(fichier_json, "w", encoding="utf-8") as desc:
        json.dump(payload, desc, indent=2, default=str)
    console.print(f"[green]Export JSON[/green] : {fichier_json}")

    # --- CSV (aplati les champs）
    fichier_csv = base / f"{tag}_resultats.csv"
    champs = list(asdict(resultats[0]).keys()) if resultats else ["op"]
    with open(fichier_csv, "w", newline="", encoding="utf-8") as desc:
        w = csv.DictWriter(desc, fieldnames=champs)
        w.writeheader()
        for r in resultats:
            ligne = asdict(r)
            # extra -> JSON imbriqué pour CSV plat
            ligne["extra"] = json.dumps(ligne.get("extra", {}), default=str)
            w.writerow(ligne)
    console.print(f"[green]Export CSV[/green]  : {fichier_csv}")


# ============================================================================
# CLI (argparse + main)
# ============================================================================


def _parser_dtype(s: str) -> np.dtype:
    """Valide et convertit une chaîne CLI en np.dtype flottant."""
    d = np.dtype(s)
    if not np.issubdtype(d, np.floating):
        raise argparse.ArgumentTypeError(
            f"Le dtype doit être float32 ou float64 ( reçu '{s}')."
        )
    return d


def _parser_phases(spec: str) -> list[str]:
    """Valide la spécification de phases ('all' ou 'threads,numa,...')."""
    if spec.strip().lower() == "all":
        return list(PHASES_VALIDES)
    parties = [p.strip().lower() for p in spec.split(",") if p.strip()]
    invalides = [p for p in parties if p not in PHASES_VALIDES]
    if invalides:
        raise argparse.ArgumentTypeError(
            "Phases invalides : " + ", ".join(invalides)
            + ". Validées : " + ", ".join(PHASES_VALIDES) + " (ou 'all')."
        )
    return parties


def _parser_liste_entiers(spec: str, vmin: int = 1) -> list[int]:
    """Analyse une liste d'entiers '1,2,4' ou 'auto'."""
    if spec.strip().lower() == "auto":
        return []
    parties = [p.strip() for p in spec.split(",") if p.strip()]
    vals: list[int] = []
    for p in parties:
        try:
            v = int(p)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"Entier invalide dans la liste : '{p}'."
            ) from exc
        if v < vmin:
            raise argparse.ArgumentTypeError(f"Valeur {v} < min {vmin}.")
        vals.append(v)
    # Dédoublonner + trier
    return sorted(set(vals))


def construire_parseur() -> argparse.ArgumentParser:
    """Construit le parseur CLI argparse."""
    p = argparse.ArgumentParser(
        prog="bench_numa_linalg",
        description=(
            "Benchmark d'analyse de régression NUMA pour l'algèbre linéaire "
            "dense (cov, sqrtm, inv, dot) ~ n=5500."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("-n", "--taille", type=int, default=5500,
                   help="Dimension de la matrice carrée ( défaut 5500).")
    p.add_argument("--dtype", type=_parser_dtype, default=np.dtype("float64"),
                   help="Précision : float32 ou float64 (défaut float64).")
    p.add_argument("--phases", type=_parser_phases, default="all",
                   help="Phases : all ou recon,threads,numa,tech,report.")
    p.add_argument("--threads", type=lambda s: _parser_liste_entiers(s),
                   default="auto",
                   help="Liste de threads BLAS, ex '1,2,4,18,36,72' "
                        "ou 'auto' ( défaut, déduit de la topologie).")
    p.add_argument("--repeats", type=int, default=3,
                   help="Runs chronométrés par mesure ( défaut 3).")
    p.add_argument("--warmup", type=int, default=1,
                   help="Runs préalables non chronométrés ( défaut 1).")
    p.add_argument("--no-cache-evict", action="store_true",
                   help="Désactive l'éviction de cache entre runs (plus rapide, "
                        "moins reproductible).")
    p.add_argument("--numa-threads", type=int, default=None,
                   help="Threads BLAS imposés pour la phase NUMA ( défaut = cœur "
                        "physiques).")
    p.add_argument("--dask-chunks", type=lambda s: _parser_liste_entiers(s),
                   default="2,4,8",
                   help="Tailles de chunks Dask relatives (n/k) ex '2,4,8' "
                        "( défaut). Un entier k => chunk = n//k.")
    p.add_argument("--export", type=str, default=None,
                   help="Répertoire d'export JSON+CSV (si omis, pas d'export).")
    p.add_argument("--tag", type=str, default="run",
                   help="Étiquette ajoutée aux fichiers d'export.")
    p.add_argument("--verbose", action="store_true",
                   help="Affiche des détails d'exécution supplémentaires.")
    return p


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée CLI principal : orchestre les phases sélectionnées.

    Parameters
    ----------
    argv : list[str] | None
        Arguments CLI ( défaut sys.argv[1:]).

    Returns
    -------
    int
        Code de sortie (0 succès, 1 erreur).
    """
    args = construire_parseur().parse_args(argv)

    verifier_dependances()

    # Bannière
    console.print(
        Panel.fit(
            "[bold blue]bench_numa_linalg[/bold blue]\n"
            "Investigation de régression NumPy/SciPy vs serveur NUMA multi-sockets",
            border_style="bright_blue",
        )
    )

    try:
        # --- Phase recon (toujours utile : topologie + contrôles)
        topo, _ = phase_recon(args.taille, args.dtype)

        # Liste de threads (auto si besoin)
        if args.threads:
            threads_liste = args.threads
        else:
            threads_liste = liste_threads_auto(topo)
        console.print(f"[dim]Threads BLAS testés : {threads_liste}[/dim]")

        # Conversion dask-chunks (entiers k => chunks = max(1, n//k))
        # NB : on interprète chaque valeur comme un diviseur de n.
        dask_chunks_abs = [max(1, args.taille // k) for k in args.dask_chunks] \
            if args.dask_chunks else [max(1, args.taille // 4)]

        ops = list(OPS_LIN)
        resultats: list[ResultatMesure] = []

        # --- Phase threads
        if "threads" in args.phases:
            resultats += phase_threads(
                topo, args.taille, args.dtype, ops, threads_liste,
                repeats=args.repeats, warmup=args.warmup,
                evict_cache=not args.no_cache_evict,
            )
            if not args.no_cache_evict:
                _evacuer_cache_memoire()

        # --- Phase NUMA
        if "numa" in args.phases:
            resultats += phase_numa(
                topo, args.taille, args.dtype, ops,
                n_threads_opt=args.numa_threads or topo.cœurs_physiques,
                repeats=args.repeats, warmup=args.warmup,
                evict_cache=not args.no_cache_evict,
            )

        # --- Phase techno
        if "tech" in args.phases:
            resultats += phase_tech(
                topo, args.taille, args.dtype,
                n_threads_opt=args.numa_threads or topo.cœurs_physiques,
                dask_chunks=dask_chunks_abs,
                repeats=args.repeats, warmup=args.warmup,
                evict_cache=not args.no_cache_evict,
            )

        # --- Phase rapport
        if "report" in args.phases:
            phase_rapport(resultats, topo, args.export, args.tag)

    except AllocationMemoireError as exc:
        console.print(f"[bold red]Erreur d'allocation :[/bold red] {exc}")
        return 1
    except DependanceManquanteError as exc:
        console.print(f"[bold red]Dépendance manquante :[/bold red] {exc}")
        return 1
    except NonConvergenceError as exc:
        console.print(f"[bold red]Non-convergence numérique :[/bold red] {exc}")
        return 1
    except BenchError as exc:
        console.print(f"[bold red]Erreur :[/bold red] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())