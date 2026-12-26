from pathlib import Path
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt


# 1. Données officielles du Projet 17 (pages 57-59) — Aucune modification
LIAISONS_OFFICIELLES = [
    ("N01", "N05", 7.1, 9.1, 11.0), ("N01", "N28", 5.5, 6.0, 8.3),
    ("N02", "N10", 7.4, 8.7, 12.0), ("N02", "N16", 3.8, 5.0, 6.6),
    ("N02", "N18", 6.6, 7.9, 10.0), ("N02", "N25", 5.4, 6.5, 8.0),
    ("N02", "N26", 6.0, 7.6, 10.2), ("N03", "N11", 4.9, 6.5, 8.3),
    ("N03", "N29", 4.0, 5.0, 6.8),  ("N04", "N06", 6.7, 8.6, 11.7),
    ("N04", "N08", 2.2, 2.4, 3.1),  ("N04", "N15", 3.8, 4.9, 6.9),
    ("N04", "N20", 5.9, 8.2, 10.2), ("N05", "N06", 6.2, 7.4, 9.9),
    ("N05", "N12", 3.1, 3.9, 5.0),  ("N05", "N20", 8.3, 10.7, 14.0),
    ("N05", "N29", 6.9, 9.4, 11.6), ("N06", "N08", 8.3, 10.8, 13.7),
    ("N06", "N12", 4.9, 6.2, 8.3),  ("N06", "N20", 4.3, 5.1, 6.6),
    ("N07", "N19", 7.3, 9.3, 11.5), ("N07", "N27", 6.1, 8.0, 9.7),
    ("N08", "N15", 3.1, 3.9, 4.8),  ("N08", "N20", 6.7, 9.6, 12.0),
    ("N09", "N17", 7.7, 8.8, 10.6), ("N09", "N22", 2.1, 2.7, 3.5),
    ("N09", "N25", 6.4, 8.2, 9.4),  ("N09", "N30", 2.0, 2.7, 3.5),
    ("N10", "N16", 4.0, 5.0, 6.2),  ("N10", "N26", 3.0, 3.9, 5.2),
    ("N11", "N29", 3.2, 3.8, 5.2),  ("N12", "N13", 8.4, 9.9, 13.8),
    ("N12", "N20", 7.8, 9.6, 12.5), ("N13", "N14", 7.1, 8.5, 11.0),
    ("N13", "N23", 2.0, 2.7, 3.5),  ("N13", "N27", 4.8, 6.0, 7.9),
    ("N14", "N17", 4.0, 5.4, 6.9),  ("N14", "N18", 7.7, 8.4, 11.0),
    ("N14", "N23", 7.6, 9.0, 11.8), ("N14", "N24", 5.0, 6.8, 8.1),
    ("N16", "N25", 6.0, 8.0, 10.3), ("N16", "N26", 3.0, 3.6, 4.7),
    ("N17", "N18", 3.0, 4.0, 4.8),  ("N17", "N24", 6.7, 9.6, 11.3),
    ("N17", "N25", 7.3, 9.4, 11.0), ("N18", "N25", 5.1, 6.1, 8.1),
    ("N19", "N21", 2.0, 2.7, 3.4),  ("N22", "N25", 4.1, 5.4, 6.9),
    ("N22", "N30", 2.0, 2.7, 3.2),  ("N23", "N27", 4.9, 6.6, 7.7),
    ("N25", "N26", 6.4, 7.4, 10.5), ("N25", "N30", 5.0, 6.0, 8.5),
]

POS_RESEAU = {
    "N28": (0.04, 0.88), "N01": (0.11, 0.74), "N05": (0.24, 0.68),
    "N03": (0.18, 0.95), "N11": (0.31, 0.95), "N29": (0.25, 0.84),
    "N12": (0.36, 0.65), "N06": (0.27, 0.48), "N20": (0.12, 0.50),
    "N04": (0.13, 0.28), "N08": (0.26, 0.24), "N15": (0.18, 0.10),
    "N13": (0.48, 0.65), "N23": (0.61, 0.69), "N27": (0.59, 0.86),
    "N07": (0.73, 0.90), "N19": (0.85, 0.91), "N21": (0.95, 0.83),
    "N14": (0.52, 0.44), "N24": (0.41, 0.29), "N17": (0.62, 0.39),
    "N18": (0.56, 0.19), "N09": (0.74, 0.54), "N22": (0.87, 0.57),
    "N30": (0.96, 0.46), "N25": (0.76, 0.28), "N02": (0.62, 0.10),
    "N16": (0.76, 0.03), "N26": (0.92, 0.22), "N10": (0.95, 0.06),
}

# Bornes horaires en minutes depuis minuit (ex: 6h = 6*60 = 360 min)
T_06H = 360.0
T_10H = 600.0
T_16H = 960.0


# 2. Style graphique et gestion des sorties
# J'utilise cette fonction au début de chaque script pour garder le même style
# de police et de taille sur toutes mes figures (seule la légende varie un peu).
def configurer_style_matplotlib(legend_fontsize: float = 9.5):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": legend_fontsize,
    })


# Cette fonction prépare et crée automatiquement les dossiers où je sauvegarde
# mes figures finales en PDF. J'ajoute rapport/ seulement si
# inclure_rapport=True (utile pour le tableau LaTeX de Q3).
def dossiers_sortie(inclure_rapport: bool = False) -> dict[str, Path]:
    racine = Path(__file__).resolve().parent.parent
    chemins = {
        "finales": racine / "figures_finales",
    }
    if inclure_rapport:
        chemins["rapport"] = racine / "rapport"
    for p in chemins.values():
        p.mkdir(parents=True, exist_ok=True)
    return chemins


# Sauvegarde une figure matplotlib uniquement au format PDF vectoriel pour le rapport.
def sauvegarder_figure(fig, base_path: Path):
    fig.savefig(base_path.with_suffix(".pdf"), bbox_inches="tight")


# Convertit un temps en minutes (ex: 360.5) en heure lisible HHhMMmSSs (ex: 06h00m30s)
# pour l'affichage dans les tableaux, la console et les légendes des graphes.
def formater_heure(t_min: float) -> str:
    total_sec = int(round(t_min * 60))
    hh = total_sec // 3600
    mm = (total_sec % 3600) // 60
    ss = total_sec % 60
    return f"{hh:02d}h{mm:02d}m{ss:02d}s"



# 3. Modélisation du graphe et fonctions de temps de parcours

# Remet les deux sommets d'une arête dans l'ordre alphabétique (ex: ("N12", "N05")
# devient ("N05", "N12")) pour pouvoir comparer facilement les routes dans les deux sens.
def norm_arete(u: str, v: str) -> tuple[str, str]:
    return (u, v) if u < v else (v, u)


# Construit les deux versions du réseau à partir de LIAISONS_OFFICIELLES :
# - G : graphe non orienté (52 arêtes) pour le dessin et le Dijkstra statique
# - Gp : graphe orienté symétrique (104 arcs) pour TD-Dijkstra
# Je stocke les 3 temps (taus) et aussi poids_fixe=t2 (créneau 10h-16h pour Q2).
def construire_graphes() -> tuple[nx.Graph, nx.DiGraph]:
    G = nx.Graph()
    Gp = nx.DiGraph()
    for u, v, t1, t2, t3 in LIAISONS_OFFICIELLES:
        taus = (t1, t2, t3)
        G.add_edge(u, v, taus=taus, poids_fixe=t2)
        Gp.add_edge(u, v, taus=taus, poids_fixe=t2)
        Gp.add_edge(v, u, taus=taus, poids_fixe=t2)
    return G, Gp


# Retourne juste la durée (en min) pour traverser un arc selon l'heure d'entrée :
# t1 avant 10h00, t2 entre 10h00 et 16h00, t3 à partir de 16h00.
def temps_parcours_arc(t_entree: float, taus: tuple[float, float, float]) -> float:
    t1, t2, t3 = taus
    if t_entree < T_10H:
        return t1
    elif t_entree < T_16H:
        return t2
    return t3


# Même logique que temps_parcours_arc, mais retourne en plus le nom du créneau
# horaire et vérifie que l'heure d'entrée n'est pas avant 06h00 (utilisé dans Q1).
def temps_parcours_arc_et_creneau(t_entree: float, taus: tuple[float, float, float]) -> tuple[float, str]:
    if t_entree < T_06H:
        raise ValueError(f"Heure d'entrée invalide ({t_entree} min < 06h00).")
    t1, t2, t3 = taus
    if t_entree < T_10H:
        return t1, "06h00-10h00"
    elif t_entree < T_16H:
        return t2, "10h00-16h00"
    return t3, "16h00-20h00 (et >=20h00)"



# 4. Utilitaires géométriques pour le tracé des arêtes

# Calcule la distance la plus courte entre un point p (un autre sommet) et le
# segment [a, b] (une arête). Sert à détecter si un trait passe sur un nœud.
def dist_point_segment(p, a, b) -> float:
    p, a, b = map(np.array, (p, a, b))
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom == 0.0:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


# Regarde si l'arête (u, v) passe trop près d'un troisième sommet (distance < seuil).
# Si oui, je renvoie une courbure de 0.20 pour contourner le nœud, sinon 0.0 (droit).
def arete_courbee_si_proche(u: str, v: str, pos: dict, seuil: float = 0.055) -> float:
    a, b = pos[u], pos[v]
    for w, pw in pos.items():
        if w != u and w != v and dist_point_segment(pw, a, b) < seuil:
            return 0.20
    return 0.0
