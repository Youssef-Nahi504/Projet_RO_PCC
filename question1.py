"""
Projet 17 (ENSAM Casablanca - Filière GEM)
Question 1 : Modélisation du graphe, connexité et Dijkstra dépendant du temps

Génère :
  - Figures finales (PNG 300 DPI + PDF vectoriel) dans figures_finales/ :
      * fig01_graphe_initial.{png,pdf}   (sobre, sans temps sur les arcs)
      * fig02_chemin_optimal_q1.{png,pdf} (chemin optimal, temps d'arc + cumulés)
  - Version haute résolution pour les annexes (PNG 450 DPI + PDF) dans rapport/ :
      * annexe_graphe_detaille.{png,pdf} (les 3 temps par liaison sans chevauchement)
  - Résultats complémentaires dans resultats/ :
      * graphe_initial.png, graphe_initial_detaille.png, graphe_chemin_optimal_q1.png
      * tableau_resultats_q1.csv
"""

from collections import deque
import heapq
from pathlib import Path
import numpy as np
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12.5,
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.5,
})

# ---------------------------------------------------------------------------
# 1. Données officielles du Projet 17 (pages 57-59) — Aucune modification
# ---------------------------------------------------------------------------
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

# Décalages manuels des badges de temps cumulé pour Q1 (évite tout chevauchement d'arête)
OFFSETS_CUMUL_Q1 = {
    "N05": (-0.015, -0.058),
    "N12": (0.018, 0.052),
    "N13": (-0.025, 0.055),
    "N14": (-0.048, 0.048),
    "N17": (0.020, -0.056),
    "N09": (-0.025, 0.055),
    "N30": (-0.045, -0.062),
}

T_06H = 360.0
T_10H = 600.0
T_16H = 960.0


def dossiers_sortie() -> dict[str, Path]:
    racine = Path(__file__).resolve().parent.parent
    chemins = {
        "graphes": racine / "resultats" / "graphes",
        "tableaux": racine / "resultats" / "tableaux",
        "finales": racine / "figures_finales",
        "rapport": racine / "rapport",
    }
    for p in chemins.values():
        p.mkdir(parents=True, exist_ok=True)
    return chemins


def sauvegarder_figure(fig, base_path: Path, dpi: int = 300):
    """Exporte une figure en PNG haute résolution et en PDF vectoriel."""
    fig.savefig(base_path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(base_path.with_suffix(".pdf"), bbox_inches="tight")


def formater_heure(t_min: float) -> str:
    total_sec = int(round(t_min * 60))
    hh = total_sec // 3600
    mm = (total_sec % 3600) // 60
    ss = total_sec % 60
    return f"{hh:02d}h{mm:02d}m{ss:02d}s"


def construire_graphes() -> tuple[nx.Graph, nx.DiGraph]:
    G = nx.Graph()
    Gp = nx.DiGraph()
    for u, v, t1, t2, t3 in LIAISONS_OFFICIELLES:
        taus = (t1, t2, t3)
        G.add_edge(u, v, taus=taus)
        Gp.add_edge(u, v, taus=taus)
        Gp.add_edge(v, u, taus=taus)
    return G, Gp


def verifier_connexite_bfs(G: nx.Graph, depart: str = "N01") -> tuple[bool, list[str]]:
    visites = {depart}
    ordre = [depart]
    file = deque([depart])
    while file:
        u = file.popleft()
        for v in sorted(G.neighbors(u)):
            if v not in visites:
                visites.add(v)
                ordre.append(v)
                file.append(v)
    return len(visites) == G.number_of_nodes(), ordre


def temps_parcours_arc(t_entree: float, taus: tuple[float, float, float]) -> tuple[float, str]:
    if t_entree < T_06H:
        raise ValueError(f"Heure d'entrée invalide ({t_entree} min < 06h00).")
    t1, t2, t3 = taus
    if t_entree < T_10H:
        return t1, "06h00-10h00"
    elif t_entree < T_16H:
        return t2, "10h00-16h00"
    return t3, "16h00-20h00 (et >=20h00)"


def dijkstra_dependant_temps(Gp: nx.DiGraph, source: str, cible: str, t_depart: float):
    arrivee = {v: float("inf") for v in Gp.nodes()}
    pred = {v: None for v in Gp.nodes()}
    arrivee[source] = t_depart
    tas = [(t_depart, source)]
    fermes = set()

    while tas:
        t_u, u = heapq.heappop(tas)
        if u in fermes:
            continue
        fermes.add(u)
        if u == cible:
            break
        for v in sorted(Gp.successors(u)):
            if v in fermes:
                continue
            duree, _ = temps_parcours_arc(t_u, Gp[u][v]["taus"])
            t_v = t_u + duree
            if t_v < arrivee[v]:
                arrivee[v] = t_v
                pred[v] = u
                heapq.heappush(tas, (t_v, v))

    chemin, cur = [], cible
    while cur is not None:
        chemin.append(cur)
        cur = pred[cur]
    chemin.reverse()

    etapes = []
    t_courant = t_depart
    for idx, (u, v) in enumerate(zip(chemin[:-1], chemin[1:]), start=1):
        duree, creneau = temps_parcours_arc(t_courant, Gp[u][v]["taus"])
        t_suivant = t_courant + duree
        etapes.append({
            "Etape": idx,
            "Origine": u,
            "Destination": v,
            "Liaison": f"{u} -> {v}",
            "Creneau_entree": creneau,
            "Heure_depart_min": round(t_courant, 2),
            "Heure_depart": formater_heure(t_courant),
            "Temps_parcours_min": duree,
            "Heure_arrivee_min": round(t_suivant, 2),
            "Heure_arrivee": formater_heure(t_suivant),
            "Duree_cumulee_min": round(t_suivant - t_depart, 2),
        })
        t_courant = t_suivant

    return arrivee[cible], chemin, etapes


def dist_point_segment(p, a, b) -> float:
    p, a, b = map(np.array, (p, a, b))
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom == 0.0:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def arete_courbee_si_proche(u: str, v: str, pos: dict, seuil: float = 0.055) -> float:
    a, b = pos[u], pos[v]
    for w, pw in pos.items():
        if w != u and w != v and dist_point_segment(pw, a, b) < seuil:
            return 0.20
    return 0.0


def dessiner_noeuds_sobres(G: nx.Graph, ax, chemin: list[str] | None = None,
                           couleur_chemin: str = "#c62828", fond_chemin: str = "#ffebee",
                           node_size: int = 560, font_size: float = 8.5):
    """Dessine les 30 sommets avec un style académique sobre et lisible."""
    chemin_set = set(chemin) if chemin else set()
    for n in G.nodes():
        if n == "N01":
            fc, ec, tc = "#2e7d32", "#1b5e20", "white"
        elif n == "N30":
            fc, ec, tc = "#c62828", "#7f0000", "white"
        elif n in chemin_set:
            fc, ec, tc = fond_chemin, couleur_chemin, "#212121"
        else:
            fc, ec, tc = "#f5f7fa", "#455a64", "#263238"

        nx.draw_networkx_nodes(
            G, POS_RESEAU, nodelist=[n], ax=ax,
            node_size=node_size, node_color=fc, edgecolors=ec, linewidths=1.8
        ).set_zorder(5)
        x, y = POS_RESEAU[n]
        ax.text(x, y, n, fontsize=font_size, fontweight="bold", color=tc,
                ha="center", va="center", zorder=6)


# ---------------------------------------------------------------------------
# Figure 01 : Graphe initial sobre (sans poids sur les arcs)
# ---------------------------------------------------------------------------
def tracer_fig01_graphe_initial(G: nx.Graph, chemins_sortie: list[Path]):
    fig, ax = plt.subplots(figsize=(11.5, 7.2))

    for u, v in G.edges():
        rad = arete_courbee_si_proche(u, v, POS_RESEAU)
        nx.draw_networkx_edges(
            G, POS_RESEAU, edgelist=[(u, v)], ax=ax,
            edge_color="#78909c", width=1.4, alpha=0.82,
            arrows=True, arrowstyle="-", connectionstyle=f"arc3,rad={rad}",
        )

    dessiner_noeuds_sobres(G, ax, node_size=540, font_size=8.2)
    legende = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2e7d32",
               markeredgecolor="#1b5e20", markersize=11, label="Usine — Origine (N01)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#c62828",
               markeredgecolor="#7f0000", markersize=11, label="Chantier — Destination (N30)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#f5f7fa",
               markeredgecolor="#455a64", markersize=10, label="Carrefours intermédiaires (N02 à N29)"),
        Line2D([0], [0], color="#78909c", lw=1.6, label="Liaisons routières bidirectionnelles (52 arêtes)"),
    ]
    ax.legend(handles=legende, loc="lower left", frameon=True, facecolor="white",
              edgecolor="#cfd8dc", fontsize=9)
    ax.set_title("Réseau routier urbain modélisé (30 sommets, 52 liaisons bidirectionnelles)",
                 fontsize=13, fontweight="bold", pad=10)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.03, 1.01)
    ax.axis("off")
    plt.tight_layout()

    for p in chemins_sortie:
        if p.suffix == ".png":
            fig.savefig(p, dpi=300, bbox_inches="tight")
        else:
            sauvegarder_figure(fig, p)
    plt.close()


# ---------------------------------------------------------------------------
# Annexe haute résolution : Graphe détaillé avec les 3 temps sans chevauchement
# ---------------------------------------------------------------------------
def placer_etiquettes_sans_chevauchement(ancres: list[tuple[float, float]],
                                         noeuds_pos: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """
    Algorithme simple de relaxation force-répulsion pour éviter tout chevauchement
    entre étiquettes et avec les sommets du graphe.
    """
    pts = [np.array(a, dtype=float) for a in ancres]
    anc = [np.array(a, dtype=float) for a in ancres]
    obs = [np.array(p, dtype=float) for p in noeuds_pos]

    dx_lbl, dy_lbl = 0.082, 0.036
    dx_nod, dy_nod = 0.056, 0.044

    for _ in range(90):
        forces = [0.10 * (anc[i] - pts[i]) for i in range(len(pts))]

        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                diff = pts[i] - pts[j]
                if abs(diff[0]) < dx_lbl and abs(diff[1]) < dy_lbl:
                    px = (dx_lbl - abs(diff[0])) * (1.0 if diff[0] >= 0 else -1.0)
                    py = (dy_lbl - abs(diff[1])) * (1.0 if diff[1] >= 0 else -1.0)
                    # Pousser principalement selon l'axe le plus facile à séparer
                    if abs(diff[1]) / dy_lbl >= abs(diff[0]) / dx_lbl:
                        forces[i][1] += 0.35 * py
                        forces[j][1] -= 0.35 * py
                    else:
                        forces[i][0] += 0.25 * px
                        forces[j][0] -= 0.25 * px

            for pw in obs:
                diff_n = pts[i] - pw
                if abs(diff_n[0]) < dx_nod and abs(diff_n[1]) < dy_nod:
                    nx_push = (dx_nod - abs(diff_n[0])) * (1.0 if diff_n[0] >= 0 else -1.0)
                    ny_push = (dy_nod - abs(diff_n[1])) * (1.0 if diff_n[1] >= 0 else -1.0)
                    forces[i][0] += 0.30 * nx_push
                    forces[i][1] += 0.30 * ny_push

        for i in range(len(pts)):
            pts[i] = np.clip(pts[i] + forces[i], [0.00, -0.01], [1.00, 1.00])

    return [(float(p[0]), float(p[1])) for p in pts]


def tracer_annexe_detaille(G: nx.Graph, chemins_sortie: list[Path]):
    """Version haute résolution (450 DPI + PDF) destinée aux annexes avec les 3 temps."""
    fig, ax = plt.subplots(figsize=(20, 12.5))

    ancres, textes = [], []
    for u, v, data in G.edges(data=True):
        rad = arete_courbee_si_proche(u, v, POS_RESEAU)
        nx.draw_networkx_edges(
            G, POS_RESEAU, edgelist=[(u, v)], ax=ax,
            edge_color="#78909c", width=1.4, alpha=0.75,
            arrows=True, arrowstyle="-", connectionstyle=f"arc3,rad={rad}",
        )
        x1, y1 = POS_RESEAU[u]
        x2, y2 = POS_RESEAU[v]
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        if rad != 0.0:
            mx += 0.5 * rad * (y2 - y1)
            my -= 0.5 * rad * (x2 - x1)
        ancres.append((mx, my))
        t1, t2, t3 = data["taus"]
        textes.append(f"{t1:.1f} / {t2:.1f} / {t3:.1f}")

    pos_lbls = placer_etiquettes_sans_chevauchement(ancres, list(POS_RESEAU.values()))
    for (mx, my), (lx, ly), txt in zip(ancres, pos_lbls, textes):
        if np.hypot(lx - mx, ly - my) > 0.022:
            ax.plot([mx, lx], [my, ly], color="#cfd8dc", lw=0.7, zorder=3)
        ax.text(
            lx, ly, txt, fontsize=7.6, color="#263238", fontweight="medium",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#b0bec5", lw=0.6, alpha=0.95),
            zorder=4,
        )

    dessiner_noeuds_sobres(G, ax, node_size=640, font_size=9.0)
    legende = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2e7d32",
               markeredgecolor="#1b5e20", markersize=11, label="Usine — Origine (N01)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#c62828",
               markeredgecolor="#7f0000", markersize=11, label="Chantier — Destination (N30)"),
        Line2D([0], [0], color="#78909c", lw=1.6,
               label="Temps de parcours par créneau (min) : 06h-10h / 10h-16h / 16h-20h"),
    ]
    ax.legend(handles=legende, loc="lower left", frameon=True, facecolor="white",
              edgecolor="#b0bec5", fontsize=10.5)
    ax.set_title(
        "Annexe — Réseau complet avec temps de parcours des trois créneaux horaires (en minutes)",
        fontsize=14.5, fontweight="bold", pad=12,
    )
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.04, 1.02)
    ax.axis("off")
    plt.tight_layout()

    for p in chemins_sortie:
        if p.suffix == ".png":
            fig.savefig(p, dpi=450, bbox_inches="tight")
        else:
            sauvegarder_figure(fig, p, dpi=450)
    plt.close()


# ---------------------------------------------------------------------------
# Figure 02 : Chemin optimal Q1 (temps par arc + cumulés + résumé horaire)
# ---------------------------------------------------------------------------
def tracer_fig02_chemin_q1(G: nx.Graph, chemin: list[str], etapes: list[dict],
                           arr_min: float, chemins_sortie: list[Path]):
    aretes_opt = {tuple(sorted((a, b))) for a, b in zip(chemin[:-1], chemin[1:])}
    cumuls = {e["Destination"]: (e["Duree_cumulee_min"], e["Heure_arrivee"][:5]) for e in etapes}

    fig, ax = plt.subplots(figsize=(11.5, 7.2))

    for u, v, data in G.edges(data=True):
        est_opt = tuple(sorted((u, v))) in aretes_opt
        rad = arete_courbee_si_proche(u, v, POS_RESEAU)
        nx.draw_networkx_edges(
            G, POS_RESEAU, edgelist=[(u, v)], ax=ax,
            edge_color="#c62828" if est_opt else "#cfd8dc",
            width=3.2 if est_opt else 1.1,
            alpha=0.98 if est_opt else 0.75,
            arrows=True, arrowstyle="-", connectionstyle=f"arc3,rad={rad}",
        )
        if est_opt:
            x1, y1 = POS_RESEAU[u]
            x2, y2 = POS_RESEAU[v]
            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            if rad != 0.0:
                mx += 0.5 * rad * (y2 - y1)
                my -= 0.5 * rad * (x2 - x1)
            ax.text(
                mx, my, f"{data['taus'][0]:.1f} min",
                fontsize=8.2, fontweight="bold", color="#7f0000",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#c62828", lw=0.9, alpha=0.95),
                zorder=6,
            )

    dessiner_noeuds_sobres(G, ax, chemin=chemin, couleur_chemin="#c62828",
                           fond_chemin="#ffebee", node_size=560, font_size=8.4)

    # Badges de temps cumulé à chaque étape du chemin
    for sommet, (cumul, h_str) in cumuls.items():
        dx, dy = OFFSETS_CUMUL_Q1.get(sommet, (0.0, -0.055))
        x, y = POS_RESEAU[sommet]
        ax.text(
            x + dx, y + dy, f"Σ {cumul:.1f} min",
            fontsize=7.4, fontweight="bold", color="#37474f",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.13", fc="#fffde7", ec="#fbc02d", lw=0.7, alpha=0.95),
            zorder=7,
        )

    legende = [
        Line2D([0], [0], color="#c62828", lw=3.2, label="Itinéraire optimal TD-Dijkstra (N01 → N30)"),
        Line2D([0], [0], color="#cfd8dc", lw=1.4, label="Autres liaisons du réseau"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2e7d32",
               markeredgecolor="#1b5e20", markersize=10, label="Départ N01 : 06h00m00s"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#c62828",
               markeredgecolor="#7f0000", markersize=10, label=f"Arrivée N30 : {formater_heure(arr_min)}"),
    ]
    ax.legend(handles=legende, loc="lower left", frameon=True, facecolor="white",
              edgecolor="#cfd8dc", fontsize=8.8)

    ax.set_title(
        f"Question 1 — Itinéraire optimal au départ de 06h00 | Durée totale : {arr_min - T_06H:.1f} min "
        f"(arrivée {formater_heure(arr_min)})",
        fontsize=12.5, fontweight="bold", pad=10,
    )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.04, 1.01)
    ax.axis("off")
    plt.tight_layout()

    for p in chemins_sortie:
        if p.suffix == ".png":
            fig.savefig(p, dpi=300, bbox_inches="tight")
        else:
            sauvegarder_figure(fig, p)
    plt.close()


def executer_tests_q1(G: nx.Graph, Gp: nx.DiGraph, chemin: list[str], etapes: list[dict], arr_min: float):
    assert G.number_of_nodes() == 30 and G.number_of_edges() == 52 and Gp.number_of_edges() == 104
    assert nx.is_connected(G)
    for u, v, t1, t2, t3 in LIAISONS_OFFICIELLES:
        assert t1 <= t2 <= t3, f"Règle FIFO violée sur {u}-{v}"
    assert chemin[0] == "N01" and chemin[-1] == "N30"
    assert abs((arr_min - T_06H) - sum(e["Temps_parcours_min"] for e in etapes)) < 1e-6


if __name__ == "__main__":
    dirs = dossiers_sortie()
    G, Gp = construire_graphes()
    connexe_bfs, ordre_bfs = verifier_connexite_bfs(G, "N01")
    arr_min, chemin, etapes = dijkstra_dependant_temps(Gp, "N01", "N30", T_06H)
    executer_tests_q1(G, Gp, chemin, etapes, arr_min)

    df_etapes = pd.DataFrame(etapes)
    df_etapes.to_csv(dirs["tableaux"] / "tableau_resultats_q1.csv", index=False, encoding="utf-8-sig")

    print("=== QUESTION 1 : GRAPHE ET TD-DIJKSTRA À 06h00 ===")
    print(f"Connexité BFS : {connexe_bfs} ({len(ordre_bfs)}/30 sommets)")
    print(f"Chemin        : {' -> '.join(chemin)} | Durée : {arr_min - T_06H:.1f} min | Arrivée : {formater_heure(arr_min)}")
    print(df_etapes[["Etape", "Liaison", "Heure_depart", "Temps_parcours_min", "Heure_arrivee", "Duree_cumulee_min"]].to_string(index=False))

    # Génération des figures finales (PNG 300 DPI + PDF vectoriel) et annexes/résultats
    tracer_fig01_graphe_initial(G, [
        dirs["finales"] / "fig01_graphe_initial",
        dirs["graphes"] / "graphe_initial.png",
    ])
    tracer_annexe_detaille(G, [
        dirs["rapport"] / "annexe_graphe_detaille",
        dirs["graphes"] / "graphe_initial_detaille.png",
    ])
    tracer_fig02_chemin_q1(G, chemin, etapes, arr_min, [
        dirs["finales"] / "fig02_chemin_optimal_q1",
        dirs["graphes"] / "graphe_chemin_optimal_q1.png",
    ])
    print("Figures finales et annexes générées avec succès.")
