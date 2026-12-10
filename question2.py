"""
Projet 17 (ENSAM Casablanca - Filière GEM)
Question 2 : Comparaison avec les temps fixes du créneau 10h-16h

Génère :
  - Figures finales (PNG 300 DPI + PDF vectoriel) dans figures_finales/ :
      * fig03_chemin_statique_q2.{png,pdf} (graphe sobre du chemin statique)
      * fig04_comparaison_q2.{png,pdf}     (comparaison arc par arc Q1 vs Q2)
  - Résultats complémentaires dans resultats/ :
      * graphe_chemin_q2.png
      * tableau_comparaison_q2.csv, tableau_comparaison_arcs_q2.csv
"""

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

T_06H = 360.0
T_10H = 600.0
T_16H = 960.0


def dossiers_sortie() -> dict[str, Path]:
    racine = Path(__file__).resolve().parent.parent
    chemins = {
        "graphes": racine / "resultats" / "graphes",
        "tableaux": racine / "resultats" / "tableaux",
        "finales": racine / "figures_finales",
    }
    for p in chemins.values():
        p.mkdir(parents=True, exist_ok=True)
    return chemins


def sauvegarder_figure(fig, base_path: Path, dpi: int = 300):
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
        G.add_edge(u, v, taus=taus, poids_fixe=t2)
        Gp.add_edge(u, v, taus=taus, poids_fixe=t2)
        Gp.add_edge(v, u, taus=taus, poids_fixe=t2)
    return G, Gp


def temps_parcours_arc(t_entree: float, taus: tuple[float, float, float]) -> float:
    t1, t2, t3 = taus
    if t_entree < T_10H:
        return t1
    elif t_entree < T_16H:
        return t2
    return t3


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
            t_v = t_u + temps_parcours_arc(t_u, Gp[u][v]["taus"])
            if t_v < arrivee[v]:
                arrivee[v] = t_v
                pred[v] = u
                heapq.heappush(tas, (t_v, v))

    chemin, cur = [], cible
    while cur is not None:
        chemin.append(cur)
        cur = pred[cur]
    chemin.reverse()
    return arrivee[cible], chemin


def dijkstra_statique(G: nx.Graph, source: str, cible: str):
    dist = {v: float("inf") for v in G.nodes()}
    pred = {v: None for v in G.nodes()}
    dist[source] = 0.0
    tas = [(0.0, source)]
    fermes = set()

    while tas:
        du, u = heapq.heappop(tas)
        if u in fermes:
            continue
        fermes.add(u)
        if u == cible:
            break
        for v in sorted(G.neighbors(u)):
            if v in fermes:
                continue
            nd = du + G[u][v]["poids_fixe"]
            if nd < dist[v]:
                dist[v] = nd
                pred[v] = u
                heapq.heappush(tas, (nd, v))

    chemin, cur = [], cible
    while cur is not None:
        chemin.append(cur)
        cur = pred[cur]
    chemin.reverse()
    return dist[cible], chemin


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


# ---------------------------------------------------------------------------
# Figure 03 : Chemin statique Q2 simplifié (sans histogramme dans la figure)
# ---------------------------------------------------------------------------
def tracer_fig03_chemin_statique(G: nx.Graph, chemin_stat: list[str], dur_stat: float,
                                 dur_td: float, chemins_sortie: list[Path]):
    aretes_stat = {tuple(sorted((a, b))) for a, b in zip(chemin_stat[:-1], chemin_stat[1:])}
    chemin_set = set(chemin_stat)
    fig, ax = plt.subplots(figsize=(11.5, 7.2))

    for u, v, data in G.edges(data=True):
        est_opt = tuple(sorted((u, v))) in aretes_stat
        rad = arete_courbee_si_proche(u, v, POS_RESEAU)
        nx.draw_networkx_edges(
            G, POS_RESEAU, edgelist=[(u, v)], ax=ax,
            edge_color="#1565c0" if est_opt else "#cfd8dc",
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
                mx, my, f"{data['poids_fixe']:.1f} min",
                fontsize=8.2, fontweight="bold", color="#0d47a1",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#1565c0", lw=0.9, alpha=0.95),
                zorder=6,
            )

    for n in G.nodes():
        if n == "N01":
            fc, ec, tc = "#2e7d32", "#1b5e20", "white"
        elif n == "N30":
            fc, ec, tc = "#c62828", "#7f0000", "white"
        elif n in chemin_set:
            fc, ec, tc = "#e3f2fd", "#1565c0", "#0d47a1"
        else:
            fc, ec, tc = "#f5f7fa", "#78909c", "#37474f"

        nx.draw_networkx_nodes(
            G, POS_RESEAU, nodelist=[n], ax=ax,
            node_size=560, node_color=fc, edgecolors=ec, linewidths=1.8
        ).set_zorder(5)
        x, y = POS_RESEAU[n]
        ax.text(x, y, n, fontsize=8.4, fontweight="bold", color=tc,
                ha="center", va="center", zorder=6)

    ecart = dur_stat - dur_td
    legende = [
        Line2D([0], [0], color="#1565c0", lw=3.2, label="Chemin optimal statique (poids fixes 10h-16h)"),
        Line2D([0], [0], color="#cfd8dc", lw=1.4, label="Autres liaisons du réseau"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2e7d32",
               markeredgecolor="#1b5e20", markersize=10, label="Usine (N01)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#c62828",
               markeredgecolor="#7f0000", markersize=10, label="Chantier (N30)"),
    ]
    ax.legend(handles=legende, loc="lower left", frameon=True, facecolor="white",
              edgecolor="#cfd8dc", fontsize=8.8)
    ax.set_title(
        f"Question 2 — Chemin optimal statique (créneau 10h-16h) | Durée : {dur_stat:.1f} min "
        f"(+{ecart:.1f} min vs Q1)",
        fontsize=12.5, fontweight="bold", pad=10,
    )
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
# Figure 04 : Comparaison dédiée Q1 vs Q2 arc par arc
# ---------------------------------------------------------------------------
def tracer_fig04_comparaison(df_arcs: pd.DataFrame, dur_td: float, dur_stat: float,
                             chemins_sortie: list[Path]):
    ecart = dur_stat - dur_td
    pct = 100.0 * ecart / dur_td

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    x = np.arange(len(df_arcs))
    w = 0.36

    b1 = ax.bar(x - w / 2, df_arcs["Temps_Q1_06h_10h_min"], width=w,
                color="#c62828", alpha=0.88, label=f"Q1 — TD-Dijkstra à 06h00 ({dur_td:.1f} min)")
    b2 = ax.bar(x + w / 2, df_arcs["Temps_Q2_10h_16h_min"], width=w,
                color="#1565c0", alpha=0.88, label=f"Q2 — Statique 10h-16h ({dur_stat:.1f} min)")

    for b, diff in zip(b1, df_arcs["Ecart_min"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15,
                f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.5, color="#7f0000")
    for b, diff in zip(b2, df_arcs["Ecart_min"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15,
                f"{b.get_height():.1f}\n(+{diff:.1f})", ha="center", va="bottom",
                fontsize=8.2, color="#0d47a1", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(df_arcs["Arc"], fontsize=9.5, fontweight="medium")
    ax.set_ylabel("Temps de parcours par arc (minutes)", fontsize=10.5)
    ax.set_xlabel("Liaisons empruntées sur l'itinéraire optimal", fontsize=10.5)
    ax.set_ylim(0, max(df_arcs["Temps_Q2_10h_16h_min"]) + 2.4)
    ax.set_title(
        f"Question 2 — Comparaison arc par arc : écart cumulé = +{ecart:.1f} min (+{pct:.1f} %)",
        fontsize=12.5, fontweight="bold", pad=10,
    )
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cfd8dc")
    ax.grid(axis="y", ls="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    for p in chemins_sortie:
        if p.suffix == ".png":
            fig.savefig(p, dpi=300, bbox_inches="tight")
        else:
            sauvegarder_figure(fig, p)
    plt.close()


def executer_tests_q2(G: nx.Graph, dur_td: float, dur_stat: float,
                      chemin_stat: list[str], df_arcs: pd.DataFrame):
    assert G.number_of_nodes() == 30 and G.number_of_edges() == 52
    assert nx.is_connected(G)
    assert chemin_stat[0] == "N01" and chemin_stat[-1] == "N30"
    dur_nx = nx.dijkstra_path_length(G, "N01", "N30", weight="poids_fixe")
    assert abs(dur_stat - dur_nx) < 1e-6
    somme_diff = float(df_arcs["Ecart_min"].sum())
    assert abs(somme_diff - (dur_stat - dur_td)) < 1e-6, "La somme des différences par arc doit égaler l'écart total !"


if __name__ == "__main__":
    dirs = dossiers_sortie()
    G, Gp = construire_graphes()

    arr_td, chemin_td = dijkstra_dependant_temps(Gp, "N01", "N30", T_06H)
    dur_td = arr_td - T_06H

    dur_stat, chemin_stat = dijkstra_statique(G, "N01", "N30")
    ecart_min = dur_stat - dur_td
    ecart_pct = 100.0 * ecart_min / dur_td

    lignes_arcs = []
    for u, v in zip(chemin_td[:-1], chemin_td[1:]):
        t1, t2, _ = G[u][v]["taus"]
        lignes_arcs.append({
            "Arc": f"{u} -> {v}",
            "Temps_Q1_06h_10h_min": t1,
            "Temps_Q2_10h_16h_min": t2,
            "Ecart_min": round(t2 - t1, 2),
            "Hausse_pct": round(100.0 * (t2 - t1) / t1, 1),
        })
    df_arcs = pd.DataFrame(lignes_arcs)
    executer_tests_q2(G, dur_td, dur_stat, chemin_stat, df_arcs)

    # Tableau récapitulatif avec ligne TOTAL pour vérification
    df_arcs_export = pd.concat([
        df_arcs,
        pd.DataFrame([{
            "Arc": "TOTAL",
            "Temps_Q1_06h_10h_min": round(df_arcs["Temps_Q1_06h_10h_min"].sum(), 2),
            "Temps_Q2_10h_16h_min": round(df_arcs["Temps_Q2_10h_16h_min"].sum(), 2),
            "Ecart_min": round(df_arcs["Ecart_min"].sum(), 2),
            "Hausse_pct": round(ecart_pct, 1),
        }])
    ], ignore_index=True)

    df_comp = pd.DataFrame([
        {
            "Methode": "Q1 : TD-Dijkstra (départ 06h00)",
            "Itineraire": " -> ".join(chemin_td),
            "Duree_totale_min": round(dur_td, 2),
            "Heure_depart": "06h00m00s",
            "Heure_arrivee": formater_heure(arr_td),
            "Ecart_duree_min": 0.0,
            "Ecart_pct": 0.0,
        },
        {
            "Methode": "Q2 : Statique 10h-16h (simulé depuis 06h00)",
            "Itineraire": " -> ".join(chemin_stat),
            "Duree_totale_min": round(dur_stat, 2),
            "Heure_depart": "06h00m00s",
            "Heure_arrivee": formater_heure(T_06H + dur_stat),
            "Ecart_duree_min": round(ecart_min, 2),
            "Ecart_pct": round(ecart_pct, 2),
        },
        {
            "Methode": "Q2 : Statique 10h-16h (départ effectif 10h00)",
            "Itineraire": " -> ".join(chemin_stat),
            "Duree_totale_min": round(dur_stat, 2),
            "Heure_depart": "10h00m00s",
            "Heure_arrivee": formater_heure(T_10H + dur_stat),
            "Ecart_duree_min": round(ecart_min, 2),
            "Ecart_pct": round(ecart_pct, 2),
        },
    ])

    df_comp.to_csv(dirs["tableaux"] / "tableau_comparaison_q2.csv", index=False, encoding="utf-8-sig")
    df_arcs_export.to_csv(dirs["tableaux"] / "tableau_comparaison_arcs_q2.csv", index=False, encoding="utf-8-sig")

    print("=== QUESTION 2 : COMPARAISON Q1 VS Q2 ===")
    print(df_comp.to_string(index=False))
    print("\nTableau arc par arc (vérification somme des écarts) :")
    print(df_arcs_export.to_string(index=False))

    tracer_fig03_chemin_statique(G, chemin_stat, dur_stat, dur_td, [
        dirs["finales"] / "fig03_chemin_statique_q2",
        dirs["graphes"] / "graphe_chemin_q2.png",
    ])
    tracer_fig04_comparaison(df_arcs, dur_td, dur_stat, [
        dirs["finales"] / "fig04_comparaison_q2",
    ])
    print("Figures fig03 et fig04 générées avec succès.")
