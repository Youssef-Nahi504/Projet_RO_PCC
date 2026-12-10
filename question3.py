"""
Projet 17 (ENSAM Casablanca - Filière GEM)
Question 3 : Scénario de fermeture de deux axes durant le créneau 10h00-16h00

Génère :
  - Figure finale fusionnée (PNG 300 DPI + PDF vectoriel) dans figures_finales/ :
      * fig05_fermetures_q3.{png,pdf} (réseau, 2 axes fermés, nominal vs dévié, sans tableau intégré)
  - Tableau LaTeX prêt à insérer dans rapport/ :
      * tableau_q3.tex
  - Résultats complémentaires dans resultats/ :
      * graphe_scenario_q3.png, graphe_chemin_optimal_q3.png, tableau_comparaison_q3.csv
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
    "legend.fontsize": 9.2,
})

# HYPOTHÈSE DE SIMULATION (modifiable) — Non issue des données originales
AXES_FERMES_10H_16H = {("N05", "N12"), ("N14", "N17")}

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
        "rapport": racine / "rapport",
    }
    for p in chemins.values():
        p.mkdir(parents=True, exist_ok=True)
    return chemins


def sauvegarder_figure(fig, base_path: Path, dpi: int = 300):
    fig.savefig(base_path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(base_path.with_suffix(".pdf"), bbox_inches="tight")


def norm_arete(u: str, v: str) -> tuple[str, str]:
    return (u, v) if u < v else (v, u)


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


def temps_parcours_arc(t_entree: float, taus: tuple[float, float, float]) -> float:
    t1, t2, t3 = taus
    if t_entree < T_10H:
        return t1
    elif t_entree < T_16H:
        return t2
    return t3


def td_dijkstra_chantier(
    Gp: nx.DiGraph, source: str, cible: str, t_depart: float,
    axes_fermes: set[tuple[str, str]] | None = None,
):
    fermes_10_16 = {norm_arete(u, v) for u, v in (axes_fermes or set())}
    arrivee = {v: float("inf") for v in Gp.nodes()}
    pred = {v: None for v in Gp.nodes()}
    arrivee[source] = t_depart
    tas = [(t_depart, source)]
    regles = set()

    while tas:
        t_u, u = heapq.heappop(tas)
        if u in regles:
            continue
        regles.add(u)
        if u == cible:
            break
        for v in sorted(Gp.successors(u)):
            if v in regles:
                continue
            if norm_arete(u, v) in fermes_10_16 and (T_10H <= t_u < T_16H):
                continue
            t_v = t_u + temps_parcours_arc(t_u, Gp[u][v]["taus"])
            if t_v < arrivee[v]:
                arrivee[v] = t_v
                pred[v] = u
                heapq.heappush(tas, (t_v, v))

    chemin = []
    if arrivee[cible] < float("inf"):
        cur = cible
        while cur is not None:
            chemin.append(cur)
            cur = pred[cur]
        chemin.reverse()
    return arrivee[cible], chemin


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
# Figure 05 : Figure fusionnée sobre pour le rapport (sans tableau redondant)
# ---------------------------------------------------------------------------
def tracer_fig05_fermetures_q3(
    G: nx.Graph,
    chemin_nom: list[str],
    arr_nom: float,
    chemin_ch: list[str],
    arr_ch: float,
    axes_fermes: set[tuple[str, str]],
    chemins_sortie: list[Path],
):
    fermes_norm = {norm_arete(u, v) for u, v in axes_fermes}
    nom_edges = {norm_arete(a, b) for a, b in zip(chemin_nom[:-1], chemin_nom[1:])}
    ch_edges = {norm_arete(a, b) for a, b in zip(chemin_ch[:-1], chemin_ch[1:])}
    ch_set = set(chemin_ch)
    nom_set = set(chemin_nom)

    fig, ax = plt.subplots(figsize=(11.5, 7.2))

    # 1) Tracé des liaisons avec styles distincts
    for u, v, data in G.edges(data=True):
        e = norm_arete(u, v)
        rad = arete_courbee_si_proche(u, v, POS_RESEAU)

        if e in fermes_norm:
            nx.draw_networkx_edges(
                G, POS_RESEAU, edgelist=[(u, v)], ax=ax,
                edge_color="#212121", style="-.", width=2.8, alpha=0.95,
                arrows=True, arrowstyle="-", connectionstyle=f"arc3,rad={rad}",
            )
            x1, y1 = POS_RESEAU[u]
            x2, y2 = POS_RESEAU[v]
            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            if rad != 0.0:
                mx += 0.5 * rad * (y2 - y1)
                my -= 0.5 * rad * (x2 - x1)
            ax.text(
                mx, my, "FERMÉ", fontsize=6.8, fontweight="bold", color="white",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.14", fc="#212121", ec="none"), zorder=7,
            )
        elif e in ch_edges and e in nom_edges:
            # Tronçon commun aux deux itinéraires : orange plein + rappel bleu dessous
            nx.draw_networkx_edges(
                G, POS_RESEAU, edgelist=[(u, v)], ax=ax,
                edge_color="#1565c0", style="--", width=4.6, alpha=0.45,
                arrows=True, arrowstyle="-", connectionstyle=f"arc3,rad={rad}",
            )
            nx.draw_networkx_edges(
                G, POS_RESEAU, edgelist=[(u, v)], ax=ax,
                edge_color="#d95f02", style="-", width=2.6, alpha=0.98,
                arrows=True, arrowstyle="-", connectionstyle=f"arc3,rad={rad}",
            )
        elif e in ch_edges:
            nx.draw_networkx_edges(
                G, POS_RESEAU, edgelist=[(u, v)], ax=ax,
                edge_color="#d95f02", style="-", width=3.2, alpha=0.98,
                arrows=True, arrowstyle="-", connectionstyle=f"arc3,rad={rad}",
            )
        elif e in nom_edges:
            nx.draw_networkx_edges(
                G, POS_RESEAU, edgelist=[(u, v)], ax=ax,
                edge_color="#1565c0", style="--", width=2.4, alpha=0.90,
                arrows=True, arrowstyle="-", connectionstyle=f"arc3,rad={rad}",
            )
        else:
            nx.draw_networkx_edges(
                G, POS_RESEAU, edgelist=[(u, v)], ax=ax,
                edge_color="#cfd8dc", style="-", width=1.0, alpha=0.75,
                arrows=True, arrowstyle="-", connectionstyle=f"arc3,rad={rad}",
            )

        # Durée 10h-16h uniquement sur le nouvel itinéraire optimal
        if e in ch_edges:
            x1, y1 = POS_RESEAU[u]
            x2, y2 = POS_RESEAU[v]
            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            if rad != 0.0:
                mx += 0.5 * rad * (y2 - y1)
                my -= 0.5 * rad * (x2 - x1)
            ax.text(
                mx, my, f"{data['taus'][1]:.1f}",
                fontsize=7.6, fontweight="bold", color="#a63603",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#d95f02", lw=0.8, alpha=0.95),
                zorder=6,
            )

    # 2) Sommets et identifiants N01..N30 clairement affichés au premier plan
    noeuds_liste = list(G.nodes())
    couleurs_noeuds, bordures_noeuds = [], []
    labels_blancs, labels_oranges, labels_bleus, labels_gris = {}, {}, {}, {}

    for n in noeuds_liste:
        if n == "N01":
            couleurs_noeuds.append("#2e7d32")
            bordures_noeuds.append("#1b5e20")
            labels_blancs[n] = n
        elif n == "N30":
            couleurs_noeuds.append("#c62828")
            bordures_noeuds.append("#7f0000")
            labels_blancs[n] = n
        elif n in ch_set:
            couleurs_noeuds.append("#fff3e0")
            bordures_noeuds.append("#d95f02")
            labels_oranges[n] = n
        elif n in nom_set:
            couleurs_noeuds.append("#e3f2fd")
            bordures_noeuds.append("#1565c0")
            labels_bleus[n] = n
        else:
            couleurs_noeuds.append("#f5f7fa")
            bordures_noeuds.append("#78909c")
            labels_gris[n] = n

    nx.draw_networkx_nodes(
        G, POS_RESEAU, nodelist=noeuds_liste, ax=ax,
        node_size=580, node_color=couleurs_noeuds, edgecolors=bordures_noeuds, linewidths=1.8
    ).set_zorder(8)

    for lbl_dict, col in [
        (labels_blancs, "white"),
        (labels_oranges, "#212121"),
        (labels_bleus, "#0d47a1"),
        (labels_gris, "#37474f"),
    ]:
        if lbl_dict:
            texts = nx.draw_networkx_labels(
                G, POS_RESEAU, labels=lbl_dict, ax=ax,
                font_size=8.4, font_weight="bold", font_color=col
            )
            for txt in texts.values():
                txt.set_zorder(10)

    liste_fermes = " et ".join(f"{u}-{v}" for u, v in sorted(fermes_norm))
    retard = arr_ch - arr_nom
    legende = [
        Line2D([0], [0], color="#d95f02", lw=3.0, ls="-",
               label=f"Nouvel itinéraire optimal ({arr_ch - T_10H:.1f} min, arrivée {formater_heure(arr_ch)})"),
        Line2D([0], [0], color="#1565c0", lw=2.4, ls="--",
               label=f"Itinéraire nominal sans fermeture ({arr_nom - T_10H:.1f} min, arrivée {formater_heure(arr_nom)})"),
        Line2D([0], [0], color="#212121", lw=2.8, ls="-.",
               label=f"Liaisons fermées en 10h-16h ({liste_fermes} — hypothèse)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2e7d32",
               markeredgecolor="#1b5e20", markersize=10, label="Usine (N01)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#c62828",
               markeredgecolor="#7f0000", markersize=10, label="Chantier (N30)"),
        Line2D([0], [0], color="#cfd8dc", lw=1.3, ls="-", label="Autres liaisons (durées affichées en min)"),
    ]
    ax.legend(handles=legende, loc="lower left", frameon=True, facecolor="white",
              edgecolor="#cfd8dc", fontsize=8.4)
    ax.set_title(
        f"Question 3 — Fermeture de {liste_fermes} en 10h-16h (départ 10h00 | retard : +{retard:.1f} min)",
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


def generer_latex_tableau_q3(df_q3: pd.DataFrame, fichier_tex: Path):
    """Exporte un tableau LaTeX sobre prêt à être inséré dans le rapport."""
    lignes_tex = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Comparaison des itinéraires avant et après fermeture de N05--N12 et N14--N17 (10h00--16h00)}",
        "\\label{tab:q3_chantier}",
        "\\begin{tabular}{lcccc}",
        "\\hline",
        "\\textbf{Départ} & \\textbf{Durée initiale} & \\textbf{Durée chantier} & \\textbf{Arrivée chantier} & \\textbf{Retard} \\\\",
        "\\hline",
    ]
    for _, r in df_q3.iterrows():
        var_str = f"+{r['Variation_duree_min']:.1f} min" if r["Variation_duree_min"] > 0 else "0,0 min"
        lignes_tex.append(
            f"{r['Scenario_depart']} & {r['Duree_initiale_min']:.1f} min & "
            f"{r['Duree_chantier_min']:.1f} min & {r['Arrivee_chantier']} & {var_str} \\\\"
        )
    lignes_tex.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
    fichier_tex.write_text("\n".join(lignes_tex), encoding="utf-8")


def executer_tests_q3(G: nx.Graph, axes_fermes: set[tuple[str, str]], chemin_ch: list[str], arr_ch: float):
    assert G.number_of_nodes() == 30 and G.number_of_edges() == 52
    assert len(axes_fermes) == 2
    G_red = G.copy()
    G_red.remove_edges_from(axes_fermes)
    assert nx.is_connected(G_red)
    assert arr_ch < float("inf") and chemin_ch[0] == "N01" and chemin_ch[-1] == "N30"


if __name__ == "__main__":
    dirs = dossiers_sortie()
    G, Gp = construire_graphes()

    departs = [
        ("06h00 (avant travaux)", T_06H),
        ("09h30 (passage avant 10h00)", 9 * 60 + 30.0),
        ("09h45 (transition 10h00)", 9 * 60 + 45.0),
        ("10h00 (créneau 10h-16h)", T_10H),
    ]

    lignes, res_10h = [], {}
    for libelle, t0 in departs:
        arr_nom, p_nom = td_dijkstra_chantier(Gp, "N01", "N30", t0, set())
        arr_ch, p_ch = td_dijkstra_chantier(Gp, "N01", "N30", t0, AXES_FERMES_10H_16H)
        lignes.append({
            "Scenario_depart": libelle,
            "Depart_min": t0,
            "Duree_initiale_min": round(arr_nom - t0, 2),
            "Arrivee_initiale": formater_heure(arr_nom),
            "Duree_chantier_min": round(arr_ch - t0, 2),
            "Arrivee_chantier": formater_heure(arr_ch),
            "Variation_duree_min": round(arr_ch - arr_nom, 2),
            "Itineraire_initial": " -> ".join(p_nom),
            "Itineraire_chantier": " -> ".join(p_ch),
        })
        if t0 == T_10H:
            res_10h = {"p_nom": p_nom, "arr_nom": arr_nom, "p_ch": p_ch, "arr_ch": arr_ch}

    executer_tests_q3(G, AXES_FERMES_10H_16H, res_10h["p_ch"], res_10h["arr_ch"])
    df_q3 = pd.DataFrame(lignes)
    df_q3.to_csv(dirs["tableaux"] / "tableau_comparaison_q3.csv", index=False, encoding="utf-8-sig")
    generer_latex_tableau_q3(df_q3, dirs["rapport"] / "tableau_q3.tex")

    print("=== QUESTION 3 : SCÉNARIO DE FERMETURE DE DEUX AXES EN 10h-16h ===")
    print(df_q3[["Scenario_depart", "Duree_initiale_min", "Duree_chantier_min",
                 "Arrivee_chantier", "Variation_duree_min"]].to_string(index=False))

    tracer_fig05_fermetures_q3(
        G, res_10h["p_nom"], res_10h["arr_nom"], res_10h["p_ch"], res_10h["arr_ch"],
        AXES_FERMES_10H_16H, [dirs["finales"] / "fig05_fermetures_q3"]
    )
    print("Figure fig05_fermetures_q3.{png,pdf} et tableau LaTeX générés avec succès.")
