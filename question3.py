import heapq
from pathlib import Path
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from informationGeneral import (
    POS_RESEAU,
    T_06H,
    T_10H,
    T_16H,
    arete_courbee_si_proche,
    configurer_style_matplotlib,
    construire_graphes,
    dossiers_sortie,
    formater_heure,
    norm_arete,
    sauvegarder_figure,
    temps_parcours_arc,
)


configurer_style_matplotlib(legend_fontsize=9.2)

# HYPOTHÈSE DE SIMULATION (modifiable) — Non issue des données originales
AXES_FERMES_10H_16H = {("N05", "N12"), ("N14", "N17")}


# TD-Dijkstra adapté au scénario de chantier : si on arrive sur un sommet u entre
# 10h00 et 16h00, l'algorithme ignore les arcs listés dans axes_fermes.
# Retourne l'heure d'arrivée et le chemin trouvé (liste vide si inaccessible).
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


# Génère la figure 05 : affiche le réseau complet avec les deux axes fermés (badge "FERMÉ"),
# l'ancien chemin nominal en bleu pointillé, le nouvel itinéraire dévié en orange plein
# (avec ses durées 10h-16h) et le retard dans le titre.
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
        sauvegarder_figure(fig, p)
    plt.close()


# Convertit le tableau de comparaison Q3 en code LaTeX (\begin{table}...) et l'écrit
# dans fichier_tex pour pouvoir l'intégrer directement dans mon rapport.
def generer_latex_tableau_q3(lignes_q3: list[dict], fichier_tex: Path):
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
    for r in lignes_q3:
        var_str = f"+{r['Variation_duree_min']:.1f} min" if r["Variation_duree_min"] > 0 else "0,0 min"
        lignes_tex.append(
            f"{r['Scenario_depart']} & {r['Duree_initiale_min']:.1f} min & "
            f"{r['Duree_chantier_min']:.1f} min & {r['Arrivee_chantier']} & {var_str} \\\\"
        )
    lignes_tex.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
    fichier_tex.write_text("\n".join(lignes_tex), encoding="utf-8")


# Tests de cohérence pour Q3 : vérifie que même en supprimant les 2 axes fermés,
# le réseau reste connexe et qu'un chemin valide relie toujours N01 à N30.
def executer_tests_q3(G: nx.Graph, axes_fermes: set[tuple[str, str]], chemin_ch: list[str], arr_ch: float):
    assert G.number_of_nodes() == 30 and G.number_of_edges() == 52
    assert len(axes_fermes) == 2
    G_red = G.copy()
    G_red.remove_edges_from(axes_fermes)
    assert nx.is_connected(G_red)
    assert arr_ch < float("inf") and chemin_ch[0] == "N01" and chemin_ch[-1] == "N30"


if __name__ == "__main__":
    dirs = dossiers_sortie(inclure_rapport=True)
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
    generer_latex_tableau_q3(lignes, dirs["rapport"] / "tableau_q3.tex")

    print("=== QUESTION 3 : SCÉNARIO DE FERMETURE DE DEUX AXES EN 10h-16h ===")
    print(f"{'Scenario':<30} {'Init (min)':>10} {'Chantier':>10} {'Arrivee':<11} {'Retard':>8}")
    for r in lignes:
        print(
            f"{r['Scenario_depart']:<30} {r['Duree_initiale_min']:>10.1f} {r['Duree_chantier_min']:>10.1f} "
            f"{r['Arrivee_chantier']:<11} {r['Variation_duree_min']:>8.1f}"
        )

    tracer_fig05_fermetures_q3(
        G, res_10h["p_nom"], res_10h["arr_nom"], res_10h["p_ch"], res_10h["arr_ch"],
        AXES_FERMES_10H_16H, [dirs["finales"] / "fig05_fermetures_q3"]
    )
    print("Figure fig05_fermetures_q3.pdf et tableau LaTeX générés avec succès.")
