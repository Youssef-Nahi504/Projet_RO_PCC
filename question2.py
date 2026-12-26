import heapq
from pathlib import Path
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from informationGeneral import (
    POS_RESEAU,
    T_06H,
    T_10H,
    arete_courbee_si_proche,
    configurer_style_matplotlib,
    construire_graphes,
    dossiers_sortie,
    formater_heure,
    norm_arete,
    sauvegarder_figure,
    temps_parcours_arc,
)


configurer_style_matplotlib(legend_fontsize=9.5)


# Version simple de TD-Dijkstra (dépendante du temps) pour retrouver le résultat
# de référence de Q1 (heure d'arrivée et chemin optimal au départ de t_depart).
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


# Dijkstra classique (statique) qui utilise uniquement poids_fixe (les temps du
# créneau 10h-16h) sans tenir compte de l'heure d'entrée sur chaque arête.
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


# Génère la figure 03 : affiche tous les sommets et relations du réseau en mettant
# en bleu le chemin optimal statique (poids fixes 10h-16h), avec la durée de chaque
# arc emprunté et l'écart total par rapport à Q1 dans le titre.
def tracer_fig03_chemin_statique(G: nx.Graph, chemin_stat: list[str], dur_stat: float,
                                 dur_td: float, chemins_sortie: list[Path]):
    aretes_stat = {norm_arete(a, b) for a, b in zip(chemin_stat[:-1], chemin_stat[1:])}
    chemin_set = set(chemin_stat)
    fig, ax = plt.subplots(figsize=(11.5, 7.2))

    for u, v, data in G.edges(data=True):
        est_opt = norm_arete(u, v) in aretes_stat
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
        sauvegarder_figure(fig, p)
    plt.close()


# Vérifie mes résultats de Q2 : je compare ma durée statique avec celle calculée
# par NetworkX et je vérifie que la somme des écarts par arc égale bien l'écart total.
def executer_tests_q2(G: nx.Graph, dur_td: float, dur_stat: float,
                      chemin_stat: list[str], lignes_arcs: list[dict]):
    assert G.number_of_nodes() == 30 and G.number_of_edges() == 52
    assert nx.is_connected(G)
    assert chemin_stat[0] == "N01" and chemin_stat[-1] == "N30"
    dur_nx = nx.dijkstra_path_length(G, "N01", "N30", weight="poids_fixe")
    assert abs(dur_stat - dur_nx) < 1e-6
    somme_diff = sum(r["Ecart_min"] for r in lignes_arcs)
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
    executer_tests_q2(G, dur_td, dur_stat, chemin_stat, lignes_arcs)

    print("=== QUESTION 2 : COMPARAISON Q1 VS Q2 ===")
    print(f"Q1 TD-Dijkstra (départ 06h00) : {' -> '.join(chemin_td)} | {dur_td:.1f} min | Arrivée : {formater_heure(arr_td)}")
    print(f"Q2 Statique 10h-16h (sim. 06h): {' -> '.join(chemin_stat)} | {dur_stat:.1f} min | Arrivée : {formater_heure(T_06H + dur_stat)} | Écart : +{ecart_min:.1f} min (+{ecart_pct:.1f}%)")
    print(f"Q2 Statique 10h-16h (dép. 10h): {' -> '.join(chemin_stat)} | {dur_stat:.1f} min | Arrivée : {formater_heure(T_10H + dur_stat)} | Écart : +{ecart_min:.1f} min (+{ecart_pct:.1f}%)")
    print("\nTableau arc par arc (vérification somme des écarts) :")
    print(f"{'Arc':<12} {'Q1 (min)':>10} {'Q2 (min)':>10} {'Ecart':>8} {'Hausse %':>9}")
    for r in lignes_arcs:
        print(
            f"{r['Arc']:<12} {r['Temps_Q1_06h_10h_min']:>10.1f} {r['Temps_Q2_10h_16h_min']:>10.1f} "
            f"{r['Ecart_min']:>8.1f} {r['Hausse_pct']:>8.1f}%"
        )
    total_q1 = sum(r["Temps_Q1_06h_10h_min"] for r in lignes_arcs)
    total_q2 = sum(r["Temps_Q2_10h_16h_min"] for r in lignes_arcs)
    total_ecart = sum(r["Ecart_min"] for r in lignes_arcs)
    print(f"{'TOTAL':<12} {total_q1:>10.1f} {total_q2:>10.1f} {total_ecart:>8.1f} {ecart_pct:>8.1f}%")

    tracer_fig03_chemin_statique(G, chemin_stat, dur_stat, dur_td, [
        dirs["finales"] / "fig03_chemin_statique_q2",
    ])
    print("Figure fig03_chemin_statique_q2.pdf générée avec succès.")
