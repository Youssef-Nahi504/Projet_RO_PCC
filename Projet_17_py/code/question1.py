from collections import deque
import heapq
from pathlib import Path
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from informationGeneral import (
    LIAISONS_OFFICIELLES,
    POS_RESEAU,
    T_06H,
    arete_courbee_si_proche,
    configurer_style_matplotlib,
    construire_graphes,
    dossiers_sortie,
    formater_heure,
    norm_arete,
    sauvegarder_figure,
    temps_parcours_arc_et_creneau,
)


configurer_style_matplotlib(legend_fontsize=9.5)

# Décalages manuels des badges de temps cumulé pour Q1 (évite que le texte touche une arête)
OFFSETS_CUMUL_Q1 = {
    "N05": (-0.015, -0.058),
    "N12": (0.018, 0.052),
    "N13": (-0.025, 0.055),
    "N14": (-0.048, 0.048),
    "N17": (0.020, -0.056),
    "N09": (-0.025, 0.055),
    "N30": (-0.045, -0.062),
}


# Parcours en largeur (BFS) à partir de N01 pour vérifier que tout le réseau est
# connexe (on doit pouvoir atteindre les 30 sommets). Retourne (True/False, ordre de visite).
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


# Algorithme de Dijkstra dépendant du temps (TD-Dijkstra) : le poids d'un arc
# change selon l'heure d'arrivée au sommet u. Retourne l'heure d'arrivée finale,
# la liste des nœuds du chemin optimal et le détail étape par étape pour le tableau.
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
            duree, _ = temps_parcours_arc_et_creneau(t_u, Gp[u][v]["taus"])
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
        duree, creneau = temps_parcours_arc_et_creneau(t_courant, Gp[u][v]["taus"])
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


# Dessine les 30 sommets du réseau sur l'axe matplotlib :
# N01 en vert (départ), N30 en rouge (arrivée), les sommets du chemin choisi
# mis en couleur et les autres en gris clair pour garder la figure lisible.
def dessiner_noeuds_sobres(G: nx.Graph, ax, chemin: list[str] | None = None,
                           couleur_chemin: str = "#c62828", fond_chemin: str = "#ffebee",
                           node_size: int = 560, font_size: float = 8.5):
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


# Génère la figure 01 : vue globale et sobre du réseau initial (30 sommets et
# 52 arêtes, sans afficher les temps sur les liens) et l'enregistre aux chemins donnés.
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
        sauvegarder_figure(fig, p)
    plt.close()


# Génère la figure 02 : met en rouge le chemin optimal trouvé par TD-Dijkstra à 06h00,
# affiche la durée de chaque arc emprunté et ajoute un badge jaune avec le temps cumulé (Σ).
def tracer_fig02_chemin_q1(G: nx.Graph, chemin: list[str], etapes: list[dict],
                           arr_min: float, chemins_sortie: list[Path]):
    aretes_opt = {norm_arete(a, b) for a, b in zip(chemin[:-1], chemin[1:])}
    cumuls = {e["Destination"]: (e["Duree_cumulee_min"], e["Heure_arrivee"][:5]) for e in etapes}

    fig, ax = plt.subplots(figsize=(11.5, 7.2))

    for u, v, data in G.edges(data=True):
        est_opt = norm_arete(u, v) in aretes_opt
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
        sauvegarder_figure(fig, p)
    plt.close()


# Série de vérifications automatiques (assert) pour être sûr que Q1 est correct :
# taille du graphe (30/52/104), connexité, règle FIFO (t1 <= t2 <= t3), extrémités et somme des durées.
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

    print("=== QUESTION 1 : GRAPHE ET TD-DIJKSTRA À 06h00 ===")
    print(f"Connexité BFS : {connexe_bfs} ({len(ordre_bfs)}/30 sommets)")
    print(f"Chemin        : {' -> '.join(chemin)} | Durée : {arr_min - T_06H:.1f} min | Arrivée : {formater_heure(arr_min)}")
    print(f"{'Etape':>5} {'Liaison':<12} {'Depart':<11} {'Duree (min)':>11} {'Arrivee':<11} {'Cumul (min)':>11}")
    for e in etapes:
        print(
            f"{e['Etape']:>5} {e['Liaison']:<12} {e['Heure_depart']:<11} "
            f"{e['Temps_parcours_min']:>11.1f} {e['Heure_arrivee']:<11} {e['Duree_cumulee_min']:>11.1f}"
        )

    tracer_fig01_graphe_initial(G, [
        dirs["finales"] / "fig01_graphe_initial",
    ])
    tracer_fig02_chemin_q1(G, chemin, etapes, arr_min, [
        dirs["finales"] / "fig02_chemin_optimal_q1",
    ])
    print("Figures fig01_graphe_initial.pdf et fig02_chemin_optimal_q1.pdf générées avec succès.")
