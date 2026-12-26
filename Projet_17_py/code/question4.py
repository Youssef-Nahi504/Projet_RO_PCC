import heapq
from pathlib import Path
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from informationGeneral import (
    T_06H,
    T_10H,
    T_16H,
    configurer_style_matplotlib,
    construire_graphes,
    dossiers_sortie,
    formater_heure,
    sauvegarder_figure,
    temps_parcours_arc,
)


configurer_style_matplotlib(legend_fontsize=9.0)

T_07H30 = 7 * 60 + 30.0
T_08H30 = 8 * 60 + 30.0


# Formateur matplotlib pour afficher les graduations des axes X et Y en format HHhMM
# (ex: 480 min affiché comme "08h00") sur le graphique de la question 4.
def fmt_axe_heure(x, _pos) -> str:
    hh = int(x // 60)
    mm = int(round(x % 60))
    if mm == 60:
        hh += 1
        mm = 0
    return f"{hh:02d}h{mm:02d}"


# Fonction inverse d'un arc : si on veut arriver à destination au plus tard à l'heure
# beta, elle retourne l'heure de départ la plus tardive possible sur cet arc en tenant
# compte des changements de créneau (06h, 10h, 16h). Sert à la recherche arrière.
def f_arc_inv(beta: float, taus: tuple[float, float, float], eps: float = 1e-6) -> float:
    t1, t2, t3 = taus
    if beta >= T_16H + t3:
        return beta - t3
    elif beta >= T_16H + t2:
        return T_16H - eps
    elif beta >= T_10H + t2:
        return beta - t2
    elif beta >= T_10H + t1:
        return T_10H - eps
    elif beta >= T_06H + t1:
        return beta - t1
    return float("-inf")


# TD-Dijkstra classique (en avant) : à partir d'une heure de départ t_depart à la source,
# calcule l'heure d'arrivée la plus tôt à la cible et renvoie aussi le chemin optimal.
def td_dijkstra(Gp: nx.DiGraph, source: str, cible: str, t_depart: float):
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


# Recherche arrière (Dijkstra inversé depuis N30) : on part de l'échéance imposée
# (08h30) et on remonte les arcs avec f_arc_inv pour trouver directement l'heure
# de départ la plus tardive possible à N01 ainsi que le chemin correspondant.
def recherche_arriere(Gp: nx.DiGraph, source: str, cible: str, echeance: float):
    u = {v: float("-inf") for v in Gp.nodes()}
    succ = {v: None for v in Gp.nodes()}
    u[cible] = echeance
    tas = [(-echeance, cible)]
    fermes = set()

    while tas:
        neg_beta, j = heapq.heappop(tas)
        beta = -neg_beta
        if j in fermes:
            continue
        fermes.add(j)
        if j == source:
            break
        for i in sorted(Gp.predecessors(j)):
            if i in fermes:
                continue
            dep_i = f_arc_inv(beta, Gp[i][j]["taus"])
            if dep_i > u[i]:
                u[i] = dep_i
                succ[i] = j
                heapq.heappush(tas, (-dep_i, i))

    chemin, cur = [], source
    while cur is not None:
        chemin.append(cur)
        cur = succ[cur]
    return u[source], chemin


# Deuxième méthode pour vérifier le résultat : recherche par dichotomie entre t_min
# et l'échéance en appelant td_dijkstra à chaque étape, pour approcher l'heure de
# départ maximale permettant encore d'arriver avant 08h30 (à tol minutes près).
def dichotomie_depart_au_plus_tard(Gp: nx.DiGraph, source: str, cible: str,
                                  t_min: float, echeance: float, tol: float = 1e-5) -> float:
    lo, hi = t_min, echeance
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        arr, _ = td_dijkstra(Gp, source, cible, mid)
        if arr <= echeance:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return lo


# Génère la figure 06 : trace la courbe continue heure d'arrivée = g(heure de départ),
# la ligne d'échéance 08h30, la zone admissible en vert, les points testés toutes les
# 15 min, le dernier départ valide de la grille (07h45) et le compromis recommandé (07h30).
def tracer_fig06_q4(lignes: list[dict], Gp: nx.DiGraph, t0_star: float,
                    dernier_grille: dict, chemins_sortie: list[Path]):
    t_grid = [T_06H + i for i in range(0, 241)]
    g_grid = [td_dijkstra(Gp, "N01", "N30", t)[0] for t in t_grid]

    arr_0730, _ = td_dijkstra(Gp, "N01", "N30", T_07H30)
    marge_0730 = T_08H30 - arr_0730

    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    ax.axvspan(T_06H, t0_star, color="#e8f5e9", alpha=0.65,
               label=f"Plage continue admissible [06h00, {formater_heure(t0_star)[:5]}]")

    ax.plot(t_grid, g_grid, color="#1565c0", lw=2.4, label="Heure d'arrivée optimale g(t₀)")

    ax.axhline(T_08H30, color="#c62828", ls="--", lw=2.0, label="Échéance maximale : 08h30")

    ax.axvline(t0_star, color="#37474f", ls=":", lw=1.8,
               label=f"Seuil théorique continu : {formater_heure(t0_star)}")

    adm = [r for r in lignes if r["Respecte_08h30"]]
    ref = [r for r in lignes if not r["Respecte_08h30"]]
    ax.scatter([r["Depart_min"] for r in adm], [r["Arrivee_min"] for r in adm], color="#2e7d32", s=44, zorder=5,
               label="Départs admissibles (grille 15 min)")
    ax.scatter([r["Depart_min"] for r in ref], [r["Arrivee_min"] for r in ref], color="#c62828", marker="x", s=46, zorder=5,
               label="Départs hors délai (> 08h30)")

    t_last = float(dernier_grille["Depart_min"])
    a_last = float(dernier_grille["Arrivee_min"])
    ax.scatter([t_last], [a_last], color="#f9a825", edgecolor="#212121", s=110, marker="D", zorder=7,
               label=f"Dernier départ grille 15 min : {dernier_grille['Depart']} (marge {dernier_grille['Marge_avant_08h30_min']:.1f} min)")

    ax.scatter([T_07H30], [arr_0730], color="#1b5e20", edgecolor="white", s=130, marker="*", zorder=8,
               label=f"Compromis recommandé : 07h30 (arrivée {formater_heure(arr_0730)[:5]}, marge {marge_0730:.1f} min)")

    ax.annotate(
        f"Seuil théorique\n{formater_heure(t0_star)} → 08h30",
        xy=(t0_star, T_08H30), xytext=(t0_star + 22, T_08H30 - 30),
        fontsize=8.6, fontweight="bold", color="#263238",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#37474f", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#37474f", lw=1.1),
    )
    ax.annotate(
        f"Grille 15 min : 07h45\n(arrivée {formater_heure(a_last)[:5]}, marge 5,6 min)",
        xy=(t_last, a_last), xytext=(t_last + 25, a_last - 52),
        fontsize=8.4, color="#5d4037",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fffde7", ec="#f9a825", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#f57f17", lw=1.1),
    )
    ax.annotate(
        f"Compromis recommandé : 07h30\n(marge de sécurité : {marge_0730:.1f} min)",
        xy=(T_07H30, arr_0730), xytext=(T_06H + 10, arr_0730 + 38),
        fontsize=8.6, fontweight="bold", color="#1b5e20",
        bbox=dict(boxstyle="round,pad=0.25", fc="#e8f5e9", ec="#2e7d32", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#2e7d32", lw=1.1),
    )

    ax.xaxis.set_major_locator(mticker.MultipleLocator(30))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(30))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_axe_heure))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_axe_heure))

    ax.set_xlabel("Heure de départ depuis l'usine N01", fontsize=10.5)
    ax.set_ylabel("Heure d'arrivée au chantier N30", fontsize=10.5)
    ax.set_title(
        "Question 4 — Heure d'arrivée selon l'heure de départ (contrainte ≤ 08h30)",
        fontsize=12.5, fontweight="bold", pad=10,
    )
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cfd8dc", fontsize=8.3)
    ax.grid(True, ls="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    for p in chemins_sortie:
        sauvegarder_figure(fig, p)
    plt.close()


# Tests de validation de Q4 : vérifie qu'on a bien les 17 créneaux (06h00 à 10h00 par pas
# de 15 min), que l'heure d'arrivée ne décroît jamais (FIFO), que la dichotomie et la
# recherche arrière donnent le même seuil, et que le drapeau Respecte_08h30 est cohérent.
def executer_tests_q4(lignes: list[dict], t0_dicho: float, t0_back: float):
    assert len(lignes) == 17
    assert all(lignes[i]["Arrivee_min"] <= lignes[i + 1]["Arrivee_min"] for i in range(len(lignes) - 1))
    assert abs(t0_dicho - t0_back) < 1e-3, "Dichotomie et recherche arrière doivent coïncider"
    for r in lignes:
        assert (r["Arrivee_min"] <= T_08H30 + 1e-9) == bool(r["Respecte_08h30"])


if __name__ == "__main__":
    dirs = dossiers_sortie()
    _, Gp = construire_graphes()

    lignes = []
    for k in range(17):
        t0 = T_06H + 15.0 * k
        arr, chemin = td_dijkstra(Gp, "N01", "N30", t0)
        lignes.append({
            "Depart": f"{int(t0 // 60):02d}h{int(t0 % 60):02d}",
            "Depart_min": t0,
            "Arrivee": formater_heure(arr),
            "Arrivee_min": round(arr, 2),
            "Duree_min": round(arr - t0, 2),
            "Marge_avant_08h30_min": round(T_08H30 - arr, 2),
            "Respecte_08h30": arr <= T_08H30 + 1e-9,
            "Itineraire": " -> ".join(chemin),
        })

    t0_dicho = dichotomie_depart_au_plus_tard(Gp, "N01", "N30", T_06H, T_08H30)
    t0_back, _ = recherche_arriere(Gp, "N01", "N30", T_08H30)
    executer_tests_q4(lignes, t0_dicho, t0_back)

    dernier_grille = [r for r in lignes if r["Respecte_08h30"]][-1]

    print("=== QUESTION 4 : DÉPARTS ENTRE 06h00 ET 10h00 (ÉCHÉANCE 08h30) ===")
    print(f"{'Depart':<8} {'Arrivee':<11} {'Duree':>8} {'Marge':>8} {'OK 08h30':>9}")
    for r in lignes:
        print(
            f"{r['Depart']:<8} {r['Arrivee']:<11} {r['Duree_min']:>8.1f} "
            f"{r['Marge_avant_08h30_min']:>8.1f} {str(r['Respecte_08h30']):>9}"
        )
    print(f"\nSeuil théorique continu (dichotomie / arrière) : {formater_heure(t0_back)}")
    print(f"Dernier départ admissible (grille 15 min)      : {dernier_grille['Depart']} -> {dernier_grille['Arrivee']}")

    tracer_fig06_q4(lignes, Gp, t0_back, dernier_grille, [
        dirs["finales"] / "fig06_depart_arrivee_q4",
    ])
    print("Figure fig06_depart_arrivee_q4.pdf générée avec succès.")
