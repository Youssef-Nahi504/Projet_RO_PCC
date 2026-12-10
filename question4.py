"""
Projet 17 (ENSAM Casablanca - Filière GEM)
Question 4 : Recherche de l'heure de départ optimale entre 06h00 et 10h00

Génère :
  - Figure finale (PNG 300 DPI + PDF vectoriel) dans figures_finales/ :
      * fig06_depart_arrivee_q4.{png,pdf}
  - Résultats complémentaires dans resultats/ :
      * graphique_depart_arrivee_q4.png
      * tableau_depart_arrivee_q4.csv
"""

import heapq
from pathlib import Path
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12.5,
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.0,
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

T_06H = 360.0
T_07H30 = 7 * 60 + 30.0
T_08H30 = 8 * 60 + 30.0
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


def fmt_axe_heure(x, _pos) -> str:
    hh = int(x // 60)
    mm = int(round(x % 60))
    if mm == 60:
        hh += 1
        mm = 0
    return f"{hh:02d}h{mm:02d}"


def construire_digraphe() -> nx.DiGraph:
    Gp = nx.DiGraph()
    for u, v, t1, t2, t3 in LIAISONS_OFFICIELLES:
        taus = (t1, t2, t3)
        Gp.add_edge(u, v, taus=taus)
        Gp.add_edge(v, u, taus=taus)
    return Gp


def temps_parcours_arc(t_entree: float, taus: tuple[float, float, float]) -> float:
    t1, t2, t3 = taus
    if t_entree < T_10H:
        return t1
    elif t_entree < T_16H:
        return t2
    return t3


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


# ---------------------------------------------------------------------------
# Figure 06 : Courbe départ -> arrivée, seuil 08h30, borne continue & grille
# ---------------------------------------------------------------------------
def tracer_fig06_q4(df: pd.DataFrame, Gp: nx.DiGraph, t0_star: float,
                    dernier_grille: pd.Series, chemins_sortie: list[Path]):
    t_grid = [T_06H + i for i in range(0, 241)]
    g_grid = [td_dijkstra(Gp, "N01", "N30", t)[0] for t in t_grid]

    arr_0730, _ = td_dijkstra(Gp, "N01", "N30", T_07H30)
    marge_0730 = T_08H30 - arr_0730

    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    # Zone admissible
    ax.axvspan(T_06H, t0_star, color="#e8f5e9", alpha=0.65,
               label=f"Plage continue admissible [06h00, {formater_heure(t0_star)[:5]}]")

    # Courbe continue g(t0)
    ax.plot(t_grid, g_grid, color="#1565c0", lw=2.4, label="Heure d'arrivée optimale g(t₀)")

    # Contrainte 08h30
    ax.axhline(T_08H30, color="#c62828", ls="--", lw=2.0, label="Échéance maximale : 08h30")

    # Seuil théorique continu t0*
    ax.axvline(t0_star, color="#37474f", ls=":", lw=1.8,
               label=f"Seuil théorique continu : {formater_heure(t0_star)}")

    # Points de la grille 15 min (admissibles vs tardifs)
    adm = df[df["Respecte_08h30"]]
    ref = df[~df["Respecte_08h30"]]
    ax.scatter(adm["Depart_min"], adm["Arrivee_min"], color="#2e7d32", s=44, zorder=5,
               label="Départs admissibles (grille 15 min)")
    ax.scatter(ref["Depart_min"], ref["Arrivee_min"], color="#c62828", marker="x", s=46, zorder=5,
               label="Départs hors délai (> 08h30)")

    # Mise en avant du dernier départ de la grille (07h45)
    t_last = float(dernier_grille["Depart_min"])
    a_last = float(dernier_grille["Arrivee_min"])
    ax.scatter([t_last], [a_last], color="#f9a825", edgecolor="#212121", s=110, marker="D", zorder=7,
               label=f"Dernier départ grille 15 min : {dernier_grille['Depart']} (marge {dernier_grille['Marge_avant_08h30_min']:.1f} min)")

    # Mise en avant du compromis recommandé (07h30)
    ax.scatter([T_07H30], [arr_0730], color="#1b5e20", edgecolor="white", s=130, marker="*", zorder=8,
               label=f"Compromis recommandé : 07h30 (arrivée {formater_heure(arr_0730)[:5]}, marge {marge_0730:.1f} min)")

    # Annotations ciblées sans chevauchement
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
        if p.suffix == ".png":
            fig.savefig(p, dpi=300, bbox_inches="tight")
        else:
            sauvegarder_figure(fig, p)
    plt.close()


def executer_tests_q4(df: pd.DataFrame, t0_dicho: float, t0_back: float):
    assert len(df) == 17
    assert df["Arrivee_min"].is_monotonic_increasing
    assert abs(t0_dicho - t0_back) < 1e-3, "Dichotomie et recherche arrière doivent coïncider"
    for _, r in df.iterrows():
        assert (r["Arrivee_min"] <= T_08H30 + 1e-9) == bool(r["Respecte_08h30"])


if __name__ == "__main__":
    dirs = dossiers_sortie()
    Gp = construire_digraphe()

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

    df_q4 = pd.DataFrame(lignes)
    t0_dicho = dichotomie_depart_au_plus_tard(Gp, "N01", "N30", T_06H, T_08H30)
    t0_back, _ = recherche_arriere(Gp, "N01", "N30", T_08H30)
    executer_tests_q4(df_q4, t0_dicho, t0_back)

    df_q4.to_csv(dirs["tableaux"] / "tableau_depart_arrivee_q4.csv", index=False, encoding="utf-8-sig")
    dernier_grille = df_q4[df_q4["Respecte_08h30"]].iloc[-1]

    print("=== QUESTION 4 : DÉPARTS ENTRE 06h00 ET 10h00 (ÉCHÉANCE 08h30) ===")
    print(df_q4[["Depart", "Arrivee", "Duree_min", "Marge_avant_08h30_min", "Respecte_08h30"]].to_string(index=False))
    print(f"\nSeuil théorique continu (dichotomie / arrière) : {formater_heure(t0_back)}")
    print(f"Dernier départ admissible (grille 15 min)      : {dernier_grille['Depart']} -> {dernier_grille['Arrivee']}")

    tracer_fig06_q4(df_q4, Gp, t0_back, dernier_grille, [
        dirs["finales"] / "fig06_depart_arrivee_q4",
        dirs["graphes"] / "graphique_depart_arrivee_q4.png",
    ])
    print("Figure fig06_depart_arrivee_q4.{png,pdf} générée avec succès.")
