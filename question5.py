"""
Projet 17 (ENSAM Casablanca - Filière GEM)
Question 5 : Analyse critique de l'hypothèse FIFO et variabilité du trafic

Génère :
  - Deux figures finales séparées (PNG 300 DPI + PDF vectoriel) dans figures_finales/ :
      * fig07_histogramme_q5.{png,pdf} (distribution sur P1 + indicateurs statistiques)
      * fig08_boxplot_q5.{png,pdf}     (boîtes à moustaches comparatives P1, P2, P3)
  - Résultats complémentaires dans resultats/ :
      * graphique_scenarios_q5.png
      * tableau_scenarios_q5.csv
"""

import heapq
from pathlib import Path
import random
import numpy as np
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12.5,
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.0,
})

# Paramètres reproductibles de la simulation expérimentale (clairement identifiés)
N_SIMULATIONS = 5000
GRAINE_ALEATOIRE = 17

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

T_07H30 = 7 * 60 + 30.0
T_07H45 = 7 * 60 + 45.0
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


def construire_digraphe() -> nx.DiGraph:
    Gp = nx.DiGraph()
    for u, v, t1, t2, t3 in LIAISONS_OFFICIELLES:
        taus = (t1, t2, t3)
        Gp.add_edge(u, v, taus=taus)
        Gp.add_edge(v, u, taus=taus)
    return Gp


def verifier_fifo_donnees() -> pd.DataFrame:
    lignes = []
    for u, v, t1, t2, t3 in LIAISONS_OFFICIELLES:
        lignes.append({
            "Liaison": f"{u}-{v}",
            "tau_1": t1, "tau_2": t2, "tau_3": t3,
            "FIFO_large": t1 <= t2 <= t3,
            "FIFO_strict": t1 < t2 < t3,
        })
    return pd.DataFrame(lignes)


def contre_exemple_non_fifo() -> tuple[float, float]:
    def tau(u, v, t):
        if (u, v) == ("s", "v"):
            return 2.0
        if (u, v) == ("s", "u"):
            return 3.0
        if (u, v) == ("u", "v"):
            return 1.0
        if (u, v) == ("v", "z"):
            return 10.0 if t < 4.0 else 2.0
        raise KeyError((u, v))

    adj = {"s": ["v", "u"], "u": ["v"], "v": ["z"], "z": []}
    d = {x: float("inf") for x in adj}
    d["s"] = 0.0
    tas = [(0.0, "s")]
    fermes = set()

    while tas:
        tu, x = heapq.heappop(tas)
        if x in fermes:
            continue
        fermes.add(x)
        for y in adj[x]:
            if y in fermes:
                continue
            arr = tu + tau(x, y, tu)
            if arr < d[y]:
                d[y] = arr
                heapq.heappush(tas, (arr, y))

    return d["z"], 6.0


def evaluer_duree_chemin(Gp: nx.DiGraph, chemin: list[str], t0: float,
                         multiplicateurs: dict | None = None) -> float:
    t_cur = t0
    for u, v in zip(chemin[:-1], chemin[1:]):
        t1, t2, t3 = Gp[u][v]["taus"]
        tau_base = t1 if t_cur < T_10H else (t2 if t_cur < T_16H else t3)
        mult = 1.0 if multiplicateurs is None else multiplicateurs.get((u, v), multiplicateurs.get((v, u), 1.0))
        t_cur += tau_base * mult
    return t_cur - t0


def simuler_monte_carlo(Gp: nx.DiGraph, itineraires: dict[str, list[str]],
                        t0: float, n_sim: int = N_SIMULATIONS, seed: int = GRAINE_ALEATOIRE):
    """
    SIMULATION EXPÉRIMENTALE REPRODUCTIBLE (graine fixée) :
      - Facteur macroscopique urbain : lognormal(mu=0, sigma=0.14)
      - Aléa local par liaison : triangulaire(min=0.90, max=1.35, mode=1.00)
    """
    rng = random.Random(seed)
    aretes = [(u, v) for u, v, _, _, _ in LIAISONS_OFFICIELLES]
    durees = {nom: [] for nom in itineraires}

    for _ in range(n_sim):
        facteur_macro = rng.lognormvariate(0.0, 0.14)
        mults = {e: facteur_macro * rng.triangular(0.90, 1.35, 1.00) for e in aretes}
        for nom, chemin in itineraires.items():
            durees[nom].append(evaluer_duree_chemin(Gp, chemin, t0, mults))

    stats_rows = []
    for nom, vals in durees.items():
        arr = np.array(vals)
        moy = float(np.mean(arr))
        std = float(np.std(arr, ddof=1))
        q05 = float(np.percentile(arr, 5))
        q50 = float(np.percentile(arr, 50))
        q95 = float(np.percentile(arr, 95))
        p_45 = 100.0 * float(np.mean(arr <= 45.0))
        p_60 = 100.0 * float(np.mean(arr <= 60.0))
        stats_rows.append({
            "Source_donnees": f"Simulation experimentale (Monte-Carlo N={n_sim}, seed={seed})",
            "Itineraire": nom,
            "Moyenne_min": round(moy, 2),
            "Ecart_type_min": round(std, 2),
            "Q05_min": round(q05, 2),
            "Q50_mediane_min": round(q50, 2),
            "Q95_min": round(q95, 2),
            "Pire_cas_max_min": round(float(np.max(arr)), 2),
            "Arrivee_moyenne_si_07h45": formater_heure(T_07H45 + moy),
            "Arrivee_moyenne_si_07h30": formater_heure(T_07H30 + moy),
            "P_duree_inf_45min_07h45_pct": round(p_45, 2),
            "P_duree_inf_60min_07h30_pct": round(p_60, 2),
        })
    return pd.DataFrame(stats_rows), durees


# ---------------------------------------------------------------------------
# Figure 07 : Histogramme dédié sur P1 (indicateurs + seuils décisionnels)
# ---------------------------------------------------------------------------
def tracer_fig07_histogramme(durees: dict[str, list[float]], df_mc: pd.DataFrame, chemins_sortie: list[Path]):
    nom_p1 = "P1_nominal (N17-N09-N30)"
    vals = np.array(durees[nom_p1])
    r = df_mc[df_mc["Itineraire"] == nom_p1].iloc[0]

    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    ax.hist(vals, bins=42, density=True, color="#457b9d", alpha=0.80,
            edgecolor="white", linewidth=0.6,
            label=f"Distribution simulée sur P1 (N = {N_SIMULATIONS}, graine = {GRAINE_ALEATOIRE})")

    ax.axvline(r["Moyenne_min"], color="#0d47a1", ls="-", lw=2.2,
               label=f"Moyenne : {r['Moyenne_min']:.2f} min (σ = {r['Ecart_type_min']:.2f} min)")
    ax.axvline(r["Q50_mediane_min"], color="#00838f", ls=":", lw=2.2,
               label=f"Médiane (Q50) : {r['Q50_mediane_min']:.2f} min")
    ax.axvline(r["Q95_min"], color="#ef6c00", ls="-.", lw=2.2,
               label=f"Quantile 95 % (Q95) : {r['Q95_min']:.2f} min")
    ax.axvline(45.0, color="#c62828", ls="--", lw=2.2,
               label=f"Budget 45 min (départ 07h45) : P(≤ 45) = {r['P_duree_inf_45min_07h45_pct']:.1f} %")
    ax.axvline(60.0, color="#2e7d32", ls="--", lw=2.2,
               label=f"Budget 60 min (départ 07h30) : P(≤ 60) = {r['P_duree_inf_60min_07h30_pct']:.1f} %")

    ax.set_xlabel("Durée simulée du trajet (minutes)", fontsize=10.5)
    ax.set_ylabel("Densité empirique de probabilité", fontsize=10.5)
    ax.set_title(
        "Question 5 — Histogramme des durées simulées (itinéraire nominal P1)",
        fontsize=12.5, fontweight="bold", pad=22,
    )
    ax.text(
        0.5, 1.02,
        f"Hypothèses (simulation) : aléa global log-normal (σ=0,14) × aléa local triangulaire [0,90 ; 1,35] | graine={GRAINE_ALEATOIRE}",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=8.8, color="#455a64", style="italic",
    )
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cfd8dc", fontsize=8.8)
    ax.grid(True, ls="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    for p in chemins_sortie:
        if p.suffix == ".png":
            fig.savefig(p, dpi=300, bbox_inches="tight")
        else:
            sauvegarder_figure(fig, p)
    plt.close()


# ---------------------------------------------------------------------------
# Figure 08 : Boxplot comparatif des 3 itinéraires candidats
# ---------------------------------------------------------------------------
def tracer_fig08_boxplot(durees: dict[str, list[float]], df_mc: pd.DataFrame, chemins_sortie: list[Path]):
    noms = list(durees.keys())
    fig, ax = plt.subplots(figsize=(11.2, 5.4))

    bp = ax.boxplot(
        [durees[k] for k in noms],
        vert=False, patch_artist=True, showmeans=True, widths=0.52,
        meanprops=dict(marker="D", markerfacecolor="#fbc02d", markeredgecolor="#212121", markersize=7),
        medianprops=dict(color="#b71c1c", linewidth=2.0),
        whiskerprops=dict(color="#455a64", linewidth=1.2),
        capprops=dict(color="#455a64", linewidth=1.2),
        flierprops=dict(marker="o", markersize=3, alpha=0.35, markerfacecolor="#78909c", markeredgecolor="none"),
    )
    couleurs_boites = ["#bbdefb", "#c8e6c9", "#ffe0b2"]
    for patch, col in zip(bp["boxes"], couleurs_boites):
        patch.set_facecolor(col)
        patch.set_edgecolor("#37474f")
        patch.set_linewidth(1.2)

    ax.axvline(45.0, color="#c62828", ls="--", lw=1.9, label="Budget 45 min (départ 07h45)")
    ax.axvline(60.0, color="#2e7d32", ls="--", lw=1.9, label="Budget 60 min (départ 07h30)")

    # Encadré statistique aligné sur la droite pour chaque itinéraire
    x_max = max(max(durees[k]) for k in noms)
    ax.set_xlim(left=min(min(durees[k]) for k in noms) - 2, right=x_max + 26)
    for idx, k in enumerate(noms, start=1):
        r = df_mc[df_mc["Itineraire"] == k].iloc[0]
        resume = (
            f"μ = {r['Moyenne_min']:.1f} | Med = {r['Q50_mediane_min']:.1f}\n"
            f"σ = {r['Ecart_type_min']:.1f} | Q95 = {r['Q95_min']:.1f} min"
        )
        ax.text(x_max + 2.0, idx, resume, va="center", ha="left", fontsize=8.3,
                color="#263238", bbox=dict(boxstyle="round,pad=0.22", fc="#f5f7fa", ec="#cfd8dc"))

    ax.set_yticks([1, 2, 3])
    ax.set_yticklabels(noms, fontsize=9.8, fontweight="medium")
    ax.set_xlabel("Durée simulée du trajet (minutes)", fontsize=10.5)
    ax.set_title(
        f"Question 5 — Comparaison de dispersion par itinéraire (N = {N_SIMULATIONS}, graine = {GRAINE_ALEATOIRE})",
        fontsize=12.5, fontweight="bold", pad=12,
    )
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cfd8dc", fontsize=9.0)
    ax.grid(True, axis="x", ls="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    for p in chemins_sortie:
        if p.suffix == ".png":
            fig.savefig(p, dpi=300, bbox_inches="tight")
        else:
            sauvegarder_figure(fig, p)
    plt.close()


def executer_tests_q5(df_fifo: pd.DataFrame, dijk_nf: float, exact_nf: float, df_mc: pd.DataFrame):
    assert len(df_fifo) == 52
    assert df_fifo["FIFO_large"].all() and df_fifo["FIFO_strict"].all()
    assert dijk_nf > exact_nf
    for _, r in df_mc.iterrows():
        assert r["Q05_min"] <= r["Q50_mediane_min"] <= r["Q95_min"] <= r["Pire_cas_max_min"]
        assert 0.0 <= r["P_duree_inf_45min_07h45_pct"] <= r["P_duree_inf_60min_07h30_pct"] <= 100.0


if __name__ == "__main__":
    dirs = dossiers_sortie()
    Gp = construire_digraphe()

    df_fifo = verifier_fifo_donnees()
    dijk_nf, exact_nf = contre_exemple_non_fifo()

    itineraires = {
        "P1_nominal (N17-N09-N30)": ["N01", "N05", "N12", "N13", "N14", "N17", "N09", "N30"],
        "P2_sud (N17-N25-N30)":     ["N01", "N05", "N12", "N13", "N14", "N17", "N25", "N30"],
        "P3_alt (N18-N25-N30)":     ["N01", "N05", "N12", "N13", "N14", "N18", "N25", "N30"],
    }

    scenarios_discrets = [
        ("Fluide (x0.90)", 0.25, 0.90),
        ("Nominal (x1.00)", 0.50, 1.00),
        ("Congestion moderee (x1.35)", 0.20, 1.35),
        ("Embouteillage severe (x1.65)", 0.05, 1.65),
    ]
    lignes_discrets = []
    for nom, chemin in itineraires.items():
        dur_base = evaluer_duree_chemin(Gp, chemin, T_07H45)
        for s_nom, prob, coef in scenarios_discrets:
            d_sim = round(dur_base * coef, 2)
            lignes_discrets.append({
                "Source_donnees": "Simulation experimentale (scenario discret)",
                "Itineraire": nom,
                "Scenario": s_nom,
                "Probabilite": prob,
                "Duree_simulee_min": d_sim,
                "Arrivee_si_07h45": formater_heure(T_07H45 + d_sim),
                "Arrivee_si_07h30": formater_heure(T_07H30 + d_sim),
            })
    df_discrets = pd.DataFrame(lignes_discrets)

    df_mc, durees_mc = simuler_monte_carlo(Gp, itineraires, T_07H45, n_sim=N_SIMULATIONS, seed=GRAINE_ALEATOIRE)
    executer_tests_q5(df_fifo, dijk_nf, exact_nf, df_mc)

    print("=== QUESTION 5 : ANALYSE CRITIQUE FIFO ET VARIABILITÉ DU TRAFIC ===")
    print(f"FIFO vérifiée sur 52 liaisons | Contre-exemple non-FIFO : {dijk_nf:.1f} vs {exact_nf:.1f} min")
    print("\nStatistiques Monte-Carlo (N = 5000, graine = 17) :")
    print(df_mc[["Itineraire", "Moyenne_min", "Ecart_type_min", "Q05_min", "Q50_mediane_min",
                 "Q95_min", "Pire_cas_max_min", "P_duree_inf_45min_07h45_pct",
                 "P_duree_inf_60min_07h30_pct"]].to_string(index=False))

    df_export = pd.concat([df_mc, df_discrets], ignore_index=True)
    df_export.to_csv(dirs["tableaux"] / "tableau_scenarios_q5.csv", index=False, encoding="utf-8-sig")

    tracer_fig07_histogramme(durees_mc, df_mc, [
        dirs["finales"] / "fig07_histogramme_q5",
        dirs["graphes"] / "graphique_scenarios_q5.png",
    ])
    tracer_fig08_boxplot(durees_mc, df_mc, [
        dirs["finales"] / "fig08_boxplot_q5",
    ])
    print("Figures fig07_histogramme_q5.{png,pdf} et fig08_boxplot_q5.{png,pdf} générées avec succès.")
