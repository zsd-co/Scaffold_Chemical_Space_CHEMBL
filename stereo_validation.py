from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdFMCS
from rdkit.Chem.EnumerateStereoisomers import (
    EnumerateStereoisomers,
    StereoEnumerationOptions,
)
from rdkit.Chem.Scaffolds import MurckoScaffold
import matplotlib

# Suppress RDKit's per-molecule console notices (MorganGenerator deprecation
# advice, "non-ring atom marked aromatic", etc.).  With ~40k molecules these
# otherwise flood stderr with tens of thousands of identical lines.  Real RDKit
# failures still surface as None returns (handled everywhere below) or as Python
# exceptions, so no error information of value is lost.
RDLogger.DisableLog("rdApp.*")

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import cdist
from scipy.stats import gaussian_kde
import umap

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = ROOT / "stereo_output"

SEED = 42
SAMPLE_PER_SCAFFOLD = 1000      # sampled embedding for the separation index
QUICK_SAMPLE = 300              # --quick smoke-test size
KEY_IDX = 2                     # Scaffold 3 (0-based)
N_SCAFF = 10

# 10 spirooxindole scaffold cores, indexed 0..9 -> Scaffold 1..10
# (identical to skeleton_smiles_list in the upstream chembl.py)
SKELETON_SMILES = [
    "O=C1NC2=CC=CC=C2C1",
    "O=C1NC2=CC=CC=C2C13CCCC3",
    "O=C1NC2=CC=CC=C2C13CCC4C3CCC4",          # <-- Scaffold 3 (key)
    "O=C1NC2=CC=CC=C2C13CC3",
    "O=C1NC2=CC=CC=C2C13CCCCC3",
    "O=C1NC2=CC=CC=C2C13CC(C=CC=C4)=C4CC3",
    "O=C1NC2=CC=CC=C2C13CC(C=CC=C4)=C4C3",
    "O=C1NC2=CC=CC=C2C13CCC3",
    "O=C1NC2=CC=CC=C2C13C4(CCCC4)CCC3",
    "O=C1NC2=CC=CC=C2C13CCCC4=C3NC5=C4C=CC=C5",
]

UMAP_KW = dict(n_neighbors=15, min_dist=0.1, metric="jaccard", random_state=SEED)

# ---- shared matplotlib style (single source of truth for all figures) ------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "axes.grid": False,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "savefig.bbox": "tight",
})

# ---- colour system ---------------------------------------------------------
# RESERVED fixed colours (must never be reused by any other group):
GREEN = "#2ca02c"   # Scaffold 3 aggregate
RED = "#d62728"     # stereo-scaffold 3-1
BLUE = "#1f77b4"     # stereo-scaffold 3-2
#
# Every other group is clearly distinct from the three reserved colours and
# mutually distinct.  Only the narrow hue neighbourhoods of red (~0 deg),
# green (~120 deg) and blue (~204 deg) are excluded; the remaining groups come
# from the FULL spectrum (farthest-point selection in CIE76 Lab space with a
# minimum hue separation).  The palette spans magenta / lime-yellow / orange /
# cyan / yellow-olive / violet / teal / magenta-rose / purple.
_PARENT_OTHERS = [1, 2, 4, 5, 6, 7, 8, 9, 10]
_PARENT_PAL = [
    "#FF19FF",  # parent 1  (1-1)  magenta
    "#9BFF19",  # parent 2          lime-yellow
    "#FF5E19",  # parent 4          orange
    "#11A7B2",  # parent 5  (5-1)  cyan
    "#B2A447",  # parent 6          yellow-olive
    "#5947B2",  # parent 7  (7-1)  violet
    "#19FFD1",  # parent 8  (8-1)  teal
    "#B21182",  # parent 9          magenta-rose
    "#6A15D8",  # parent 10         purple
]
PARENT_COLOR = {p: _PARENT_PAL[i] for i, p in enumerate(_PARENT_OTHERS)}
PARENT_COLOR[3] = GREEN

# Spare distinct colours for the remaining Scaffold-3 stereoisomers (3-3..3-8),
# unused in the current dataset but kept so the code is robust to new hits.
_PARENT3_EXTRA = ["#FFA319", "#EAFF66", "#D666FF", "#B26347", "#82B211", "#FFD819"]

# Legacy 10-colour palette used only by the early parent-level 2x5 figure.
PALETTE_PARENT = {
    1: "#c0392b", 2: "#2980b9", 3: "#e67e22", 4: "#27ae60", 5: "#8e44ad",
    6: "#16a085", 7: "#d6336c", 8: "#b7950b", 9: "#1f3a93", 10: "#7cb342",
}


def color_for_stereo(sid: str) -> str:
    """Colour for a stereo-scaffold id: 3-1/3-2 reserved; 3-3..3-8 get their
    own distinct colours; every other parent's isomer inherits the parent hue."""
    if sid == "3-1":
        return RED
    if sid == "3-2":
        return BLUE
    p = int(str(sid).split("-")[0])
    if p == 3:
        lab = int(str(sid).split("-")[1])
        return _PARENT3_EXTRA[(lab - 3) % len(_PARENT3_EXTRA)]
    return PARENT_COLOR.get(p, "#777777")


# --------------------------------------------------------------------------- #
# Path / IO helpers
# --------------------------------------------------------------------------- #
def resolve_data_dir(cli_value: str | None) -> Path:
    """Locate the ChEMBL matched-molecule tables.  Search order:
    --data-dir, <repo>/data, <repo>/output_dir, <repo parent>/output_dir.
    The last two keep the script runnable in the original in-place layout."""
    candidates = []
    if cli_value:
        candidates.append(Path(cli_value).expanduser().resolve())
    candidates += [ROOT / "data", ROOT / "output_dir", ROOT.parent / "output_dir"]
    for c in candidates:
        if (c / "df_results1_positive.csv").exists():
            return c
    raise FileNotFoundError(
        "Could not find df_results{1..10}_positive.csv. Pass --data-dir PATH, "
        "or place the CSVs in a 'data/' folder next to this script. Tried: "
        + ", ".join(str(c) for c in candidates)
    )


def load_hits(data_dir: Path) -> dict[int, pd.DataFrame]:
    hits = {}
    for idx in range(N_SCAFF):
        f = data_dir / f"df_results{idx + 1}_positive.csv"
        if not f.exists():
            print(f"[warn] missing {f.name}, scaffold {idx + 1} skipped")
            continue
        df = pd.read_csv(f)
        df = df.dropna(subset=["canonical_smiles"]).copy()
        df["canonical_smiles"] = df["canonical_smiles"].astype(str)
        hits[idx] = df
        print(f"[data] Scaffold{idx + 1}: {len(df)} molecules  ({f.name})")
    if not hits:
        raise RuntimeError("No input CSVs found — nothing to analyse.")
    return hits


def sampled_df(df: pd.DataFrame, per_scaffold: int | None,
               rng: np.random.Generator) -> pd.DataFrame:
    """Deterministically down-sample a scaffold's hit table (keeps ALL columns)."""
    if per_scaffold and len(df) > per_scaffold:
        sel = rng.choice(len(df), per_scaffold, replace=False)
        return df.iloc[sel].copy()
    return df


def molecules(hits: dict[int, pd.DataFrame], per_scaffold: int | None):
    """Iterate (scaffold_idx, smiles_list) with optional deterministic sampling."""
    rng = np.random.default_rng(SEED)
    for idx, df in hits.items():
        sub = sampled_df(df, per_scaffold, rng)
        yield idx, sub["canonical_smiles"].tolist()


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# Cheminformatics helpers
# --------------------------------------------------------------------------- #
def fps_for_smiles(smis, use_chirality: bool = False) -> np.ndarray:
    fps = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(
            m, radius=2, nBits=1024, useChirality=use_chirality
        )
        fps.append(np.frombuffer(fp.ToBitString().encode(), dtype=np.uint8) - ord("0"))
    return np.array(fps, dtype=np.float32) if fps else np.zeros((0, 1024), np.float32)


def fps_pair(smis):
    """Aligned (topology-only, stereo-aware) fingerprint arrays for the same
    molecules.  Invalid SMILES are skipped in BOTH arrays so lengths always match."""
    topo, stereo = [], []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        ft = AllChem.GetMorganFingerprintAsBitVect(
            m, radius=2, nBits=1024, useChirality=False)
        fs = AllChem.GetMorganFingerprintAsBitVect(
            m, radius=2, nBits=1024, useChirality=True)
        topo.append(np.frombuffer(ft.ToBitString().encode(), dtype=np.uint8) - ord("0"))
        stereo.append(np.frombuffer(fs.ToBitString().encode(), dtype=np.uint8) - ord("0"))
    if not topo:
        z = np.zeros((0, 1024), np.float32)
        return z, z.copy()
    return np.array(topo, np.float32), np.array(stereo, np.float32)


def stereo_profile(smi: str) -> dict:
    """Chiral-centre statistics for one SMILES (stereo preserved)."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return dict(n_stereo=0, n_defined=0, n_undefined=0, has_defined=False)
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    n_total = len(centers)
    n_defined = sum(1 for _, s in centers if s in ("R", "S"))
    return dict(n_stereo=n_total, n_defined=n_defined,
                n_undefined=n_total - n_defined, has_defined=(n_defined > 0))


def core_stereo_enum_count(smi: str) -> int:
    """Number of distinct stereoisomers enumerable from the flat scaffold core."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return 0
    opts = StereoEnumerationOptions(tryEmbedding=True, unique=True, maxIsomers=1024)
    try:
        return len(list(EnumerateStereoisomers(mol, options=opts)))
    except Exception:
        return 0


def enumerate_core(skeleton_smi: str):
    core = Chem.MolFromSmiles(skeleton_smi)
    if core is None:
        return [], None
    opts = StereoEnumerationOptions(tryEmbedding=True, unique=True, maxIsomers=1024)
    return list(EnumerateStereoisomers(core, options=opts)), core


def frag_iso(mol, atoms):
    raw = Chem.MolFragmentToSmiles(mol, atomsToUse=list(atoms),
                                   isomericSmiles=True, canonical=False)
    m = Chem.MolFromSmiles(raw)
    return Chem.MolToSmiles(m, isomericSmiles=True) if m else None


# Caches: the 39k-molecule corpus contains many repeated Murcko cores, so
# caching by (scaffold idx, core isomeric SMILES) cuts MCS calls by >50%.
_murcko_cache: dict[str, object] = {}
_assign_cache: dict[int, dict[str, object]] = {}


def assign_murcko(murcko, core, emis, idx=None):
    if murcko is None:
        return None
    try:
        murcko_iso = Chem.MolToSmiles(murcko, isomericSmiles=True)
    except Exception:
        return None
    if idx is not None and murcko_iso in _assign_cache.get(idx, {}):
        return _assign_cache[idx][murcko_iso]
    try:
        mcs = rdFMCS.FindMCS([murcko, core], ringMatchesRingOnly=True,
                             completeRingsOnly=False,
                             bondCompare=rdFMCS.BondCompare.CompareOrder, timeout=1)
    except Exception:
        return None
    if mcs.numAtoms < 3:
        return None
    mcs_mol = Chem.MolFromSmarts(mcs.smartsString)
    if mcs_mol is None:
        return None
    mm = murcko.GetSubstructMatch(mcs_mol)
    if not mm:
        return None
    mi = frag_iso(murcko, mm)
    label = None
    if mi is not None:
        for k, em in enumerate(emis, 1):
            emm = em.GetSubstructMatch(mcs_mol)
            if not emm:
                continue
            if frag_iso(em, emm) == mi:
                label = str(k)
                break
    if idx is not None:
        _assign_cache.setdefault(idx, {})[murcko_iso] = label
    return label


def match_stereo(smi: str, core, emis, idx=None):
    """Assign a molecule to one enumerated core stereoisomer via the MCS-common
    ring framework (robust to the loose >=0.8 MCS matching of chembl.py)."""
    if smi in _murcko_cache:
        murcko = _murcko_cache[smi]
    else:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            _murcko_cache[smi] = None
            return None
        try:
            murcko = MurckoScaffold.GetScaffoldForMol(mol)
        except Exception:
            murcko = None
        _murcko_cache[smi] = murcko
    return assign_murcko(murcko, core, emis, idx=idx)


def score_subset(df: pd.DataFrame) -> dict:
    """Original 5-component multi-parameter score (identical to chembl.py)."""
    if len(df) == 0:
        return dict(hit_num=0, target_ratio=0, good_ratio=0,
                    mean_target_density=0, mean_marketed=0, final_score=0.0)
    hit_num = len(df)
    sum_target = df["target_count"].sum()
    good_num = int((df["scaffold_label"] == 1).sum())
    good_ratio = good_num / hit_num
    target_ratio = hit_num / sum_target if sum_target else 0
    mtd = df["target_density"].mean()
    mm = df["is_marketed"].mean()
    s1, s2 = target_ratio * 100, good_ratio * 100
    S3 = np.clip(mtd * 100, 0, 100)
    S4 = np.clip(mm * 100, 0, 100)
    S5 = np.clip(hit_num, 0, 100)
    return dict(hit_num=hit_num, target_ratio=round(target_ratio, 4),
                good_ratio=round(good_ratio, 4),
                mean_target_density=round(float(mtd), 4),
                mean_marketed=round(float(mm), 4),
                final_score=round((s1 + s2 + S3 + S4 + S5) / 5, 2))


def separation_index(emb, labels, target):
    """inter(cluster) - intra(cluster) mean distance. Positive => isolated."""
    m_t = labels == target
    if m_t.sum() < 2:
        return None
    emb_t, emb_o = emb[m_t], emb[~m_t]
    intra = cdist(emb_t, emb_t)
    n = len(emb_t)
    intra_mean = (intra.sum() - np.trace(intra)) / (n * (n - 1))
    inter = cdist(emb_t, emb_o).min(axis=1).mean()
    return float(inter - intra_mean)


def _minmax(s: pd.Series) -> pd.Series:
    lo, hi = s.min(), s.max()
    if hi == lo:
        return pd.Series(100.0, index=s.index)
    return (s - lo) / (hi - lo) * 100


# --------------------------------------------------------------------------- #
# Stage 1 — stereochemical profiling + augmented scoring
# --------------------------------------------------------------------------- #
def stage_profile(hits, out_dir: Path) -> pd.DataFrame:
    log("[1/8] stereochemical profiling + 6th score component ...")
    records = []
    for idx, df in hits.items():
        smis = df["canonical_smiles"].tolist()
        n_mol = len(smis)
        prof = [stereo_profile(s) for s in smis]
        mean_stereo = np.mean([p["n_stereo"] for p in prof]) if prof else 0.0
        mean_defined = np.mean([p["n_defined"] for p in prof]) if prof else 0.0
        frac_defined = sum(1 for p in prof if p["has_defined"]) / n_mol if n_mol else 0.0
        enum_count = core_stereo_enum_count(SKELETON_SMILES[idx])

        hit_num = len(df)
        sum_target = df["target_count"].sum()
        good_num = int((df["scaffold_label"] == 1).sum())
        good_ratio = good_num / hit_num if hit_num else 0
        target_ratio = hit_num / sum_target if sum_target else 0
        mtd = df["target_density"].mean() if hit_num else 0
        mm = df["is_marketed"].mean() if hit_num else 0
        s1, s2 = target_ratio * 100, good_ratio * 100
        S3 = np.clip(mtd * 100, 0, 100)
        S4 = np.clip(mm * 100, 0, 100)
        S5 = np.clip(hit_num, 0, 100)
        final_score = round((s1 + s2 + S3 + S4 + S5) / 5, 2)

        records.append(dict(
            Scaffold=f"Scaffold{idx + 1}", idx=idx, hit_num=hit_num,
            n_stereo_centers_mean=round(float(mean_stereo), 3),
            n_defined_centers_mean=round(float(mean_defined), 3),
            frac_molecules_with_stereo=round(float(frac_defined), 4),
            core_enumerable_stereoisomers=enum_count,
            final_score_baseline=final_score,
        ))

    d = pd.DataFrame(records)
    d["richness_norm"] = _minmax(d["n_stereo_centers_mean"])
    d["enum_norm"] = _minmax(np.log2(d["core_enumerable_stereoisomers"] + 1))
    d["defined_norm"] = _minmax(d["frac_molecules_with_stereo"])
    d["S_stereo"] = (d["richness_norm"] + d["enum_norm"] + d["defined_norm"]) / 3
    d["final_score_augmented"] = (
        (d["final_score_baseline"] * 5 + d["S_stereo"]) / 6
    ).round(2)
    d["rank_baseline"] = d["final_score_baseline"].rank(
        ascending=False, method="min").astype(int)
    d["rank_augmented"] = d["final_score_augmented"].rank(
        ascending=False, method="min").astype(int)
    d["rank_delta"] = d["rank_baseline"] - d["rank_augmented"]
    d = d.sort_values("final_score_augmented", ascending=False).reset_index(drop=True)

    d.to_csv(out_dir / "stereo_metrics.csv", index=False, encoding="utf-8-sig")
    rank_cols = ["Scaffold", "hit_num", "final_score_baseline", "rank_baseline",
                 "S_stereo", "final_score_augmented", "rank_augmented", "rank_delta",
                 "n_stereo_centers_mean", "frac_molecules_with_stereo",
                 "core_enumerable_stereoisomers"]
    d[rank_cols].to_csv(out_dir / "stereo_augmented_ranking.csv", index=False,
                        encoding="utf-8-sig")
    key = d[d["Scaffold"] == "Scaffold3"].iloc[0]
    log(f"       Scaffold 3: S_stereo={key['S_stereo']:.2f}, "
        f"baseline={key['final_score_baseline']}, augmented={key['final_score_augmented']}, "
        f"rank {int(key['rank_baseline'])} -> {int(key['rank_augmented'])}")
    return d


# --------------------------------------------------------------------------- #
# Stage 2 — sampled UMAP separation index (topology-only vs stereo-aware)
# --------------------------------------------------------------------------- #
def stage_separation(hits, out_dir: Path, per_scaffold: int | None):
    log("[2/8] sampled UMAP embeddings + separation index ...")
    Xt, Xs, y = [], [], []
    for idx, smis in molecules(hits, per_scaffold):
        ft, fs = fps_pair(smis)
        if len(ft):
            Xt.append(ft)
            Xs.append(fs)
            y.extend([idx] * len(ft))
    Xt = np.vstack(Xt).astype(np.float32)
    Xs = np.vstack(Xs).astype(np.float32)
    y = np.array(y)
    log(f"       sampled points: {Xt.shape[0]}")
    emb_topo = umap.UMAP(**UMAP_KW).fit_transform(Xt)
    emb_stereo = umap.UMAP(**UMAP_KW).fit_transform(Xs)

    sep = {}
    for lab in range(N_SCAFF):
        sep[f"scaffold{lab + 1}"] = dict(
            topo=separation_index(emb_topo, y, lab),
            stereo=separation_index(emb_stereo, y, lab),
        )
    kt = sep[f"scaffold{KEY_IDX + 1}"]["topo"]
    ks = sep[f"scaffold{KEY_IDX + 1}"]["stereo"]
    summary = dict(key_scaffold=f"Scaffold{KEY_IDX + 1}", sep_topo=kt, sep_stereo=ks,
                   sep_change=round(ks - kt, 4) if (kt and ks) else None,
                   per_scaffold=sep)
    with open(out_dir / "stereo_separation.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    log(f"       Scaffold 3 separation: topo={kt:.2f}  stereo={ks:.2f}  "
        f"delta={summary['sep_change']}")
    return emb_topo, y  # reused by stage 7 (parent-level neighborhoods)


# --------------------------------------------------------------------------- #
# Stage 3 — FULL-corpus parent-level UMAP figures
# --------------------------------------------------------------------------- #
def _plot_umap_scaffold(emb, labels, score_map, title, out_path: Path):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    order = sorted(range(N_SCAFF),
                   key=lambda i: score_map.get(f"Scaffold{i + 1}", 0))
    for rank, i in enumerate(order):
        m = labels == i
        if m.sum() == 0:
            continue
        ax.scatter(emb[m, 0], emb[m, 1], s=7, alpha=0.5,
                   color=PARENT_COLOR[i + 1], linewidths=0,
                   label=f"Scaffold{i + 1}", zorder=rank + 1)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title(title)
    ax.legend(markerscale=2.5, fontsize=8, loc="best", framealpha=0.9)
    fig.savefig(out_path)
    plt.close(fig)


def stage_umap(hits, out_dir: Path, df_rec: pd.DataFrame, per_scaffold: int | None):
    log("[3/8] FULL-corpus topology-only / stereo-aware UMAP ...")
    Xt, Xs, y = [], [], []
    for idx, smis in molecules(hits, per_scaffold):
        ft, fs = fps_pair(smis)
        if len(ft):
            Xt.append(ft)
            Xs.append(fs)
            y.extend([idx] * len(ft))
    Xt = np.vstack(Xt).astype(np.float32)
    Xs = np.vstack(Xs).astype(np.float32)
    y = np.array(y)
    log(f"       total points: {Xt.shape[0]}")
    emb_topo = umap.UMAP(**UMAP_KW).fit_transform(Xt)
    emb_stereo = umap.UMAP(**UMAP_KW).fit_transform(Xs)

    score_map = dict(zip(df_rec["Scaffold"], df_rec["final_score_augmented"]))
    _plot_umap_scaffold(
        emb_topo, y, score_map,
        "Chemical space — topology-only Morgan (useChirality=False)",
        out_dir / "umap_topo.png")
    _plot_umap_scaffold(
        emb_stereo, y, score_map,
        "Chemical space — stereo-aware Morgan (useChirality=True)",
        out_dir / "umap_stereo.png")
    log("       wrote umap_topo.png, umap_stereo.png (all points, high-score on top)")


# --------------------------------------------------------------------------- #
# Stage 4 — MCS stereoisomer split of the FULL corpus + scoring + 2 figures
# --------------------------------------------------------------------------- #
def stage_split(hits, out_dir: Path, per_scaffold: int | None):
    log("[4/8] MCS stereoisomer assignment (full corpus) + stereo-scaffold scores ...")
    rng = np.random.default_rng(SEED)
    umap_X, umap_labels, unassigned_X, score_rows = [], [], [], []
    unassigned_total = 0

    for idx, df in hits.items():
        parent = idx + 1
        df_valid = sampled_df(df, per_scaffold, rng)
        smis = df_valid["canonical_smiles"].tolist()
        emis, core = enumerate_core(SKELETON_SMILES[idx])
        n_stereo = len(emis)
        labels = [match_stereo(s, core, emis, idx=parent) for s in smis]
        df_valid = df_valid.copy()
        df_valid["stereo_label"] = labels
        df_valid["stereo_id"] = [f"{parent}-{l}" if l else None for l in labels]
        assigned = df_valid[df_valid["stereo_label"].notna()]
        unassigned = df_valid[df_valid["stereo_label"].isna()]
        unassigned_total += len(unassigned)

        # gray underlay: fingerprints of every unassigned molecule
        un_fp = fps_for_smiles(unassigned["canonical_smiles"].tolist(), False)
        if len(un_fp):
            unassigned_X.append(un_fp)

        present = set(assigned["stereo_label"].dropna().unique())
        for k in range(1, n_stereo + 1):
            lab = str(k)
            ss = assigned[assigned["stereo_label"] == lab]
            sc = score_subset(ss)
            sc.update(dict(parent=parent, stereo_label=lab,
                           stereo_id=f"{parent}-{lab}", n_enumerated=n_stereo,
                           observed=(lab in present)))
            score_rows.append(sc)

        for lab, grp in assigned.groupby("stereo_label"):
            fp = fps_for_smiles(grp["canonical_smiles"].tolist(), False)
            if len(fp):
                umap_X.append(fp)
                umap_labels.extend([f"{parent}-{lab}"] * len(fp))
        log(f"       Scaffold{parent}: {n_stereo} enumerated, {len(assigned)} assigned, "
            f"{len(unassigned)} unassigned")

    df_score = pd.DataFrame(score_rows)
    df_score = df_score.sort_values(["parent", "final_score"],
                                    ascending=[True, False]).reset_index(drop=True)
    df_score.to_csv(out_dir / "stereo_scaffold_scores.csv", index=False,
                   encoding="utf-8-sig")
    log(f"       total unassigned (no matching core stereoisomer): {unassigned_total}")

    # ---- one shared stereo-scaffold embedding (also used by stage 5) ----
    Xss = np.vstack(umap_X + unassigned_X).astype(np.float32)
    lab_ss = np.array(umap_labels
                      + ["__unassigned__"] * sum(len(a) for a in unassigned_X))
    log(f"       stereo-scaffold UMAP: {Xss.shape[0]} points "
        f"(incl. {int((lab_ss == '__unassigned__').sum())} unassigned)")
    emb_ss = umap.UMAP(**UMAP_KW).fit_transform(Xss)

    score_of = {r.stereo_id: r.final_score
                for _, r in df_score[df_score["hit_num"] > 0].iterrows()}
    present_ids = sorted(set(lab_ss) - {"__unassigned__"},
                         key=lambda s: score_of.get(s, 0))
    draw_order = ["__unassigned__"] + present_ids
    col = {sid: color_for_stereo(sid) for sid in present_ids}

    # Fig: UMAP of stereo-scaffolds (unassigned gray underlay, high score on top)
    fig, ax = plt.subplots(figsize=(9, 7))
    for rank, u in enumerate(draw_order):
        m = lab_ss == u
        if m.sum() == 0:
            continue
        if u == "__unassigned__":
            ax.scatter(emb_ss[m, 0], emb_ss[m, 1], s=5, alpha=0.12,
                       color="0.65", label="unassigned", linewidths=0, zorder=1)
        else:
            ax.scatter(emb_ss[m, 0], emb_ss[m, 1], s=7, alpha=0.6, color=col[u],
                       linewidths=0, label=u, zorder=rank + 2)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title("UMAP of stereo-scaffolds (each stereoisomer = distinct scaffold)")
    ax.legend(markerscale=2.0, fontsize=8, loc="best", framealpha=0.9, ncol=2)
    fig.savefig(out_dir / "umap_stereo_scaffolds.png")
    plt.close(fig)

    # Fig: horizontal score bar for observed stereo-scaffolds
    d = df_score[df_score["hit_num"] > 0].copy().sort_values("final_score",
                                                            ascending=True)
    fig, ax = plt.subplots(figsize=(9, max(5, 0.45 * len(d))))
    ax.barh(d["stereo_id"], d["final_score"],
            color=[color_for_stereo(s) for s in d["stereo_id"]])
    ax.set_xlabel("Multi-parameter final score")
    ax.set_title("Scores of stereoisomer-split scaffolds")
    ax.tick_params(axis="y", labelsize=9)
    for yp, (_, r) in zip(range(len(d)), d.iterrows()):
        ax.text(r["final_score"] + 0.5, yp, f"{int(r['hit_num'])}",
                va="center", fontsize=8, color="0.3")
    fig.savefig(out_dir / "stereo_scaffold_scores.png")
    plt.close(fig)
    log(f"       wrote umap_stereo_scaffolds.png ({len(present_ids)} stereo-scaffolds), "
        f"stereo_scaffold_scores.png")
    return emb_ss, lab_ss, df_score


# --------------------------------------------------------------------------- #
# Stage 5 — scaffold-specific UMAP neighborhoods (stereo-scaffolds, 3x4)
# --------------------------------------------------------------------------- #
def _draw_neighborhood_panel(ax, emb, lab, focal, color):
    bg = emb[lab != focal]
    ax.scatter(bg[:, 0], bg[:, 1], s=3, alpha=0.18, color="#9a9a9a",
               linewidths=0, zorder=1)
    m = lab == focal
    fx = np.asarray(emb[m, 0], dtype=float)
    fy = np.asarray(emb[m, 1], dtype=float)
    n = int(m.sum())

    # per-panel focal zoom: guarantees the cluster + KDE contour are never
    # clipped (a shared global extent is dominated by the 1-1 mega-cluster).
    sx = max(fx.max() - fx.min(), 1e-3)
    sy = max(fy.max() - fy.min(), 1e-3)
    px0, px1 = fx.min() - 0.38 * sx, fx.max() + 0.38 * sx
    py0, py1 = fy.min() - 0.38 * sy, fy.max() + 0.38 * sy

    if n >= 20:
        try:
            cov = np.cov(np.vstack([fx, fy]))
            if np.all(np.linalg.eigvalsh(cov) > 1e-6):
                kde = gaussian_kde(np.vstack([fx, fy]))
                padx, pady = 0.30 * sx, 0.30 * sy
                gx = np.linspace(fx.min() - padx, fx.max() + padx, 80)
                gy = np.linspace(fy.min() - pady, fy.max() + pady, 80)
                GX, GY = np.meshgrid(gx, gy)
                pdf = kde(np.vstack([GX.ravel(), GY.ravel()])).reshape(GX.shape)
                if pdf.max() > 0:
                    ax.contour(GX, GY, pdf,
                               levels=[0.15 * pdf.max(), 0.5 * pdf.max()],
                               colors=[color], linewidths=[1.8, 2.8],
                               alpha=0.8, zorder=2)
        except Exception as e:
            log(f"       [warn] KDE skipped for {focal}: {e}")

    ax.scatter(fx, fy, s=13, alpha=0.9, color=color,
               linewidths=(0.4 if n < 50 else 0),
               edgecolors=("black" if n < 50 else "none"), zorder=3)
    ax.set_xlim(px0, px1)
    ax.set_ylim(py0, py1)
    ax.set_title(focal, color=color, fontweight="bold", fontsize=24)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])


def stage_neighborhoods(emb, lab, out_dir: Path):
    log("[5/8] scaffold-specific UMAP neighborhoods (3x4 faceted) ...")
    focal = sorted(set(lab) - {"__unassigned__"},
                   key=lambda s: (int(s.split("-")[0]), int(s.split("-")[1])))
    ncols = 4
    nrows = int(np.ceil(len(focal) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(17, 4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for i, f in enumerate(focal):
        _draw_neighborhood_panel(axes[i], emb, lab, f, color_for_stereo(f))
    for ax in axes[len(focal):]:
        ax.axis("off")
    fig.suptitle("Scaffold-specific UMAP neighborhoods",
                 fontsize=16, fontweight="bold", y=0.97)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "umap_scaffold_neighborhoods.png", dpi=150)
    plt.close(fig)
    log(f"       wrote umap_scaffold_neighborhoods.png ({len(focal)} panels)")


# --------------------------------------------------------------------------- #
# Stage 6 — baseline vs augmented grouped bar
# --------------------------------------------------------------------------- #
def stage_rank(df_rec: pd.DataFrame, out_dir: Path):
    log("[6/8] baseline vs augmented score comparison ...")
    d2 = df_rec.sort_values("final_score_baseline", ascending=False)
    x = np.arange(len(d2))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - 0.2, d2["final_score_baseline"], width=0.4,
           label="Baseline (5-comp)", color="#9ecae1")
    ax.bar(x + 0.2, d2["final_score_augmented"], width=0.4,
           label="Augmented (+stereo)", color="#fc9272")
    ax.set_xticks(x)
    ax.set_xticklabels(d2["Scaffold"])
    ax.set_ylabel("Final score")
    ax.set_title("Baseline vs stereochemistry-augmented scaffold scores")
    ax.legend()
    fig.savefig(out_dir / "rank_compare.png")
    plt.close(fig)
    log("       wrote rank_compare.png")


# --------------------------------------------------------------------------- #
# Stage 7 — early parent-scaffold 2x5 faceted neighborhoods
# --------------------------------------------------------------------------- #
def stage_parent_neighborhoods(emb, labels, out_dir: Path):
    log("[7/8] parent-scaffold UMAP neighborhoods (2x5 faceted) ...")
    fig, axes = plt.subplots(2, 5, figsize=(19, 8))
    axes = axes.ravel()
    for k in range(N_SCAFF):
        ax = axes[k]
        hue = PALETTE_PARENT[k + 1]
        m = labels == k
        ax.scatter(emb[:, 0], emb[:, 1], s=4, c="0.75", alpha=0.30,
                   linewidths=0, zorder=1)
        ax.scatter(emb[m, 0], emb[m, 1], s=11, c=hue, alpha=0.65,
                   linewidths=0, zorder=3)
        if m.sum() >= 30:
            sns.kdeplot(x=emb[m, 0], y=emb[m, 1], ax=ax, color=hue,
                        alpha=0.55, levels=6, linewidths=1.4,
                        bw_adjust=0.9, zorder=2)
        ax.set_title(f"Scaffold {k + 1}", color=hue, fontsize=13,
                     fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("Scaffold-specific UMAP neighborhoods (parent scaffolds)",
                 fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_dir / "umap_neighborhoods.png", dpi=150)
    plt.close(fig)
    log("       wrote umap_neighborhoods.png")


# --------------------------------------------------------------------------- #
# Stage 8 — Excel export (single-sheet per table + combined workbook)
# --------------------------------------------------------------------------- #
def stage_excel(out_dir: Path):
    log("[8/8] Excel export ...")
    tables = {
        "stereo_metrics": out_dir / "stereo_metrics.csv",
        "stereo_augmented_ranking": out_dir / "stereo_augmented_ranking.csv",
        "stereo_scaffold_scores": out_dir / "stereo_scaffold_scores.csv",
    }
    frames = {}
    for name, path in tables.items():
        df = pd.read_csv(path, encoding="utf-8-sig")
        frames[name] = df
        df.to_excel(out_dir / f"{name}.xlsx", sheet_name=name[:31],
                    index=False, engine="openpyxl")

    # combined multi-sheet workbook (+ flattened separation metrics)
    sep = json.loads((out_dir / "stereo_separation.json").read_text(encoding="utf-8"))
    sep_rows = [dict(scaffold=k, sep_topo=v["topo"], sep_stereo=v["stereo"],
                     sep_change=(v["stereo"] - v["topo"])
                     if (v["topo"] is not None and v["stereo"] is not None) else None)
                for k, v in sep["per_scaffold"].items()]
    with pd.ExcelWriter(out_dir / "stereo_results.xlsx", engine="openpyxl") as w:
        for name, df in frames.items():
            df.to_excel(w, sheet_name=name[:31], index=False)
        pd.DataFrame(sep_rows).to_excel(w, sheet_name="separation", index=False)
    log("       wrote stereo_metrics.xlsx, stereo_augmented_ranking.xlsx, "
        "stereo_scaffold_scores.xlsx, stereo_results.xlsx")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    global SEED
    ap = argparse.ArgumentParser(
        description="Stereochemistry-augmented scaffold chemical-space analysis")
    ap.add_argument("--data-dir", default=None,
                    help="folder with df_results{1..10}_positive.csv "
                         "(default: ./data, then ../output_dir)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR),
                    help="output folder (default: ./stereo_output)")
    ap.add_argument("--quick", action="store_true",
                    help=f"smoke test with {QUICK_SAMPLE} molecules/scaffold "
                         "(figures/tables NOT for publication)")
    ap.add_argument("--validate-only", action="store_true",
                    help="check inputs + dependencies, generate nothing")
    ap.add_argument("--seed", type=int, default=SEED, help="random seed")
    args = ap.parse_args()

    SEED = args.seed
    UMAP_KW["random_state"] = SEED

    t0 = time.time()
    log("=" * 68)
    log("Stereochemistry-augmented scaffold chemical-space analysis")
    log("=" * 68)
    data_dir = resolve_data_dir(args.data_dir)
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"[cfg] script root : {ROOT}")
    log(f"[cfg] data dir    : {data_dir}")
    log(f"[cfg] output dir  : {out_dir}")
    log(f"[cfg] seed        : {SEED}   quick={args.quick}")

    hits = load_hits(data_dir)
    if args.validate_only:
        log("[ok] inputs and dependencies validated. No outputs generated.")
        return 0

    per_scaffold = QUICK_SAMPLE if args.quick else None
    sampled_cap = QUICK_SAMPLE if args.quick else SAMPLE_PER_SCAFFOLD

    df_rec = stage_profile(hits, out_dir)
    emb_s, y_s = stage_separation(hits, out_dir, sampled_cap)
    stage_umap(hits, out_dir, df_rec, per_scaffold)
    emb_ss, lab_ss, _ = stage_split(hits, out_dir, per_scaffold)
    stage_neighborhoods(emb_ss, lab_ss, out_dir)
    stage_rank(df_rec, out_dir)
    stage_parent_neighborhoods(emb_s, y_s, out_dir)
    stage_excel(out_dir)

    log("-" * 68)
    log("Headline result (see stereo_impact_report.md / rebuttal):")
    key = df_rec[df_rec["Scaffold"] == "Scaffold3"].iloc[0]
    log(f"  Scaffold 3: baseline {key['final_score_baseline']} (rank "
        f"{int(key['rank_baseline'])}) -> augmented {key['final_score_augmented']} "
        f"(rank {int(key['rank_augmented'])})  |  S_stereo={key['S_stereo']:.2f}, "
        f"enumerable core stereoisomers={int(key['core_enumerable_stereoisomers'])}")
    log(f"[done] all outputs in {out_dir}  ({time.time() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
