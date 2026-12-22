#!/usr/bin/env python3
"""
Pseudobulk DESeq2 tumor marker discovery.

For each cancer type, tumor cells are compared with cancer-specific normal cells
and with every other cell type, using sample x cell type pseudobulks. Single-cell
percent expression and mean log-normalized expression are attached to each result.
"""
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

warnings.filterwarnings("ignore")

# -------------------------------------------------------------
# 0. config

ADATA_PATH = "PATH_TO_MERGED_H5AD"
OUTDIR = Path("OUTPUT_DIRECTORY")
OUTDIR.mkdir(parents=True, exist_ok=True)

CANCER_COL = "cancer_type"
SAMPLE_COL = "dataset"
CELL_TYPE_COL = "cell_type"

# raw counts for pseudobulk; set COUNTS_LAYER = None if raw counts are in adata.X
COUNTS_LAYER = "counts"
LOGNORM_LAYER = "lognorm"
CHUNK_SIZE = 20000

CANCER_TYPES = ["BRCA", "CHOL", "CRC", "GBM", "HNSC", "LUNG", "PDAC", "PRAD", "RCC_ccRCC", "SKCM"]

TUMOR_CELL_TYPES = ["Tumor"]
TUMOR_CELL_TYPES_BY_CANCER = {}

NORMAL_CELL_TYPES_BY_CANCER = {
    "BRCA": ["Normal_Luminal", "Basal/Myoepithelial"],
    "CHOL": ["Cholangiocyte", "Hepatocyte"],
    "CRC": ["Intestinal_epithelium", "Dysplasia", "Squamous_epithelium"],
    "GBM": ["Astrocyte", "OPC"],
    "HNSC": ["Squamous_cell", "Basal_keratinocyte"],
    "LUNG": ["AT2"],
    "PDAC": ["Duct_like"],
    "PRAD": ["Luminal"],
    "RCC_ccRCC": ["PT"],
    "SKCM": [],
}

# cell exclusions
EXCLUDED_CELL_TYPES = {"Unknown", "lowCount"}
# BRCA Luminal cells were reassigned from Normal_Luminal
EXCLUDED_CELL_TYPES_BY_CANCER = {"BRCA": {"Luminal"}}

# sample exclusions
APPLY_EXCLUDED_SAMPLE_IDS = False
EXCLUDED_SAMPLE_IDS_BY_CANCER = {
    "LUNG": ("C3L-01455-12Fp1U1", "C3N-01411-14Fp1U1", "C3N-04162-12Fp1U1"),
}

# RCC subtypes assigned
RCC_CANCER_LABEL = "RCC"
RCC_TUMOR_SUBTYPE_MAP = {"Tumor_ccRCC": "RCC_ccRCC", "Tumor_pRCC": "RCC_rareRCC", "Tumor_chRCC": "RCC_rareRCC"}
RCC_SUBTYPE_PRIORITY = ["RCC_ccRCC", "RCC_rareRCC"]
RCC_NAT_ASSIGN_TO = "RCC_ccRCC"
RCC_SAMPLE_SUBTYPE_OVERRIDE = {}
CELL_TYPE_RENAME_BY_CANCER = {RCC_CANCER_LABEL: {label: "Tumor" for label in RCC_TUMOR_SUBTYPE_MAP}}

# comparisons
COMPARE_TUMOR_VS_NORMAL = True
COMPARE_TUMOR_VS_ALL_OTHER_CELLTYPES = True
# True: pool all normal cell types of a cancer into one reference per sample
MERGE_NORMAL_REFERENCES = False

# filters
MIN_CELLS_PER_PSEUDOBULK = 20
MIN_PSEUDOBULK_REPLICATES_PER_GROUP = 3
MIN_TOTAL_COUNTS_PER_GENE = 10
MIN_SAMPLES_FOR_PAIRED_DESIGN = 2
PAIRED_COVERAGE_THRESHOLD = 0.70
MIN_LOG2FC = 1.0
MAX_PADJ = 0.05

# DESeq2
N_CPUS = 20
REFIT_COOKS = True

# -------------------------------------------------------------
# 1. helpers

def sanitize_filename(x):
    return re.sub(r"[^\w\-_\.]+", "_", str(x)).strip("_")


def is_excluded_sample(analysis_cancer, sample_id):
    if not APPLY_EXCLUDED_SAMPLE_IDS:
        return False
    return str(sample_id) in set(EXCLUDED_SAMPLE_IDS_BY_CANCER.get(str(analysis_cancer), ()))


def report_sample_exclusions(obs):
    """Exact IDs are matched literally, so print which configured IDs were found."""
    if not APPLY_EXCLUDED_SAMPLE_IDS:
        print("\nAPPLY_EXCLUDED_SAMPLE_IDS is False: no samples excluded.")
        return
    for cancer, sample_ids in EXCLUDED_SAMPLE_IDS_BY_CANCER.items():
        present = set(obs.loc[obs["analysis_cancer_type"] == cancer, SAMPLE_COL])
        print(f"\nConfigured sample exclusions for {cancer}:")
        for sid in sample_ids:
            if sid in present:
                print(f"  matched   {sid} ({int((obs[SAMPLE_COL] == sid).sum()):,} cells)")
            else:
                similar = [s for s in sorted(present) if sid in s or s in sid]
                print(f"  NOT FOUND {sid}" + (f"; similar: {similar}" if similar else ""))


def assign_rcc_sample_subtypes(obs):
    """Map each RCC sample to a subtype from its tumor cells; NAT samples go to RCC_NAT_ASSIGN_TO."""
    samples = sorted(obs[SAMPLE_COL].unique())
    subtypes = sorted(set(RCC_TUMOR_SUBTYPE_MAP.values()))
    tumor = obs[obs[CELL_TYPE_COL].isin(list(RCC_TUMOR_SUBTYPE_MAP))]
    counts = (
        pd.crosstab(tumor[SAMPLE_COL], tumor[CELL_TYPE_COL].map(RCC_TUMOR_SUBTYPE_MAP))
        .reindex(index=samples, columns=subtypes, fill_value=0)
    )

    rows, mixed = [], []
    for sample in samples:
        c = counts.loc[sample]
        present = [s for s in RCC_SUBTYPE_PRIORITY if c.get(s, 0) > 0]
        if sample in RCC_SAMPLE_SUBTYPE_OVERRIDE:
            label, reason = RCC_SAMPLE_SUBTYPE_OVERRIDE[sample], "manual override"
        elif not present:
            label, reason = RCC_NAT_ASSIGN_TO, "NAT (no tumor cells)"
        else:
            label = present[0]
            reason = "tumor cells: " + ", ".join(f"{k}={int(v)}" for k, v in c.items() if v > 0)
            if len(present) > 1:
                mixed.append(sample)
        in_sample = obs[SAMPLE_COL] == sample
        rows.append({
            SAMPLE_COL: sample,
            "analysis_cancer_type": label,
            "n_cells": int(in_sample.sum()),
            "n_PT_cells": int((in_sample & (obs[CELL_TYPE_COL] == "PT")).sum()),
            **{f"n_{k}": int(v) for k, v in c.items()},
            "reason": reason,
        })

    table = pd.DataFrame(rows)
    table.to_csv(OUTDIR / "RCC_sample_subtype_assignment.csv", index=False)
    print("\nRCC sample subtype assignment:")
    print(table.to_string(index=False))
    if mixed:
        print(f"WARNING: tumor cells of more than one subtype in {', '.join(mixed)}. "
              "Assigned by RCC_SUBTYPE_PRIORITY; tumor cells of the other subtype are dropped.")
    return table.set_index(SAMPLE_COL)["analysis_cancer_type"].to_dict()


def read_block(adata, start, end, layer=None):
    X = adata.layers[layer][start:end, :] if layer is not None else adata.X[start:end, :]
    return X.tocsr() if sparse.issparse(X) else np.asarray(X)


def sum_by_gene(X):
    return np.asarray(X.sum(axis=0)).ravel().astype(np.float64)


def nonzero_by_gene(X):
    return np.asarray((X > 0).sum(axis=0)).ravel().astype(np.float64)


def accumulate(store, key, values):
    if key in store:
        store[key] += values
    else:
        store[key] = values.copy()


def infer_tumor_labels(cell_types, cancer):
    cell_types = sorted(set(map(str, cell_types)))
    for candidates in (TUMOR_CELL_TYPES_BY_CANCER.get(cancer, []), TUMOR_CELL_TYPES):
        labels = [x for x in candidates if x in cell_types]
        if labels:
            return labels
    return [ct for ct in cell_types
            if any(k in ct.lower() for k in ("tumor", "malignant", "cancer")) and "non" not in ct.lower()]


def find_normal_labels(cell_types, cancer):
    cell_types = set(map(str, cell_types))
    expected = NORMAL_CELL_TYPES_BY_CANCER.get(cancer, [])
    missing = [ct for ct in expected if ct not in cell_types]
    if missing:
        print(f"Warning: normal labels not found for {cancer}: {missing}")
    return [ct for ct in expected if ct in cell_types]


def make_combined_ref_name(cancer, ref_cell_types):
    return ref_cell_types[0] if len(ref_cell_types) == 1 else f"{cancer}_Normal"


def merge_reference_rows_per_sample(count_sub, meta_sub, ref_group_name):
    """Sum all reference cell types of one sample into a single pseudobulk row."""
    target = meta_sub[meta_sub["condition"] == "target"]
    ref = meta_sub[meta_sub["condition"] == "reference"]

    new_counts = [count_sub.loc[idx].values for idx in target.index]
    new_meta = [{
        "pb_id": idx, "sample_id": row["sample_id"], "condition": "target",
        "cell_type": row["cell_type"], "merged_cell_types": row["cell_type"], "n_cells": row["n_cells"],
    } for idx, row in target.iterrows()]

    for sample_id, idxs in ref.groupby("sample_id").groups.items():
        idxs = list(idxs)
        new_counts.append(count_sub.loc[idxs].sum(axis=0).values)
        new_meta.append({
            "pb_id": f"{sample_id}___{ref_group_name}", "sample_id": sample_id, "condition": "reference",
            "cell_type": ref_group_name,
            "merged_cell_types": ";".join(sorted(ref.loc[idxs, "cell_type"].unique())),
            "n_cells": ref.loc[idxs, "n_cells"].sum(),
        })

    new_meta = pd.DataFrame(new_meta).set_index("pb_id")
    return pd.DataFrame(np.vstack(new_counts), index=new_meta.index, columns=count_sub.columns), new_meta


def choose_design_mode(meta_sub):
    """Paired (~ sample_id + condition) when enough samples carry both groups, otherwise unpaired."""
    tab = pd.crosstab(meta_sub["sample_id"], meta_sub["condition"])
    if not {"target", "reference"}.issubset(tab.columns):
        return "unpaired", None

    paired = tab[(tab["target"] > 0) & (tab["reference"] > 0)].index.tolist()
    n_usable = int(((tab["target"] > 0) | (tab["reference"] > 0)).sum())
    if n_usable == 0:
        return "unpaired", None

    frac = len(paired) / n_usable
    print(f"Paired samples: {len(paired)} / {n_usable} ({frac:.2f})")
    if len(paired) >= MIN_SAMPLES_FOR_PAIRED_DESIGN and frac >= PAIRED_COVERAGE_THRESHOLD:
        return "paired", paired
    return "unpaired", None


def run_pydeseq2(counts, metadata, design_mode="unpaired"):
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    counts = counts.round().clip(lower=0).astype(int)
    metadata = metadata.astype(str)
    factors = ["sample_id", "condition"] if design_mode == "paired" else ["condition"]

    try:
        dds = DeseqDataSet(counts=counts, metadata=metadata, design="~ " + " + ".join(factors),
                           refit_cooks=REFIT_COOKS, n_cpus=N_CPUS)
    except TypeError:  # older PyDESeq2
        dds = DeseqDataSet(counts=counts, metadata=metadata, design_factors=factors,
                           refit_cooks=REFIT_COOKS, n_cpus=N_CPUS)

    dds.deseq2()
    stat_res = DeseqStats(dds, contrast=("condition", "target", "reference"), n_cpus=N_CPUS)
    stat_res.summary()
    return stat_res.results_df.reset_index().rename(columns={"index": "gene"})

# -------------------------------------------------------------
# 2. pseudobulk and single-cell metrics

def prepare_obs(adata):
    obs = adata.obs[[CANCER_COL, SAMPLE_COL, CELL_TYPE_COL]].astype(str).copy()
    obs.index = obs.index.astype(str)
    if obs.index.has_duplicates:
        raise ValueError("adata.obs_names contains duplicated cell IDs.")

    obs["analysis_cancer_type"] = obs[CANCER_COL]
    is_rcc = obs[CANCER_COL] == RCC_CANCER_LABEL
    if is_rcc.any():
        mapping = assign_rcc_sample_subtypes(obs.loc[is_rcc])
        obs.loc[is_rcc, "analysis_cancer_type"] = obs.loc[is_rcc, SAMPLE_COL].map(mapping)

    include = obs["analysis_cancer_type"].isin(CANCER_TYPES) & ~obs[CELL_TYPE_COL].isin(EXCLUDED_CELL_TYPES)
    for cancer, cell_types in EXCLUDED_CELL_TYPES_BY_CANCER.items():
        include &= ~((obs["analysis_cancer_type"] == cancer) & obs[CELL_TYPE_COL].isin(cell_types))

    # RCC tumor cells must match the subtype of their sample
    rcc_subtype = obs[CELL_TYPE_COL].map(RCC_TUMOR_SUBTYPE_MAP)
    include &= ~(is_rcc & rcc_subtype.notna() & (rcc_subtype != obs["analysis_cancer_type"]))

    report_sample_exclusions(obs)
    excluded_sample = np.array([is_excluded_sample(c, s) for c, s in zip(obs["analysis_cancer_type"], obs[SAMPLE_COL])])
    include &= ~excluded_sample
    obs["include_in_analysis"] = include

    excluded = obs.loc[~include].groupby(["analysis_cancer_type", CELL_TYPE_COL]).size().rename("n_cells")
    print("\nExcluded cells:")
    print(excluded.to_string() if len(excluded) else "None")

    for cancer, rename_map in CELL_TYPE_RENAME_BY_CANCER.items():
        mask = obs[CANCER_COL] == cancer
        obs.loc[mask, CELL_TYPE_COL] = obs.loc[mask, CELL_TYPE_COL].replace(rename_map)

    obs["pb_id"] = obs["analysis_cancer_type"] + "___" + obs[SAMPLE_COL] + "___" + obs[CELL_TYPE_COL]
    obs["sc_group_id"] = obs["analysis_cancer_type"] + "___" + obs[CELL_TYPE_COL]

    print(f"\nCells: {len(obs):,}, included: {int(include.sum()):,}")
    print("\nIncluded cells per cancer x cell type:")
    print(obs.loc[include].groupby(["analysis_cancer_type", CELL_TYPE_COL]).size().to_string())
    return obs


def aggregate_chunks(adata, obs):
    """Sum counts per pseudobulk (cancer x sample x cell type) and per single-cell group (cancer x cell type)."""
    agg = {k: {} for k in ["pb_sum", "pb_ncell", "sc_nonzero", "sc_sum_log1p", "sc_ncell"]}
    include_all = obs["include_in_analysis"].to_numpy(dtype=bool)

    for start in range(0, adata.n_obs, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, adata.n_obs)
        keep = include_all[start:end]
        if not keep.any():
            continue
        print(f"Processing cells {start:,} to {end:,}")
        chunk = obs.iloc[start:end].loc[keep]
        X_counts = read_block(adata, start, end, COUNTS_LAYER)[keep]
        X_lognorm = read_block(adata, start, end, LOGNORM_LAYER)[keep]

        for pb_id, idx in chunk.groupby("pb_id", sort=False).indices.items():
            accumulate(agg["pb_sum"], pb_id, sum_by_gene(X_counts[idx]))
            agg["pb_ncell"][pb_id] = agg["pb_ncell"].get(pb_id, 0) + len(idx)

        for gid, idx in chunk.groupby("sc_group_id", sort=False).indices.items():
            accumulate(agg["sc_nonzero"], gid, nonzero_by_gene(X_counts[idx]))
            accumulate(agg["sc_sum_log1p"], gid, sum_by_gene(X_lognorm[idx]))
            agg["sc_ncell"][gid] = agg["sc_ncell"].get(gid, 0) + len(idx)
    return agg


def build_pseudobulk_and_single_cell_metrics():
    print("Loading AnnData in backed mode...")
    adata = sc.read_h5ad(ADATA_PATH, backed="r")
    print(adata)
    for col in [CANCER_COL, SAMPLE_COL, CELL_TYPE_COL]:
        if col not in adata.obs.columns:
            raise ValueError(f"'{col}' not found in adata.obs")
    for layer in [COUNTS_LAYER, LOGNORM_LAYER]:
        if layer is not None and layer not in adata.layers:
            raise ValueError(f"Layer '{layer}' not found in adata.layers")

    genes = adata.var_names.astype(str).to_numpy()
    obs = prepare_obs(adata)
    agg = aggregate_chunks(adata, obs)
    adata.file.close()
    print("Finished chunked aggregation.")

    pb_ids = list(agg["pb_sum"])
    pb_counts = pd.DataFrame(np.vstack([agg["pb_sum"][x] for x in pb_ids]), index=pb_ids, columns=genes)
    pb_meta = pd.DataFrame(
        [dict(zip(["cancer_type", "sample_id", "cell_type"], x.split("___", 2)), pb_id=x, n_cells=agg["pb_ncell"][x])
         for x in pb_ids]
    ).set_index("pb_id")
    keep = pb_meta["n_cells"] >= MIN_CELLS_PER_PSEUDOBULK
    pb_counts, pb_meta = pb_counts.loc[keep], pb_meta.loc[keep]
    print(f"Pseudobulk rows after filtering: {len(pb_meta):,}")

    sc_ids = list(agg["sc_ncell"])
    sc_meta = pd.DataFrame(
        [dict(zip(["cancer_type", "cell_type"], x.split("___", 1)), sc_group_id=x, n_cells=agg["sc_ncell"][x])
         for x in sc_ids]
    ).set_index("sc_group_id")
    sc_n = np.array([agg["sc_ncell"][x] for x in sc_ids])[:, None]
    sc_pct = np.vstack([agg["sc_nonzero"][x] for x in sc_ids]) / sc_n
    sc_avg = np.vstack([agg["sc_sum_log1p"][x] for x in sc_ids]) / sc_n

    pb_counts.to_csv(OUTDIR / "pseudobulk_counts_sample_x_celltype.csv.gz", compression="gzip")
    pb_meta.to_csv(OUTDIR / "pseudobulk_metadata_sample_x_celltype.csv")
    sc_meta.to_csv(OUTDIR / "single_cell_metric_groups_cancer_x_celltype.csv")
    pd.DataFrame(sc_pct, index=sc_ids, columns=genes).to_csv(
        OUTDIR / "single_cell_pct_exp_cancer_x_celltype.csv.gz", compression="gzip")
    pd.DataFrame(sc_avg, index=sc_ids, columns=genes).to_csv(
        OUTDIR / "single_cell_avg_lognorm_cancer_x_celltype.csv.gz", compression="gzip")
    print(f"Saved pseudobulk and single-cell metrics to: {OUTDIR}")

    sc_metrics = {
        "genes": genes,
        "nonzero": agg["sc_nonzero"],
        "sum_log1p": agg["sc_sum_log1p"],
        "n_cells": agg["sc_ncell"],
        "meta": sc_meta,
    }
    return pb_counts, pb_meta, sc_metrics

# -------------------------------------------------------------
# 3. comparisons

def build_comparisons(pb_meta):
    comparisons = []
    for cancer in CANCER_TYPES:
        cell_types = sorted(pb_meta.loc[pb_meta["cancer_type"] == cancer, "cell_type"].unique())
        if not cell_types:
            print(f"Skipping {cancer}: no pseudobulk rows.")
            continue

        tumor_labels = infer_tumor_labels(cell_types, cancer)
        normal_labels = find_normal_labels(cell_types, cancer)
        print(f"\n{cancer}\n  cell types: {cell_types}\n  tumor: {tumor_labels}\n  normal: {normal_labels}")
        if not tumor_labels:
            print(f"No tumor cell type found for {cancer}.")
            continue

        ref_sets = []
        if COMPARE_TUMOR_VS_NORMAL and normal_labels:
            normal_sets = [normal_labels] if MERGE_NORMAL_REFERENCES else [[n] for n in normal_labels]
            ref_sets += [(refs, "tumor_vs_normal") for refs in normal_sets]
        if COMPARE_TUMOR_VS_ALL_OTHER_CELLTYPES:
            others = [ct for ct in cell_types if ct not in tumor_labels and ct not in normal_labels]
            ref_sets += [([ct], "tumor_vs_other_celltype") for ct in others]

        for tumor_label in tumor_labels:
            for refs, comparison_type in ref_sets:
                comparisons.append({
                    "cancer_type": cancer,
                    "target_cell_type": tumor_label,
                    "ref_cell_types": refs,
                    "ref_group_name": make_combined_ref_name(cancer, refs),
                    "comparison_type": comparison_type,
                })

    comparison_df = pd.DataFrame(comparisons)
    if comparison_df.empty:
        raise ValueError("No comparisons were generated. Check cell_type labels.")
    comparison_df["ref_cell_types_string"] = comparison_df["ref_cell_types"].str.join(";")
    comparison_df.to_csv(OUTDIR / "planned_comparisons.csv", index=False)
    print(f"\nPlanned comparisons: {len(comparison_df)}")
    return comparison_df

# -------------------------------------------------------------
# 4. single-cell metric lookup

def get_sc_group_arrays(sc_metrics, cancer, cell_types):
    """Pct expressing cells and mean log-normalized expression, pooling cells across cell_types."""
    genes = sc_metrics["genes"]
    n_total, nonzero, sum_log1p = 0, np.zeros(len(genes)), np.zeros(len(genes))
    present, missing = [], []
    for ct in cell_types:
        gid = f"{cancer}___{ct}"
        if gid not in sc_metrics["n_cells"]:
            missing.append(ct)
            continue
        present.append(ct)
        n_total += sc_metrics["n_cells"][gid]
        nonzero += sc_metrics["nonzero"][gid]
        sum_log1p += sc_metrics["sum_log1p"][gid]

    with np.errstate(invalid="ignore", divide="ignore"):
        pct = nonzero / n_total if n_total else np.full(len(genes), np.nan)
        avg = sum_log1p / n_total if n_total else np.full(len(genes), np.nan)
    return pd.DataFrame({
        "gene": genes, "n_cells_sc": n_total, "pct_exp_sc": pct, "avg_log1p_exp_sc": avg,
        "present_cell_types": ";".join(present), "missing_cell_types": ";".join(missing),
    })


def add_single_cell_metrics(res, sc_metrics, cancer, target_cell_type, ref_cell_types):
    out = res
    for prefix, cts in [("target", [target_cell_type]), ("ref", ref_cell_types)]:
        arr = get_sc_group_arrays(sc_metrics, cancer, cts)
        arr.columns = ["gene"] + [f"{prefix}_{c}" for c in arr.columns[1:]]
        out = out.merge(arr, on="gene", how="left")
    out["diff_pct_exp_sc"] = out["target_pct_exp_sc"] - out["ref_pct_exp_sc"]
    out["diff_avg_log1p_exp_sc"] = out["target_avg_log1p_exp_sc"] - out["ref_avg_log1p_exp_sc"]
    return out

# -------------------------------------------------------------
# 5. run one comparison

def run_one_comparison(pb_counts, pb_meta, sc_metrics, cancer, target_cell_type, ref_cell_types,
                       ref_group_name, comparison_type):
    print("\n================================================")
    print(f"{cancer}: {target_cell_type} vs {ref_group_name} ({comparison_type})")
    print("================================================")

    keep = (pb_meta["cancer_type"] == cancer) & pb_meta["cell_type"].isin([target_cell_type] + list(ref_cell_types))
    meta_sub = pb_meta.loc[keep].copy()
    count_sub = pb_counts.loc[meta_sub.index]
    meta_sub["condition"] = np.where(meta_sub["cell_type"] == target_cell_type, "target", "reference")

    if len(ref_cell_types) > 1 and comparison_type == "tumor_vs_normal":
        count_sub, meta_sub = merge_reference_rows_per_sample(count_sub, meta_sub, ref_group_name)

    n_target = int((meta_sub["condition"] == "target").sum())
    n_ref = int((meta_sub["condition"] == "reference").sum())
    print(f"Pseudobulk rows: target {n_target}, reference {n_ref}")
    if min(n_target, n_ref) < MIN_PSEUDOBULK_REPLICATES_PER_GROUP:
        print("Skipping: not enough pseudobulk replicates.")
        return None

    design_mode, paired_samples = choose_design_mode(meta_sub)
    print(f"Design: {design_mode}")
    if design_mode == "paired":
        meta_sub = meta_sub[meta_sub["sample_id"].isin(paired_samples)]
        count_sub = count_sub.loc[meta_sub.index]

    nonzero_rows = count_sub.sum(axis=1) > 0
    count_sub, meta_sub = count_sub.loc[nonzero_rows], meta_sub.loc[nonzero_rows]
    count_sub = count_sub.loc[:, count_sub.sum(axis=0) >= MIN_TOTAL_COUNTS_PER_GENE]
    if count_sub.shape[1] == 0:
        print("Skipping: no genes left after filtering.")
        return None

    try:
        res = run_pydeseq2(count_sub, meta_sub[["sample_id", "condition"]], design_mode=design_mode)
    except Exception as e:
        print(f"DESeq2 failed: {e}")
        return None

    res = add_single_cell_metrics(res, sc_metrics, cancer, target_cell_type, ref_cell_types)
    res = res.assign(
        cancer_type=cancer,
        target_cell_type=target_cell_type,
        ref_group_name=ref_group_name,
        ref_cell_types=";".join(ref_cell_types),
        comparison_type=comparison_type,
        design_mode=design_mode,
        n_target_pseudobulk=int((meta_sub["condition"] == "target").sum()),
        n_ref_pseudobulk=int((meta_sub["condition"] == "reference").sum()),
    )
    res = res[(res["log2FoldChange"] >= MIN_LOG2FC) & (res["padj"] <= MAX_PADJ)]
    res = res.sort_values("log2FoldChange", ascending=False)

    safe_name = sanitize_filename(f"{cancer}__{target_cell_type}__vs__{ref_group_name}__{comparison_type}")
    res.to_csv(OUTDIR / f"{safe_name}_STRICT_log2FC{MIN_LOG2FC}_padj{MAX_PADJ}.csv", index=False)

    print(f"Genes passing filter: {len(res)}")
    if len(res):
        cols = ["gene", "log2FoldChange", "padj", "target_pct_exp_sc", "target_avg_log1p_exp_sc",
                "ref_pct_exp_sc", "ref_avg_log1p_exp_sc", "diff_pct_exp_sc", "diff_avg_log1p_exp_sc"]
        print(res[cols].head(20).to_string(index=False))
    return res

# -------------------------------------------------------------
# 6. run all and summarize

def run_all_comparisons(pb_counts, pb_meta, sc_metrics, comparison_df):
    results = []
    for _, row in comparison_df.iterrows():
        res = run_one_comparison(
            pb_counts, pb_meta, sc_metrics,
            cancer=row["cancer_type"],
            target_cell_type=row["target_cell_type"],
            ref_cell_types=row["ref_cell_types"],
            ref_group_name=row["ref_group_name"],
            comparison_type=row["comparison_type"],
        )
        if res is not None and not res.empty:
            results.append(res)

    if not results:
        print("No genes passed the filter in any comparison.")
        return None

    combined = pd.concat(results, ignore_index=True).sort_values(
        ["cancer_type", "target_cell_type", "log2FoldChange"], ascending=[True, True, False])
    out = OUTDIR / f"ALL_STRICT_DESeq2_results_log2FC{MIN_LOG2FC}_padj{MAX_PADJ}_with_pct_avg.csv"
    combined.to_csv(out, index=False)
    print(f"\nSaved combined result: {out}")
    return combined


def summarize_marker_candidates(combined):
    """One row per cancer x gene: how many reference groups it beats, with fold change and expression ranges."""
    if combined is None or combined.empty:
        return

    join = lambda x: ";".join(sorted(set(map(str, x))))
    summary = (
        combined.groupby(["cancer_type", "target_cell_type", "gene"])
        .agg(
            n_strict_comparisons=("ref_group_name", "nunique"),
            strict_ref_groups=("ref_group_name", join),
            comparison_types=("comparison_type", join),
            max_log2FC=("log2FoldChange", "max"),
            mean_log2FC=("log2FoldChange", "mean"),
            worst_padj=("padj", "max"),
            mean_target_pct_exp_sc=("target_pct_exp_sc", "mean"),
            mean_target_avg_log1p_exp_sc=("target_avg_log1p_exp_sc", "mean"),
            max_ref_pct_exp_sc=("ref_pct_exp_sc", "max"),
            max_ref_avg_log1p_exp_sc=("ref_avg_log1p_exp_sc", "max"),
            min_diff_pct_exp_sc=("diff_pct_exp_sc", "min"),
            min_diff_avg_log1p_exp_sc=("diff_avg_log1p_exp_sc", "min"),
        )
        .reset_index()
        .sort_values(["cancer_type", "n_strict_comparisons", "max_log2FC"], ascending=[True, False, False])
    )
    out = OUTDIR / f"summary_across_reference_groups_log2FC{MIN_LOG2FC}_padj{MAX_PADJ}.csv"
    summary.to_csv(out, index=False)
    print(f"Saved marker summary: {out}")
    print(summary.head(50).to_string(index=False))

# -------------------------------------------------------------
# 7. main

def main():
    pb_counts, pb_meta, sc_metrics = build_pseudobulk_and_single_cell_metrics()
    comparison_df = build_comparisons(pb_meta)
    combined = run_all_comparisons(pb_counts, pb_meta, sc_metrics, comparison_df)
    summarize_marker_candidates(combined)
    print("\nDone.")


if __name__ == "__main__":
    main()