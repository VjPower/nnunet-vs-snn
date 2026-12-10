"""Turn the measurements into the tables and figures that answer the four questions (and Idea 2).

Reads  results/metrics/, results/cost/, results/robustness/rows.csv, configs/experiment.yaml
Writes results/report.md, results/tables/*.csv, results/figures/*.png
Anything not measured yet is skipped, so this can run after any stage.
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from snnseg.common import load_config, results_dir  # noqa: E402
from snnseg.corruptions import SEQUENCES  # noqa: E402

REG = ["WT", "TC", "ET"]
# One fixed colour per model (colour follows the entity, never its rank).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
REF_GRAY = "#9c9c9c"
TEXT2 = "#666666"


def style():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": TEXT2, "axes.labelcolor": "#191919",
        "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False,
    })


def fmt(x, nd=3):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def load_json(p):
    return json.loads(p.read_text()) if p.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    style()
    R = results_dir()
    (R / "tables").mkdir(exist_ok=True)
    (R / "figures").mkdir(exist_ok=True)
    order = list(cfg["models"])
    color = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(order)}
    label = {m: cfg["models"][m]["label"] for m in order}
    acc = load_json(R / "metrics" / "summary_val.json")
    cost = load_json(R / "cost" / "summary_cost.json")
    per_case = {m: pd.read_csv(R / "metrics" / f"{m}_val.csv") for m in order
                if (R / "metrics" / f"{m}_val.csv").exists()}
    S, A, T = cfg["main_snn"], cfg["main_ann"], cfg["twin_ann"]
    rep = ["# Results: 2D spiking U-Net vs nnU-Net on MSD Task01 (BraTS)", "",
           f"Validation: fold {cfg['fold']} of a fixed patient split (seed {cfg['split']['seed']}). "
           "Dice/HD95 per patient in 3D, mean over patients. nnU-Net validation predictions use test-time mirroring.",
           ""]

    # ---------------- Table 1: accuracy ----------------
    rows = []
    for m in order:
        if m in acc:
            a = acc[m]
            rows.append({"model": label[m], **{f"Dice {r}": fmt(a[f"dice_{r}"]) for r in REG},
                         "Dice mean": fmt(a["dice_mean"]),
                         **{f"HD95 {r} (mm)": fmt(a[f"hd95_{r}"], 2) for r in REG}, "n": a["n_cases"]})
    for ref in cfg["reference_3d"].values():
        rows.append({"model": ref["label"], **{f"Dice {r}": fmt(ref.get(f"dice_{r}")) for r in REG},
                     "Dice mean": fmt(ref["dice_mean"]), **{f"HD95 {r} (mm)": "" for r in REG}, "n": ""})
    if rows:
        t1 = pd.DataFrame(rows)
        t1.to_csv(R / "tables" / "accuracy.csv", index=False)
        rep += ["## Accuracy", "", md_table(t1), "",
                "3D rows are last semester's runs (different pipeline): reference points, not a head-to-head.", ""]

    # ---------------- Q1: cost of spiking (paired tests) ----------------
    def paired(a, b):
        if a not in per_case or b not in per_case:
            return None
        da, db = per_case[a].set_index("case"), per_case[b].set_index("case")
        common = da.index.intersection(db.index)
        out = []
        for r in REG + ["mean"]:
            x, y = da.loc[common, f"dice_{r}"], db.loc[common, f"dice_{r}"]
            d = x - y
            p = wilcoxon(x, y).pvalue if np.any(d != 0) else 1.0
            out.append({"region": r, f"{label[a]}": fmt(x.mean()), f"{label[b]}": fmt(y.mean()),
                        "difference": fmt(d.mean()), "Wilcoxon p": f"{p:.2g}", "n": len(common)})
        return pd.DataFrame(out)

    for ref_model, name in ((A, "vs_nnunet2d"), (T, "vs_ann_twin")):
        t = paired(ref_model, S)
        if t is not None:
            t.to_csv(R / "tables" / f"q1_spiking_cost_{name}.csv", index=False)
            rep += [f"## Q1: Dice cost of spiking ({label[S]} vs {label[ref_model]})", "",
                    "difference = non-spiking minus spiking (positive = spiking loses Dice). "
                    "Paired two-sided Wilcoxon signed-rank test over patients.", "", md_table(t), ""]

    # ---------------- Q2: gap decomposition ----------------
    ref3d = cfg["reference_3d"]["nnunet3d"]
    if A in acc and S in acc:
        rows = []
        for r in ["mean"] + REG:
            d3 = ref3d.get(f"dice_{r}")
            d2, ds = acc[A][f"dice_{r}"], acc[S][f"dice_{r}"]
            rows.append({"region": r, "3D nnU-Net": fmt(d3), "2D nnU-Net": fmt(d2), "2D SNN": fmt(ds),
                         "cost of 2D (3D-2D)": fmt(d3 - d2) if d3 is not None else "",
                         "cost of spiking (2D ANN-SNN)": fmt(d2 - ds),
                         "total gap (3D-SNN)": fmt(d3 - ds) if d3 is not None else ""})
        t2 = pd.DataFrame(rows)
        t2.to_csv(R / "tables" / "q2_gap_decomposition.csv", index=False)
        rep += ["## Q2: Where does the gap to 3D come from?", "", md_table(t2), "",
                "Caveat: the 3D numbers come from last semester's pipeline and split.", ""]

        fig, ax = plt.subplots(figsize=(5.2, 2.8))
        bars = [(cfg["reference_3d"]["swinunetr"]["label"], cfg["reference_3d"]["swinunetr"]["dice_mean"], REF_GRAY),
                (ref3d["label"], ref3d["dice_mean"], REF_GRAY), (label[A], acc[A]["dice_mean"], color[A])]
        if T in acc:
            bars.append((label[T], acc[T]["dice_mean"], color[T]))
        bars.append((label[S], acc[S]["dice_mean"], color[S]))
        y = np.arange(len(bars))[::-1]
        ax.barh(y, [b[1] for b in bars], color=[b[2] for b in bars], height=0.6, edgecolor="white", linewidth=1)
        for yi, b in zip(y, bars):
            ax.text(b[1] + 0.005, yi, f"{b[1]:.3f}", va="center", fontsize=8, color="#191919")
        ax.set_yticks(y, [b[0] for b in bars])
        ax.set_xlabel("Mean Dice (WT, TC, ET)")
        ax.set_xlim(0, 1)
        ax.grid(axis="x"), ax.grid(axis="y", visible=False)
        ax.set_title("From 3D to 2D to spiking (gray = last semester, reference only)", fontsize=9, loc="left")
        fig.savefig(R / "figures" / "q2_gap.png")
        plt.close(fig)

    # ---------------- Q4: per-region Dice ----------------
    ms = [m for m in order if m in acc and cfg["models"][m]["group"] in ("main", "control")]
    if ms:
        fig, ax = plt.subplots(figsize=(5.2, 2.8))
        w = 0.8 / len(ms)
        for i, m in enumerate(ms):
            vals = [acc[m][f"dice_{r}"] for r in REG]
            ax.bar(np.arange(3) + (i - (len(ms) - 1) / 2) * w, vals, w * 0.92, color=color[m], label=label[m])
        ax.set_xticks(range(3), ["Whole tumour", "Tumour core", "Enhancing tumour"])
        ax.set_ylabel("Dice")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(ms))
        ax.set_title("Q4: Dice by tumour region", fontsize=9, loc="left")
        fig.savefig(R / "figures" / "q4_regions.png")
        plt.close(fig)

    # ---------------- Q3: cost / energy ----------------
    if cost:
        rows = []
        base_e = cost.get(A, {}).get("energy_mJ_per_volume")
        for m in order:
            if m not in cost:
                continue
            c = cost[m]
            rows.append({
                "model": label[m], "params (M)": fmt(c["params"] / 1e6, 2),
                "train s/epoch": fmt(c.get("epoch_seconds_median"), 1),
                "train peak mem (GB)": fmt(c.get("train_peak_mem_gb"), 1),
                "train batch": c.get("train_batch_size", ""),
                "patch latency (ms)": fmt(c["patch_latency_ms"], 1),
                "s / volume": fmt(c["volume_seconds_mean"], 2),
                "GMAC / volume": fmt(c["macs_per_volume"] / 1e9, 1),
                "GSOP / volume": fmt(c["sops_per_volume"] / 1e9, 1),
                "energy (mJ / volume)": fmt(c["energy_mJ_per_volume"], 1),
                "energy vs nnU-Net 2D": f"{c['energy_mJ_per_volume'] / base_e:.3f}x" if base_e else "",
                "firing rate": fmt(c.get("firing_rate"), 4),
            })
        t3 = pd.DataFrame(rows)
        t3.to_csv(R / "tables" / "q3_cost.csv", index=False)
        rep += ["## Q3: Computation and estimated energy", "",
                f"Energy = {cfg['energy']['e_mac_pj']} pJ x MAC + {cfg['energy']['e_ac_pj']} pJ x SOP (Horowitz 2014, "
                "45 nm). Measured during sliding-window inference on "
                f"{next(iter(cost.values())).get('n_cases_measured', cfg['energy']['n_cases'])} validation patients, no mirroring. BN folded, membrane updates not counted. "
                "Latency and memory are GPU numbers: on a GPU the SNN does not save energy.", "", md_table(t3), ""]

        ms = [m for m in order if m in cost]
        fig, ax = plt.subplots(figsize=(5.2, 0.45 * len(ms) + 0.8))
        y = np.arange(len(ms))[::-1]
        e = [cost[m]["energy_mJ_per_volume"] for m in ms]
        ax.barh(y, e, color=[color[m] for m in ms], height=0.6)
        for yi, v in zip(y, e):
            ax.text(v * 1.08, yi, f"{v:,.0f} mJ" if v >= 100 else f"{v:.1f} mJ", va="center", fontsize=8)
        ax.set_yticks(y, [label[m] for m in ms])
        ax.set_xscale("log")
        ax.set_xlim(right=max(e) * 4)
        ax.set_xlabel("Estimated energy per patient volume (mJ, log scale)")
        ax.grid(axis="x"), ax.grid(axis="y", visible=False)
        ax.set_title("Q3: Estimated inference energy", fontsize=9, loc="left")
        fig.savefig(R / "figures" / "q3_energy.png")
        plt.close(fig)

        fr_path = R / "cost" / f"{S}.json"
        if fr_path.exists():
            fr = json.loads(fr_path.read_text()).get("firing_rate_per_layer", {})
            if fr:
                fig, ax = plt.subplots(figsize=(6.4, 2.6))
                ax.bar(range(len(fr)), list(fr.values()), color=color[S], width=0.8)
                ax.set_xticks(range(len(fr)), [k.replace(".fn", "").replace("encoder.stages.", "enc")
                                               .replace("decoder.stages.", "dec").replace(".act", "")
                                               for k in fr], rotation=90, fontsize=6)
                ax.set_ylabel("Firing rate (spikes / neuron / step)")
                ax.set_title(f"Firing rate per layer, {label[S]}", fontsize=9, loc="left")
                fig.savefig(R / "figures" / "q3_firing_per_layer.png")
                plt.close(fig)

    # ---------------- Phase 4: ablations ----------------
    abl = [m for m in order if m in acc and m.startswith("snn_")]
    if len(abl) > 1:
        rows = []
        for m in abl:
            tr = cfg["models"][m]["trainer"]
            neuron, t = tr.split("_")[1], int(tr.split("_T")[1].split("_")[0])
            c = cost.get(m, {})
            pt = paired(A, m)  # nnU-Net 2D minus this SNN, per patient
            pv = pt.set_index("region") if pt is not None else None
            rows.append({"neuron": neuron, "T": t, "model": label[m], "Dice mean": fmt(acc[m]["dice_mean"]),
                         "Dice WT": fmt(acc[m]["dice_WT"]), "Dice TC": fmt(acc[m]["dice_TC"]),
                         "Dice ET": fmt(acc[m]["dice_ET"]),
                         "gap to nnU-Net 2D (mean)": pv.loc["mean", "difference"] if pv is not None else "",
                         "p (mean)": pv.loc["mean", "Wilcoxon p"] if pv is not None else "",
                         "p (WT)": pv.loc["WT", "Wilcoxon p"] if pv is not None else "",
                         "energy (mJ / volume)": fmt(c.get("energy_mJ_per_volume"), 1),
                         "firing rate": fmt(c.get("firing_rate"), 4),
                         "train s/epoch": fmt(c.get("epoch_seconds_median"), 1)})
        t4 = pd.DataFrame(rows).sort_values(["neuron", "T"])
        t4.to_csv(R / "tables" / "ablation.csv", index=False)
        rep += ["## Phase 4: timesteps and neuron type", "",
                "gap = nnU-Net 2D minus the spiking model (positive = spiking loses Dice); p = paired two-sided "
                "Wilcoxon signed-rank test against nnU-Net 2D over patients.", "", md_table(t4), ""]

        # Accuracy vs estimated energy: every trained model as one point
        pts = [m for m in order if m in acc and m in cost]
        if A in pts and len(pts) > 2:
            fig, ax = plt.subplots(figsize=(5.6, 3.2))
            xy = {m: (np.log10(cost[m]["energy_mJ_per_volume"]), acc[m]["dice_mean"]) for m in pts}
            for m in pts:
                (le, d), e = xy[m], cost[m]["energy_mJ_per_volume"]
                ax.scatter(e, d, s=60, color=color[m], edgecolor="white", linewidth=1.5, zorder=3)
                # a neighbour just to the right at about the same Dice would sit on the label: put it on the left
                blocked = any(0 < xy[o][0] - le < 0.9 and abs(xy[o][1] - d) < 0.002 for o in pts if o != m)
                ax.annotate(label[m].replace("Spiking U-Net ", "SNN "), (e, d), textcoords="offset points",
                            xytext=(-7, -3) if blocked else (7, -3), ha="right" if blocked else "left",
                            fontsize=7, color="#191919")
            ax.set_xscale("log")
            ax.set_xlim(right=max(cost[m]["energy_mJ_per_volume"] for m in pts) * 6)
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo - 0.002, hi + 0.002)
            ax.set_xlabel("Estimated energy per patient volume (mJ, log scale)")
            ax.set_ylabel("Mean Dice")
            ax.grid(axis="x")
            ax.set_title("Accuracy vs estimated energy (up and left is better)", fontsize=9, loc="left")
            fig.savefig(R / "figures" / "ablation_tradeoff.png")
            plt.close(fig)
        lif = t4[t4.neuron == "LIF"].copy()
        if len(lif) > 1:
            lif["dm"] = lif["Dice mean"].astype(float)
            fig, ax = plt.subplots(figsize=(4, 2.6))
            ax.plot(lif["T"], lif["dm"], "-o", color=color[S], lw=2, ms=6)
            for _, r in lif.iterrows():
                ax.annotate(f"{r['dm']:.3f}", (r["T"], r["dm"]), textcoords="offset points", xytext=(0, 6),
                            ha="center", fontsize=7)
            ax.set_xscale("log", base=2)
            ax.set_xticks(lif["T"], lif["T"])
            ax.set_xlabel("Timesteps T")
            ax.set_ylabel("Mean Dice")
            ax.set_title("LIF spiking U-Net: Dice vs timesteps", fontsize=9, loc="left")
            fig.savefig(R / "figures" / "ablation_timesteps.png")
            plt.close(fig)

    # ---------------- Idea 2: robustness ----------------
    rp = R / "robustness" / "rows.csv"
    if rp.exists():
        df = pd.read_csv(rp)
        df["level"] = df["level"].astype(float)
        ms = [m for m in order if m in set(df.model)]
        mean = df.groupby(["model", "corruption", "level"])[[f"dice_{r}" for r in REG] + ["dice_mean"]].mean()
        clean = mean.xs("clean", level="corruption").droplevel("level")
        rel = mean / clean.loc[mean.index.get_level_values("model")].values
        out = mean.add_prefix("").join(rel.add_prefix("rel_")).reset_index()
        out.to_csv(R / "tables" / "robustness.csv", index=False)

        rows = []
        for m in ms:
            row = {"model": label[m], "clean Dice": fmt(clean.loc[m, "dice_mean"])}
            for k in cfg["robustness"]["corruptions"]:
                if (m, k) in {(a, b) for a, b, _ in rel.index}:
                    row[f"rel. robustness {k}"] = fmt(rel.loc[(m, k), "dice_mean"].mean())
            rows.append(row)
        t5 = pd.DataFrame(rows)
        rep += ["## Idea 2: robustness to corrupted and incomplete MRI", "",
                "Relative robustness = corrupted mean Dice / clean mean Dice, averaged over the severities "
                "(missing: over the four dropped sequences). 1.0 = no loss. Inference without mirroring.", "",
                md_table(t5), ""]

        kinds = [k for k in ("rician", "bias", "gibbs") if k in set(df.corruption)]
        xlabels = {"rician": "noise sigma / mean brain intensity", "bias": "bias-field coefficient",
                   "gibbs": "k-space fraction kept"}
        fig, axes = plt.subplots(1, len(kinds) + 1, figsize=(3.0 * (len(kinds) + 1), 2.8), squeeze=False)
        for ax, k in zip(axes[0], kinds):
            levels = [float(v) for v in cfg["robustness"]["corruptions"][k]]  # config order = increasing severity
            for m in ms:
                have = [v for v in levels if (m, k, v) in rel.index]
                vals = [rel.loc[(m, "clean", 0.0), "dice_mean"]] + [rel.loc[(m, k, v), "dice_mean"] for v in have]
                ax.plot(range(len(vals)), vals, "-o", color=color[m], lw=2, ms=4, label=label[m])
            ax.set_xticks(range(len(levels) + 1), ["clean"] + [f"{v:g}" for v in levels], fontsize=7)
            ax.set_title(k, fontsize=9, loc="left")
            ax.set_xlabel(xlabels[k], fontsize=7)
            ax.set_ylim(bottom=0)
        axes[0][0].set_ylabel("Relative robustness\n(Dice / clean Dice)")
        ax = axes[0][-1]
        if "missing" in set(df.corruption):
            w = 0.8 / len(ms)
            for i, m in enumerate(ms):
                vals = [rel.loc[(m, "missing", float(c)), "dice_mean"] for c in range(4)]
                ax.bar(np.arange(4) + (i - (len(ms) - 1) / 2) * w, vals, w * 0.92, color=color[m])
            ax.set_xticks(range(4), [f"no {s}" for s in SEQUENCES], fontsize=7)
            ax.set_title("missing sequence", fontsize=9, loc="left")
            ax.set_ylim(bottom=0)
        axes[0][0].legend(fontsize=7, loc="lower left")
        fig.suptitle("Idea 2: Dice retained under corruption (higher = more robust)", fontsize=9, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(R / "figures" / "idea2_robustness.png")
        plt.close(fig)

        # Per-region view of the missing-sequence study
        if "missing" in set(df.corruption):
            rows = []
            for m in ms:
                for c in range(4):
                    r = {"model": label[m], "dropped": SEQUENCES[c]}
                    for reg in REG:
                        r[f"rel {reg}"] = fmt(rel.loc[(m, "missing", float(c)), f"dice_{reg}"])
                    rows.append(r)
            rep += ["### Missing sequence, by region", "", md_table(pd.DataFrame(rows)), ""]

    rep += ["## Figures", ""] + [f"![{p.stem}](figures/{p.name})" for p in sorted((R / "figures").glob("*.png"))]
    (R / "report.md").write_text("\n".join(rep) + "\n")
    print(f"Wrote {R / 'report.md'}")


if __name__ == "__main__":
    main()
