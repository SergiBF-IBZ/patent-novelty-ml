"""Build every table and figure in the report from the results CSVs.

Reads only results/*.csv (committed to the repo), so it runs without the raw data.
A result file that does not exist yet is skipped with a message, so the script can be
rerun as teammates add results.

Usage: python -m patent_novelty.reporting.figures
Outputs: report/tables/*.tex (LaTeX tables, booktabs), report/figures/*.pdf
"""

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from patent_novelty.config import ROOT
RESULTS = ROOT / "results"
TABLES = ROOT / "report" / "tables"
FIGURES = ROOT / "report" / "figures"
COLUMNS = [("pre", "y102"), ("pre", "y103"), ("post", "y102"), ("post", "y103")]
FIELD_NAMES = {"A61K": "pharma", "G06F": "computing", "H01L": "semiconductors"}
COLORS = {"first": "#257de0", "second": "#f47230", "text": "#191919", "muted": "#666666"}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": COLORS["muted"],
    "xtick.color": COLORS["muted"], "ytick.color": COLORS["muted"],
    "pdf.fonttype": 42,
})

# Rows of the main table: (label, results file, column to match, value to match).
# A row with no file starts a new group. To add a result (e.g. the classic novelty
# measures), add one line here and rerun.
MAIN_TABLE = [
    ("Without examiner", None, None, None),
    ("Majority class", "results_controls_claims_basic.csv", "model", "majority"),
    ("Controls", "results_controls_claims_basic.csv", "model", "controls"),
    ("+ claim structure", "results_controls_claims_basic.csv", "model", "controls + claims_basic"),
    ("+ prior-art similarity (TF-IDF)", "results_svd_prior_art_ablation.csv", "model",
     "controls + all features"),
    ("+ text embeddings (PatentSBERTa)", "results_patentsberta_logistic.csv", "features",
     "controls_claims_embeddings"),
    ("+ text embeddings, MLP", "results_patentsberta_tuned.csv", "features",
     "controls_claims_embeddings"),
    ("With examiner", None, None, None),
    ("Controls + art unit", "results_examiner.csv", "model", "controls + art unit"),
    ("Controls + examiner", "results_examiner.csv", "model", "controls + examiner"),
    ("+ claim structure", "results_examiner.csv", "model", "controls + claims + examiner"),
    ("+ claim structure, MLP", "results_neural.csv", "model", "neural network (64,)"),
]


def read(name):
    path = RESULTS / name
    if not path.is_file():
        print(f"  skipped: {name} not found")
        return None
    return pd.read_csv(path)


def auc_cells(frame, column, value):
    """Test AUC for the four (block, target) columns, '--' where missing."""
    rows = frame[frame[column] == value]
    cells = []
    for block, target in COLUMNS:
        match = rows[(rows["block"] == block) & (rows["target"] == target)]
        cells.append(match["test_auc"].iloc[0] if len(match) else None)
    return cells


def write_table(path, header, body, caption, label, align, env="table"):
    """env='table*' spans both columns of a two-column paper."""
    lines = [rf"\begin{{{env}}}[t]", r"\centering\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{align}}}", r"\toprule", *header, r"\midrule", *body,
             r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  wrote {path.relative_to(ROOT)}")


def main_table():
    """Table 1: test AUC of the model ladder, without and with the examiner."""
    rows = []
    for label, name, column, value in MAIN_TABLE:
        if name is None:
            rows.append((label, None))
            continue
        frame = read(name)
        if frame is not None:
            rows.append((label, auc_cells(frame, column, value)))

    # Bold the best value of each column within each group.
    groups, current = [], []
    for row in rows:
        if row[1] is None and current:
            groups.append(current)
            current = []
        current.append(row)
    groups.append(current)
    body = []
    for group in groups:
        title, *models = group
        if body:
            body.append(r"\midrule")
        body.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{title[0]}}}}} \\")
        best = [max((m[1][i] for m in models if m[1][i] is not None), default=None) for i in range(4)]
        for label, cells in models:
            text = []
            for value, top in zip(cells, best):
                if value is None:
                    text.append("--")
                elif value == top:
                    text.append(rf"\textbf{{{value:.3f}}}")
                else:
                    text.append(f"{value:.3f}")
            body.append(f"{label} & " + " & ".join(text) + r" \\")
    header = [r" & \multicolumn{2}{c}{Pre-AIA} & \multicolumn{2}{c}{Post-AIA} \\",
              r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
              r"Model & \S102 & \S103 & \S102 & \S103 \\"]
    caption = ("Test AUC on the held-out test period (pre-AIA: 2012--15 Mar 2013; post-AIA: 2016). "
               "Top group: each `+' row after \\emph{claim structure} adds one feature set to controls + "
               "claim structure. Bottom group: `+ claim structure' adds to controls + examiner. MLP rows use "
               "the same inputs as the row above; all other rows are logistic regression. 95\\% bootstrap "
               "intervals are about $\\pm 0.004$. Best value per column and group in bold.")
    write_table(TABLES / "main_results.tex", header, body, caption, "tab:main", "lcccc")


def data_table():
    """Table: size of each split and the share of rejections in the test period."""
    frame = read("results_controls_claims_basic.csv")
    if frame is None:
        return
    body = []
    years = {"pre": ("2008--2010", "2011", "2012--Mar 2013"), "post": ("Mar 2013--2014", "2015", "2016")}
    for block, name in [("pre", "Pre-AIA"), ("post", "Post-AIA")]:
        rows = frame[(frame["block"] == block) & (frame["model"] == "majority")].set_index("target")
        n_train, n_val, n_test = rows.loc["y102", ["n_train", "n_val", "n_test"]].astype(int)
        train, val, test = years[block]
        body.append(f"{name} & {train} & {n_train:,} & {val} & {n_val:,} & {test} & {n_test:,} & "
                    f"{rows.loc['y102', 'test_base_rate']:.2f} & {rows.loc['y103', 'test_base_rate']:.2f} \\\\")
    header = [r" & \multicolumn{2}{c}{Train} & \multicolumn{2}{c}{Validation} & \multicolumn{2}{c}{Test}"
              r" & \multicolumn{2}{c}{Test rate} \\",
              r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
              r"Block & Filed & $n$ & Filed & $n$ & Filed & $n$ & \S102 & \S103 \\"]
    caption = ("Out-of-time splits. Each block is split by filing date; exploratory analyses reuse the held-out periods. "
               "Test rate: share of applications whose first office action contains the rejection.")
    write_table(TABLES / "data_splits.tex", header, body, caption,
                "tab:data", "lcrcrcrcc", env="table*")


def walk_forward_figure():
    """Figure: test AUC per filing year, trained only on earlier years."""
    frame = read("results_walk_forward.csv")
    if frame is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3), sharey=True)
    models = [("controls + claims", "Controls + claims", COLORS["first"], "o"),
              ("controls + claims + examiner", "+ examiner", COLORS["second"], "s")]
    for ax, (target, title) in zip(axes, [("y102", "§102 (novelty)"), ("y103", "§103 (obviousness)")]):
        for model, label, color, marker in models:
            for block in ["pre", "post"]:
                d = frame[(frame["target"] == target) & (frame["model"] == model) & (frame["block"] == block)]
                ax.plot(d["year"], d["auc"], color=color, marker=marker, markersize=4, linewidth=2,
                        label=label if block == "pre" else None)
        ax.axvline(2013.5, color=COLORS["muted"], linestyle="--", linewidth=1)
        ax.text(2013.6, 0.585, "AIA in force", color=COLORS["muted"], fontsize=7)
        ax.set_title(title, color=COLORS["text"])
        ax.set_xlabel("Test year (filing year)")
        ax.set_xticks(range(2009, 2017))
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Test AUC")
    axes[0].set_ylim(0.58, 0.80)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "walk_forward.pdf")


def cooccurrence_figure():
    """Figure: P(§103 | §102) vs P(§103 | no §102) per field and block."""
    frame = read("results_joint.csv")
    if frame is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.2), sharey=True)
    width = 0.36
    for ax, (block, title) in zip(axes, [("pre", "Pre-AIA (2008–2011)"), ("post", "Post-AIA (2013–2015)")]):
        d = frame[frame["block"] == block].sort_values("field").reset_index(drop=True)
        x = range(len(d))
        bars = [(d["p103_given_102"], "§102 raised", COLORS["first"], -width / 2 - 0.01),
                (d["p103_given_no102"], "No §102", COLORS["second"], width / 2 + 0.01)]
        for values, label, color, shift in bars:
            ax.bar([i + shift for i in x], values, width=width, color=color, label=label)
            for i, v in zip(x, values):
                ax.text(i + shift, v + 0.01, f"{v:.2f}", ha="center", fontsize=6.5, color=COLORS["text"])
        ax.set_xticks(list(x), [f"{f}\n{FIELD_NAMES.get(f, '')}" for f in d["field"]])
        ax.set_title(title, color=COLORS["text"])
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Share with a §103 rejection")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "cooccurrence.pdf")



def model_overview_figure():
    """Descriptive comparison of representative models from the main report table."""
    frame = read('results_report_table.csv')
    if frame is None:
        return
    choices = [
        ('Controls + claim statistics', 'Basic inputs (LR)'),
        ('All measures + claim statistics', '+ literature measures (LR)'),
        ('Claims-text ensemble', 'Claim text (MLP ensemble)'),
        ('Controls + claims + examiner (MLP)', 'Examiner history (MLP 64)'),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharex=True, sharey=True)
    for ax, (target, title) in zip(axes, [('y102', 'Novelty (§102)'), ('y103', 'Obviousness (§103)')]):
        ax.axhspan(-0.4, 0.4, color='#f2f2f2', zorder=0)
        ax.axhline(0.5, color=COLORS['muted'], linewidth=0.6, linestyle=':')
        for block, period, color, marker, offset in [
            ('pre', 'Pre-AIA', COLORS['first'], 'o', 0.09),
            ('post', 'Post-AIA', COLORS['second'], 's', -0.09),
        ]:
            values = []
            for label, _ in choices:
                selected = frame[(frame.label == label) & (frame.block == block) & (frame.target == target)]
                if len(selected) != 1 or selected.iloc[0]['status'] != 'available':
                    raise ValueError(f'Missing or ambiguous overview score: {label}/{block}/{target}')
                values.append(float(selected.iloc[0].test_auc))
            ax.scatter(values, [3-i+offset for i in range(4)], color=color,
                       marker=marker, s=28, label=period, zorder=3)
        ax.set_title(title)
        ax.set_yticks([3, 2, 1, 0], [label for _, label in choices])
        ax.set_xlim(0.50, 0.80)
        ax.set_ylim(-0.5, 3.5)
        ax.set_xticks([0.50, 0.60, 0.70, 0.80])
        ax.set_xlabel('Test ROC-AUC')
        ax.grid(axis='x', color='#e5e5e5', linewidth=0.6)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / 'model_overview.pdf', bbox_inches='tight')
    fig.savefig(FIGURES / 'model_overview.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def field_performance_figure():
    """Within-field AUC for pooled tree models; intervals condition on fitted models."""
    frame = read('results_literature_trees_by_field.csv')
    if frame is None:
        return
    fields = ['G06F', 'H01L', 'A61K']
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 3.6), sharex=True, sharey=True)
    for row, (block, period) in enumerate([('pre', 'Pre-AIA'), ('post', 'Post-AIA')]):
        for col, (target, ground) in enumerate([('y102', 'Novelty (§102)'), ('y103', 'Obviousness (§103)')]):
            ax = axes[row, col]
            part = frame[(frame.block == block) & (frame.target == target)].set_index('field').loc[fields]
            for name, label, color, offset, marker in [
                ('basic', 'Controls + claim statistics', COLORS['first'], -0.07, 'o'),
                ('literature', '+ literature measures', COLORS['second'], 0.07, 's'),
            ]:
                values = part[f'{name}_auc'].to_numpy()
                ax.errorbar([i + offset for i in range(3)], values,
                    yerr=[values-part[f'{name}_ci_low'].to_numpy(),
                          part[f'{name}_ci_high'].to_numpy()-values],
                    fmt=marker, color=color, capsize=3, markersize=4,
                    label=label if row == 0 and col == 0 else None)
            ax.set_title(f'{period}: {ground}')
            ax.set_xticks(range(3), ['Computing', 'Semiconductors', 'Pharma'])
            ax.set_xlim(-0.4, 2.4)
            ax.set_ylim(0.49, 0.75)
            ax.grid(axis='y', color='#e5e5e5', linewidth=0.6)
            ax.set_axisbelow(True)
            if col == 0:
                ax.set_ylabel('Test ROC-AUC')
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False)
    fig.tight_layout(rect=(0,0.07,1,1))
    save(fig, 'field_performance.pdf')


def save(fig, name):
    fig.savefig(FIGURES / name, bbox_inches="tight")
    fig.savefig((FIGURES / name).with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote report/figures/{name} (+ .png preview)")


if __name__ == "__main__":
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    main_table()
    data_table()
    walk_forward_figure()
    cooccurrence_figure()
    field_performance_figure()
    model_overview_figure()
