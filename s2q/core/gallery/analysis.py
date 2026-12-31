"""Statistics for the plots: the tests that fit each plot's kind of data, with post hoc tests,
assumption checks, effect sizes and descriptive statistics.

Every plot type has a *kind* of data (one factor with groups, two factors, paired, XY, counts,
contingency table…). :func:`methods` lists the analyses that fit it, :func:`run` does one and
returns a :class:`Result` (tables + a one-line summary + pairs to mark on the plot), and
:func:`annotate` writes the result on the figure. Only scipy is needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ── which kind of data each plot shows ────────────────────────────────────────

_KIND_BY_ID = {
    # one factor: a category column and a value per observation (replicates)
    "groups": ["errorbar_sd", "box_with_jitter_123", "beeswarm_box_027", "horizontal_box_067", "violin_114",
               "violin_stats_113", "half_violin_097", "raincloud_093", "ridgeline_045", "tidy_plot",
               "vertical_bars", "vertical_bar_trend_061", "horizontal_bar_062", "vertical_lollipop_065",
               "horizontal_lollipop_066", "polar_bar_072", "two_directional_bars_100",
               "bars_with_truncation_117", "stem_plot_071"],
    # two factors: x, a second grouping and a value
    "two_factors": ["dot_bars_074", "split_violin_068", "errorbar_025"],
    # one factor, repeated on the same subjects (subject column)
    "paired_long": ["boxplot_lines_047"],
    # several numeric columns measured on the same rows (genes, samples…)
    "columns": ["expression_lines_029", "expression_trend_101", "matrix_heatmap_064", "cluster_heatmap_024",
                "circular_heatmap_070", "radar_052", "vertical_3d_bars_080"],
    # correlation between many numeric columns
    "corr_matrix": ["correlation_heatmap_082", "correlation_dot_054"],
    # x / y numbers
    "xy": ["scatter_053", "regression_scatter_041", "pearson_spearman_049", "scatter_marginal_104",
           "quadrant_scatter_010", "fold_change_scatter_044", "m6a_expression_088", "scatter_3d_091",
           "dual_y_bar_037"],
    # several y series over a numeric x
    "xy_series": ["smooth_line_001", "line_marker_055", "area_plot_057", "area_3d_058", "area_stack_059",
                  "line_stack_060"],
    # one numeric column (or groups of it, see _kind)
    "single": ["qq_plot_042", "kernel_density_036", "histogram_fit_069"],
    # a count per category
    "counts": ["pie_2d_002", "donut_051", "pie_3d_020", "waffle_050", "circle_waffle_089", "rect_funnel_007",
               "funnel_plot_005", "trapezoid_funnel_006", "circle_area_021", "half_circle_022",
               "square_area_030", "treemap_063", "voronoi_treemap_079", "circle_packing_129", "wordcloud_118",
               "element_statistics_t001"],
    # two categories (with or without a count): contingency table
    "contingency": ["two_layer_pie_003", "two_layer_donut_004", "balloon_plot_048", "mosaic_two_three_008",
                    "alluvial_cerna_017", "circrna_mirna_ring_083", "filled_stackbar_038",
                    "vertical_stack_bars_075", "horizontal_stack_bars_076", "pie_matrix_033", "multi_pie_128"],
    # two numeric columns on the same items
    "paired_cols": ["dumbbell_chart_032", "butterfly_bar_056", "dot_bar_plot_077", "gene_up_down_bar_014",
                    "pcr_rnaseq_dual_y_084"],
    "survival": ["km_survival_040"],
}
KIND_OF = {pid: k for k, ids in _KIND_BY_ID.items() for pid in ids}

KIND_TEXT = {
    "groups": "groups of values (one factor)", "two_factors": "two factors (x and a second grouping)",
    "paired_long": "repeated measures on the same subjects", "columns": "columns measured on the same rows",
    "corr_matrix": "correlation between columns", "xy": "X–Y numbers", "xy_series": "series over a numeric X",
    "single": "one distribution", "counts": "counts per category", "contingency": "two categories (table)",
    "paired_cols": "two columns on the same items", "survival": "survival times",
}

AUTO = "Auto (checks normality and variances)"
NONE = "None"

METHODS = {
    "groups": [AUTO, "Unpaired t-test (Student)", "Welch t-test", "Mann-Whitney U", "One-way ANOVA",
               "Welch ANOVA", "Kruskal-Wallis", "Paired t-test (rows in order)", "Wilcoxon signed-rank (rows in order)",
               "Repeated-measures ANOVA (rows in order)", "Friedman (rows in order)", "Descriptive statistics only"],
    "paired_long": [AUTO, "Paired t-test", "Wilcoxon signed-rank", "Repeated-measures ANOVA", "Friedman",
                    "Unpaired t-test (Student)", "Welch t-test", "Mann-Whitney U", "One-way ANOVA",
                    "Kruskal-Wallis", "Descriptive statistics only"],
    "two_factors": [AUTO, "Two-way ANOVA", "Scheirer-Ray-Hare (nonparametric two-way)",
                    "One-way ANOVA (first factor)", "Kruskal-Wallis (first factor)", "Descriptive statistics only"],
    "columns": [AUTO, "Repeated-measures ANOVA", "Friedman", "Paired t-test", "Wilcoxon signed-rank",
                "One-way ANOVA", "Welch ANOVA", "Kruskal-Wallis", "Unpaired t-test (Student)", "Welch t-test",
                "Mann-Whitney U", "Descriptive statistics only"],
    "corr_matrix": ["Pearson", "Spearman", "Kendall"],
    "xy": [AUTO, "Pearson", "Spearman", "Kendall", "Linear regression"],
    "xy_series": [AUTO, "Linear regression per series", "Pearson per series", "Spearman per series",
                  "Repeated-measures ANOVA (series)", "Friedman (series)"],
    "single": [AUTO, "Normality tests", "One-sample t-test", "Wilcoxon signed-rank (one sample)",
               "Descriptive statistics only"],
    "single_groups": [AUTO, "Unpaired t-test (Student)", "Welch t-test", "Mann-Whitney U", "One-way ANOVA",
                      "Welch ANOVA", "Kruskal-Wallis", "Normality tests", "Descriptive statistics only"],
    "counts": [AUTO, "Chi-square goodness of fit", "Binomial test (2 categories)", "Descriptive statistics only"],
    "contingency": [AUTO, "Chi-square test of independence", "G-test (log-likelihood)",
                    "Fisher exact test (2×2)"],
    "paired_cols": [AUTO, "Paired t-test", "Wilcoxon signed-rank", "Pearson", "Spearman"],
    "survival": ["Log-rank test"],
}
POSTHOC = ["Auto", "Tukey HSD", "Games-Howell", "Dunn (Holm)", "Dunn (Bonferroni)", "Dunnett (vs first group)",
           "t-tests (Holm)", "t-tests (Bonferroni)", "Mann-Whitney (Holm)", "None"]
SHOW = ["None", "Summary", "Summary + significant pairs (stars)", "Summary + significant pairs (p-values)"]

STAT_OPTS_DEFAULT = {"stat_method": AUTO, "stat_posthoc": "Auto", "stat_alpha": 0.05, "stat_show": "None",
                     "stat_mu": 0.0}


def kind(spec, cols: dict | None = None) -> str | None:
    k = KIND_OF.get(spec.id)
    if k == "single" and cols and cols.get("group"):
        return "single_groups"
    return k


def methods(spec, cols: dict | None = None) -> list[str]:
    k = kind(spec, cols)
    return [NONE] + METHODS[k] if k else [NONE]


# ── result ───────────────────────────────────────────────────────────────────

@dataclass
class Table:
    title: str
    columns: list
    rows: list = field(default_factory=list)


@dataclass
class Result:
    method: str = ""
    summary: str = ""                 # one line for the plot
    tables: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    pairs: list = field(default_factory=list)       # (group a, group b, p) for brackets
    error: str = ""

    def text(self) -> str:
        out = []
        if self.error:
            return self.error
        if self.summary:
            out.append(self.summary)
            out.append("")
        for t in self.tables:
            out.append(f"── {t.title} ──")
            out.append(_fmt_table(t))
            out.append("")
        if self.notes:
            out.append("Notes:")
            out += [f"  • {n}" for n in self.notes]
        return "\n".join(out).rstrip()

    def rows_for_csv(self) -> list[list]:
        out = []
        if self.summary:
            out += [["Summary", self.summary], []]
        for t in self.tables:
            out.append([t.title])
            out.append(list(t.columns))
            out += [[_cell(v) for v in r] for r in t.rows]
            out.append([])
        for n in self.notes:
            out.append(["Note", n])
        return out


def _cell(v):
    if isinstance(v, float):
        if not np.isfinite(v):
            return ""
        return f"{v:.6g}"
    return v


def fmt_p(p) -> str:
    if p is None or not np.isfinite(p):
        return "n/a"
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def p_eq(p) -> str:
    """"p = 0.012" or "p < 0.0001" (never "p = < 0.0001")."""
    t = fmt_p(p)
    return f"p {t}" if t.startswith("<") else f"p = {t}"


def stars(p, alpha=0.05) -> str:
    if p is None or not np.isfinite(p):
        return "n/a"
    if p >= alpha:
        return "ns"
    return "****" if p < 1e-4 else "***" if p < 1e-3 else "**" if p < 0.01 else "*"


def _fmt_table(t: Table) -> str:
    rows = [[str(c) for c in t.columns]] + [[_show(v) for v in r] for r in t.rows]
    w = [max(len(r[i]) for r in rows) for i in range(len(t.columns))]
    lines = ["  ".join(r[i].ljust(w[i]) for i in range(len(r))) for r in rows]
    lines.insert(1, "  ".join("-" * x for x in w))
    return "\n".join(lines)


def _show(v):
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "—"
        a = abs(v)
        return f"{v:.3g}" if (a and (a < 1e-3 or a >= 1e5)) else f"{v:.4g}"
    return str(v)


# ── helpers ──────────────────────────────────────────────────────────────────

def _num(s):
    import pandas as pd
    return pd.to_numeric(s, errors="coerce")


def _labels(s):
    return s.astype(object).where(s.notna(), "(blank)").astype(str)


def _groups(df, gcol, vcol) -> dict:
    v = _num(df[vcol])
    g = _labels(df[gcol])
    out = {}
    for name in dict.fromkeys(g):
        a = v[g == name].to_numpy(float)
        a = a[np.isfinite(a)]
        if len(a):
            out[name] = a
    return out


def describe(groups: dict) -> Table:
    from scipy import stats
    t = Table("Descriptive statistics", ["Group", "n", "Mean", "SD", "SEM", "95% CI low", "95% CI high",
                                         "Median", "Q1", "Q3", "Min", "Max"])
    for k, a in groups.items():
        n = len(a)
        m = float(np.mean(a)) if n else np.nan
        sd = float(np.std(a, ddof=1)) if n > 1 else np.nan
        se = sd / np.sqrt(n) if n > 1 else np.nan
        h = float(stats.t.ppf(0.975, n - 1) * se) if n > 1 else np.nan
        q1, med, q3 = (np.percentile(a, [25, 50, 75]) if n else (np.nan,) * 3)
        t.rows.append([k, n, m, sd, se, m - h, m + h, float(med), float(q1), float(q3),
                       float(np.min(a)) if n else np.nan, float(np.max(a)) if n else np.nan])
    return t


def _normality(groups: dict, alpha: float):
    """Shapiro-Wilk per group; returns (table, all normal?)."""
    from scipy import stats
    t = Table("Normality (Shapiro-Wilk)", ["Group", "n", "W", "p", "Normal?"])
    ok = True
    for k, a in groups.items():
        if 3 <= len(a) <= 5000 and np.ptp(a) > 0:
            w, p = stats.shapiro(a)
            normal = p > alpha
            ok &= normal
            t.rows.append([k, len(a), float(w), float(p), "yes" if normal else "no"])
        else:
            t.rows.append([k, len(a), np.nan, np.nan, "too few values" if len(a) < 3 else "—"])
            if len(a) < 3:
                ok = False
    return t, ok


def _variances(groups: dict, alpha: float):
    from scipy import stats
    arrs = [a for a in groups.values() if len(a) >= 2]
    t = Table("Equal variances (Brown-Forsythe / Levene, median)", ["Test", "Statistic", "p", "Equal?"])
    if len(arrs) < 2:
        return t, True
    st, p = stats.levene(*arrs, center="median")
    t.rows.append(["Brown-Forsythe", float(st), float(p), "yes" if p > alpha else "no"])
    return t, p > alpha


def adjust(ps, method: str):
    ps = np.asarray(ps, float)
    out = np.full(ps.shape, np.nan)
    ok = np.isfinite(ps)
    m = int(ok.sum())
    if not m:
        return out
    if method == "Bonferroni":
        out[ok] = np.minimum(ps[ok] * m, 1)
    elif method == "Holm":
        idx = np.argsort(np.where(ok, ps, np.inf))[:m]
        run = 0.0
        for r, i in enumerate(idx):
            run = max(run, min(1.0, ps[i] * (m - r)))
            out[i] = run
    else:
        out[ok] = ps[ok]
    return out


def _cohen_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / max(na + nb - 2, 1))
    d = (np.mean(a) - np.mean(b)) / sp if sp > 0 else np.nan
    return d * (1 - 3 / (4 * (na + nb) - 9)) if np.isfinite(d) else np.nan      # Hedges' g


# ── two groups ───────────────────────────────────────────────────────────────

def _two(groups, method, alpha):
    from scipy import stats
    (na, a), (nb, b) = list(groups.items())[:2]
    t = Table("Test", ["Comparison", "Test", "Statistic", "df", "p", "Significance", "Effect size"])
    if method.startswith("Mann"):
        r = stats.mannwhitneyu(a, b, alternative="two-sided")
        rb = 1 - 2 * r.statistic / (len(a) * len(b))
        t.rows.append([f"{na} vs {nb}", "Mann-Whitney U", float(r.statistic), "", float(r.pvalue),
                       stars(r.pvalue, alpha), f"rank-biserial r = {rb:.3f}"])
        name, p = "Mann-Whitney U", r.pvalue
        summ = f"Mann-Whitney U = {r.statistic:.4g}, {p_eq(p)}"
    else:
        welch = method.startswith("Welch")
        r = stats.ttest_ind(a, b, equal_var=not welch)
        df = float(r.df) if hasattr(r, "df") else len(a) + len(b) - 2
        name = "Welch t-test" if welch else "Unpaired t-test"
        p = r.pvalue
        t.rows.append([f"{na} vs {nb}", name, float(r.statistic), df, float(p), stars(p, alpha),
                       f"Hedges g = {_cohen_d(a, b):.3f}"])
        summ = f"{name}: t({df:.3g}) = {r.statistic:.3f}, {p_eq(p)}"
    return t, summ, [(na, nb, float(p))]


def _two_paired(a, b, names, method, alpha):
    from scipy import stats
    t = Table("Test", ["Comparison", "Test", "Statistic", "df", "p", "Significance", "n pairs", "Mean difference"])
    n = len(a)
    if method.startswith("Wilcoxon"):
        r = stats.wilcoxon(a, b)
        t.rows.append([f"{names[0]} vs {names[1]}", "Wilcoxon signed-rank", float(r.statistic), "", float(r.pvalue),
                       stars(r.pvalue, alpha), n, float(np.median(a - b))])
        summ = f"Wilcoxon signed-rank: W = {r.statistic:.4g}, {p_eq(r.pvalue)}"
        p = r.pvalue
    else:
        r = stats.ttest_rel(a, b)
        t.rows.append([f"{names[0]} vs {names[1]}", "Paired t-test", float(r.statistic), n - 1, float(r.pvalue),
                       stars(r.pvalue, alpha), n, float(np.mean(a - b))])
        summ = f"Paired t-test: t({n - 1}) = {r.statistic:.3f}, {p_eq(r.pvalue)}"
        p = r.pvalue
    return t, summ, [(names[0], names[1], float(p))]


# ── k groups (unpaired) ──────────────────────────────────────────────────────

def _welch_anova(arrs):
    from scipy import stats
    k = len(arrs)
    n = np.array([len(a) for a in arrs], float)
    m = np.array([np.mean(a) for a in arrs])
    v = np.array([np.var(a, ddof=1) for a in arrs])
    w = n / v
    mw = np.sum(w * m) / np.sum(w)
    a_ = np.sum(w * (m - mw) ** 2) / (k - 1)
    tmp = np.sum((1 - w / np.sum(w)) ** 2 / (n - 1))
    b_ = 1 + 2 * (k - 2) / (k ** 2 - 1) * tmp
    F = a_ / b_
    df2 = (k ** 2 - 1) / (3 * tmp)
    return float(F), float(k - 1), float(df2), float(stats.f.sf(F, k - 1, df2))


def _anova_k(groups, method, alpha):
    from scipy import stats
    names, arrs = list(groups), list(groups.values())
    t = Table("Test", ["Test", "Statistic", "df", "p", "Significance", "Effect size"])
    N = sum(len(a) for a in arrs)
    k = len(arrs)
    if method.startswith("Kruskal"):
        r = stats.kruskal(*arrs)
        eps = (r.statistic - k + 1) / (N - k) if N > k else np.nan
        t.rows.append(["Kruskal-Wallis H", float(r.statistic), k - 1, float(r.pvalue), stars(r.pvalue, alpha),
                       f"ε² = {eps:.3f}"])
        return t, f"Kruskal-Wallis: H({k - 1}) = {r.statistic:.3f}, {p_eq(r.pvalue)}", float(r.pvalue)
    if method.startswith("Welch"):
        F, d1, d2, p = _welch_anova(arrs)
        t.rows.append(["Welch ANOVA F", F, f"{d1:.0f}, {d2:.3g}", p, stars(p, alpha), ""])
        return t, f"Welch ANOVA: F({d1:.0f}, {d2:.3g}) = {F:.3f}, {p_eq(p)}", p
    r = stats.f_oneway(*arrs)
    grand = np.mean(np.concatenate(arrs))
    ssb = sum(len(a) * (np.mean(a) - grand) ** 2 for a in arrs)
    sst = sum(np.sum((a - grand) ** 2) for a in arrs)
    t.rows.append(["One-way ANOVA F", float(r.statistic), f"{k - 1}, {N - k}", float(r.pvalue),
                   stars(r.pvalue, alpha), f"η² = {ssb / sst:.3f}" if sst > 0 else ""])
    return t, f"One-way ANOVA: F({k - 1}, {N - k}) = {r.statistic:.3f}, {p_eq(r.pvalue)}", float(r.pvalue)


def _pairs_all(names):
    return [(i, j) for i in range(len(names)) for j in range(i + 1, len(names))]


def posthoc_unpaired(groups, how, alpha):
    """Pairwise comparisons after a k-group test. Returns (table, [(a, b, p)])."""
    from scipy import stats
    names, arrs = list(groups), list(groups.values())
    k = len(arrs)
    t = Table(f"Post hoc: {how}", ["Comparison", "Mean diff.", "Statistic", "p (adjusted)", "Significance"])
    out = []
    if how == "Tukey HSD":
        r = stats.tukey_hsd(*arrs)
        for i, j in _pairs_all(names):
            p = float(r.pvalue[i, j])
            t.rows.append([f"{names[i]} vs {names[j]}", float(np.mean(arrs[i]) - np.mean(arrs[j])),
                           float(r.statistic[i, j]), p, stars(p, alpha)])
            out.append((names[i], names[j], p))
    elif how == "Games-Howell":
        for i, j in _pairs_all(names):
            a, b = arrs[i], arrs[j]
            va, vb = np.var(a, ddof=1) / len(a), np.var(b, ddof=1) / len(b)
            tt = (np.mean(a) - np.mean(b)) / np.sqrt(va + vb)
            df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
            p = float(stats.studentized_range.sf(abs(tt) * np.sqrt(2), k, df))
            t.rows.append([f"{names[i]} vs {names[j]}", float(np.mean(a) - np.mean(b)), float(tt), p, stars(p, alpha)])
            out.append((names[i], names[j], p))
    elif how.startswith("Dunn ("):
        allv = np.concatenate(arrs)
        ranks = stats.rankdata(allv)
        N = len(allv)
        _, counts = np.unique(allv, return_counts=True)
        tie = np.sum(counts ** 3 - counts) / (12 * (N - 1))
        idx = np.cumsum([0] + [len(a) for a in arrs])
        mr = [np.mean(ranks[idx[g]:idx[g + 1]]) for g in range(k)]
        raw, comps = [], []
        for i, j in _pairs_all(names):
            se = np.sqrt((N * (N + 1) / 12 - tie) * (1 / len(arrs[i]) + 1 / len(arrs[j])))
            z = (mr[i] - mr[j]) / se
            raw.append(2 * stats.norm.sf(abs(z)))
            comps.append((i, j, z))
        adj = adjust(raw, "Holm" if "Holm" in how else "Bonferroni")
        for (i, j, z), p in zip(comps, adj):
            t.rows.append([f"{names[i]} vs {names[j]}", float(np.median(arrs[i]) - np.median(arrs[j])), float(z),
                           float(p), stars(p, alpha)])
            out.append((names[i], names[j], float(p)))
        t.columns[1] = "Median diff."
        t.columns[2] = "z"
    elif how.startswith("Dunnett"):
        r = stats.dunnett(*arrs[1:], control=arrs[0])
        for j in range(1, k):
            p = float(r.pvalue[j - 1])
            t.rows.append([f"{names[j]} vs {names[0]}", float(np.mean(arrs[j]) - np.mean(arrs[0])),
                           float(r.statistic[j - 1]), p, stars(p, alpha)])
            out.append((names[0], names[j], p))
    else:                                   # t-tests / Mann-Whitney with Holm / Bonferroni
        mw = how.startswith("Mann")
        meth = "Holm" if "Holm" in how else "Bonferroni"
        raw, comps = [], []
        for i, j in _pairs_all(names):
            a, b = arrs[i], arrs[j]
            r = stats.mannwhitneyu(a, b, alternative="two-sided") if mw else stats.ttest_ind(a, b)
            raw.append(float(r.pvalue))
            comps.append((i, j, float(r.statistic)))
        for (i, j, s), p in zip(comps, adjust(raw, meth)):
            t.rows.append([f"{names[i]} vs {names[j]}", float(np.mean(arrs[i]) - np.mean(arrs[j])), s, float(p),
                           stars(p, alpha)])
            out.append((names[i], names[j], float(p)))
    return t, out


# ── repeated measures ────────────────────────────────────────────────────────

def _rm_anova(M):
    """One-way repeated-measures ANOVA on a complete subjects × conditions matrix,
    with the Greenhouse-Geisser correction."""
    from scipy import stats
    n, k = M.shape
    grand = M.mean()
    ss_cond = n * np.sum((M.mean(0) - grand) ** 2)
    ss_subj = k * np.sum((M.mean(1) - grand) ** 2)
    ss_tot = np.sum((M - grand) ** 2)
    ss_err = ss_tot - ss_cond - ss_subj
    df1, df2 = k - 1, (k - 1) * (n - 1)
    F = (ss_cond / df1) / (ss_err / df2) if ss_err > 0 else np.inf
    p = float(stats.f.sf(F, df1, df2))
    S = np.cov(M, rowvar=False)
    if k > 2:
        C = np.eye(k) - 1.0 / k
        Sc = C @ S @ C
        eps = float(np.trace(Sc) ** 2 / ((k - 1) * np.sum(Sc * Sc))) if np.sum(Sc * Sc) > 0 else 1.0
        eps = min(1.0, max(1.0 / (k - 1), eps))
    else:
        eps = 1.0
    p_gg = float(stats.f.sf(F, df1 * eps, df2 * eps))
    pes = ss_cond / (ss_cond + ss_err) if (ss_cond + ss_err) > 0 else np.nan
    return float(F), df1, df2, p, eps, p_gg, pes


def _paired_matrix(groups_or_cols: dict):
    """Complete rows (subjects) × conditions matrix; rows with a missing value are dropped."""
    names = list(groups_or_cols)
    n = min(len(v) for v in groups_or_cols.values())
    M = np.column_stack([np.asarray(groups_or_cols[k][:n], float) for k in names]) if n else np.empty((0, len(names)))
    M = M[np.all(np.isfinite(M), axis=1)]
    return names, M


def _repeated(names, M, method, alpha, posthoc):
    from scipy import stats
    n, k = M.shape
    res = Result(method=method)
    if n < 2:
        res.error = "Repeated measures need at least 2 complete rows (subjects)."
        return res
    if k == 2 and not method.startswith(("Repeated", "Friedman")):
        t, summ, pairs = _two_paired(M[:, 0], M[:, 1], names, method, alpha)
        res.tables.append(t)
        res.summary, res.pairs = summ, pairs
        return res
    t = Table("Test", ["Test", "Statistic", "df", "p", "Significance", "Effect size"])
    if method.startswith("Friedman") or method.startswith("Wilcoxon"):
        if k < 3:
            return _repeated(names, M, "Wilcoxon signed-rank", alpha, posthoc)
        r = stats.friedmanchisquare(*[M[:, j] for j in range(k)])
        W = r.statistic / (n * (k - 1))
        t.rows.append(["Friedman χ²", float(r.statistic), k - 1, float(r.pvalue), stars(r.pvalue, alpha),
                       f"Kendall W = {W:.3f}"])
        res.summary = f"Friedman: χ²({k - 1}) = {r.statistic:.3f}, {p_eq(r.pvalue)}, n = {n}"
        pair_test, pname = (lambda a, b: stats.wilcoxon(a, b).pvalue), "Wilcoxon (Holm)"
    else:
        F, d1, d2, p, eps, pgg, pes = _rm_anova(M)
        t.rows.append(["Repeated-measures ANOVA F", F, f"{d1}, {d2}", p, stars(p, alpha), f"partial η² = {pes:.3f}"])
        if k > 2:
            t.rows.append([f"Greenhouse-Geisser (ε = {eps:.3f})", F, f"{d1 * eps:.3g}, {d2 * eps:.3g}", pgg,
                           stars(pgg, alpha), ""])
        res.summary = (f"Repeated-measures ANOVA: F({d1}, {d2}) = {F:.3f}, {p_eq(p)}"
                       + (f" (GG {p_eq(pgg)})" if k > 2 else "") + f", n = {n}")
        pair_test, pname = (lambda a, b: stats.ttest_rel(a, b).pvalue), "paired t-tests (Holm)"
    res.tables.append(t)
    if posthoc != "None" and k > 2:
        meth = "Bonferroni" if "Bonferroni" in posthoc else "Holm"
        raw, comps = [], []
        for i, j in _pairs_all(names):
            try:
                raw.append(float(pair_test(M[:, i], M[:, j])))
            except ValueError:
                raw.append(np.nan)
            comps.append((i, j))
        pt = Table(f"Post hoc: {pname.replace('Holm', meth)}", ["Comparison", "Mean diff.", "p (adjusted)", "Significance"])
        for (i, j), pa in zip(comps, adjust(raw, meth)):
            pt.rows.append([f"{names[i]} vs {names[j]}", float(np.mean(M[:, i] - M[:, j])), float(pa), stars(pa, alpha)])
            res.pairs.append((names[i], names[j], float(pa)))
        res.tables.append(pt)
    return res


# ── two-way ANOVA (type II) and Scheirer-Ray-Hare ────────────────────────────

def _design(codes, n_levels):
    """Sum-to-zero coded columns of a factor."""
    X = np.zeros((len(codes), n_levels - 1))
    for lv in range(n_levels - 1):
        X[:, lv] = (codes == lv).astype(float)
    X[codes == n_levels - 1, :] = -1.0
    return X


def _rss(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    return float(r @ r), np.linalg.matrix_rank(X)


def two_way(a, b, y):
    """Type II sums of squares for A, B and A×B. Returns rows (source, SS, df, MS, F, p) and residual."""
    from scipy import stats
    la, ca = np.unique(a, return_inverse=True)
    lb, cb = np.unique(b, return_inverse=True)
    one = np.ones((len(y), 1))
    A, B = _design(ca, len(la)), _design(cb, len(lb))
    AB = np.column_stack([A[:, i] * B[:, j] for i in range(A.shape[1]) for j in range(B.shape[1])]) \
        if A.shape[1] and B.shape[1] else np.empty((len(y), 0))
    rss_a, r_a = _rss(np.hstack([one, A]), y)
    rss_b, r_b = _rss(np.hstack([one, B]), y)
    rss_ab, r_ab = _rss(np.hstack([one, A, B]), y)
    rss_full, r_full = _rss(np.hstack([one, A, B, AB]), y)
    df_res = len(y) - r_full
    ms_res = rss_full / df_res if df_res > 0 else np.nan
    rows = []
    for name, ss, df in (("A", rss_b - rss_ab, r_ab - r_b), ("B", rss_a - rss_ab, r_ab - r_a),
                         ("A×B", rss_ab - rss_full, r_full - r_ab)):
        ms = ss / df if df > 0 else np.nan
        F = ms / ms_res if df > 0 and ms_res > 0 else np.nan
        p = float(stats.f.sf(F, df, df_res)) if np.isfinite(F) else np.nan
        rows.append([name, float(ss), int(df), float(ms), float(F), p])
    return rows, float(rss_full), int(df_res)


def _two_factor(df, xcol, hcol, vcol, method, alpha, posthoc):
    from scipy import stats
    res = Result(method=method)
    v = _num(df[vcol]).to_numpy(float)
    x = _labels(df[xcol]).to_numpy()
    h = _labels(df[hcol]).to_numpy()
    ok = np.isfinite(v)
    v, x, h = v[ok], x[ok], h[ok]
    nx, nh = len(set(x)), len(set(h))
    if nx < 2 and nh < 2:
        res.error = "Two factors need at least 2 levels in one of them."
        return res
    groups = {}
    for xi in dict.fromkeys(x):
        for hi in dict.fromkeys(h):
            a = v[(x == xi) & (h == hi)]
            if len(a):
                groups[f"{xi} · {hi}"] = a
    res.tables.append(describe(groups))
    nt, normal = _normality(groups, alpha)
    if method == AUTO:
        method = "Two-way ANOVA" if normal else "Scheirer-Ray-Hare (nonparametric two-way)"
        res.notes.append(f"Auto: values {'look normal' if normal else 'are not normal in every cell'} "
                         f"→ {method}.")
    res.method = method
    if method.startswith(("One-way", "Kruskal")):
        g = _groups(df, xcol, vcol)
        t, summ, p = _anova_k(g, method, alpha)
        res.tables.insert(0, t)
        res.summary = summ + f" (factor {xcol})"
        return res
    nonpar = method.startswith("Scheirer")
    y = stats.rankdata(v) if nonpar else v
    rows, rss, df_res = two_way(x, h, y)
    names = {"A": str(xcol), "B": str(hcol), "A×B": f"{xcol} × {hcol}"}
    if nonpar:
        ms_tot = np.var(y, ddof=1)
        t = Table("Scheirer-Ray-Hare test", ["Source", "SS (ranks)", "df", "H", "p", "Significance"])
        for src, ss, d, ms, F, p in rows:
            H = ss / ms_tot
            pp = float(stats.chi2.sf(H, d)) if d > 0 else np.nan
            t.rows.append([names[src], ss, d, float(H), pp, stars(pp, alpha)])
        res.summary = "Scheirer-Ray-Hare: " + "; ".join(f"{r[0]} {p_eq(r[4])}" for r in t.rows)
    else:
        t = Table("Two-way ANOVA (type II)", ["Source", "SS", "df", "MS", "F", "p", "Significance", "partial η²"])
        for src, ss, d, ms, F, p in rows:
            t.rows.append([names[src], ss, d, ms, F, p, stars(p, alpha), ss / (ss + rss) if ss + rss > 0 else np.nan])
        t.rows.append(["Residual", rss, df_res, rss / df_res if df_res else np.nan, np.nan, np.nan, "", np.nan])
        res.summary = "Two-way ANOVA: " + "; ".join(f"{r[0]} F({r[2]}, {df_res}) = {r[4]:.3g}, {p_eq(r[5])}"
                                                    for r in t.rows[:3])
    res.tables.insert(0, t)
    res.tables.append(nt)
    # simple effects: the second factor compared within each level of the first
    if posthoc != "None" and nh >= 2:
        meth = "Bonferroni" if "Bonferroni" in posthoc else "Holm"
        raw, comps = [], []
        for xi in dict.fromkeys(x):
            hs = [hi for hi in dict.fromkeys(h) if np.sum((x == xi) & (h == hi)) >= 2]
            for i in range(len(hs)):
                for j in range(i + 1, len(hs)):
                    a, b = v[(x == xi) & (h == hs[i])], v[(x == xi) & (h == hs[j])]
                    r = stats.mannwhitneyu(a, b, alternative="two-sided") if nonpar else stats.ttest_ind(a, b)
                    raw.append(float(r.pvalue))
                    comps.append((xi, hs[i], hs[j], float(np.mean(a) - np.mean(b))))
        if comps:
            pt = Table(f"Simple effects: {hcol} within each {xcol} ({'Mann-Whitney' if nonpar else 't-tests'}, {meth})",
                       ["Within", "Comparison", "Mean diff.", "p (adjusted)", "Significance"])
            for (xi, a, b, d), p in zip(comps, adjust(raw, meth)):
                pt.rows.append([xi, f"{a} vs {b}", d, float(p), stars(p, alpha)])
            res.tables.insert(1, pt)
    return res


# ── one factor (unpaired) with auto choice ───────────────────────────────────

def _one_factor(groups, method, alpha, posthoc):
    res = Result(method=method)
    groups = {k: v for k, v in groups.items() if len(v)}
    usable = {k: v for k, v in groups.items() if len(v) >= 2}
    res.tables.append(describe(groups))
    if method == "Descriptive statistics only":
        res.summary = f"{len(groups)} group(s), n = {sum(len(v) for v in groups.values())}"
        return res
    if len(usable) < 2:
        res.error = ("A test needs at least 2 groups with 2 or more values each "
                     f"(found {len(usable)}). With one value per category there is nothing to compare.")
        res.tables = res.tables[:1]
        return res
    if len(usable) < len(groups):
        res.notes.append("Groups with fewer than 2 values were left out of the test: "
                         + ", ".join(k for k in groups if k not in usable))
    nt, normal = _normality(usable, alpha)
    vt, equal = _variances(usable, alpha)
    k = len(usable)
    if method == AUTO:
        if normal:
            method = ("Unpaired t-test (Student)" if equal else "Welch t-test") if k == 2 else \
                ("One-way ANOVA" if equal else "Welch ANOVA")
        else:
            method = "Mann-Whitney U" if k == 2 else "Kruskal-Wallis"
        res.notes.append(f"Auto: {'normal' if normal else 'not normal'} (Shapiro-Wilk), "
                         f"{'equal' if equal else 'unequal'} variances (Brown-Forsythe) → {method}.")
    res.method = method
    two_names = ("Unpaired", "Welch t", "Mann")
    if k == 2 and (method.startswith(two_names) or method.startswith(("One-way", "Welch ANOVA", "Kruskal"))):
        if method.startswith("One-way"):
            method = "Unpaired t-test (Student)"
        elif method.startswith("Welch ANOVA"):
            method = "Welch t-test"
        elif method.startswith("Kruskal"):
            method = "Mann-Whitney U"
        t, summ, pairs = _two(usable, method, alpha)
        res.tables.insert(0, t)
        res.summary, res.pairs = summ, pairs
        res.method = method
    elif k > 2 and method.startswith(two_names):
        res.notes.append(f"{method} compares 2 groups; with {k} groups every pair is tested "
                         "(Holm-adjusted). An ANOVA / Kruskal-Wallis is the usual choice.")
        how = "Mann-Whitney (Holm)" if method.startswith("Mann") else "t-tests (Holm)"
        pt, pairs = posthoc_unpaired(usable, how, alpha)
        res.tables.insert(0, pt)
        res.pairs = pairs
        res.summary = f"{how}: " + ", ".join(f"{a} vs {b} {p_eq(p)}" for a, b, p in pairs[:4]) + \
                      (" …" if len(pairs) > 4 else "")
    else:
        t, summ, p = _anova_k(usable, method, alpha)
        res.tables.insert(0, t)
        res.summary = summ
        how = posthoc
        if how == "Auto":
            how = "Tukey HSD" if method.startswith("One-way") else "Games-Howell" if method.startswith("Welch") \
                else "Dunn (Holm)"
        if how != "None":
            try:
                pt, pairs = posthoc_unpaired(usable, how, alpha)
                res.tables.insert(1, pt)
                res.pairs = pairs
            except Exception as e:
                res.notes.append(f"Post hoc {how} failed: {e}")
    res.tables += [nt, vt]
    return res


# ── XY ───────────────────────────────────────────────────────────────────────

def _corr(x, y, how):
    from scipy import stats
    if how == "Spearman":
        r = stats.spearmanr(x, y)
        return float(r.statistic), float(r.pvalue)
    if how == "Kendall":
        r = stats.kendalltau(x, y)
        return float(r.statistic), float(r.pvalue)
    r = stats.pearsonr(x, y)
    return float(r.statistic), float(r.pvalue)


def _xy(x, y, method, alpha, label=""):
    from scipy import stats
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    out = {"n": n}
    if n < 3:
        return None
    if method == AUTO:
        nx = n <= 5000 and stats.shapiro(x).pvalue > alpha if np.ptp(x) > 0 else False
        ny = n <= 5000 and stats.shapiro(y).pvalue > alpha if np.ptp(y) > 0 else False
        method = "Pearson" if (nx and ny) else "Spearman"
        out["auto"] = f"Auto: {'both normal' if method == 'Pearson' else 'not both normal'} → {method}."
    out["method"] = method
    lr = stats.linregress(x, y)
    out["reg"] = lr
    if method in ("Pearson", "Spearman", "Kendall"):
        r, p = _corr(x, y, method)
        out["r"], out["p"] = r, p
        if method == "Pearson" and n > 3 and abs(r) < 1:
            z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
            out["ci"] = (float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se)))
    else:
        out["r"], out["p"] = float(lr.rvalue), float(lr.pvalue)
    return out


def _xy_result(series: dict, method, alpha) -> Result:
    res = Result(method=method)
    ct = Table("Correlation", ["Series", "n", "Method", "r / ρ / τ", "95% CI", "p", "Significance"])
    rt = Table("Linear regression (y = slope · x + intercept)", ["Series", "Slope", "SE slope", "Intercept",
                                                                "SE intercept", "R²", "p (slope ≠ 0)"])
    first = None
    for name, (x, y) in series.items():
        o = _xy(np.asarray(x, float), np.asarray(y, float), method, alpha)
        if o is None:
            res.notes.append(f"{name}: fewer than 3 points.")
            continue
        lr = o["reg"]
        if o["method"] != "Linear regression":
            ci = o.get("ci")
            ct.rows.append([name, o["n"], o["method"], o["r"], f"{ci[0]:.3f} – {ci[1]:.3f}" if ci else "—",
                            o["p"], stars(o["p"], alpha)])
        rt.rows.append([name, float(lr.slope), float(lr.stderr), float(lr.intercept),
                        float(getattr(lr, "intercept_stderr", np.nan)), float(lr.rvalue ** 2), float(lr.pvalue)])
        if "auto" in o and o["auto"] not in res.notes:
            res.notes.append(o["auto"])
        if first is None:
            first = o
    if ct.rows:
        res.tables.append(ct)
    res.tables.append(rt)
    if first is not None:
        sym = {"Pearson": "r", "Spearman": "ρ", "Kendall": "τ"}.get(first["method"])
        if sym:
            res.summary = f"{first['method']} {sym} = {first['r']:.3f}, {p_eq(first['p'])}, n = {first['n']}"
        else:
            lr = first["reg"]
            res.summary = (f"y = {lr.slope:.4g}·x + {lr.intercept:.4g}, R² = {lr.rvalue ** 2:.3f}, "
                           f"{p_eq(lr.pvalue)}")
        if len(series) > 1:
            res.summary += f"  ({next(iter(series))}; all series in the table)"
    return res


# ── one distribution ─────────────────────────────────────────────────────────

def _single(a, method, alpha, mu):
    from scipy import stats
    res = Result(method=method)
    a = a[np.isfinite(a)]
    res.tables.append(describe({"values": a}))
    if len(a) < 3:
        res.error = "At least 3 values are needed."
        return res
    nt = Table("Normality tests", ["Test", "Statistic", "p", "Normal?"])
    if len(a) <= 5000 and np.ptp(a) > 0:
        w, p = stats.shapiro(a)
        nt.rows.append(["Shapiro-Wilk", float(w), float(p), "yes" if p > alpha else "no"])
    if len(a) >= 8:
        k2, p = stats.normaltest(a)
        nt.rows.append(["D'Agostino-Pearson K²", float(k2), float(p), "yes" if p > alpha else "no"])
    sd = np.std(a, ddof=1)
    if sd > 0:
        ks = stats.kstest((a - np.mean(a)) / sd, "norm")
        nt.rows.append(["Kolmogorov-Smirnov (estimated mean / SD)", float(ks.statistic), float(ks.pvalue),
                        "yes" if ks.pvalue > alpha else "no"])
        ad = stats.anderson(a, "norm")
        crit = dict(zip(ad.significance_level, ad.critical_values)).get(5.0, np.nan)
        nt.rows.append(["Anderson-Darling (5 % critical value " + f"{crit:.3f})", float(ad.statistic), np.nan,
                        "yes" if ad.statistic < crit else "no"])
    normal = all(r[3] == "yes" for r in nt.rows[:1]) if nt.rows else False
    if method in (AUTO, "Normality tests"):
        res.tables.insert(0, nt)
        res.summary = ("Shapiro-Wilk: W = %.3f, %s" % (nt.rows[0][1], p_eq(nt.rows[0][2]))) if nt.rows else ""
        if method == AUTO:
            res.notes.append("Auto: normality tests. Choose a one-sample test to compare with a hypothetical value.")
        return res
    t = Table(f"One-sample test (hypothetical value {mu:g})", ["Test", "Statistic", "df", "p", "Significance"])
    if method.startswith("One-sample t"):
        r = stats.ttest_1samp(a, mu)
        t.rows.append(["One-sample t-test", float(r.statistic), len(a) - 1, float(r.pvalue), stars(r.pvalue, alpha)])
        res.summary = f"One-sample t-test vs {mu:g}: t({len(a) - 1}) = {r.statistic:.3f}, {p_eq(r.pvalue)}"
    elif method.startswith("Wilcoxon"):
        r = stats.wilcoxon(a - mu)
        t.rows.append(["Wilcoxon signed-rank", float(r.statistic), "", float(r.pvalue), stars(r.pvalue, alpha)])
        res.summary = f"Wilcoxon signed-rank vs {mu:g}: W = {r.statistic:.4g}, {p_eq(r.pvalue)}"
    else:
        res.summary = f"n = {len(a)}, mean = {np.mean(a):.4g}, SD = {sd:.4g}"
        return res
    res.tables.insert(0, t)
    res.tables.append(nt)
    if not normal and method.startswith("One-sample t"):
        res.notes.append("The values do not look normal; the Wilcoxon signed-rank test may suit better.")
    return res


# ── counts / contingency ─────────────────────────────────────────────────────

def _counts(labels, values, method, alpha):
    from scipy import stats
    res = Result(method=method)
    v = np.asarray(values, float)
    ok = np.isfinite(v) & (v >= 0)
    labels = [l for l, o in zip(labels, ok) if o]
    v = v[ok]
    t0 = Table("Counts", ["Category", "Count", "Percent"])
    tot = v.sum()
    for l, c in zip(labels, v):
        t0.rows.append([l, float(c), 100 * c / tot if tot else np.nan])
    res.tables.append(t0)
    if method == "Descriptive statistics only" or len(v) < 2 or tot <= 0:
        if len(v) < 2:
            res.error = "At least 2 categories are needed."
        return res
    if not np.allclose(v, np.round(v)):
        res.notes.append("The values are not whole numbers; these tests assume counts.")
    if method == AUTO:
        method = "Binomial test (2 categories)" if len(v) == 2 else "Chi-square goodness of fit"
    res.method = method
    t = Table("Test (all categories equally likely)", ["Test", "Statistic", "df", "p", "Significance"])
    if method.startswith("Binomial") and len(v) == 2:
        r = stats.binomtest(int(round(v[0])), int(round(v.sum())), 0.5)
        t.rows.append(["Exact binomial", float(r.statistic), "", float(r.pvalue), stars(r.pvalue, alpha)])
        res.summary = f"Binomial test: {labels[0]} {v[0]:g} of {v.sum():g}, {p_eq(r.pvalue)}"
    else:
        r = stats.chisquare(v)
        t.rows.append(["Chi-square goodness of fit", float(r.statistic), len(v) - 1, float(r.pvalue),
                       stars(r.pvalue, alpha)])
        res.summary = f"Chi-square goodness of fit: χ²({len(v) - 1}) = {r.statistic:.3f}, {p_eq(r.pvalue)}"
        if np.any(v.sum() / len(v) < 5):
            res.notes.append("Expected counts below 5: the chi-square approximation is rough.")
    res.tables.insert(0, t)
    return res


def _contingency(tab, method, alpha):
    from scipy import stats
    res = Result(method=method)
    tab = tab.loc[tab.sum(1) > 0, tab.sum(0) > 0]
    t0 = Table("Contingency table", [""] + [str(c) for c in tab.columns])
    for idx, row in tab.iterrows():
        t0.rows.append([str(idx)] + [float(x) for x in row])
    res.tables.append(t0)
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        res.error = "The table needs at least 2 rows and 2 columns."
        return res
    obs = tab.to_numpy(float)
    if not np.allclose(obs, np.round(obs)):
        res.notes.append("The values are not whole numbers; these tests assume counts.")
    chi2, p, dof, exp = stats.chi2_contingency(obs)
    small = (exp < 5).mean()
    if method == AUTO:
        method = "Fisher exact test (2×2)" if obs.shape == (2, 2) and small > 0 else "Chi-square test of independence"
    res.method = method
    n = obs.sum()
    V = np.sqrt(chi2 / (n * (min(obs.shape) - 1))) if n > 0 else np.nan
    t = Table("Test of independence", ["Test", "Statistic", "df", "p", "Significance", "Effect size"])
    if method.startswith("Fisher"):
        if obs.shape != (2, 2):
            res.notes.append("Fisher's exact test needs a 2×2 table; chi-square used instead.")
            method = "Chi-square test of independence"
        else:
            r = stats.fisher_exact(np.round(obs).astype(int))
            t.rows.append(["Fisher exact", float(r.statistic), "", float(r.pvalue), stars(r.pvalue, alpha),
                           f"odds ratio = {r.statistic:.3g}"])
            res.summary = f"Fisher exact test: OR = {r.statistic:.3g}, {p_eq(r.pvalue)}"
    if method.startswith("G-test"):
        g, pg, d, _ = stats.chi2_contingency(obs, lambda_="log-likelihood")
        t.rows.append(["G-test", float(g), int(d), float(pg), stars(pg, alpha), f"Cramér's V = {V:.3f}"])
        res.summary = f"G-test: G({d}) = {g:.3f}, {p_eq(pg)}"
    elif method.startswith("Chi"):
        t.rows.append(["Chi-square" + (" (Yates)" if obs.shape == (2, 2) else ""), float(chi2), int(dof), float(p),
                       stars(p, alpha), f"Cramér's V = {V:.3f}"])
        res.summary = f"Chi-square: χ²({dof}) = {chi2:.3f}, {p_eq(p)}, Cramér's V = {V:.3f}"
    if small > 0.2:
        res.notes.append(f"{small:.0%} of expected counts are below 5"
                         + ("; Fisher's exact test suits better." if obs.shape == (2, 2) else "; read the p-value with care."))
    res.tables.insert(0, t)
    return res


# ── survival ─────────────────────────────────────────────────────────────────

def _survival(df, c, alpha):
    from s2q.core.gallery import stats as S
    res = Result(method="Log-rank test")
    t_ = _num(df[c["time"]]).to_numpy(float)
    e_ = _num(df[c["event"]]).to_numpy(float)
    g_ = _labels(df[c["group"]]).to_numpy() if c.get("group") else np.array(["all"] * len(df))
    ok = np.isfinite(t_) & np.isfinite(e_)
    t_, e_, g_ = t_[ok], e_[ok], g_[ok]
    names = list(dict.fromkeys(g_))
    mt = Table("Median survival", ["Group", "n", "Events", "Median"])
    for gname in names:
        k = g_ == gname
        times, surv = _km(t_[k], e_[k])
        below = np.flatnonzero(surv <= 0.5)
        med = float(times[below[0]]) if len(below) else np.nan
        mt.rows.append([gname, int(k.sum()), int(e_[k].sum()), med])
    res.tables.append(mt)
    if len(names) < 2:
        res.summary = "One group: no comparison."
        return res
    p = S._logrank(t_, e_, g_)
    t = Table("Log-rank test", ["Test", "p", "Significance"])
    t.rows.append([f"Log-rank ({len(names)} groups)", float(p), stars(p, alpha)])
    res.tables.insert(0, t)
    res.summary = f"Log-rank test: {p_eq(p)}"
    if len(names) > 2:
        raw, comps = [], []
        for i, j in _pairs_all(names):
            k = (g_ == names[i]) | (g_ == names[j])
            raw.append(float(S._logrank(t_[k], e_[k], g_[k])))
            comps.append((names[i], names[j]))
        pt = Table("Pairwise log-rank (Holm)", ["Comparison", "p (adjusted)", "Significance"])
        for (a, b), pa in zip(comps, adjust(raw, "Holm")):
            pt.rows.append([f"{a} vs {b}", float(pa), stars(pa, alpha)])
        res.tables.insert(1, pt)
    return res


def _km(t, e):
    order = np.argsort(t)
    t, e = t[order], e[order]
    times, surv, s = [0.0], [1.0], 1.0
    for u in np.unique(t[e > 0]):
        at_risk = np.sum(t >= u)
        d = np.sum((t == u) & (e > 0))
        s *= 1 - d / at_risk
        times.append(float(u))
        surv.append(s)
    return np.array(times), np.array(surv)


# ── the entry point ──────────────────────────────────────────────────────────

def run(spec, df, cols: dict, opts: dict) -> Result | None:
    """The analysis chosen in *opts* for the plot's data, or None when switched off / not applicable."""
    import pandas as pd
    method = opts.get("stat_method", AUTO) or AUTO
    if method == NONE:
        return None
    k = kind(spec, cols)
    if k is None:
        return None
    alpha = float(opts.get("stat_alpha", 0.05) or 0.05)
    posthoc = opts.get("stat_posthoc", "Auto") or "Auto"
    if method not in METHODS[k]:
        method = METHODS[k][0]
    c = cols or {}
    try:
        if k == "groups":
            gcol = c.get("group") or c.get("x")
            vcol = c.get("value") or c.get("y")
            groups = _groups(df, gcol, vcol)
            if "rows in order" in method and max((len(v) for v in groups.values()), default=0) < 2:
                r = Result(method=method, tables=[describe(groups)],
                           error="Paired tests need several values (subjects) in each category; this table has one "
                                 "value per category.")
            elif "rows in order" in method:
                names, M = _paired_matrix(groups)
                r = _repeated(names, M, method.replace(" (rows in order)", ""), alpha, posthoc)
                r.notes.append("Paired by row order within each group (1st value of each group = subject 1…).")
                r.tables.append(describe(groups))
            else:
                r = _one_factor(groups, method, alpha, posthoc)
                if r.error and all(len(v) == 1 for v in groups.values()):
                    vals = np.array([v[0] for v in groups.values()])
                    if np.all(vals >= 0) and np.allclose(vals, np.round(vals)):
                        r = _counts(list(groups), vals, AUTO, alpha)
                        r.notes.append("One value per category: tested as counts (are all categories equally likely?).")
                    else:
                        r = Result(method="Descriptive statistics only", tables=[describe(groups)],
                                   summary=f"{len(groups)} categories, one value each: no test possible")
                        r.notes.append("Each category has a single value (e.g. a mean or fold change), so there is "
                                       "nothing to compare. For a test, load a table with one row per replicate "
                                       "(several rows per category); the bars then show their mean.")
        elif k == "single_groups":
            groups = _groups(df, c["group"], c["value"])
            if method == "Normality tests":
                r = Result(method=method)
                r.tables += [_normality(groups, alpha)[0], describe(groups)]
                r.summary = "Shapiro-Wilk per group (see table)"
            else:
                r = _one_factor(groups, method, alpha, posthoc)
        elif k == "paired_long":
            sub, gcol, vcol = c["subject"], c["group"], c["value"]
            d = df[[sub, gcol, vcol]].copy()
            d[vcol] = _num(d[vcol])
            wide = d.pivot_table(index=sub, columns=gcol, values=vcol, aggfunc="mean")
            wide = wide[[g for g in dict.fromkeys(_labels(df[gcol])) if g in wide.columns]] \
                if all(isinstance(x, str) for x in wide.columns) else wide
            if method.startswith(("Unpaired", "Welch", "Mann", "One-way", "Kruskal", "Descriptive")):
                r = _one_factor(_groups(df, gcol, vcol), method, alpha, posthoc)
            else:
                names = [str(x) for x in wide.columns]
                M = wide.to_numpy(float)
                M = M[np.all(np.isfinite(M), axis=1)]
                m = method
                if m == AUTO:
                    diffs = M - M.mean(1, keepdims=True)
                    normal = len(M) >= 3 and _normality({"residuals": diffs.ravel()}, alpha)[1]
                    m = ("Paired t-test" if normal else "Wilcoxon signed-rank") if M.shape[1] == 2 else \
                        ("Repeated-measures ANOVA" if normal else "Friedman")
                r = _repeated(names, M, m, alpha, posthoc)
                if method == AUTO:
                    r.notes.append(f"Auto: paired by {sub} → {m}.")
                r.tables.append(describe({n: M[:, i] for i, n in enumerate(names)}))
        elif k == "two_factors":
            x = c.get("x")
            h = c.get("hue") or c.get("group")
            v = c.get("value")
            if not h:
                r = _one_factor(_groups(df, x, v), AUTO if method == AUTO else
                                ("One-way ANOVA" if method.startswith("Two") else method), alpha, posthoc)
                r.notes.append("No second grouping chosen: one-factor analysis.")
            else:
                r = _two_factor(df, x, h, v, method, alpha, posthoc)
        elif k == "columns":
            key = next(r.key for r in spec.roles if r.multi)
            colnames = c.get(key) or []
            data = {str(n): _num(df[n]).to_numpy(float) for n in colnames}
            if len(data) < 2:
                return Result(error="Choose at least 2 numeric columns to compare.")
            if method.startswith(("One-way", "Welch", "Kruskal", "Unpaired", "Mann", "Descriptive")):
                r = _one_factor({k2: v[np.isfinite(v)] for k2, v in data.items()}, method, alpha, posthoc)
            else:
                names, M = _paired_matrix(data)
                m = method
                if m == AUTO:
                    resid = M - M.mean(1, keepdims=True)
                    normal = len(M) >= 3 and _normality({"residuals": resid.ravel()}, alpha)[1]
                    m = ("Paired t-test" if normal else "Wilcoxon signed-rank") if M.shape[1] == 2 else \
                        ("Repeated-measures ANOVA" if normal else "Friedman")
                r = _repeated(names, M, m, alpha, posthoc)
                r.notes.append("Columns paired by row (each row = one gene / sample / subject)."
                               + (f" Auto → {m}." if method == AUTO else ""))
                r.tables.append(describe({n: M[:, i] for i, n in enumerate(names)}))
        elif k == "corr_matrix":
            colnames = c.get("vars") or []
            r = Result(method=method)
            t = Table(f"{method} correlation (p Holm-adjusted)", ["Pair", "n", "r", "p", "p (Holm)", "Significance"])
            raw, rows = [], []
            for i in range(len(colnames)):
                for j in range(i + 1, len(colnames)):
                    x, y = _num(df[colnames[i]]).to_numpy(float), _num(df[colnames[j]]).to_numpy(float)
                    ok = np.isfinite(x) & np.isfinite(y)
                    if ok.sum() < 3:
                        continue
                    rr, pp = _corr(x[ok], y[ok], method)
                    raw.append(pp)
                    rows.append([f"{colnames[i]} – {colnames[j]}", int(ok.sum()), rr, pp])
            for row, pa in zip(rows, adjust(raw, "Holm")):
                t.rows.append(row + [float(pa), stars(pa, alpha)])
            r.tables.append(t)
            sig = sum(1 for row in t.rows if row[4] < alpha)
            r.summary = f"{method}: {sig} of {len(t.rows)} pairs significant (Holm, α = {alpha:g})"
        elif k == "xy":
            if spec.id == "dual_y_bar_037":
                series = {f"{c['bar']} vs {c['line']}": (_num(df[c["bar"]]).to_numpy(float),
                                                          _num(df[c["line"]]).to_numpy(float))}
            elif c.get("group"):
                g = _labels(df[c["group"]])
                series = {name: (_num(df.loc[g == name, c["x"]]).to_numpy(float),
                                 _num(df.loc[g == name, c["y"]]).to_numpy(float)) for name in dict.fromkeys(g)}
                series = {"all": (_num(df[c["x"]]).to_numpy(float), _num(df[c["y"]]).to_numpy(float)), **series}
            else:
                series = {f"{c['y']} vs {c['x']}": (_num(df[c["x"]]).to_numpy(float), _num(df[c["y"]]).to_numpy(float))}
            r = _xy_result(series, method, alpha)
        elif k == "xy_series":
            x = _num(df[c["x"]]).to_numpy(float)
            ys = c.get("y") or []
            if method.startswith(("Repeated", "Friedman")):
                data = {str(n): _num(df[n]).to_numpy(float) for n in ys}
                names, M = _paired_matrix(data)
                r = _repeated(names, M, method.replace(" (series)", ""), alpha, posthoc)
                r.notes.append(f"Series paired by {c['x']} (each x = one subject).")
            else:
                m = {"Pearson per series": "Pearson", "Spearman per series": "Spearman",
                     "Linear regression per series": "Linear regression"}.get(method, AUTO)
                r = _xy_result({str(n): (x, _num(df[n]).to_numpy(float)) for n in ys}, m, alpha)
        elif k == "single":
            r = _single(_num(df[c["value"]]).to_numpy(float), method, alpha, float(opts.get("stat_mu", 0) or 0))
        elif k == "counts":
            if spec.id == "element_statistics_t001":
                vc = _labels(df[c["x"]]).value_counts(sort=False)
                labels, values = list(vc.index), vc.to_numpy(float)
            else:
                lk = next(r.key for r in spec.roles if r.kind == "cat")
                vk = next(r.key for r in spec.roles if r.kind == "num")
                d = pd.DataFrame({"l": _labels(df[c[lk]]), "v": _num(df[c[vk]])}).groupby("l", sort=False)["v"].sum()
                labels, values = list(d.index), d.to_numpy(float)
            r = _counts(labels, values, method, alpha)
        elif k == "contingency":
            tab = _table_for(spec, df, c)
            r = _contingency(tab, method, alpha)
        elif k == "paired_cols":
            ka, kb = [r.key for r in spec.roles if r.kind == "num"][:2]
            if not c.get(kb):
                return Result(error="Choose the second column to compare.")
            a, b = _num(df[c[ka]]).to_numpy(float), _num(df[c[kb]]).to_numpy(float)
            ok = np.isfinite(a) & np.isfinite(b)
            a, b = a[ok], b[ok]
            names = [str(c[ka]), str(c[kb])]
            if method in ("Pearson", "Spearman"):
                r = _xy_result({f"{names[1]} vs {names[0]}": (a, b)}, method, alpha)
            else:
                m = method
                if m == AUTO:
                    normal = len(a) >= 3 and _normality({"d": a - b}, alpha)[1]
                    m = "Paired t-test" if normal else "Wilcoxon signed-rank"
                r = Result(method=m)
                t, summ, pairs = _two_paired(a, b, names, m, alpha)
                r.tables.append(t)
                r.summary, r.pairs = summ, pairs
                r.tables.append(describe({names[0]: a, names[1]: b}))
                if method == AUTO:
                    r.notes.append(f"Auto: differences {'normal' if m.startswith('Paired') else 'not normal'} → {m}.")
        elif k == "survival":
            r = _survival(df, c, alpha)
        else:
            return None
    except Exception as e:                           # never break the plot because of the statistics
        return Result(method=method, error=f"The analysis could not be done: {e}")
    if r is not None and not r.method:
        r.method = method
    if r is not None:
        r.notes.append(f"α = {alpha:g}. ns p ≥ α, * p < 0.05, ** p < 0.01, *** p < 0.001, **** p < 0.0001."
                       if alpha == 0.05 else f"α = {alpha:g}.")
    return r


def _table_for(spec, df, c):
    import pandas as pd
    pid = spec.id
    if pid in ("two_layer_pie_003", "two_layer_donut_004"):
        return pd.crosstab(_labels(df[c["main"]]), _labels(df[c["sub"]]), values=_num(df[c["value"]]), aggfunc="sum").fillna(0)
    if pid == "balloon_plot_048":
        return pd.crosstab(_labels(df[c["row"]]), _labels(df[c["col"]]), values=_num(df[c["size"]]), aggfunc="sum").fillna(0)
    if pid == "mosaic_two_three_008":
        return pd.crosstab(_labels(df[c["a"]]), _labels(df[c["b"]]))
    if pid == "alluvial_cerna_017":
        ax = c.get("axes") or []
        if len(ax) < 2:
            raise ValueError("choose at least 2 category columns")
        if c.get("w"):
            return pd.crosstab(_labels(df[ax[0]]), _labels(df[ax[1]]), values=_num(df[c["w"]]), aggfunc="sum").fillna(0)
        return pd.crosstab(_labels(df[ax[0]]), _labels(df[ax[1]]))
    if pid == "circrna_mirna_ring_083":
        if c.get("w"):
            return pd.crosstab(_labels(df[c["a"]]), _labels(df[c["b"]]), values=_num(df[c["w"]]), aggfunc="sum").fillna(0)
        return pd.crosstab(_labels(df[c["a"]]), _labels(df[c["b"]]))
    # rows × several numeric columns (stacked bars, pie matrix, multi pie)
    rk = "x" if "x" in c else ("row" if "row" in c else "label")
    mk = next(r.key for r in spec.roles if r.multi)
    parts = c.get(mk) or []
    t = pd.DataFrame({str(p): _num(df[p]).to_numpy(float) for p in parts}, index=_labels(df[c[rk]]))
    return t.groupby(level=0, sort=False).sum()


# ── on the plot ──────────────────────────────────────────────────────────────

def annotate(fig, res: Result, show: str, alpha: float = 0.05):
    """Write the result on the figure: the summary line, and brackets with stars / p-values for the
    significant pairs when the groups can be found on the plot's axis."""
    if res is None or show == "None" or res.error:
        return
    from s2q.core.gallery.edit import main_axes
    ax = main_axes(fig)
    fs = 8.5
    if ax is None:
        fig.text(0.01, 0.005, res.summary, fontsize=fs, color="#222222", ha="left", va="bottom")
        return
    if "pairs" in show and res.pairs:
        _brackets(ax, res, "p-values" in show, alpha, fs)
    ax.text(0.01, 0.99, res.summary, transform=ax.transAxes, fontsize=fs, ha="left", va="top", color="#222222",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.85), zorder=10)


def _brackets(ax, res, as_p, alpha, fs):
    sig = [(a, b, p) for a, b, p in res.pairs if np.isfinite(p) and p < alpha]
    if not sig:
        return
    # which axis holds the group names?
    for which in ("x", "y"):
        labels = [t.get_text() for t in (ax.get_xticklabels() if which == "x" else ax.get_yticklabels())]
        locs = list(ax.get_xticks() if which == "x" else ax.get_yticks())
        if not any(labels):
            from s2q.core.gallery.edit import _ticks
            locs, labels = _ticks(ax, which)
        pos = {str(l): float(v) for l, v in zip(labels, locs)}
        if all(str(a) in pos and str(b) in pos for a, b, _ in sig):
            break
    else:
        return
    lo, hi = (ax.get_ylim() if which == "x" else ax.get_xlim())
    span = hi - lo
    step = 0.075 * span
    level = hi + 0.02 * span
    sig.sort(key=lambda t: abs(pos[str(t[0])] - pos[str(t[1])]))
    for a, b, p in sig:
        p1, p2 = sorted((pos[str(a)], pos[str(b)]))
        txt = f"{p_eq(p)}" if as_p else stars(p, alpha)
        tick = 0.015 * span
        if which == "x":
            ax.plot([p1, p1, p2, p2], [level - tick, level, level, level - tick], color="#333333", lw=0.9,
                    clip_on=False, zorder=9)
            ax.text((p1 + p2) / 2, level, txt, ha="center", va="bottom", fontsize=fs, zorder=9)
        else:
            ax.plot([level - tick, level, level, level - tick], [p1, p1, p2, p2], color="#333333", lw=0.9,
                    clip_on=False, zorder=9)
            ax.text(level, (p1 + p2) / 2, txt, ha="left", va="center", fontsize=fs, zorder=9, rotation=0)
        level += step
    if which == "x":
        ax.set_ylim(lo, level + 0.08 * span)
    else:
        ax.set_xlim(lo, level + 0.12 * span)
