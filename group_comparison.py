"""
Group Comparison (Jupyter-friendly)
=====================================
Compares two already-split DataFrames (e.g. churned vs non-churned
customers) column by column: value counts, percentages, and a side-by-side
table, rendered as styled HTML directly in the notebook output (no files
created, no Rich/terminal rendering issues inside Jupyter).

Usage inside a notebook cell:

    churn = data[data['Churn'] == 'Yes']
    nchurn = data[data['Churn'] == 'No']

    from group_comparison import GroupComparison
    gc = GroupComparison(churn, nchurn, name_a="Churned", name_b="Not Churned")

    gc.compare("gender")                      # one categorical column
    gc.compare("tenure")                      # one numeric column -> summary stats instead
    gc.compare_many(["gender", "Contract", "InternetService"])   # several at once
    gc.numeric_summary(["tenure", "MonthlyCharges", "TotalCharges"])  # numeric columns together
    gc.overview()                              # quick counts + % of total for both groups

Paste the whole file's content into a cell, or save it next to your
notebook and `from group_comparison import GroupComparison`.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import pandas as pd
from IPython.display import display, HTML


# Blue-purple theme consistent with the rest of the toolkit
COLOR_HEADER = "#5E7AC2"
COLOR_A = "#8A2BE2"     # first group (e.g. Churned)
COLOR_B = "#7B68EE"     # second group (e.g. Not churned)
COLOR_NEUTRAL = "#81818A"


class GroupComparison:
    """
    Compares two DataFrames representing two groups of the same dataset
    (e.g. churned vs. not-churned customers) across one or more columns,
    showing value counts, percentages, and numeric summary stats side by
    side. Designed to be run directly inside a Jupyter notebook cell.
    """

    def __init__(self, df_a: pd.DataFrame, df_b: pd.DataFrame,
                 name_a: str = "Group A", name_b: str = "Group B"):
        """
        Constructor for the class.

        Args:
            df_a: First group's DataFrame (e.g. churned customers)
            df_b: Second group's DataFrame (e.g. non-churned customers)
            name_a: Display name for the first group
            name_b: Display name for the second group
        """
        self.df_a = df_a
        self.df_b = df_b
        self.name_a = name_a
        self.name_b = name_b

    # ------------------------------------------------------------------ #
    # Overview
    # ------------------------------------------------------------------ #
    def overview(self):
        """Show row counts and percentage of the combined total for each group."""
        n_a, n_b = len(self.df_a), len(self.df_b)
        total = n_a + n_b
        pct_a = (n_a / total * 100) if total else 0
        pct_b = (n_b / total * 100) if total else 0

        html = f"""
        <div style="font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;margin:8px 0;">
            <div style="font-weight:600;color:{COLOR_HEADER};font-size:1.05em;margin-bottom:6px;">Group Overview</div>
            <table style="border-collapse:collapse;">
                <tr style="background:{COLOR_HEADER};color:white;">
                    <th style="padding:6px 14px;text-align:left;">Group</th>
                    <th style="padding:6px 14px;text-align:right;">Rows</th>
                    <th style="padding:6px 14px;text-align:right;">% of Total</th>
                </tr>
                <tr>
                    <td style="padding:6px 14px;color:{COLOR_A};font-weight:600;">{self.name_a}</td>
                    <td style="padding:6px 14px;text-align:right;">{n_a:,}</td>
                    <td style="padding:6px 14px;text-align:right;">{pct_a:.1f}%</td>
                </tr>
                <tr>
                    <td style="padding:6px 14px;color:{COLOR_B};font-weight:600;">{self.name_b}</td>
                    <td style="padding:6px 14px;text-align:right;">{n_b:,}</td>
                    <td style="padding:6px 14px;text-align:right;">{pct_b:.1f}%</td>
                </tr>
                <tr style="border-top:1px solid #ccc;">
                    <td style="padding:6px 14px;color:{COLOR_NEUTRAL};">Total</td>
                    <td style="padding:6px 14px;text-align:right;color:{COLOR_NEUTRAL};">{total:,}</td>
                    <td style="padding:6px 14px;text-align:right;color:{COLOR_NEUTRAL};">100%</td>
                </tr>
            </table>
        </div>
        """
        display(HTML(html))

    # ------------------------------------------------------------------ #
    # Single column compare (auto-detects numeric vs categorical)
    # ------------------------------------------------------------------ #
    def compare(self, column: str, top_n: Optional[int] = None):
        """
        Compare one column between the two groups. Automatically shows
        value counts + percentages for categorical columns, or summary
        statistics (mean/median/std/min/max) for numeric columns.

        Args:
            column: Column name (must exist in both DataFrames)
            top_n: For categorical columns with many unique values, only
                   show the top N most frequent categories (by combined count)
        """
        for df, label in [(self.df_a, self.name_a), (self.df_b, self.name_b)]:
            if column not in df.columns:
                raise ValueError(f'Column "{column}" was not found in the "{label}" DataFrame.')

        is_numeric = pd.api.types.is_numeric_dtype(self.df_a[column]) and self.df_a[column].nunique() > 10

        if is_numeric:
            self._compare_numeric(column)
        else:
            self._compare_categorical(column, top_n=top_n)

    def _compare_categorical(self, column: str, top_n: Optional[int] = None):
        counts_a = self.df_a[column].value_counts(dropna=False)
        counts_b = self.df_b[column].value_counts(dropna=False)

        total_a, total_b = len(self.df_a), len(self.df_b)
        pct_a = (counts_a / total_a * 100) if total_a else counts_a * 0
        pct_b = (counts_b / total_b * 100) if total_b else counts_b * 0

        all_categories = counts_a.index.union(counts_b.index)
        combined_order = (counts_a.reindex(all_categories, fill_value=0) +
                           counts_b.reindex(all_categories, fill_value=0)).sort_values(ascending=False)

        categories = combined_order.index
        if top_n is not None:
            categories = categories[:top_n]

        rows_html = []
        for cat in categories:
            c_a = int(counts_a.get(cat, 0))
            c_b = int(counts_b.get(cat, 0))
            p_a = pct_a.get(cat, 0.0)
            p_b = pct_b.get(cat, 0.0)
            cat_display = "NaN / Missing" if pd.isna(cat) else str(cat)
            rows_html.append(f"""
                <tr>
                    <td style="padding:6px 14px;font-weight:500;">{cat_display}</td>
                    <td style="padding:6px 14px;text-align:right;color:{COLOR_A};">{c_a:,} ({p_a:.1f}%)</td>
                    <td style="padding:6px 14px;text-align:right;color:{COLOR_B};">{c_b:,} ({p_b:.1f}%)</td>
                </tr>""")

        n_hidden = len(combined_order) - len(categories)
        footer = f'<div style="color:{COLOR_NEUTRAL};font-size:0.85em;margin-top:4px;">...and {n_hidden} more categor{"y" if n_hidden == 1 else "ies"} not shown (use top_n to adjust).</div>' if n_hidden > 0 else ""

        html = f"""
        <div style="font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;margin:14px 0;">
            <div style="font-weight:600;color:{COLOR_HEADER};font-size:1.05em;margin-bottom:6px;">"{column}" — value counts by group</div>
            <table style="border-collapse:collapse;min-width:420px;">
                <tr style="background:{COLOR_HEADER};color:white;">
                    <th style="padding:6px 14px;text-align:left;">{column}</th>
                    <th style="padding:6px 14px;text-align:right;">{self.name_a} (n={len(self.df_a):,})</th>
                    <th style="padding:6px 14px;text-align:right;">{self.name_b} (n={len(self.df_b):,})</th>
                </tr>
                {"".join(rows_html)}
            </table>
            {footer}
        </div>
        """
        display(HTML(html))

    def _compare_numeric(self, column: str):
        s_a = pd.to_numeric(self.df_a[column], errors="coerce").dropna()
        s_b = pd.to_numeric(self.df_b[column], errors="coerce").dropna()

        stats_rows = [
            ("Count", f"{len(s_a):,}", f"{len(s_b):,}"),
            ("Mean", f"{s_a.mean():.2f}", f"{s_b.mean():.2f}"),
            ("Median", f"{s_a.median():.2f}", f"{s_b.median():.2f}"),
            ("Std Dev", f"{s_a.std():.2f}", f"{s_b.std():.2f}"),
            ("Min", f"{s_a.min():.2f}", f"{s_b.min():.2f}"),
            ("Max", f"{s_a.max():.2f}", f"{s_b.max():.2f}"),
        ]

        rows_html = "".join(f"""
            <tr>
                <td style="padding:6px 14px;font-weight:500;">{label}</td>
                <td style="padding:6px 14px;text-align:right;color:{COLOR_A};">{val_a}</td>
                <td style="padding:6px 14px;text-align:right;color:{COLOR_B};">{val_b}</td>
            </tr>""" for label, val_a, val_b in stats_rows)

        diff_pct = None
        if s_b.mean() != 0:
            diff_pct = (s_a.mean() - s_b.mean()) / abs(s_b.mean()) * 100
        diff_note = (
            f'<div style="color:{COLOR_NEUTRAL};font-size:0.85em;margin-top:4px;">'
            f'{self.name_a} mean is {abs(diff_pct):.1f}% {"higher" if diff_pct and diff_pct > 0 else "lower"} than {self.name_b}.</div>'
            if diff_pct is not None else ""
        )

        html = f"""
        <div style="font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;margin:14px 0;">
            <div style="font-weight:600;color:{COLOR_HEADER};font-size:1.05em;margin-bottom:6px;">"{column}" — summary statistics by group</div>
            <table style="border-collapse:collapse;min-width:420px;">
                <tr style="background:{COLOR_HEADER};color:white;">
                    <th style="padding:6px 14px;text-align:left;">Statistic</th>
                    <th style="padding:6px 14px;text-align:right;">{self.name_a}</th>
                    <th style="padding:6px 14px;text-align:right;">{self.name_b}</th>
                </tr>
                {rows_html}
            </table>
            {diff_note}
        </div>
        """
        display(HTML(html))

    # ------------------------------------------------------------------ #
    # Multiple columns at once
    # ------------------------------------------------------------------ #
    def compare_many(self, columns: list[str], top_n: Optional[int] = None):
        """
        Run compare() for each column in the list, one after another.

        Args:
            columns: List of column names to compare
            top_n: Passed through to compare() for categorical columns
        """
        for col in columns:
            self.compare(col, top_n=top_n)

    def numeric_summary(self, columns: list[str]):
        """
        Show one combined table of summary statistics (mean, median, std,
        min, max) for several numeric columns at once, side by side for
        both groups — more compact than calling compare() on each one.

        Args:
            columns: List of numeric column names
        """
        rows_html = []
        for col in columns:
            s_a = pd.to_numeric(self.df_a[col], errors="coerce").dropna()
            s_b = pd.to_numeric(self.df_b[col], errors="coerce").dropna()
            diff_pct = None
            if s_b.mean() != 0 and not np.isnan(s_b.mean()):
                diff_pct = (s_a.mean() - s_b.mean()) / abs(s_b.mean()) * 100
            diff_display = f"{diff_pct:+.1f}%" if diff_pct is not None else "n/a"
            diff_color = COLOR_A if (diff_pct or 0) > 0 else COLOR_B

            rows_html.append(f"""
                <tr>
                    <td style="padding:6px 14px;font-weight:600;color:{COLOR_HEADER};">{col}</td>
                    <td style="padding:6px 14px;text-align:right;color:{COLOR_A};">{s_a.mean():.2f}</td>
                    <td style="padding:6px 14px;text-align:right;color:{COLOR_B};">{s_b.mean():.2f}</td>
                    <td style="padding:6px 14px;text-align:right;color:{diff_color};font-weight:600;">{diff_display}</td>
                    <td style="padding:6px 14px;text-align:right;color:{COLOR_A};">{s_a.median():.2f}</td>
                    <td style="padding:6px 14px;text-align:right;color:{COLOR_B};">{s_b.median():.2f}</td>
                    <td style="padding:6px 14px;text-align:right;color:{COLOR_A};">{s_a.std():.2f}</td>
                    <td style="padding:6px 14px;text-align:right;color:{COLOR_B};">{s_b.std():.2f}</td>
                </tr>""")

        html = f"""
        <div style="font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;margin:14px 0;">
            <div style="font-weight:600;color:{COLOR_HEADER};font-size:1.05em;margin-bottom:6px;">Numeric columns — summary by group</div>
            <table style="border-collapse:collapse;min-width:620px;">
                <tr style="background:{COLOR_HEADER};color:white;">
                    <th style="padding:6px 14px;text-align:left;" rowspan="2">Column</th>
                    <th style="padding:6px 14px;text-align:center;" colspan="3">Mean</th>
                    <th style="padding:6px 14px;text-align:center;" colspan="2">Median</th>
                    <th style="padding:6px 14px;text-align:center;" colspan="2">Std Dev</th>
                </tr>
                <tr style="background:{COLOR_HEADER};color:white;font-size:0.85em;">
                    <th style="padding:4px 14px;text-align:right;">{self.name_a}</th>
                    <th style="padding:4px 14px;text-align:right;">{self.name_b}</th>
                    <th style="padding:4px 14px;text-align:right;">Diff %</th>
                    <th style="padding:4px 14px;text-align:right;">{self.name_a}</th>
                    <th style="padding:4px 14px;text-align:right;">{self.name_b}</th>
                    <th style="padding:4px 14px;text-align:right;">{self.name_a}</th>
                    <th style="padding:4px 14px;text-align:right;">{self.name_b}</th>
                </tr>
                {"".join(rows_html)}
            </table>
        </div>
        """
        display(HTML(html))

    # ------------------------------------------------------------------ #
    # Everything in one go
    # ------------------------------------------------------------------ #
    def full_report(self, categorical_columns: Optional[list[str]] = None,
                     numeric_columns: Optional[list[str]] = None, top_n: Optional[int] = None):
        """
        Run overview() + compare() on every given categorical column +
        numeric_summary() on every given numeric column, in one call.

        Args:
            categorical_columns: List of categorical column names to show value counts for
            numeric_columns: List of numeric column names to summarize together
            top_n: Passed through to categorical comparisons
        """
        self.overview()
        if categorical_columns:
            self.compare_many(categorical_columns, top_n=top_n)
        if numeric_columns:
            self.numeric_summary(numeric_columns)
