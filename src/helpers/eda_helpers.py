import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import gaussian_kde


def uni_cat_target_compare(df, cat_cols, target_col="y", n_cols=2):
    n_rows = math.ceil(len(cat_cols) / n_cols)
    actual_cols = n_cols * 2  # each column gets a pair: rate | count

    titles = []
    for i in range(n_rows * n_cols):
        if i < len(cat_cols):
            titles += [f"{cat_cols[i]} - Target rate", f"{cat_cols[i]} - Count"]
        else:
            titles += ["", ""]

    fig = make_subplots(rows=n_rows, cols=actual_cols, subplot_titles=titles)

    for i, col in enumerate(cat_cols):
        row = i // n_cols + 1
        col_left = (i % n_cols) * 2 + 1
        col_right = col_left + 1

        rate = df.groupby(col)[target_col].mean().sort_values(ascending=False)
        counts = df[col].value_counts().reindex(rate.index)

        fig.add_trace(go.Bar(
            x=rate.index.astype(str),
            y=rate.values,
            text=[f"{v:.1%}" for v in rate.values],
            marker=dict(color=rate.values, colorscale="RdYlGn", showscale=False),
            opacity=0.7,
            showlegend=False,
        ), row=row, col=col_left)

        fig.add_trace(go.Bar(
            x=counts.index.astype(str),
            y=counts.values,
            text=[f"{v:,}" for v in counts.values],
            marker=dict(color=counts.values, colorscale="RdYlGn", showscale=False),
            opacity=0.7,
            showlegend=False,
        ), row=row, col=col_right)

        fig.update_yaxes(tickformat=".0%", row=row, col=col_left)

    fig.update_layout(
        title="Target rate and count by categorical features",
        height=350 * n_rows,
        width=350 * actual_cols,
    )
    fig.show()


def uni_num_target_compare(df, num_cols, target_col="y", n_cols=2):
    """Plotly grid: for each numeric column show histogram, KDE, and box plot
    as three separate subplots, plus print IQR outlier stats."""
    n_rows = math.ceil(len(num_cols) / n_cols)
    actual_cols = n_cols * 3  # each feature gets histogram + KDE + boxplot

    titles = []
    for i in range(n_rows * n_cols):
        if i < len(num_cols):
            titles += [f"{num_cols[i]} — histogram",
                       f"{num_cols[i]} — KDE",
                       f"{num_cols[i]} — box plot"]
        else:
            titles += ["", "", ""]

    fig = make_subplots(rows=n_rows, cols=actual_cols, subplot_titles=titles)

    colors = {"No": "salmon", "Yes": "steelblue"}

    for i, col in enumerate(num_cols):
        row = i // n_cols + 1
        c1 = (i % n_cols) * 3 + 1  # histogram
        c2 = c1 + 1                 # KDE
        c3 = c1 + 2                 # box plot

        for label, name in [(0, "No"), (1, "Yes")]:
            subset = df.loc[df[target_col] == label, col].dropna()

            # Histogram
            fig.add_trace(go.Histogram(
                x=subset, nbinsx=40, opacity=0.55,
                histnorm="probability density",
                name=name, marker_color=colors[name],
                legendgroup=name, showlegend=(i == 0),
            ), row=row, col=c1)

            # KDE
            if len(subset) > 2:
                kde = gaussian_kde(subset)
                x_range = np.linspace(subset.min(), subset.max(), 200)
                fig.add_trace(go.Scatter(
                    x=x_range, y=kde(x_range), mode="lines",
                    line=dict(color=colors[name], width=2),
                    fill="tozeroy", opacity=0.3,
                    legendgroup=name, showlegend=False,
                ), row=row, col=c2)

            # Box plot
            fig.add_trace(go.Box(
                y=subset, name=name, marker_color=colors[name],
                opacity=0.7, boxmean=True,
                legendgroup=name, showlegend=False,
            ), row=row, col=c3)

    fig.update_layout(
        title="Numeric features — histogram, KDE & box plots by target",
        height=370 * n_rows,
        width=300 * actual_cols,
        barmode="overlay",
        legend=dict(title="Deposit"),
    )
    fig.show()

    # Print outlier summary table
    print(f"{'Feature':<20} {'Q1':>10} {'Q3':>10} {'IQR':>10} "
          f"{'Lower':>10} {'Upper':>10} {'Outliers':>10} {'%':>7}")
    print("-" * 87)
    for col in num_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        n_out = ((df[col] < lower) | (df[col] > upper)).sum()
        print(f"{col:<20} {Q1:>10.2f} {Q3:>10.2f} {IQR:>10.2f} "
              f"{lower:>10.2f} {upper:>10.2f} {n_out:>10,} {n_out/len(df)*100:>6.1f}%")


def bi_scatter_plotly(df, col_x, col_y, target="y"):
    """Interactive scatter plot coloured by target class (WebGL for large datasets)."""
    tmp = df[[col_x, col_y, target]].dropna().copy()
    tmp[target] = tmp[target].map({0: "No", 1: "Yes"})
    fig = px.scatter(
        tmp, x=col_x, y=col_y, color=target, opacity=0.25,
        color_discrete_map={"No": "salmon", "Yes": "steelblue"},
        title=f"{col_x} vs {col_y} by deposit",
        category_orders={target: ["No", "Yes"]},
        marginal_x="histogram", marginal_y="box",
        render_mode="webgl",
    )
    fig.update_traces(marker_size=2, selector=dict(type="scattergl"))
    fig.update_layout(width=900, height=600, legend_title="Deposit")
    fig.show()


def bi_box_plotly(df, cat_col, num_col, target="y"):
    """Violin plot with embedded box: numeric feature grouped by categorical, coloured by target."""
    tmp = df[[cat_col, num_col, target]].dropna().copy()
    tmp[target] = tmp[target].map({0: "No", 1: "Yes"})
    order = tmp.groupby(cat_col)[num_col].median().sort_values(ascending=False).index.tolist()
    fig = px.violin(
        tmp, x=cat_col, y=num_col, color=target,
        color_discrete_map={"No": "salmon", "Yes": "steelblue"},
        title=f"{num_col} by {cat_col} — split by deposit",
        category_orders={cat_col: order, target: ["No", "Yes"]},
        box=True, points=False,
    )
    fig.update_layout(width=1000, height=500, legend_title="Deposit")
    fig.show()


def bi_catcat_plotly(df, cat_x, cat_y, target="y"):
    """Horizontal 100%-stacked bars comparing cat_y distribution across target groups,
    with a separate counts panel below."""
    tmp = df[[cat_x, cat_y, target]].dropna().copy()
    tmp[target] = tmp[target].map({0: "No", 1: "Yes"})

    x_vals = sorted(tmp[cat_x].unique(), key=str)
    y_vals = sorted(tmp[cat_y].unique(), key=str)
    labels = ["No", "Yes"]

    palette = px.colors.qualitative.Set2 + px.colors.qualitative.Pastel1
    color_map = {v: palette[i % len(palette)] for i, v in enumerate(y_vals)}

    bar_labels = []
    for xv in x_vals:
        for lab in labels:
            bar_labels.append(f"{xv}  —  {lab}")

    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=[
            f"{cat_y} distribution (%) by {cat_x} × deposit",
            f"{cat_y} counts by {cat_x} × deposit",
        ],
        vertical_spacing=0.12,
        row_heights=[0.5, 0.5],
    )

    for y_val in y_vals:
        pct_vals = []
        pct_text = []
        cnt_vals = []
        cnt_text = []
        for xv in x_vals:
            for lab in labels:
                mask = (tmp[cat_x] == xv) & (tmp[target] == lab)
                subset = tmp[mask]
                total = len(subset)
                count = (subset[cat_y] == y_val).sum()
                pct = (count / total * 100) if total > 0 else 0
                pct_vals.append(round(pct, 1))
                pct_text.append(f"{y_val}: {pct:.1f}%" if pct >= 5 else "")
                cnt_vals.append(count)
                cnt_text.append(f"{y_val}: {count:,}" if count > 0 else "")

        fig.add_trace(go.Bar(
            y=bar_labels, x=pct_vals, orientation="h",
            name=str(y_val), legendgroup=str(y_val),
            marker_color=color_map[y_val],
            text=pct_text, textposition="inside",
            insidetextanchor="middle",
            showlegend=True,
        ), row=1, col=1)

        fig.add_trace(go.Bar(
            y=bar_labels, x=cnt_vals, orientation="h",
            name=str(y_val), legendgroup=str(y_val),
            marker_color=color_map[y_val],
            text=cnt_text, textposition="inside",
            insidetextanchor="middle",
            showlegend=False,
        ), row=2, col=1)

    n_bars = len(bar_labels)
    fig.update_layout(
        barmode="stack",
        width=1100,
        height=max(500, 55 * n_bars + 150),
        legend_title=cat_y,
        title=f"{cat_y} by {cat_x} — split by deposit",
        yaxis=dict(categoryorder="array", categoryarray=bar_labels[::-1]),
        yaxis2=dict(categoryorder="array", categoryarray=bar_labels[::-1]),
    )
    fig.update_xaxes(title_text="%", row=1, col=1)
    fig.update_xaxes(title_text="count", row=2, col=1)
    fig.show()


def bi_heatmap_plotly(df, cat_x, cat_y, target="y"):
    """Interactive heatmap: deposit rate for cat_x × cat_y cross-tab with sample sizes."""
    ct_rate = pd.crosstab(df[cat_y], df[cat_x], values=df[target], aggfunc="mean")
    ct_count = pd.crosstab(df[cat_y], df[cat_x])
    text = [[f"{r:.1%}<br>(n={n:,})" for r, n in zip(rate_row, count_row)]
            for rate_row, count_row in zip(ct_rate.values, ct_count.values)]
    fig = go.Figure(go.Heatmap(
        z=ct_rate.values, x=ct_rate.columns.astype(str), y=ct_rate.index.astype(str),
        colorscale="RdYlGn", text=text,
        texttemplate="%{text}", zmin=0, zmax=ct_rate.values.max() * 1.2,
    ))
    fig.update_layout(
        title=f"Deposit rate: {cat_y} × {cat_x}",
        width=900, height=500,
    )
    fig.show()


def corr_heatmap_plotly(df, cols=None):
    """Interactive correlation heatmap (lower triangle)."""
    if cols is None:
        cols = df.select_dtypes(include="number").columns.tolist()
    corr = df[cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    masked = corr.where(~mask)
    fig = go.Figure(go.Heatmap(
        z=masked.values, x=corr.columns.tolist(), y=corr.index.tolist(),
        colorscale="RdBu_r", zmid=0, zmin=-1, zmax=1,
        text=[[f"{v:.2f}" if not np.isnan(v) else "" for v in row] for row in masked.values],
        texttemplate="%{text}",
    ))
    fig.update_layout(
        title="Correlation Heatmap (numeric features)",
        width=800, height=700,
        yaxis=dict(autorange="reversed"),
    )
    fig.show()
