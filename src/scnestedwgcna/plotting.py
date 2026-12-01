"""Plotting helpers."""
import numpy as np
import pandas as pd


def plot_3d(X: np.ndarray, y: np.ndarray, title: str = "Gene embedding visualization", dot_size: int = 5) -> None:
    """
    Interactive 3D scatter of genes colored by module assignment, using the
    first 3 columns of an embedding (e.g. the first 3 UMAP components from
    `get_clust()`/`get_fgms_from_cgm()`).

    For comparing unattenuated vs. attenuated structure within a
    CGM, call this twice on `get_fgms_from_cgm()`'s two embedding outputs
    (colored by the same `submodules_df["module"]` labels so the two plots
    are directly comparable):

        submodules_df, embedding_raw, embedding_attenuated = get_fgms_from_cgm(...)
        plot_3d(embedding_raw, submodules_df["module"].values, title="Unattenuated")
        plot_3d(embedding_attenuated, submodules_df["module"].values, title="Attenuated")
    """
    from plotly.offline import iplot
    import plotly.graph_objs as go
    from plotly.colors import qualitative

    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)

    digits_3d = pd.DataFrame(
        {
            "x": X.iloc[:, 0],
            "y": X.iloc[:, 1],
            "z": X.iloc[:, 2],
            "label": y,
            "index_name": X.index.astype(str),
        }
    )

    if y.dtype.kind in ("U", "S"):
        unique_labels = sorted(np.unique(y), key=lambda x: int(x.split("_")[-1]))
    else:
        unique_labels = np.unique(y)

    n_classes = len(unique_labels)

    if n_classes <= 10:
        colors = qualitative.Plotly
    elif n_classes <= 24:
        colors = qualitative.Dark24
    else:
        colors = qualitative.Alphabet * (n_classes // 26 + 1)

    data = []
    for i, label_name in enumerate(unique_labels):
        subset = digits_3d[digits_3d["label"] == label_name]
        color = colors[i]

        trace = go.Scatter3d(
            x=subset["x"],
            y=subset["y"],
            z=subset["z"],
            mode="markers",
            marker={"size": dot_size, "color": color},
            name=str(label_name),
            text=subset["index_name"],
            hovertemplate=(
                "<b>Gene:</b> %{text}<br>"
                + "<b>X:</b> %{x}<br>"
                + "<b>Y:</b> %{y}<br>"
                + "<b>Z:</b> %{z}<br>"
                + "<extra></extra>"
            ),
        )
        data.append(trace)

    layout = go.Layout(title=title, width=900, height=600)
    fig = go.Figure(data=data, layout=layout)
    iplot(fig, show_link=False)
