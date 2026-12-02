#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 23/09/26 13:40 
# @Author  : niujinyun
# @File    : graph_3D.py
# @Email   : niujinyun@aliyun.com
# cython: language_level=3

import warnings

import torch
import faiss
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from scipy.sparse import issparse
from sklearn.metrics.pairwise import euclidean_distances

my_color_25 = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#b5bd61", "#17becf", "#aec7e8",
    "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94",
    "#f7b6d2", "#dbdb8d", "#9edae5", "#ad494a", "#8c6d31",
    "#393b79", "#00a087", "#a50404", "#f17c58", "#75675b",
    "#d4d441"
]

def get_color(n: int = 1):
    if n < 1:
        raise ValueError("n must be greater than or equal to 1")

    return [my_color_25[i % len(my_color_25)] for i in range(n)]

def spatial_match_all(
    source_adata,
    target_adata,
    emb_key="latent",
    spatial_key="loc_scaled",
    reorder=False,
    smooth=True,
    smooth_range=20,
    return_euclid=False,
    verbose=True
):
    adata0 = source_adata
    adata1 = target_adata

    if emb_key == "X":
        embd0 = adata0.X.toarray() if issparse(adata0.X) else np.asarray(adata0.X)
        embd1 = adata1.X.toarray() if issparse(adata1.X) else np.asarray(adata1.X)
    else:
        embd0 = adata0.obsm[emb_key]
        embd1 = adata1.obsm[emb_key]

    # Optional reordering
    if reorder and embd0.shape[0] < embd1.shape[0]:
        adata0, adata1 = adata1, adata0
        embd0, embd1 = embd1, embd0

    # adata_list = [adata0, adata1]

    if verbose:
        tp0 = (
            adata0.obs["timepoint"].iloc[0]
            if "timepoint" in adata0.obs
            else "source"
        )
        tp1 = (
            adata1.obs["timepoint"].iloc[0]
            if "timepoint" in adata1.obs
            else "target"
        )

        print(f"Source slice: {tp0}, n_spots={adata0.n_obs}")
        print(f"Target slice: {tp1}, n_spots={adata1.n_obs}")


    embd0_np = (embd0.detach().cpu().numpy()if torch.is_tensor(embd0)else np.asarray(embd0))
    embd1_np = (embd1.detach().cpu().numpy()if torch.is_tensor(embd1)else np.asarray(embd1))
    embd0_np = embd0_np.copy().astype("float32")
    embd1_np = embd1_np.copy().astype("float32")

    faiss.normalize_L2(embd0_np)
    faiss.normalize_L2(embd1_np)

    index = faiss.index_factory(embd1_np.shape[1],"Flat",faiss.METRIC_INNER_PRODUCT)
    index.add(embd1_np)

    k = min(smooth_range,embd1_np.shape[0])

    similarity, order = index.search(embd0_np,k)

    if not smooth:
        best = order[:, 0]
        return (best, order, similarity)

    coord0 = (adata0.obsm[spatial_key].copy().astype(float))
    coord1 = (adata1.obsm[spatial_key].copy().astype(float))

    best = []
    dis_list = []

    for query in range(embd0_np.shape[0]):
        candidate_indices = (order[query,:k])
        dis = euclidean_distances(coord0[query,:].reshape(1, -1),coord1[candidate_indices,:])
        dis_list.append(dis)
        best_idx = candidate_indices[np.argmin(dis)]
        best.append(best_idx)

    best = np.asarray(best)

    if return_euclid:
        dis_array = np.squeeze(np.array(dis_list))
        return (best, order, similarity, dis_array)
    else:
        return (best, order, similarity)

def spatial_match_all_multi(
    adata_list,
    emb_key="latent",
    spatial_key="loc_scaled",
    smooth=True,
    smooth_range=20,
    return_similarity=False,
    verbose=True,
):
    matching_list = []
    similarity_list = []

    for i in range(len(adata_list) - 1):
        source_adata = adata_list[i]
        target_adata = adata_list[i + 1]

        source_tp = str(source_adata.obs["timepoint"].iloc[0])
        target_tp = str(target_adata.obs["timepoint"].iloc[0])

        best, index, similarity = spatial_match_all(
            source_adata=source_adata,
            target_adata=target_adata,
            emb_key=emb_key,
            spatial_key=spatial_key,
            reorder=False,
            smooth=smooth,
            smooth_range=smooth_range,
            return_euclid=False,
            verbose=verbose,
        )

        matching = np.array([range(index.shape[0]), best])

        matching_list.append(matching)
        similarity_list.append(similarity[:,0])

    if return_similarity:
        return matching_list, similarity_list

    return matching_list

class match_3D_pair:
    def __init__(
        self,
        source_adata,
        target_adata,
        matching,
        spatial_key="loc_scaled",
        meta="annotation",
        expr=None,
        subset=None,
        subsample_size=300,
    ):
        self.source_adata = source_adata
        self.target_adata = target_adata
        self.matching = matching
        self.spatial_key = spatial_key
        self.meta = meta
        self.subset = subset
        self.expr = expr if expr else False

        if spatial_key not in source_adata.obsm:
            raise KeyError(f"`{spatial_key}` not found in source_adata.obsm.")
        if spatial_key not in target_adata.obsm:
            raise KeyError(f"`{spatial_key}` not found in target_adata.obsm.")

        if meta:
            if meta not in source_adata.obs:
                raise KeyError(f"`{meta}` not found in source_adata.obs.")
            if meta not in target_adata.obs:
                raise KeyError(f"`{meta}` not found in target_adata.obs.")

            set1 = list(set(self.source_adata.obs[meta].dropna()))
            set2 = list(set(self.target_adata.obs[meta].dropna()))
            self.celltypes = set1 + [x for x in set2 if x not in set1]
            self.celltypes.sort()

            overlap = set(set2).intersection(set1)

            print(
                f"dataset1: {len(set1)} cell types; dataset2: {len(set2)} cell types; "
                f"Total: {len(self.celltypes)} cell types; Overlap: {len(overlap)} cell types; "
                f"Not overlap: {[y for y in (set1 + set2) if y not in overlap]}"
            )

        if subset is not None:
            matching = matching[:, subset]

        if matching.shape[1] > subsample_size and subsample_size > 0:
            self.matching = matching[:, np.random.choice(matching.shape[1], subsample_size, replace=False)]
        else:
            subsample_size = matching.shape[1]
            self.matching = matching

        print(f"Subsampled {subsample_size} pairs from {matching.shape[1]}")

        self.datasets = [self.source_adata, self.target_adata]

    def _get_expr(self, adata):
        if not self.expr:
            return None

        if self.expr in adata.obs.columns:
            return adata.obs[self.expr].to_numpy()

        if self.expr in adata.var_names:
            values = adata[:, self.expr].X

            if hasattr(values, "toarray"):
                values = values.toarray()

            return np.asarray(values).reshape(-1)

        raise KeyError(
            f"`{self.expr}` was not found in either "
            f"`adata.obs.columns` or `adata.var_names`."
        )

    def draw_3D(
        self,
        size=[10, 10],
        conf_cutoff=0,
        point_size=[0.1, 0.1],
        line_width=0.3,
        line_color="grey",
        line_alpha=0.7,
        hide_axis=False,
        show_error_line=True,
        show_celltype_line=False,
        cmap="Reds",
        save=None,
        elev=0,
        azim=90,
    ):
        self.conf_cutoff = conf_cutoff
        show_error_line = show_error_line if self.meta else False

        fig = plt.figure(figsize=(size[0], size[1]))
        ax = fig.add_subplot(111, projection="3d")
        ax.view_init(elev=elev, azim=azim)

        c_map = None

        if self.meta:
            color = get_color(len(self.celltypes))
            c_map = {celltype: color[i] for i, celltype in enumerate(self.celltypes)}
            self.c_map = c_map

            if self.expr:
                expr_concat = np.concatenate([self._get_expr(adata) for adata in self.datasets])
                norm = plt.Normalize(expr_concat.min(), expr_concat.max())

            for i, adata in enumerate(self.datasets):
                spatial = adata.obsm[self.spatial_key]
                labels = adata.obs[self.meta].to_numpy()
                expr_values = self._get_expr(adata) if self.expr else None

                for cell_type in self.celltypes:
                    mask = labels == cell_type

                    xs = spatial[mask, 0]
                    ys = spatial[mask, 1]
                    zs = spatial[mask, 2]

                    if self.expr:
                        ax.scatter(xs, ys, zs, s=point_size[i], c=expr_values[mask], cmap=cmap, norm=norm)
                    else:
                        ax.scatter(xs, ys, zs, s=point_size[i], c=[c_map[cell_type]])

        else:
            for i, adata in enumerate(self.datasets):
                spatial = adata.obsm[self.spatial_key]

                xs = spatial[:, 0]
                ys = spatial[:, 1]
                zs = spatial[:, 2]

                if self.expr:
                    expr_values = self._get_expr(adata)
                    ax.scatter(xs, ys, zs, s=point_size[i], c=expr_values, cmap=cmap)
                else:
                    ax.scatter(xs, ys, zs, s=point_size[i])

        self.draw_lines(ax, show_error_line, show_celltype_line, line_color, line_width, line_alpha)

        if hide_axis:
            ax.set_axis_off()

        if save is not None:
            plt.savefig(save, bbox_inches="tight")

        plt.show()

    def draw_lines(
        self, 
        ax, 
        show_error_line=True, 
        show_celltype_line=False, 
        line_color="grey", 
        line_width=0.3, 
        line_alpha=0.7
    ):
        source_spatial = self.source_adata.obsm[self.spatial_key]
        target_spatial = self.target_adata.obsm[self.spatial_key]

        for i in range(self.matching.shape[1]):
            if hasattr(self, "conf") and self.conf is not None and self.conf[i] < self.conf_cutoff:
                continue

            pair = self.matching[:, i]

            source_idx = int(pair[0])
            target_idx = int(pair[1])

            default_color = line_color

            if self.meta is not None:
                celltype1 = str(self.source_adata.obs[self.meta].iloc[source_idx])
                celltype2 = str(self.target_adata.obs[self.meta].iloc[target_idx])

                if show_error_line:
                    if celltype1 == celltype2:
                        color = "#ade8f4"
                    else:
                        color = "#ffafcc"

                if show_celltype_line:
                    if celltype1 == celltype2:
                        color = self.c_map[celltype1]
                    else:
                        color = "#696969"

            point0 = source_spatial[source_idx, :3]
            point1 = target_spatial[target_idx, :3]

            coord = np.row_stack((point0, point1))

            color = color if show_error_line or show_celltype_line else default_color

            ax.plot(
                coord[:, 0],
                coord[:, 1],
                coord[:, 2],
                color=color,
                linestyle="dashed",
                linewidth=line_width,
                alpha=line_alpha,
            )


class match_3D_multi:
    def __init__(
        self,
        adata_list,
        matching_list,
        spatial_key="loc_scaled",
        meta="annotation",
        expr=None,
        subsample_size=300,
    ):
        self.datasets = adata_list
        self.matching_list = matching_list
        self.spatial_key = spatial_key
        self.meta = meta
        self.expr = expr if expr else False

        if len(adata_list) < 2:
            raise ValueError("At least two slices are required.")

        if len(matching_list) != len(adata_list) - 1:
            raise ValueError(
                f"`matching_list` should contain {len(adata_list) - 1} pairwise matchings, "
                f"but got {len(matching_list)}."
            )

        for i, adata in enumerate(self.datasets):
            if spatial_key not in adata.obsm:
                raise KeyError(f"`{spatial_key}` not found in adata_list[{i}].obsm.")

            if adata.obsm[spatial_key].shape[1] < 3:
                raise ValueError(
                    f"`adata_list[{i}].obsm['{spatial_key}']` must contain at least 3 dimensions."
                )

            if meta and meta not in adata.obs:
                raise KeyError(f"`{meta}` not found in adata_list[{i}].obs.")

        if self.meta:
            celltypes = []

            for adata in self.datasets:
                celltypes.extend(adata.obs[self.meta].dropna().unique().tolist())

            self.celltypes = sorted(list(set(celltypes)))

            print(
                f"{len(self.datasets)} datasets; "
                f"Total: {len(self.celltypes)} cell types."
            )

        self.matching_list_full = []
        self.matching_list = []

        for i, matching in enumerate(matching_list):
            matching = np.asarray(matching)

            if matching.ndim != 2 or matching.shape[0] != 2:
                raise ValueError(
                    f"`matching_list[{i}]` must have shape (2, n_pairs), "
                    f"but got {matching.shape}."
                )

            source_n = self.datasets[i].n_obs
            target_n = self.datasets[i + 1].n_obs

            if np.any(matching[0] < 0) or np.any(matching[0] >= source_n):
                raise IndexError(f"Source indices in matching_list[{i}] are out of range.")

            if np.any(matching[1] < 0) or np.any(matching[1] >= target_n):
                raise IndexError(f"Target indices in matching_list[{i}] are out of range.")

            self.matching_list_full.append(matching)

            if matching.shape[1] > subsample_size and subsample_size > 0:
                sample_idx = np.random.choice(
                    matching.shape[1],
                    subsample_size,
                    replace=False,
                )

                matching_sub = matching[:, sample_idx]

            else:
                matching_sub = matching

            self.matching_list.append(matching_sub)

            source_tp = (
                str(self.datasets[i].obs["timepoint"].iloc[0])
                if "timepoint" in self.datasets[i].obs
                else f"slice_{i}"
            )

            target_tp = (
                str(self.datasets[i + 1].obs["timepoint"].iloc[0])
                if "timepoint" in self.datasets[i + 1].obs
                else f"slice_{i + 1}"
            )

            print(
                f"{source_tp} -> {target_tp}: "
                f"Subsampled {matching_sub.shape[1]} pairs "
                f"from {matching.shape[1]}"
            )

    def _get_expr(self, adata):
        if not self.expr:
            return None

        if self.expr in adata.obs.columns:
            return adata.obs[self.expr].to_numpy()

        if self.expr in adata.var_names:
            values = adata[:, self.expr].X

            if hasattr(values, "toarray"):
                values = values.toarray()

            return np.asarray(values).reshape(-1)

        raise KeyError(
            f"`{self.expr}` was not found in either "
            f"`adata.obs.columns` or `adata.var_names`."
        )

    def draw_3D(
        self,
        size=[10, 10],
        point_size=1,
        line_width=0.3,
        line_color="grey",
        line_alpha=0.7,
        hide_axis=False,
        show_error_line=True,
        show_celltype_line=False,
        cmap="Reds",
        elev=0,
        azim=-90,
        save=None,
    ):
        show_error_line = show_error_line if self.meta else False

        fig = plt.figure(figsize=(size[0], size[1]))
        ax = fig.add_subplot(111, projection="3d")
        ax.view_init(elev=elev, azim=azim)

        if np.isscalar(point_size):
            point_size = [point_size] * len(self.datasets)

        if len(point_size) != len(self.datasets):
            raise ValueError(
                f"`point_size` should contain {len(self.datasets)} values."
            )

        c_map = None

        if self.meta:
            color = get_color(len(self.celltypes))
            c_map = {
                celltype: color[i]
                for i, celltype in enumerate(self.celltypes)
            }

            self.c_map = c_map

            if self.expr:
                expr_concat = np.concatenate(
                    [self._get_expr(adata) for adata in self.datasets]
                )

                norm = plt.Normalize(
                    expr_concat.min(),
                    expr_concat.max(),
                )

            for i, adata in enumerate(self.datasets):
                spatial = adata.obsm[self.spatial_key]
                labels = adata.obs[self.meta].to_numpy()

                expr_values = (
                    self._get_expr(adata)
                    if self.expr
                    else None
                )

                for cell_type in self.celltypes:
                    mask = labels == cell_type

                    xs = spatial[mask, 0]
                    ys = spatial[mask, 1]
                    zs = spatial[mask, 2]

                    if self.expr:
                        ax.scatter(xs, ys, zs, s=point_size[i], c=expr_values[mask], cmap=cmap, norm=norm)

                    else:
                        ax.scatter(xs, ys, zs, s=point_size[i], c=[c_map[cell_type]])

        else:
            for i, adata in enumerate(self.datasets):
                spatial = adata.obsm[self.spatial_key]

                xs = spatial[:, 0]
                ys = spatial[:, 1]
                zs = spatial[:, 2]

                if self.expr:
                    expr_values = self._get_expr(adata)

                    ax.scatter(xs, ys, zs, s=point_size[i], c=expr_values[mask], cmap=cmap)

                else:
                    ax.scatter( xs, ys, zs, s=point_size[i])

        self.draw_lines(
            ax=ax,
            show_error_line=show_error_line,
            show_celltype_line=show_celltype_line,
            line_color=line_color,
            line_width=line_width,
            line_alpha=line_alpha,
        )

        if hide_axis:
            ax.set_axis_off()

        if save is not None:
            plt.savefig(save, bbox_inches="tight")

        plt.show()

    def draw_lines(
        self,
        ax,
        show_error_line=True,
        show_celltype_line=False,
        line_color="grey",
        line_width=0.3,
        line_alpha=0.7,
    ):
        for slice_idx, matching in enumerate(self.matching_list):
            source_adata = self.datasets[slice_idx]
            target_adata = self.datasets[slice_idx + 1]

            source_spatial = source_adata.obsm[self.spatial_key]
            target_spatial = target_adata.obsm[self.spatial_key]

            for i in range(matching.shape[1]):
                pair = matching[:, i]

                source_idx = int(pair[0])
                target_idx = int(pair[1])

                color = line_color

                if self.meta is not None:
                    celltype1 = str(
                        source_adata.obs[self.meta].iloc[source_idx]
                    )

                    celltype2 = str(
                        target_adata.obs[self.meta].iloc[target_idx]
                    )

                    if show_error_line:
                        if celltype1 == celltype2:
                            color = "#ade8f4"
                        else:
                            color = "#ffafcc"

                    if show_celltype_line:
                        if celltype1 == celltype2:
                            color = self.c_map[celltype1]
                        else:
                            color = "#696969"

                point0 = source_spatial[source_idx, :3]
                point1 = target_spatial[target_idx, :3]

                coord = np.row_stack((point0, point1))

                ax.plot(
                    coord[:, 0],
                    coord[:, 1],
                    coord[:, 2],
                    color=color,
                    linestyle="dashed",
                    linewidth=line_width,
                    alpha=line_alpha,
                )


def Sankey(
    matching_table,
    filter_num=50,
    color="red",
    title="",
    adata_name_list=["E11.5", "E12.5"],
    layout=[1300, 900],
    font_size=15,
    font_color="Black",
    save_name=None,
    format="png",
    width=1200,
    height=1000,
    return_fig=False,
):
    source = []
    target = []
    value = []

    label_ref = [label + f"_{adata_name_list[0]}" for label in matching_table.columns.to_list()]

    label_query = [label + f"_{adata_name_list[1]}"for label in matching_table.index.to_list()]

    label_all = label_query + label_ref
    label2index = dict(zip(label_all, range(len(label_all)),))

    for i, query in enumerate(label_query):
        for j, ref in enumerate(label_ref):
            count = int(matching_table.iloc[i, j])

            if count > filter_num:
                target.append(label2index[query])
                source.append(label2index[ref])
                value.append(count)

    fig = go.Figure(
        data=[go.Sankey(node=dict(pad=50, thickness=50, line=dict(color="green", width=0.5),
                    label=label_all,
                    color=color
                    ),
                link=dict(source=source, target=target, value=value)
                ,)
        ],
        layout=go.Layout(autosize=False, width=layout[0], height=layout[1],
                         ),
    )

    fig.update_layout(title_text=title, font_size=font_size, font_color=font_color)

    fig.show()

    if save_name is not None:
        fig.write_image(
            save_name + f".{format}",
            width=width,
            height=height,
        )

    if return_fig:
        return fig


def _sankey_keep_links(keep_links, stage_names):
    links = set(tuple(link) for link in (keep_links or []))
    adjacent = set(zip(stage_names, stage_names[1:]))
    for link in links:
        if len(link) != 4 or (link[0], link[2]) not in adjacent:
            raise ValueError(f"keep_links must specify the matching of organizations at adjacent time points: {link}")
    return links


def multi_Sankey(
    matching_tables,
    color="random",
    title="Sankey plot",
    layout=[1300, 900],
    day=0,
    filter_num=10,
    save_name=None,
    format="svg",
    celltype_order=None,
    celltype_palette=None,
    stage_labels=None,
    node_pad=16,
    node_thickness=8,
    font_size=12,
    show=True,
    keep_links=None,
):
    """Plot retained matching counts; use color='celltype' for tissue colors.

    Rows are target types and columns are source types. Only counts strictly
    greater than filter_num are retained, plus positive-count keep_links.
    keep_links entries: (source stage, source type, target stage, target type).
    Returns the Plotly figure.
    """
    if not matching_tables:
        raise ValueError("matching_tables must contain at least one table")

    mappings = len(matching_tables) + 1
    prefixes = [day + i for i in range(mappings)]
    if stage_labels is None:
        stage_labels = [f"E{prefix:g}" for prefix in prefixes]
    if len(stage_labels) != mappings:
        raise ValueError("stage_labels must contain one label per stage")
    keep_links = _sankey_keep_links(keep_links, stage_labels)

    # A shared order keeps related tissues together across all timepoints.
    reference_colors = {
        "Urogenital ridge": "#BDBDBD", "Ovary": "#CCB8D9",
        "Kidney": "#A58AC0", "Brain": "#66C2A5",
        "Choroid plexus": "#FC8D62", "Meninges": "#FFD92F",
        "Heart": "#E78AC3", "Blood vessel": "#80CDBB",
        "Adipose tissue": "#8DD3C7", "Connective tissue": "#FC8D62",
        "Lung primordium": "#C5D98B", "Lung": "#B3DE69",
        "Liver": "#A6D854", "Dermomyotome": "#8DA0CB",
        "Sclerotome": "#A6B6D6", "Muscle": "#FFE34D",
        "Smooth muscle": "#E5C494", "Dorsal root ganglion": "#9AAED1",
        "Spinal cord": "#B3B3B3", "Cartilage primordium": "#80B1D3",
        "Cartilage": "#74A9CF", "Bone": "#BEAED4",
        "Jaw and tooth": "#D9B5A5", "Surface ectoderm": "#F4A6A6",
        "Epidermis": "#FCCDE5", "Olfactory epithelium": "#C7B9DE",
        "Mucosal epithelium": "#D9C3A5", "GI tract": "#D6C66B",
        "Mesentery": "#C4C99A", "Mesothelium": "#C8B8A8",
        "Cavity": "#C7C7C7", "Unknown": "#D9D9D9",
    }
    order = list(celltype_order) if celltype_order is not None else list(reference_colors)
    order_index = {label: i for i, label in enumerate(order)}

    # Build the retained links first.  Nodes with no retained links must not
    # be added: Plotly's "snap" layout otherwise moves those isolated nodes to
    # the first visual column, regardless of their requested x coordinate.
    retained_links = []
    labels_by_stage = [[] for _ in range(mappings)]

    for stage, matching_table in enumerate(matching_tables):
        for query in matching_table.index:
            query = str(query)
            for ref in matching_table.columns:
                ref = str(ref)
                count = int(matching_table.loc[query, ref])

                keep = (stage_labels[stage], ref, stage_labels[stage + 1], query) in keep_links
                if count > 0 and (count > filter_num or keep):
                    retained_links.append((stage, ref, query, count))

                    if ref not in labels_by_stage[stage]:
                        labels_by_stage[stage].append(ref)
                    if query not in labels_by_stage[stage + 1]:
                        labels_by_stage[stage + 1].append(query)

    if not retained_links:
        raise ValueError(
            f"No links have a count greater than filter_num={filter_num}."
        )

    for labels in labels_by_stage:
        labels.sort(key=lambda label: (order_index.get(label, len(order)), label))

    node_labels = []
    node_x = []
    node_y = []
    node_types = []
    stage_indices = []
    label2index = {}

    for stage, stage_types in enumerate(labels_by_stage):
        x = stage / (mappings - 1)
        # Plotly handles boundary nodes more reliably when they are just
        # inside the [0, 1] interval.
        x = min(max(x, 0.001), 0.999)

        indices = []
        for label in stage_types:
            label2index[(stage, label)] = len(node_labels)
            indices.append(len(node_labels))
            node_labels.append(f"{label}_{prefixes[stage]}")
            node_types.append(label)
            node_x.append(x)
        stage_indices.append(indices)

    source = [
        label2index[(stage, ref)]
        for stage, ref, query, count in retained_links
    ]
    target = [
        label2index[(stage + 1, query)]
        for stage, ref, query, count in retained_links
    ]
    value = [count for stage, ref, query, count in retained_links]

    # Match Sankey's common count-to-height scale, then place each node using
    # its actual height. Equal center spacing makes large nodes overlap.
    margin = dict(l=24, r=24, t=85 if title else 45, b=24)
    plot_height = layout[1] - margin['t'] - margin['b']
    max_nodes = max(map(len, stage_indices))
    if plot_height <= node_pad * (max_nodes - 1):
        raise ValueError("Increase layout height or decrease node_pad")
    incoming = [0] * len(node_labels)
    outgoing = [0] * len(node_labels)
    for s, t, v in zip(source, target, value):
        outgoing[s] += v
        incoming[t] += v
    weights = [max(a, b) for a, b in zip(incoming, outgoing)]
    scale = min(
        (plot_height - node_pad * (len(indices) - 1))
        / sum(weights[i] for i in indices)
        for indices in stage_indices if indices
    )
    node_y = [0.0] * len(node_labels)
    for indices in stage_indices:
        if not indices:
            continue
        used_height = sum(weights[i] * scale for i in indices)
        gap = (plot_height - used_height) / (len(indices) - 1) if len(indices) > 1 else 0
        cursor = 0 if len(indices) > 1 else (plot_height - used_height) / 2
        for i in indices:
            height = weights[i] * scale
            node_y[i] = (cursor + height / 2) / plot_height
            cursor += height + gap

    link_colors = ["rgba(150,150,150,0.12)"] * len(value)
    if isinstance(color, str) and color == "celltype":
        from matplotlib.colors import to_rgb

        palette = dict(reference_colors)
        if celltype_palette is not None:
            palette.update(celltype_palette)
        fallback = get_color(len(set(node_types)))
        for i, label in enumerate(sorted(set(node_types))):
            palette.setdefault(label, fallback[i])
        color = [palette[label] for label in node_types]
        for i, (s, t) in enumerate(zip(source, target)):
            if node_types[s] == node_types[t]:
                r, g, b = [round(v * 255) for v in to_rgb(color[s])]
                link_colors[i] = f"rgba({r},{g},{b},0.22)"
    elif isinstance(color, str) and color == "random":
        color = get_color(len(node_labels))

    fig = go.Figure(
        data=[go.Sankey(arrangement="fixed",
                node=dict(pad=node_pad, thickness=node_thickness,
                    line=dict(color="#444444", width=0.7),
                    label=node_labels,
                    x=node_x,
                    y=node_y,
                    color=color,
                ),
                link=dict(source=source, target=target, value=value, color=link_colors),
            )
        ],
        layout=go.Layout(autosize=False, width=layout[0], height=layout[1],),
        )

    fig.update_layout(
        title_text=title,
        title_x=0.015,
        font=dict(family="Arial, sans-serif", size=font_size, color="#222222"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=margin,
    )

    # Column headings allow shorter node labels without repeating the day.
    fig.data[0].node.label = node_types
    fig.data[0].node.customdata = node_labels
    fig.data[0].node.hovertemplate = "%{customdata}<br>Matching count: %{value}<extra></extra>"
    for stage, heading in enumerate(stage_labels):
        fig.add_annotation(
            x=min(max(stage / (mappings - 1), 0.001), 0.999), y=1.025,
            xref="paper", yref="paper", text=f"<b>{heading}</b>",
            showarrow=False, xanchor="center", yanchor="bottom",
            font=dict(size=font_size + 2, color="#333333"),
        )

    if save_name is not None:
        fig.write_image(
            save_name + f".{format}",
            width=layout[0],
            height=layout[1],
        )

    if show:
        fig.show()
    return fig


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Rectangle


def proportion_sankey(
    adata_list,
    matching_tables,
    annotation_key="annotation",
    filter_num=500,
    celltype_order=None,
    palette=None,
    save_name="sankey_proportion",
    keep_links=None,
):
    n_stage = len(adata_list)
    if n_stage < 2 or len(matching_tables) != n_stage - 1:
        raise ValueError("The number of matching_tables should be equal to the number of slices minus 1.")


    proportions = []
    stage_names = []

    for adata_tmp in adata_list:
        if adata_tmp.n_obs == 0:
            raise ValueError("There are empty slices.")

        labels = (
            adata_tmp.obs[annotation_key]
            .astype(object)
            .fillna("Unknown")
            .astype(str)
        )
        proportions.append(labels.value_counts() / adata_tmp.n_obs)
        stage_names.append(
            str(adata_tmp.obs["timepoint"].iloc[0]).split("_")[0]
        )

    keep_links = _sankey_keep_links(keep_links, stage_names)

    reference_palette = {
        "Urogenital ridge": "#BDBDBD",
        "Kidney": "#A58AC0",
        "Brain": "#66C2A5",
        "Choroid plexus": "#FC8D62",
        "Meninges": "#FFD92F",
        "Heart": "#E78AC3",
        "Blood vessel": "#80CDBB",
        "Adipose tissue": "#8DD3C7",
        "Connective tissue": "#FC8D62",
        "Lung": "#B3DE69",
        "Liver": "#A6D854",
        "Dermomyotome": "#8DA0CB",
        "Sclerotome": "#A6B6D6",
        "Muscle": "#FFE34D",
        "Smooth muscle": "#E5C494",
        "Dorsal root ganglion": "#9AAED1",
        "Spinal cord": "#B3B3B3",
        "Cartilage primordium": "#80B1D3",
        "Cartilage": "#74A9CF",
        "Bone": "#BEAED4",
        "Epidermis": "#FCCDE5",
        "Cavity": "#C7C7C7",
        "Unknown": "#D9D9D9",
    }

    all_types = set().union(*(p.index for p in proportions))
    preferred = (
        list(reference_palette)
        if celltype_order is None
        else list(map(str, celltype_order))
    )
    order = list(dict.fromkeys(t for t in preferred if t in all_types))
    order += sorted(all_types - set(order))

    fallback = [
        color
        for cmap in ("tab20", "tab20b", "tab20c")
        for color in plt.get_cmap(cmap).colors
    ]
    colors = {t: fallback[i % len(fallback)] for i, t in enumerate(order)}
    colors.update(reference_palette)
    if palette is not None:
        colors.update(palette)

    stage_types = [[t for t in order if t in p.index] for p in proportions]
    tables = []
    retained_tables = []
    connected_types = [set() for _ in range(n_stage)]
    for stage, original_table in enumerate(matching_tables):
        table = original_table.copy()
        table.index = table.index.map(str)      # target
        table.columns = table.columns.map(str)  # source

        if not table.index.is_unique or not table.columns.is_unique:
            raise ValueError("The matching table has duplicate cell type labels.")

        table = table.astype(float).fillna(0)
        if (
            not np.isfinite(table.to_numpy()).all()
            or (table.to_numpy() < 0).any()
        ):
            raise ValueError("The matching numbers must be finite non-negative numbers.")

        source_types = stage_types[stage]
        target_types = stage_types[stage + 1]

        unknown_source = set(
            table.columns[table.sum(axis=0) > 0]
        ) - set(source_types)
        unknown_target = set(
            table.index[table.sum(axis=1) > 0]
        ) - set(target_types)

        if unknown_source or unknown_target:
            raise ValueError(
                f"The {stage + 1}th matching table is inconsistent with the slice annotation:"
                f"source={unknown_source}, target={unknown_target}"
            )

        table = table.reindex(
            index=target_types,
            columns=source_types,
            fill_value=0,
        )

        tables.append(table)
        retained = table > filter_num
        for source_stage, source_type, target_stage, target_type in keep_links:
            if (source_stage, target_stage) != (stage_names[stage], stage_names[stage + 1]):
                continue
            if (
                source_type in table.columns
                and target_type in table.index
                and table.loc[target_type, source_type] > 0
            ):
                retained.loc[target_type, source_type] = True
            else:
                warnings.warn(
                    f"{source_stage} {source_type} → {target_stage} {target_type} "
                    f"The {stage + 1}th matching table is inconsistent with the slice annotation:"
                    f"source={unknown_source}, target={unknown_target}"
                )
        retained_tables.append(retained)
        connected_types[stage].update(table.columns[retained.any(axis=0)])
        connected_types[stage + 1].update(table.index[retained.any(axis=1)])

    stage_types = [
        [t for t in types if t in connected_types[stage]]
        for stage, types in enumerate(stage_types)
    ]
    if not any(stage_types):
        raise ValueError(f"There are no connections with the number greater than {filter_num}. Please reduce the value of filter_num.")

    max_nodes = max(map(len, stage_types))

    gap = min(0.018, 0.5 / max(max_nodes - 1, 1))
    height_scale = 1.0 - gap * (max_nodes - 1)
    node_width = 0.025

    fig, ax = plt.subplots(
        figsize=(18, max(8, 0.38 * max_nodes))
    )

    bounds = {}
    for stage, types in enumerate(stage_types):
        top = 1.0
        for celltype in types:
            height = proportions[stage][celltype] * height_scale
            bounds[stage, celltype] = (top - height, top)
            top -= height + gap

    def draw_ribbon(x0, x1, source_top, source_bottom,
                    target_top, target_bottom, color, alpha):
        dx = (x1 - x0) * 0.45
        vertices = [
            (x0, source_top),
            (x0 + dx, source_top),
            (x1 - dx, target_top),
            (x1, target_top),
            (x1, target_bottom),
            (x1 - dx, target_bottom),
            (x0 + dx, source_bottom),
            (x0, source_bottom),
            (x0, source_top),
        ]
        codes = [
            MplPath.MOVETO,
            MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
            MplPath.LINETO,
            MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
            MplPath.CLOSEPOLY,
        ]
        ax.add_patch(
            PathPatch(
                MplPath(vertices, codes),
                facecolor=color,
                edgecolor="none",
                alpha=alpha,
                zorder=1,
            )
        )

    for stage, table in enumerate(tables):
        source_types = stage_types[stage]
        target_types = stage_types[stage + 1]

        source_total = table.sum(axis=0)
        target_total = table.sum(axis=1)

        source_cursor = {
            t: bounds[stage, t][1] for t in source_types
        }
        target_cursor = {
            t: bounds[stage + 1, t][1] for t in target_types
        }

        for source_type in source_types:
            for target_type in target_types:
                count = table.loc[target_type, source_type]
                if not retained_tables[stage].loc[target_type, source_type]:
                    continue

                source_height = (
                    proportions[stage][source_type] * height_scale
                )
                target_height = (
                    proportions[stage + 1][target_type] * height_scale
                )

                source_width = (
                    source_height * count / source_total[source_type]
                )
                target_width = (
                    target_height * count / target_total[target_type]
                )

                st = source_cursor[source_type]
                tt = target_cursor[target_type]
                same_type = source_type == target_type

                draw_ribbon(
                    stage + node_width / 2,
                    stage + 1 - node_width / 2,
                    st, st - source_width,
                    tt, tt - target_width,
                    colors[source_type] if same_type else "#A0A0A0",
                    0.30 if same_type else 0.16,
                )

                source_cursor[source_type] -= source_width
                target_cursor[target_type] -= target_width

    for stage, types in enumerate(stage_types):
        for celltype in types:
            bottom, top = bounds[stage, celltype]
            ax.add_patch(
                Rectangle(
                    (stage - node_width / 2, bottom),
                    node_width,
                    top - bottom,
                    facecolor=colors[celltype],
                    edgecolor="#444444",
                    linewidth=0.6,
                    zorder=3,
                )
            )

            last_stage = stage == n_stage - 1
            label_x = stage + (-0.035 if last_stage else 0.035)

            ax.text(
                label_x,
                (bottom + top) / 2,
                celltype,
                ha="right" if last_stage else "left",
                va="center",
                fontsize=8,
                color="#222222",
                zorder=4,
            )

        ax.text(
            stage, 1.035, stage_names[stage],
            ha="center", va="bottom",
            fontsize=12, fontweight="bold",
        )

    ax.set_xlim(-0.08, n_stage - 1 + 0.08)
    ax.set_ylim(-0.02, 1.08)
    ax.axis("off")
    fig.tight_layout()

    if save_name:
        for extension in ("png", "svg", "pdf"):
            fig.savefig(
                f"{save_name}.{extension}",
                dpi=300,
                bbox_inches="tight",
                facecolor="white",
            )

    plt.show()
    return fig, ax


