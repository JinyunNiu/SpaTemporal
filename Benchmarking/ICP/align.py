"""Boundary-based ICP from Alignment_PASTE_ICP/align.py.
Keeps ST convex-hull and Visium/grid edge detection, angle search and chain transforms.
Copies inputs so the original AnnData objects remain intact.
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from .icp import icp, transform

def align_spots(adata_st_list_input, # list of spatial transcriptomics datasets
                method="icp", # ICP only
                data_type="Visium", # a spot has six nearest neighborhoods if "Visium", four nearest neighborhoods otherwise
                coor_key="spatial", # "spatial" for visium; key for the spatial coordinates used for alignment
                tol=0.01, # parameter for "icp" method; tolerance level
                test_all_angles=False, # parameter for "icp" method; whether to test multiple rotation angles or not
                plot=True, # whether to plot the spots before and after alignment
                ):
    # Align coordinates of spatial transcriptomics

    # The first adata in the list is used as a reference for alignment
    if method.lower() != "icp":
        raise ValueError("This module implements ICP only.")
    if len(adata_st_list_input) < 2:
        raise ValueError("At least two slices are required.")
    adata_st_list = [adata.copy() for adata in adata_st_list_input]

    if plot:
        # Choose colors
        cmap = matplotlib.colormaps['rainbow'].resampled(len(adata_st_list))
        colors_list = [matplotlib.colors.rgb2hex(cmap(i)) for i in range(len(adata_st_list))]

        # Plot spots before alignment
        plt.figure(figsize=(5, 5))
        plt.title("Before alignment")
        for i in range(len(adata_st_list)):
            plt.scatter(adata_st_list[i].obsm[coor_key][:, 0], 
                adata_st_list[i].obsm[coor_key][:, 1], 
                c=colors_list[i],
                label="Slice %d spots" % i, s=5., alpha=0.5)
        ax = plt.gca()
        ax.set_ylim(ax.get_ylim()[::-1])
        plt.xticks([])
        plt.yticks([])
        plt.legend(loc=(1.02, .2), ncol=(len(adata_st_list)//13 + 1))
        plt.show()


    if method.lower() == "icp":
        print("Using the Iterative Closest Point algorithm for alignemnt.")
        # Detect edges
        print("Detecting edges...")
        point_cloud_list = []
        for adata in adata_st_list:
            # Use in-tissue spots only
            if 'in_tissue' in adata.obs.columns:
                adata = adata[adata.obs['in_tissue'] == 1]
            if data_type == "Visium":
                loc_x = np.asarray(adata.obs.loc[:, ["array_row"]]) * np.sqrt(3)
                loc_y = np.asarray(adata.obs.loc[:, ["array_col"]])
                loc = np.concatenate((loc_x, loc_y), axis=1)
                pairwise_loc_distsq = np.sum(
                    (loc.reshape([1, -1, 2]) - loc.reshape([-1, 1, 2])) ** 2,
                    axis=2,
                )
                n_neighbors = np.sum(pairwise_loc_distsq < 5, axis=1) - 1
                edge = (n_neighbors > 1) & (n_neighbors < 5)
            elif data_type == "ST":
                loc = np.asarray(adata.obsm[coor_key], dtype=float)[:, :2]
                if loc.shape[0] < 3:
                    raise ValueError(
                        f"A slice requires at least 3 spatial points, but currently only has {loc.shape[0]}."
                    )
                if not np.isfinite(loc).all():
                    raise ValueError("Spatial coordinates contain NaN or infinite values")
                hull = ConvexHull(loc)
                edge = np.zeros(loc.shape[0], dtype=bool)
                edge[hull.vertices] = True
            else:
                loc_x = np.asarray(adata.obs.loc[:, ["array_row"]])
                loc_y = np.asarray(adata.obs.loc[:, ["array_col"]])
                loc = np.concatenate((loc_x, loc_y), axis=1)
                pairwise_loc_distsq = np.sum(
                    (loc.reshape([1, -1, 2]) - loc.reshape([-1, 1, 2])) ** 2,
                    axis=2,
                )
                min_distsq = np.sort(np.unique(pairwise_loc_distsq))[1]
                n_neighbors = np.sum(
                    pairwise_loc_distsq < min_distsq * 3,
                    axis=1,
                ) - 1
                edge = (n_neighbors > 1) & (n_neighbors < 7)
            point_cloud = np.asarray(adata.obsm[coor_key])[:, :2][edge].copy()
            if point_cloud.shape[0] == 0:
                raise ValueError(
                    "Edge detection did not generate any points. " \
                    "Please check the coordinates or edge detection parameters."
                    )
            point_cloud_list.append(point_cloud)

        # Align edges
        print("Aligning edges...")
        trans_list = []
        adata_st_list[0].obsm["spatial_aligned"] = adata_st_list[0].obsm[coor_key].copy()
        # Calculate pairwise transformation matrices
        for i in range(len(adata_st_list) - 1):
            if test_all_angles == True:
                for angle in np.arange(0, 2 * np.pi, np.pi / 6):
                # for angle in [0., np.pi * 1 / 3, np.pi * 2 / 3, np.pi, np.pi * 4 / 3, np.pi * 5 / 3]:
                    R = np.array([[np.cos(angle), np.sin(angle), 0], 
                                  [-np.sin(angle), np.cos(angle), 0], 
                                  [0, 0, 1]]).T
                    T, distances, _ = icp(transform(point_cloud_list[i+1], R), point_cloud_list[i], tolerance=tol)
                    if angle == 0:
                        loss_best = np.mean(distances)
                        angle_best = angle
                        R_best = R
                        T_best = T
                    else:
                        if np.mean(distances) < loss_best:
                            loss_best = np.mean(distances)
                            angle_best = angle
                            R_best = R
                            T_best = T
                T = T_best @ R_best
            else:
                T, _, _ = icp(point_cloud_list[i+1], point_cloud_list[i], tolerance=tol)
            trans_list.append(T)
        # Tranform
        for i in range(len(adata_st_list) - 1):
            point_cloud_align = adata_st_list[i+1].obsm[coor_key].copy()
            for T in trans_list[:(i+1)][::-1]:
                point_cloud_align = transform(point_cloud_align, T)
            adata_st_list[i+1].obsm["spatial_aligned"] = point_cloud_align

    if plot:
        plt.figure(figsize=(5, 5))
        plt.title("After alignment")
        for i in range(len(adata_st_list)):
            plt.scatter(adata_st_list[i].obsm["spatial_aligned"][:, 0], 
                adata_st_list[i].obsm["spatial_aligned"][:, 1], 
                c=colors_list[i],
                label="Slice %d spots" % i, s=5., alpha=0.5)
        ax = plt.gca()
        ax.set_ylim(ax.get_ylim()[::-1])
        plt.xticks([])
        plt.yticks([])
        plt.legend(loc=(1.02, .2), ncol=(len(adata_st_list)//13 + 1))
        plt.show()

    return adata_st_list

def plot_aligned_slices(adata_st_list, coor_key="spatial_aligned", title="After alignment"):
    # 创建颜色映射
    cmap = matplotlib.colormaps['rainbow'].resampled(len(adata_st_list))
    colors_list = [matplotlib.colors.rgb2hex(cmap(i)) for i in range(len(adata_st_list))]

    plt.figure(figsize=(6, 6))
    plt.title(title)
    for i in range(len(adata_st_list)):
        coords = adata_st_list[i].obsm[coor_key]
        plt.scatter(coords[:, 0], coords[:, 1], 
                    c=colors_list[i], 
                    label=f"Slice {i}", 
                    s=5., alpha=0.5)
    
    ax = plt.gca()
    ax.set_ylim(ax.get_ylim()[::-1])  # 翻转Y轴，保持与Visium坐标一致
    plt.xticks([])
    plt.yticks([])
    plt.legend(loc=(1.02, 0.2), ncol=(len(adata_st_list)//13 + 1))
    plt.tight_layout()
    plt.show()
