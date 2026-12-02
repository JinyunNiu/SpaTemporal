#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 23/09/26 13:40 
# @Author  : niujinyun
# @File    : graph_3D.py
# @Email   : niujinyun@aliyun.com
# cython: language_level=3

import os
import torch

import numpy as np
import anndata as ad
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

from tqdm import tqdm
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from process import read_adata


def spatiotemporal_graph_min(
               adata_name_list,
               data_root,
               temporal_scale=1.5,  # scale factor for spatial coordinates
               temporal_gap=None,  # cutoff radius of spots for building graph
               k_cutoff=12,
               mode='KNN',
               norm=True, 
               dmax=50,
               dataset='MOE',
               ):
    if data_root is None:
        raise ValueError("Please provide 'data_root' for reading data!")
    adata = read_adata(adata_name_list, data_root, dataset=dataset)
    # adata_st = ad.concat(adata_st_list, label="slice_name", keys=section_ids)
    # adata_st.obs['Ground Truth'] = adata_st.obs['Ground Truth'].astype('category')
    # adata_st.obs["slice_name"] = adata_st.obs["slice_name"].astype('category')
    # Build a graph for spots across multiple slices

    adata.obs['timepoint'] = pd.Categorical(adata.obs['timepoint'], categories=adata_name_list, ordered=True)
    adata.obs['timepoint_numeric'] = adata.obs['timepoint'].cat.codes
    loc_tp = np.array(adata.obs['timepoint_numeric']).astype('int')

    loc_xy = adata.obsm['spatial']
    loc_xy_scaled = np.zeros(loc_xy.shape, dtype=np.float64)
    for i in range(len(adata_name_list)):
        scaler = StandardScaler()
        loc_xy_tmp = loc_xy[loc_tp == i, :]
        loc_xy_tmp = scaler.fit_transform(loc_xy_tmp)
        loc_xy_scaled[loc_tp == i, :] = loc_xy_tmp

    loc_tp = loc_tp[:, np.newaxis]
    loc = np.concatenate((loc_xy_scaled, loc_tp), axis=1)
    loc = pd.DataFrame(loc)
    loc.index = adata.obs.index
    loc.columns = ['x', 'y', 'z']

    if temporal_gap is None:
        # The first adata in adata_list is used as a reference for computing cutoff radius of spots
        loc_ref = loc[loc['z']==0]
        # pair_dist_ref = pairwise_distances(loc_ref)
        # min_dist_ref = np.sort(np.unique(pair_dist_ref), axis=None)[1]
        # temporal_gap = min_dist_ref * scale_factor
        loc_ref_xy = loc_ref[['x', 'y']].values
        nbrs = NearestNeighbors(n_neighbors=2).fit(loc_ref_xy)
        distances, _ = nbrs.kneighbors(loc_ref_xy)
        min_dist_ref = distances[:, 1].min()
        temporal_gap = min_dist_ref * temporal_scale
        print(
                f"min_dist_ref = {min_dist_ref:.6f}, "
                f"temporal_scale = {temporal_scale}, "
                f"rad_cutoff = {temporal_gap:.6f}"
            )
        loc_tp_scaled = np.zeros(loc.shape[0])
        for i in range(len(adata_name_list)):
            loc_tp_scaled[loc['z']==i] = temporal_gap * i
    else:
        loc_tp_scaled = loc['z'] * temporal_gap

    loc_tp_scaled = np.asarray(loc_tp_scaled).reshape(-1, 1)
    loc_scaled = np.concatenate([loc_xy_scaled, loc_tp_scaled], axis=1)
    loc_scaled = pd.DataFrame(loc_scaled, index=loc.index, columns=['x', 'y', 'z'])
    adata.obsm['loc_scaled'] = loc_scaled.values

    if mode == 'KNN':
        adj_m1 = generate_adj_mat(adata, include_self=False, n=k_cutoff-1, spatial="loc_scaled")
        # adj_m1 = graph_computing(adata.obsm['spatial'], n=n)
    else:
        adj_m1 = generate_adj_mat_1(adata, dmax, spatial="loc_scaled")
    adj_m1 = sp.coo_matrix(adj_m1)

    # Store original adjacency matrix (without diagonal entries) for later
    adj_m1 = adj_m1 - sp.dia_matrix((adj_m1.diagonal()[np.newaxis, :], [0]), shape=adj_m1.shape)
    adj_m1.eliminate_zeros()

    # Some preprocessing
    if norm:
        adj_norm_m1 = preprocess_graph(adj_m1)
    else:
        adj_norm_m1 = sparse_mx_to_torch_sparse_tensor(adj_m1)
    adj_m1 = adj_m1 + sp.eye(adj_m1.shape[0])
    # adj_label_m1 = torch.FloatTensor(adj_label_m1.toarray())


    adj_m1 = adj_m1.tocoo()
    shape = adj_m1.shape
    values = adj_m1.data
    indices = np.stack([adj_m1.row, adj_m1.col])
    adj_label_m1 = torch.sparse_coo_tensor(indices, values, shape)

    norm_m1 = adj_m1.shape[0] * adj_m1.shape[0] / float((adj_m1.shape[0] * adj_m1.shape[0] - adj_m1.sum()) * 2)

    # # generate random mask
    # adj_mask = mask_generator(adj_label_m1.to_sparse(), N)

    graph_dict = {
        "adj_norm": adj_norm_m1,
        "adj_label": adj_label_m1.coalesce(),
        "norm_value": norm_m1,
    }
    
    return adata, graph_dict

def spatiotemporal_graph_median(
               adata_name_list,
               data_root,
               temporal_scale=1.5,  # scale factor for spatial coordinates
               temporal_gap=None,  # cutoff radius of spots for building graph
               k_cutoff=12,
               mode='KNN',
               norm=True, 
               dmax=50,
               dataset='MOE',
               ):
    if data_root is None:
        raise ValueError("Please provide 'data_root' for reading data!")
    adata = read_adata(adata_name_list, data_root, dataset=dataset)
    # adata_st = ad.concat(adata_st_list, label="slice_name", keys=section_ids)
    # adata_st.obs['Ground Truth'] = adata_st.obs['Ground Truth'].astype('category')
    # adata_st.obs["slice_name"] = adata_st.obs["slice_name"].astype('category')
    # Build a graph for spots across multiple slices

    adata.obs['timepoint'] = pd.Categorical(adata.obs['timepoint'], categories=adata_name_list, ordered=True)
    adata.obs['timepoint_numeric'] = adata.obs['timepoint'].cat.codes
    loc_tp = np.array(adata.obs['timepoint_numeric']).astype('int')

    loc_xy = adata.obsm['spatial']
    loc_xy_scaled = np.zeros(loc_xy.shape, dtype=np.float64)
    for i in range(len(adata_name_list)):
        scaler = StandardScaler()
        loc_xy_tmp = loc_xy[loc_tp == i, :]
        loc_xy_tmp = scaler.fit_transform(loc_xy_tmp)
        loc_xy_scaled[loc_tp == i, :] = loc_xy_tmp

    loc_tp = loc_tp[:, np.newaxis]
    loc = np.concatenate((loc_xy_scaled, loc_tp), axis=1)
    loc = pd.DataFrame(loc)
    loc.index = adata.obs.index
    loc.columns = ['x', 'y', 'z']

    if temporal_gap is None:
        # The first adata in adata_list is used as a reference for computing cutoff radius of spots
        loc_ref = loc[loc['z']==0]
        # pair_dist_ref = pairwise_distances(loc_ref)
        # min_dist_ref = np.sort(np.unique(pair_dist_ref), axis=None)[1]
        # temporal_gap = min_dist_ref * scale_factor
        # min_dist_ref = distances[:, 1].min()
        loc_ref_xy = loc_ref[['x', 'y']].values
        nbrs = NearestNeighbors(n_neighbors=6).fit(loc_ref_xy)
        distances, _ = nbrs.kneighbors(loc_ref_xy)
        nn_dist = distances[:, 1:6]
        median_dist_ref = np.median(nn_dist)
        temporal_gap = median_dist_ref * temporal_scale
        print(
                f"median_dist_ref = {median_dist_ref:.6f}, "
                f"scale_factor = {temporal_scale}, "
                f"rad_cutoff = {temporal_gap:.6f}"
            )
        loc_tp_scaled = np.zeros(loc.shape[0])
        for i in range(len(adata_name_list)):
            loc_tp_scaled[loc['z']==i] = temporal_gap * i
    else:
        loc_tp_scaled = loc['z'] * temporal_gap

    loc_tp_scaled = np.asarray(loc_tp_scaled).reshape(-1, 1)
    loc_scaled = np.concatenate([loc_xy_scaled, loc_tp_scaled], axis=1)
    loc_scaled = pd.DataFrame(loc_scaled, index=loc.index, columns=['x', 'y', 'z'])
    adata.obsm['loc_scaled'] = loc_scaled.values

    if mode == 'KNN':
        adj_m1 = generate_adj_mat(adata, include_self=False, n=k_cutoff-1, spatial="loc_scaled")
        # adj_m1 = graph_computing(adata.obsm['spatial'], n=n)
    else:
        adj_m1 = generate_adj_mat_1(adata, dmax, spatial="loc_scaled")
    adj_m1 = sp.coo_matrix(adj_m1)

    # Store original adjacency matrix (without diagonal entries) for later
    adj_m1 = adj_m1 - sp.dia_matrix((adj_m1.diagonal()[np.newaxis, :], [0]), shape=adj_m1.shape)
    adj_m1.eliminate_zeros()

    # Some preprocessing
    if norm:
        adj_norm_m1 = preprocess_graph(adj_m1)
    else:
        adj_norm_m1 = sparse_mx_to_torch_sparse_tensor(adj_m1)
    adj_m1 = adj_m1 + sp.eye(adj_m1.shape[0])
    # adj_label_m1 = torch.FloatTensor(adj_label_m1.toarray())


    adj_m1 = adj_m1.tocoo()
    shape = adj_m1.shape
    values = adj_m1.data
    indices = np.stack([adj_m1.row, adj_m1.col])
    adj_label_m1 = torch.sparse_coo_tensor(indices, values, shape)

    norm_m1 = adj_m1.shape[0] * adj_m1.shape[0] / float((adj_m1.shape[0] * adj_m1.shape[0] - adj_m1.sum()) * 2)

    # # generate random mask
    # adj_mask = mask_generator(adj_label_m1.to_sparse(), N)

    graph_dict = {
        "adj_norm": adj_norm_m1,
        "adj_label": adj_label_m1.coalesce(),
        "norm_value": norm_m1,
    }
    
    return adata, graph_dict

def generate_adj_mat(adata, include_self=False, n=6, spatial="spatial"):
    """Build a symmetric KNN graph without allocating dense N-by-N arrays."""
    assert spatial in adata.obsm, 'AnnData object should provided spatial information'

    if not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("n must be a non-negative integer")
    n_obs = len(adata)
    n_neighbors = min(n, max(n_obs - 1, 0))
    if n_neighbors:
        nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm='kd_tree')
        nbrs.fit(adata.obsm[spatial])
        # X=None excludes the query point itself, even at duplicate coordinates.
        adj_mat = nbrs.kneighbors_graph(mode='connectivity').astype(np.float32)
        adj_mat = adj_mat.maximum(adj_mat.T)
    else:
        adj_mat = sp.csr_matrix((n_obs, n_obs), dtype=np.float32)
    if include_self:
        adj_mat.setdiag(1)
    adj_mat.eliminate_zeros()
    return adj_mat.tocsr()

def generate_adj_mat_1(adata, max_dist, spatial="spatial"):
    from sklearn import metrics
    assert spatial in adata.obsm, 'AnnData object should provided spatial information'

    dist = metrics.pairwise_distances(adata.obsm[spatial], metric='euclidean')
    adj_mat = dist < max_dist
    adj_mat = adj_mat.astype(np.int64)
    return adj_mat

##### normalze graph
def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)

def preprocess_graph(adj):
    adj_ = adj + sp.eye(adj.shape[0])
    rowsum = np.array(adj_.sum(1))
    degree_mat_inv_sqrt = sp.diags(np.power(rowsum, -0.5).flatten())
    adj_normalized = adj_.dot(degree_mat_inv_sqrt).transpose().dot(degree_mat_inv_sqrt).tocoo()
    return sparse_mx_to_torch_sparse_tensor(adj_normalized)


