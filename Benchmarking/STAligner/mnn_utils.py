import numpy as np
import pandas as pd

from sklearn.neighbors import NearestNeighbors
from annoy import AnnoyIndex
import itertools
import networkx as nx
import hnswlib

#函数用于在多个数据批次（如不同切片或不同实验批次的空间转录组学数据）之间找到互为最近邻（MNN, Mutual Nearest Neighbors）
# Modified from https://github.com/lkmklsmn/insct
def create_dictionary_mnn(adata, use_rep, batch_name, k = 50, save_on_disk = True, approx = True, verbose = 1, iter_comb = None):

    cell_names = adata.obs_names #存储了所有的细胞名（空间点）,AAACAACGAATAGTTC-1类似的序列...

    batch_list = adata.obs[batch_name] #batch_list 会包含每个细胞所属的批次标签
    datasets = []
    datasets_pcs = []
    cells = []
    #从第一个批次（slices）开始,
    for i in batch_list.unique():
        datasets.append(adata[batch_list == i]) #将属于当前批次的细胞数据添加到 datasets 列表中
        datasets_pcs.append(adata[batch_list == i].obsm[use_rep]) #从 adata 中提取与当前批次相关的主成分（STAGATE的低维嵌入）并添加到 datasets_pcs 列表中
        cells.append(cell_names[batch_list == i]) #将当前批次中细胞的名称添加到 cells 列表中

    batch_name_df = pd.DataFrame(np.array(batch_list.unique())) #[0,151507
                                                                # 1,151508
                                                                # 2,151509
                                                                # 3,151510]
    mnns = dict()

    if iter_comb is None:
        iter_comb = list(itertools.combinations(range(len(cells)), 2)) #[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    for comb in iter_comb:
        i = comb[0]
        j = comb[1]
        key_name1 = batch_name_df.loc[comb[0]].values[0] + "_" + batch_name_df.loc[comb[1]].values[0]
        mnns[key_name1] = {} # for multiple-slice setting, the key_names1 can avoid the mnns replaced by previous slice-pair
        if(verbose > 0):
            print('Processing datasets {}'.format((i, j)))

        new = list(cells[j]) #151510的样本名称
        ref = list(cells[i]) #151509的样本名称

        ds1 = adata[new].obsm[use_rep] #adata.loc[new, :].obsm[use_rep],151510的anndata数据
        ds2 = adata[ref].obsm[use_rep] #adata.loc[ref, :].obsm[use_rep],151509的anndata数据
        names1 = new
        names2 = ref
        # if k>1，one point in ds1 may have multiple MNN points in ds2.
        match = mnn(ds1, ds2, names1, names2, knn=k, save_on_disk = save_on_disk, approx = approx)

        G = nx.Graph()
        G.add_edges_from(match)
        node_names = np.array(G.nodes)
        anchors = list(node_names)
        adj = nx.adjacency_matrix(G)
        tmp = np.split(adj.indices, adj.indptr[1:-1])

        for i in range(0, len(anchors)):
            key = anchors[i]
            i = tmp[i]
            names = list(node_names[i])
            mnns[key_name1][key]= names
    return(mnns)

def validate_sparse_labels(Y):
    if not zero_indexed(Y):
        raise ValueError('Ensure that your labels are zero-indexed')
    if not consecutive_indexed(Y):
        raise ValueError('Ensure that your labels are indexed consecutively')


def zero_indexed(Y):
    if min(abs(Y)) != 0:
        return False
    return True


def consecutive_indexed(Y):
    """ Assumes that Y is zero-indexed. """
    n_classes = len(np.unique(Y[Y != np.array(-1)]))
    if max(Y) >= n_classes:
        return False
    return True

#利用 HNSWlib 库对两个数据集 ds1 和 ds2 执行近似最近邻搜索（Approximate Nearest Neighbors, ANN），并返回两个数据集中的最近邻匹配对
def nn_approx(ds1, ds2, names1, names2, knn=50):
    dim = ds2.shape[1] #低维嵌入的维度30
    num_elements = ds2.shape[0] #4226
    p = hnswlib.Index(space='l2', dim=dim)
    p.init_index(max_elements=num_elements, ef_construction=100, M = 16)
    p.set_ef(10)
    p.add_items(ds2)
    ind,  distances = p.knn_query(ds1, k=knn) #使用 p.knn_query() 函数在 ds1 中查找每个样本在 ds2 中的 k=knn 个最近邻
    match = set()
    for a, b in zip(range(ds1.shape[0]), ind):
        for b_i in b:
            match.add((names1[a], names2[b_i]))
    return match


def nn(ds1, ds2, names1, names2, knn=50, metric_p=2):
    # Find nearest neighbors of first dataset.
    nn_ = NearestNeighbors(knn, p=metric_p)
    nn_.fit(ds2)
    ind = nn_.kneighbors(ds1, return_distance=False)

    match = set()
    for a, b in zip(range(ds1.shape[0]), ind):
        for b_i in b:
            match.add((names1[a], names2[b_i]))

    return match


def nn_annoy(ds1, ds2, names1, names2, knn = 20, metric='euclidean', n_trees = 50, save_on_disk = True):
    """ Assumes that Y is zero-indexed. """
    # Build index.
    a = AnnoyIndex(ds2.shape[1], metric=metric)
    if(save_on_disk):
        a.on_disk_build('annoy.index')
    for i in range(ds2.shape[0]):
        a.add_item(i, ds2[i, :])
    a.build(n_trees)

    # Search index.
    ind = []
    for i in range(ds1.shape[0]):
        ind.append(a.get_nns_by_vector(ds1[i, :], knn, search_k=-1))
    ind = np.array(ind)

    # Match.
    match = set()
    for a, b in zip(range(ds1.shape[0]), ind):
        for b_i in b:
            match.add((names1[a], names2[b_i]))

    return match


def mnn(ds1, ds2, names1, names2, knn = 20, save_on_disk = True, approx = True):
    if approx: 
        # Find nearest neighbors in first direction.
        # output KNN point for each point in ds1.  match1 is a set(): (points in names1, points in names2), the size of the set is ds1.shape[0]*knn
        match1 = nn_approx(ds1, ds2, names1, names2, knn=knn)#, save_on_disk = save_on_disk)
        # Find nearest neighbors in second direction.
        match2 = nn_approx(ds2, ds1, names2, names1, knn=knn)#, save_on_disk = save_on_disk)
    else:
        match1 = nn(ds1, ds2, names1, names2, knn=knn)
        match2 = nn(ds2, ds1, names2, names1, knn=knn)
    # Compute mutual nearest neighbors.
    mutual = match1 & set([ (b, a) for a, b in match2 ]) #通过交集来选择出相互最近邻

    return mutual

