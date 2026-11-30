import numpy as np
import scipy.sparse as sp
import torch


def encode_onehot(labels):
    classes = set(labels)
    classes_dict = {c: np.identity(len(classes))[i, :] for i, c in
                    enumerate(classes)}
    labels_onehot = np.array(list(map(classes_dict.get, labels)),
                             dtype=np.int32)
    return labels_onehot


def load_data(path="../data/cora/", dataset="cora", rewiring_prob=0.0,
              rewire_method="maslov_sneppen"):
    """Load citation network dataset and optionally apply edge rewiring."""
    print('Loading {} dataset...'.format(dataset))

    idx_features_labels = np.genfromtxt("{}{}.content".format(path, dataset),
                                        dtype=np.dtype(str))
    features = sp.csr_matrix(idx_features_labels[:, 1:-1], dtype=np.float32)
    labels = encode_onehot(idx_features_labels[:, -1])

    # build graph
    idx = np.array(idx_features_labels[:, 0], dtype=np.int32)
    idx_map = {j: i for i, j in enumerate(idx)}
    edges_unordered = np.genfromtxt("{}{}.cites".format(path, dataset),
                                    dtype=np.int32)
    edges = np.array(list(map(idx_map.get, edges_unordered.flatten())),
                     dtype=np.int32).reshape(edges_unordered.shape)
    adj = sp.coo_matrix((np.ones(edges.shape[0]), (edges[:, 0], edges[:, 1])),
                        shape=(labels.shape[0], labels.shape[0]),
                        dtype=np.float32)

    # build symmetric undirected adjacency matrix (remove self-loops before rewiring)
    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    adj.setdiag(0)
    adj.eliminate_zeros()

    if rewiring_prob > 0.0:
        adj = rewire_edges(adj, rewiring_prob=rewiring_prob, method=rewire_method)

    # Original paper contiguous splits (replace with Planetoid masks if using ind.cora.*)
    idx_train = range(140)
    idx_val = range(200, 500)
    idx_test = range(500, 1500)

    features = normalize(features)

    # Symmetric Normalization (Kipf & Welling): D_tilde^{-1/2} (A + I) D_tilde^{-1/2}
    adj = adj + sp.eye(adj.shape[0])
    adj = normalize_symmetric(adj)

    features = torch.FloatTensor(np.array(features.todense()))
    labels = torch.LongTensor(np.where(labels)[1])
    adj = sparse_mx_to_torch_sparse_tensor(adj)

    idx_train = torch.LongTensor(idx_train)
    idx_val = torch.LongTensor(idx_val)
    idx_test = torch.LongTensor(idx_test)

    return adj, features, labels, idx_train, idx_val, idx_test


def rewire_edges(adj, rewiring_prob=1.0, method="maslov_sneppen", max_attempts_factor=20):
    """
    Perturbs an undirected binary scipy sparse adjacency matrix (without self-loops).
    - 'maslov_sneppen': Degree-preserving double-edge swaps (u,v),(x,y) -> (u,y),(x,v).
    - 'uniform': Uniform random edge replacement preserving total edge count.
    """
    if rewiring_prob <= 0.0:
        return adj

    num_nodes = adj.shape[0]
    adj_upper = sp.triu(adj, k=1).tocoo()
    edge_list = list(zip(adj_upper.row.tolist(), adj_upper.col.tolist()))
    num_edges = len(edge_list)

    if num_edges < 2:
        return adj

    edge_set = set((min(u, v), max(u, v)) for u, v in edge_list)
    num_swaps = int(round(num_edges * rewiring_prob))

    if method == "maslov_sneppen":
        swaps_done = 0
        attempts = 0
        max_attempts = max(num_swaps * max_attempts_factor, 1000)

        while swaps_done < num_swaps and attempts < max_attempts:
            attempts += 1
            idx1 = np.random.randint(0, num_edges)
            idx2 = np.random.randint(0, num_edges)
            if idx1 == idx2:
                continue

            u, v = edge_list[idx1]
            x, y = edge_list[idx2]

            # Randomly orient endpoints so swaps are unbiased
            if np.random.rand() < 0.5:
                x, y = y, x

            # Ensure 4 distinct vertices (no self-loops)
            if u == x or u == y or v == x or v == y:
                continue

            cand1 = (min(u, y), max(u, y))
            cand2 = (min(x, v), max(x, v))

            # Reject if either candidate edge already exists (no multi-edges)
            if cand1 in edge_set or cand2 in edge_set:
                continue

            old1 = (min(u, v), max(u, v))
            old2 = (min(x, y), max(x, y))

            edge_set.remove(old1)
            edge_set.remove(old2)
            edge_set.add(cand1)
            edge_set.add(cand2)

            edge_list[idx1] = cand1
            edge_list[idx2] = cand2
            swaps_done += 1

        print(f"Maslov-Sneppen rewiring: completed {swaps_done}/{num_swaps} degree-preserving swaps.")

    elif method == "uniform":
        idx_to_remove = np.random.choice(num_edges, size=min(num_swaps, num_edges), replace=False)
        for idx in idx_to_remove:
            u, v = edge_list[idx]
            edge_set.discard((min(u, v), max(u, v)))

        while len(edge_set) < num_edges:
            u = np.random.randint(0, num_nodes)
            v = np.random.randint(0, num_nodes)
            if u != v:
                edge_set.add((min(u, v), max(u, v)))

        print(f"Uniform rewiring: replaced {len(idx_to_remove)}/{num_edges} edges.")
    else:
        raise ValueError(f"Unknown rewire_method: {method}")

    if len(edge_set) == 0:
        return sp.coo_matrix((num_nodes, num_nodes), dtype=np.float32)

    rows, cols = zip(*edge_set)
    rows = np.array(rows, dtype=np.int32)
    cols = np.array(cols, dtype=np.int32)
    all_rows = np.concatenate([rows, cols])
    all_cols = np.concatenate([cols, rows])
    data = np.ones(len(all_rows), dtype=np.float32)

    return sp.coo_matrix((data, (all_rows, all_cols)),
                         shape=(num_nodes, num_nodes), dtype=np.float32)


def normalize(mx):
    """Row-normalize sparse matrix (Used for features)"""
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx


def normalize_symmetric(mx):
    """Symmetrically normalize sparse matrix (Used for adjacency)"""
    rowsum = np.array(mx.sum(1))
    r_inv_sqrt = np.power(rowsum, -0.5).flatten()
    r_inv_sqrt[np.isinf(r_inv_sqrt)] = 0.
    r_mat_inv_sqrt = sp.diags(r_inv_sqrt)
    mx = mx.dot(r_mat_inv_sqrt).transpose().dot(r_mat_inv_sqrt)
    return mx


def accuracy(output, labels):
    preds = output.max(1)[1].type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    return correct / len(labels)


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)
