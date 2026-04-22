import numpy as np
import networkx as nx
import torch
import torch.nn.functional as F
import json


STUDENTS = {
    0:  {"name": "Alice",   "year": 3, "gpa": 3.8, "dept": "CS",      "dept_id": 0},
    1:  {"name": "Bob",     "year": 2, "gpa": 3.2, "dept": "Math",    "dept_id": 1},
    2:  {"name": "Carol",   "year": 3, "gpa": 3.6, "dept": "CS",      "dept_id": 0},
    3:  {"name": "David",   "year": 1, "gpa": 2.9, "dept": "Physics", "dept_id": 2},
    4:  {"name": "Eva",     "year": 4, "gpa": 3.9, "dept": "CS",      "dept_id": 0},
    5:  {"name": "Frank",   "year": 2, "gpa": 3.1, "dept": "Math",    "dept_id": 1},
    6:  {"name": "Grace",   "year": 3, "gpa": 3.5, "dept": "Physics", "dept_id": 2},
    7:  {"name": "Henry",   "year": 4, "gpa": 3.7, "dept": "CS",      "dept_id": 0},
}

# (u, v, strength, common_courses)
FRIENDSHIPS = [
    (0, 1, 0.8, 3),
    (0, 2, 0.9, 5),
    (0, 4, 0.7, 4),
    (1, 3, 0.6, 2),
    (1, 5, 0.9, 6),
    (2, 4, 0.8, 5),
    (2, 6, 0.5, 1),
    (3, 6, 0.7, 3),
    (4, 7, 0.9, 7),
    (5, 6, 0.6, 2),
    (6, 7, 0.4, 1),
    (0, 7, 0.3, 1),
]

N = len(STUDENTS)
M = len(FRIENDSHIPS)



def build_graph() -> nx.Graph:
    G = nx.Graph()
    for nid, attrs in STUDENTS.items():
        G.add_node(nid, **attrs)
    for u, v, strength, courses in FRIENDSHIPS:
        G.add_edge(u, v, strength=strength, common_courses=courses)
    return G



def compute_adjacency(G: nx.Graph) -> np.ndarray:
    """Binary adjacency matrix A (N x N)."""
    return nx.to_numpy_array(G, dtype=float)


def compute_degree(A: np.ndarray) -> np.ndarray:
    """Degree matrix D (diagonal)."""
    degrees = A.sum(axis=1)
    return np.diag(degrees)


def compute_laplacian(D: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Graph Laplacian L = D - A."""
    return D - A


def compute_incidence(G: nx.Graph) -> np.ndarray:
    """
    Incidence matrix B (N x M).
    B[i,e] = +1 if node i is an endpoint of edge e, else 0.
    (Undirected: both endpoints get +1)
    """
    nodes  = sorted(G.nodes())
    edges  = list(G.edges())
    B = np.zeros((len(nodes), len(edges)))
    node_idx = {n: i for i, n in enumerate(nodes)}
    for j, (u, v) in enumerate(edges):
        B[node_idx[u], j] = 1
        B[node_idx[v], j] = 1
    return B


def all_matrices(G: nx.Graph):
    A = compute_adjacency(G)
    D = compute_degree(A)
    L = compute_laplacian(D, A)
    B = compute_incidence(G)
    return A, D, L, B



def node_feature_matrix() -> torch.Tensor:
    """
    X: (N, 3) — [year, gpa, dept_id]  (raw, unnormalised)
    """
    feats = []
    for nid in range(N):
        s = STUDENTS[nid]
        feats.append([s["year"], s["gpa"], s["dept_id"]])
    X = torch.tensor(feats, dtype=torch.float)
    # Normalise each feature to [0,1]
    X = (X - X.min(0).values) / (X.max(0).values - X.min(0).values + 1e-8)
    return X



def gcn_normalised_adj(A: np.ndarray) -> torch.Tensor:
    """
    Symmetric normalised adjacency with self-loops:
    Ã = A + I
    D̃^{-1/2} · Ã · D̃^{-1/2}
    """
    A_hat = A + np.eye(A.shape[0])
    D_hat = np.diag(A_hat.sum(axis=1))
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(D_hat) + 1e-8))
    A_norm = D_inv_sqrt @ A_hat @ D_inv_sqrt
    return torch.tensor(A_norm, dtype=torch.float)


def two_layer_gcn(X: torch.Tensor, A_norm: torch.Tensor,
                   hidden_dim: int = 8, out_dim: int = 4,
                   seed: int = 42) -> torch.Tensor:
    """
    Manual 2-layer GCN:
      H^(1) = ReLU( Â · X · W1 )
      H^(2) = Â · H^(1) · W2
    Returns final embeddings (N, out_dim).
    """
    torch.manual_seed(seed)
    in_dim = X.shape[1]
    W1 = torch.randn(in_dim,    hidden_dim) * 0.1
    W2 = torch.randn(hidden_dim, out_dim)   * 0.1

    H1 = F.relu(A_norm @ X @ W1)       # (N, hidden_dim)
    H2 = A_norm @ H1 @ W2              # (N, out_dim)
    return H2


def compute_node_embedding(target_node: int = 0):
    """
    Full pipeline: build graph → compute matrices → GCN → node embedding.
    Returns a dict suitable for JSON serialisation.
    """
    G      = build_graph()
    A, D, L, B = all_matrices(G)
    X      = node_feature_matrix()
    A_norm = gcn_normalised_adj(A)
    H      = two_layer_gcn(X, A_norm)

    # Neighbourhood info for computational graph illustration
    neighbours      = list(G.neighbors(target_node))
    two_hop = set()
    for nb in neighbours:
        for nb2 in G.neighbors(nb):
            if nb2 != target_node:
                two_hop.add(nb2)
    two_hop -= set(neighbours)

    return {
        "target_node":    target_node,
        "target_name":    STUDENTS[target_node]["name"],
        "embedding":      H[target_node].tolist(),
        "all_embeddings": H.tolist(),
        "neighbours":     neighbours,
        "two_hop":        list(two_hop),
        "node_names":     {str(k): v["name"] for k, v in STUDENTS.items()},
    }



def full_analysis(target_node: int = 0) -> dict:
    G          = build_graph()
    A, D, L, B = all_matrices(G)
    X          = node_feature_matrix()
    A_norm     = gcn_normalised_adj(A)
    H          = two_layer_gcn(X, A_norm)
    emb_info   = compute_node_embedding(target_node)

    node_data = []
    for nid, attrs in STUDENTS.items():
        node_data.append({
            "ID": nid,
            "Name": attrs["name"],
            "Year": attrs["year"],
            "GPA":  attrs["gpa"],
            "Dept": attrs["dept"],
            "Degree": int(A[nid].sum()),
        })

    edge_data = []
    for u, v, s, c in FRIENDSHIPS:
        edge_data.append({
            "From": STUDENTS[u]["name"],
            "To":   STUDENTS[v]["name"],
            "Strength": s,
            "Common Courses": c,
        })

    return {
        "G":          G,
        "A":          A,
        "D":          D,
        "L":          L,
        "B":          B,
        "X":          X,
        "A_norm":     A_norm,
        "H":          H,
        "node_data":  node_data,
        "edge_data":  edge_data,
        "emb_info":   emb_info,
        "students":   STUDENTS,
        "friendships": FRIENDSHIPS,
    }


if __name__ == "__main__":
    data = full_analysis()
    A, D, L, B = data["A"], data["D"], data["L"], data["B"]
    print("=== Adjacency Matrix ===")
    print(np.array2string(A, precision=0, suppress_small=True))
    print("\n=== Degree Matrix (diagonal) ===")
    print(np.diag(D))
    print("\n=== Laplacian Matrix ===")
    print(np.array2string(L, precision=1))
    print("\n=== Incidence Matrix (first 5 cols) ===")
    print(B[:, :5])
    print("\n=== Node Embeddings (H) ===")
    print(data["H"])
    print("\nNode 0 (Alice) embedding:", data["emb_info"]["embedding"])
