import sys, os
sys.path.insert(0, ".")

import streamlit as st
import numpy as np
import pandas as pd
import torch
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.patches import FancyArrowPatch
import warnings
warnings.filterwarnings("ignore")

from social_network_gnn import full_analysis, STUDENTS, FRIENDSHIPS, N


st.set_page_config(
    page_title="Social Network GNN",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=Syne:wght@400;600;700;800&display=swap');

  html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
  }

  .main .block-container {
    padding: 1.2rem 2rem 2rem 2rem;
    max-width: 1400px;
  }

  /* ── Hero banner ── */
  .hero {
    background: linear-gradient(135deg, #0f0f1a 0%, #1a1035 50%, #0d1f2d 100%);
    border: 1px solid #2a2a4a;
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
  }
  .hero::before {
    content: '';
    position: absolute;
    top: -40px; right: -40px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(99,102,241,0.18) 0%, transparent 70%);
    border-radius: 50%;
  }
  .hero-title {
    font-size: 2.1rem;
    font-weight: 800;
    color: #f0f0ff;
    margin: 0;
    letter-spacing: -0.5px;
  }
  .hero-sub {
    color: #8b8bcc;
    font-size: 0.92rem;
    margin-top: 6px;
    font-family: 'DM Mono', monospace;
  }
  .hero-badge {
    display: inline-block;
    background: rgba(99,102,241,0.2);
    border: 1px solid rgba(99,102,241,0.5);
    color: #a5b4fc;
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    padding: 3px 10px;
    border-radius: 20px;
    margin-right: 6px;
    margin-top: 10px;
  }

  /* ── Section cards ── */
  .section-card {
    background: #111120;
    border: 1px solid #1e1e38;
    border-radius: 12px;
    padding: 20px 22px;
    margin-bottom: 16px;
  }
  .section-title {
    font-size: 1.0rem;
    font-weight: 700;
    color: #c7c7ff;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .section-title .num {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white;
    font-size: 0.7rem;
    font-weight: 700;
    border-radius: 50%;
    width: 22px; height: 22px;
    display: inline-flex; align-items: center; justify-content: center;
  }

  /* ── Stat pills ── */
  .stat-row { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 12px; }
  .stat-pill {
    background: #1a1a30;
    border: 1px solid #2a2a50;
    border-radius: 8px;
    padding: 10px 18px;
    min-width: 110px;
    text-align: center;
  }
  .stat-num { font-size: 1.6rem; font-weight: 800; color: #818cf8; font-family: 'DM Mono', monospace; }
  .stat-lbl { font-size: 0.72rem; color: #5a5a8a; margin-top: 2px; text-transform: uppercase; letter-spacing: 0.5px; }

  /* ── Feature tags ── */
  .feat-tag {
    display: inline-block;
    background: #1a1a2e;
    border: 1px solid #2d2d55;
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 0.78rem;
    font-family: 'DM Mono', monospace;
    color: #9090cc;
    margin: 3px;
  }
  .feat-tag.node { border-color: #4f46e5; color: #818cf8; }
  .feat-tag.edge { border-color: #059669; color: #34d399; }

  /* ── Matrix display ── */
  .matrix-wrap {
    background: #0a0a14;
    border: 1px solid #1a1a30;
    border-radius: 8px;
    padding: 14px 16px;
    overflow-x: auto;
    font-family: 'DM Mono', monospace;
    font-size: 0.78rem;
    color: #7dd3fc;
    line-height: 1.6;
  }
  .matrix-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    color: #4a4a7a;
    margin-bottom: 6px;
    text-transform: uppercase;
    letter-spacing: 1px;
  }

  /* ── Embedding vector ── */
  .emb-val {
    display: inline-block;
    background: #0d1f2d;
    border: 1px solid #1a3a50;
    border-radius: 6px;
    padding: 8px 14px;
    font-family: 'DM Mono', monospace;
    font-size: 0.85rem;
    color: #38bdf8;
    margin: 4px;
  }

  /* ── Tabs ── */
  .stTabs [data-baseweb="tab-list"] {
    background: #0a0a14;
    border-radius: 10px 10px 0 0;
    gap: 0;
    border-bottom: 1px solid #1e1e38;
  }
  .stTabs [data-baseweb="tab"] {
    font-family: 'Syne', sans-serif;
    font-weight: 600;
    font-size: 0.82rem;
    color: #5a5a8a;
    padding: 10px 20px;
    border-radius: 8px 8px 0 0;
    letter-spacing: 0.3px;
  }
  .stTabs [aria-selected="true"] {
    background: #1a1a30 !important;
    color: #818cf8 !important;
  }

  /* ── Sidebar ── */
  [data-testid="stSidebar"] {
    background: #080812;
    border-right: 1px solid #1a1a30;
  }
  [data-testid="stSidebar"] * { color: #9090cc !important; }

  /* Streamlit tables */
  .stDataFrame { border-radius: 8px; overflow: hidden; }
  div[data-testid="stTable"] table { font-family: 'DM Mono', monospace; font-size: 0.78rem; }

  /* Scrollbar */
  ::-webkit-scrollbar { width: 6px; height: 6px; }
  ::-webkit-scrollbar-track { background: #0a0a14; }
  ::-webkit-scrollbar-thumb { background: #2a2a50; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data(target=0):
    return full_analysis(target)


DEPT_COLORS  = {"CS": "#6366f1", "Math": "#059669", "Physics": "#f59e0b"}
YEAR_SIZES   = {1: 600, 2: 800, 3: 1000, 4: 1200}

def dept_color(nid):
    return DEPT_COLORS.get(STUDENTS[nid]["dept"], "#888")


def fig_dark():
    fig, ax = plt.subplots(facecolor="#0a0a14")
    ax.set_facecolor("#0a0a14")
    return fig, ax

def format_matrix_str(M: np.ndarray, decimals=1) -> str:
    rows = []
    for row in M:
        vals = "  ".join(f"{v:+.{decimals}f}" if v != 0 else f"{'·':>6}" for v in row)
        rows.append(f"[ {vals} ]")
    return "\n".join(rows)



def plot_graph(G, target_node=None, highlight_neighbours=False, figsize=(9, 6)):
    fig, ax = fig_dark()
    pos = nx.spring_layout(G, seed=7, k=1.8)

    # Edge widths by strength
    strengths = [G[u][v]["strength"] for u, v in G.edges()]
    edge_widths = [1 + 3.5 * s for s in strengths]

    nx.draw_networkx_edges(
        G, pos, ax=ax,
        edge_color=[f"rgba(130,130,220,{s*0.7})" if s < 0.8 else "#6366f1"
                    for s in strengths],
        width=edge_widths, alpha=0.5,
    )

    node_colors = [dept_color(n) for n in G.nodes()]
    node_sizes  = [YEAR_SIZES[STUDENTS[n]["year"]] for n in G.nodes()]

    if target_node is not None and highlight_neighbours:
        nbs = set(G.neighbors(target_node))
        node_colors = []
        for n in G.nodes():
            if n == target_node:
                node_colors.append("#f43f5e")
            elif n in nbs:
                node_colors.append("#fbbf24")
            else:
                node_colors.append(dept_color(n))

    nx.draw_networkx_nodes(G, pos, ax=ax,
                            node_color=node_colors,
                            node_size=node_sizes,
                            edgecolors="#ffffff22", linewidths=1.5)
    nx.draw_networkx_labels(G, pos, ax=ax,
                             labels={n: STUDENTS[n]["name"] for n in G.nodes()},
                             font_size=8, font_color="#e0e0ff", font_weight="bold")

    # Edge weight labels
    edge_labels = {(u, v): f"{G[u][v]['strength']:.1f}" for u, v in G.edges()}
    nx.draw_networkx_edge_labels(G, pos, ax=ax, edge_labels=edge_labels,
                                  font_size=6.5, font_color="#7070aa",
                                  bbox=dict(alpha=0))

    # Legend
    patches = [mpatches.Patch(color=c, label=d) for d, c in DEPT_COLORS.items()]
    ax.legend(handles=patches, loc="upper left", fontsize=8,
               facecolor="#0a0a14", edgecolor="#2a2a50",
               labelcolor="#9090cc", framealpha=0.9)

    ax.set_title("University Friend Network", color="#c7c7ff",
                  fontsize=13, fontweight="bold", pad=12)
    ax.axis("off")
    plt.tight_layout()
    return fig



def plot_matrix_heatmap(M: np.ndarray, title: str, cmap="Blues",
                         fmt=".0f", figsize=(5.5, 4.5)):
    fig, ax = fig_dark()
    im = ax.imshow(M, cmap=cmap, aspect="auto",
                    interpolation="nearest", vmin=M.min(), vmax=max(M.max(), 1))

    labels = [STUDENTS[i]["name"][:3] for i in range(M.shape[0])]
    ax.set_xticks(range(M.shape[1]))
    ax.set_yticks(range(M.shape[0]))
    if M.shape[1] <= 12:
        ax.set_xticklabels(labels[:M.shape[1]], color="#9090cc", fontsize=7, rotation=40, ha="right")
    if M.shape[0] <= 12:
        ax.set_yticklabels(labels, color="#9090cc", fontsize=7)

    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if abs(v) > 0.01:
                ax.text(j, i, f"{v:{fmt}}", ha="center", va="center",
                        fontsize=6.5, color="#ffffff" if abs(v) > M.max()*0.6 else "#aaaaff",
                        fontfamily="monospace")

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.ax.yaxis.set_tick_params(color="#5a5a8a")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#5a5a8a", fontsize=7)

    ax.set_title(title, color="#c7c7ff", fontsize=11, fontweight="bold", pad=10)
    ax.tick_params(colors="#5a5a8a")
    for spine in ax.spines.values():
        spine.set_edgecolor("#1e1e38")
    plt.tight_layout()
    return fig



def plot_computational_graph(target_node: int, G: nx.Graph):
    fig, ax = fig_dark()
    neighbours = list(G.neighbors(target_node))
    two_hop = set()
    for nb in neighbours:
        for nb2 in G.neighbors(nb):
            if nb2 != target_node and nb2 not in neighbours:
                two_hop.add(nb2)

    # Positions: concentric rings
    pos = {}
    pos[target_node] = (0, 0)
    for i, nb in enumerate(neighbours):
        angle = 2 * np.pi * i / max(len(neighbours), 1)
        pos[nb] = (1.6 * np.cos(angle), 1.6 * np.sin(angle))
    for i, nb2 in enumerate(sorted(two_hop)):
        angle = 2 * np.pi * i / max(len(two_hop), 1) + np.pi / max(len(two_hop), 1)
        pos[nb2] = (3.0 * np.cos(angle), 3.0 * np.sin(angle))

    def draw_node(nid, color, size, label_color="#ffffff"):
        x, y = pos[nid]
        circle = plt.Circle((x, y), size, color=color, zorder=4,
                              linewidth=2, edgecolor="#ffffff33")
        ax.add_patch(circle)
        ax.text(x, y, STUDENTS[nid]["name"], ha="center", va="center",
                fontsize=7.5, color=label_color, fontweight="bold", zorder=5)
        ax.text(x, y - size - 0.12, f"d={G.degree(nid)}", ha="center",
                fontsize=6, color="#6060aa", zorder=5)

    # Draw edges (2-hop → 1-hop)
    for nb2 in two_hop:
        for nb in neighbours:
            if G.has_edge(nb2, nb):
                x0, y0 = pos[nb2]; x1, y1 = pos[nb]
                ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                             arrowprops=dict(arrowstyle="->,head_width=0.25,head_length=0.15",
                                             color="#334466", lw=1.2))

    # 1-hop → target
    for nb in neighbours:
        x0, y0 = pos[nb]; x1, y1 = pos[target_node]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                     arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.18",
                                     color="#6366f1", lw=1.8))
        # Label aggregation
        mid = ((x0 + x1) / 2, (y0 + y1) / 2)
        ax.text(*mid, "⊕", fontsize=10, color="#818cf8", ha="center", va="center", zorder=6)

    # Draw circles
    for nb2 in two_hop:
        draw_node(nb2, "#1a3a1a", 0.28, "#34d399")
    for nb in neighbours:
        draw_node(nb, "#1e1e50", 0.34, "#818cf8")
    draw_node(target_node, "#6366f1", 0.44, "#ffffff")

    # Ring labels
    ax.text(0, -0.55, "Layer 2\n(Target)", ha="center", color="#c7c7ff",
            fontsize=7.5, style="italic")
    if neighbours:
        angle = np.pi / 6
        r = 1.6
        ax.text(r*np.cos(angle)+0.1, r*np.sin(angle)+0.5, "Layer 1\n(1-hop)", ha="center",
                color="#818cf8", fontsize=7.5, style="italic")
    if two_hop:
        r = 3.0
        ax.text(r*np.cos(angle)+0.1, r*np.sin(angle)+0.4, "Layer 0\n(2-hop)", ha="center",
                color="#34d399", fontsize=7.5, style="italic")

    name = STUDENTS[target_node]["name"]
    ax.set_title(f"Computational Graph — GCN for Node '{name}'",
                  color="#c7c7ff", fontsize=11, fontweight="bold", pad=12)
    ax.set_xlim(-4, 4.5); ax.set_ylim(-4, 4.5)
    ax.set_aspect("equal"); ax.axis("off")
    plt.tight_layout()
    return fig



def plot_embeddings(H: torch.Tensor):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor="#0a0a14")

    # Left: heatmap of all embeddings
    ax = axes[0]; ax.set_facecolor("#0a0a14")
    emb = H.detach().numpy()
    im = ax.imshow(emb, cmap="coolwarm", aspect="auto")
    ax.set_yticks(range(N))
    ax.set_yticklabels([STUDENTS[i]["name"] for i in range(N)],
                        color="#9090cc", fontsize=8)
    ax.set_xticks(range(emb.shape[1]))
    ax.set_xticklabels([f"dim {i}" for i in range(emb.shape[1])],
                        color="#9090cc", fontsize=8)
    ax.set_title("Node Embedding Matrix H", color="#c7c7ff", fontsize=10, fontweight="bold")
    for i in range(emb.shape[0]):
        for j in range(emb.shape[1]):
            ax.text(j, i, f"{emb[i,j]:.3f}", ha="center", va="center",
                    fontsize=6.5, color="#ffffff", fontfamily="monospace")
    plt.colorbar(im, ax=ax, shrink=0.8).ax.yaxis.set_tick_params(color="#5a5a8a")
    for spine in ax.spines.values(): spine.set_edgecolor("#1e1e38")

    # Right: bar chart for each node's embedding norm
    ax2 = axes[1]; ax2.set_facecolor("#0a0a14")
    norms = [float(H[i].norm()) for i in range(N)]
    names = [STUDENTS[i]["name"] for i in range(N)]
    colors = [dept_color(i) for i in range(N)]
    bars = ax2.barh(names, norms, color=colors, edgecolor="#ffffff11", height=0.6)
    ax2.set_xlabel("Embedding L2-Norm", color="#9090cc", fontsize=8)
    ax2.set_title("Per-node Embedding Magnitude", color="#c7c7ff", fontsize=10, fontweight="bold")
    ax2.tick_params(colors="#9090cc", labelsize=8)
    ax2.set_facecolor("#0a0a14")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#1e1e38")
        spine.set_visible(False)
    ax2.xaxis.grid(True, color="#1e1e38", linewidth=0.8)
    for bar, v in zip(bars, norms):
        ax2.text(v + 0.0001, bar.get_y() + bar.get_height()/2,
                  f"{v:.4f}", va="center", ha="left", fontsize=7,
                  color="#9090cc", fontfamily="monospace")

    plt.tight_layout()
    return fig



with st.sidebar:
    st.markdown("### ⚙️ Controls")
    target_node = st.selectbox(
        "Target node for embedding",
        options=list(STUDENTS.keys()),
        format_func=lambda i: f"{STUDENTS[i]['name']} (Node {i})",
        index=0,
    )
    st.markdown("---")
    st.markdown("### 📐 Graph Stats")
    G0 = nx.Graph()
    for nid, attrs in STUDENTS.items():  G0.add_node(nid, **attrs)
    for u, v, s, c in FRIENDSHIPS:      G0.add_edge(u, v, strength=s, common_courses=c)
    st.markdown(f"""
    - **Nodes:** {G0.number_of_nodes()}
    - **Edges:** {G0.number_of_edges()}
    - **Avg degree:** {np.mean([d for _, d in G0.degree()]):.2f}
    - **Density:** {nx.density(G0):.3f}
    - **Diameter:** {nx.diameter(G0)}
    - **Clustering:** {nx.average_clustering(G0):.3f}
    """)
    st.markdown("---")
    st.markdown("### 🎨 Legend")
    for dept, color in {"CS": "#6366f1", "Math": "#059669", "Physics": "#f59e0b"}.items():
        st.markdown(
            f'<span style="background:{color};padding:2px 10px;border-radius:4px;'
            f'color:#fff;font-size:0.8rem;font-weight:600">{dept}</span>',
            unsafe_allow_html=True,
        )
    st.markdown("<br>Node size ∝ Year of study", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### 🛠 Tools")
    st.code("NetworkX\nPyTorch\nMatplotlib\nSeaborn", language="text")


st.markdown("""
<div class="hero">
  <div class="hero-title">🕸️ Social Network Analysis + GCN</div>
  <div class="hero-sub">University Friend Network — Graph Neural Network Node Embeddings</div>
  <div style="margin-top:10px">
    <span class="hero-badge">NetworkX</span>
    <span class="hero-badge">PyTorch GCN</span>
    <span class="hero-badge">Bahdanau Attention</span>
    <span class="hero-badge">8 Nodes · 12 Edges</span>
  </div>
</div>
""", unsafe_allow_html=True)

# Load
data = load_data(target_node)
G = data["G"]
A, D, L, B = data["A"], data["D"], data["L"], data["B"]
H = data["H"]
emb_info = data["emb_info"]


st.markdown("""
<div class="stat-row">
  <div class="stat-pill"><div class="stat-num">8</div><div class="stat-lbl">Nodes</div></div>
  <div class="stat-pill"><div class="stat-num">12</div><div class="stat-lbl">Edges</div></div>
  <div class="stat-pill"><div class="stat-num">3</div><div class="stat-lbl">Departments</div></div>
  <div class="stat-pill"><div class="stat-num">3</div><div class="stat-lbl">Node Features</div></div>
  <div class="stat-pill"><div class="stat-num">2</div><div class="stat-lbl">Edge Features</div></div>
  <div class="stat-pill"><div class="stat-num">4-d</div><div class="stat-lbl">Embedding dim</div></div>
</div>
""", unsafe_allow_html=True)


t1, t2, t3, t4, t5 = st.tabs([
    "🌐 Graph",
    "🔢 Matrices",
    "🧠 Node Embedding",
    "📊 Data Tables",
    "📖 Theory"
])

with t1:
    st.markdown("""
    <div class="section-card">
      <div class="section-title"><span class="num">1</span> Nodes & Edges</div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns([3, 2])
    with c1:
        fig_g = plot_graph(G, target_node, highlight_neighbours=True)
        st.pyplot(fig_g, use_container_width=True)
    with c2:
        st.markdown("**Node Features** (per student):")
        st.markdown("""
        <span class="feat-tag node">year</span>
        <span class="feat-tag node">GPA</span>
        <span class="feat-tag node">department</span>
        """, unsafe_allow_html=True)
        st.markdown("<br>**Edge Features** (per friendship):", unsafe_allow_html=True)
        st.markdown("""
        <span class="feat-tag edge">friendship_strength</span>
        <span class="feat-tag edge">common_courses</span>
        """, unsafe_allow_html=True)
        st.markdown("<br>**Colour coding:**", unsafe_allow_html=True)
        for dept, color in DEPT_COLORS.items():
            st.markdown(f'● <span style="color:{color};font-weight:700">{dept}</span> department', unsafe_allow_html=True)
        st.markdown("**Node size** = Year of study (larger = senior)")
        st.markdown("**Edge width** = Friendship strength")
        st.markdown(f"""
        <br>
        <div class="matrix-wrap">
  Highlighted:
  🔴 {STUDENTS[target_node]['name']} (target)
  🟡 1-hop neighbours
  ⚪ Other nodes
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

with t2:
    st.markdown("""
    <div class="section-card">
      <div class="section-title"><span class="num">3</span> Matrix Representations</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Adjacency Matrix A")
        st.markdown('<div class="matrix-label">A[i,j] = 1 if edge between node i and j</div>',
                     unsafe_allow_html=True)
        fig_a = plot_matrix_heatmap(A, "Adjacency Matrix A  (8×8)", cmap="Purples")
        st.pyplot(fig_a, use_container_width=True)

        st.markdown("#### Degree Matrix D")
        st.markdown('<div class="matrix-label">D = diagonal matrix, D[i,i] = degree(i)</div>',
                     unsafe_allow_html=True)
        fig_d = plot_matrix_heatmap(D, "Degree Matrix D  (8×8)", cmap="Blues")
        st.pyplot(fig_d, use_container_width=True)

    with col2:
        st.markdown("#### Laplacian Matrix L = D - A")
        st.markdown('<div class="matrix-label">L captures graph structure for spectral analysis</div>',
                     unsafe_allow_html=True)
        fig_l = plot_matrix_heatmap(L, "Laplacian Matrix L  (8×8)", cmap="RdBu_r", fmt=".0f")
        st.pyplot(fig_l, use_container_width=True)

        st.markdown("#### Incidence Matrix B")
        st.markdown('<div class="matrix-label">B[i,e] = 1 if node i is endpoint of edge e  (8×12)</div>',
                     unsafe_allow_html=True)
        fig_b = plot_matrix_heatmap(B, "Incidence Matrix B  (8×12)", cmap="Greens", fmt=".0f")
        st.pyplot(fig_b, use_container_width=True)

    # Raw matrix display
    st.markdown("#### Raw Matrix Values")
    mat_choice = st.selectbox("View matrix:", ["Adjacency (A)", "Degree (D)", "Laplacian (L)", "Incidence (B)"])
    mat_map = {"Adjacency (A)": A, "Degree (D)": D, "Laplacian (L)": L, "Incidence (B)": B}
    selected_mat = mat_map[mat_choice]

    mat_html = "<div class='matrix-wrap'>"
    for i, row in enumerate(selected_mat):
        row_str = "  ".join(
            f"<span style='color:#818cf8'>{int(v):+3d}</span>" if v != 0
            else "<span style='color:#2a2a4a'>  ·</span>"
            for v in row
        )
        label = STUDENTS[i]["name"][:5] if i < len(STUDENTS) else ""
        mat_html += f"<span style='color:#4a4a7a;font-size:0.7rem'>{label:>6}</span>  {row_str}<br>"
    mat_html += "</div>"
    st.markdown(mat_html, unsafe_allow_html=True)

    # Properties
    st.markdown("#### Matrix Properties")
    pc1, pc2, pc3, pc4 = st.columns(4)
    eigenvalues = np.linalg.eigvalsh(L)
    with pc1:
        st.metric("Algebraic Connectivity (λ₂)", f"{eigenvalues[1]:.4f}")
    with pc2:
        st.metric("Spectral Radius (λₙ)", f"{eigenvalues[-1]:.4f}")
    with pc3:
        st.metric("Matrix Rank (A)", f"{int(np.linalg.matrix_rank(A))}")
    with pc4:
        st.metric("Frobenius Norm (L)", f"{np.linalg.norm(L):.3f}")


with t3:
    target_name = STUDENTS[target_node]["name"]

    st.markdown(f"""
    <div class="section-card">
      <div class="section-title"><span class="num">4</span> Computational Graph & Node Embedding — {target_name}</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns([3, 2])

    with c1:
        st.markdown("##### Computational Graph (2-layer GCN message passing)")
        fig_cg = plot_computational_graph(target_node, G)
        st.pyplot(fig_cg, use_container_width=True)

    with c2:
        st.markdown("##### GCN Architecture")
        st.markdown("""
        <div class="matrix-wrap">
  2-Layer Graph Convolutional Network
  ─────────────────────────────────
  Layer 0: Raw node features X
           shape: (8, 3)
           [year, GPA, dept_id]

  Norm:    Â = D̃⁻¹²·(A+I)·D̃⁻¹²
           (symmetric normalisation
            with self-loops)

  Layer 1: H¹ = ReLU(Â · X · W₁)
           W₁: (3 → 8)

  Layer 2: H² = Â · H¹ · W₂
           W₂: (8 → 4)

  Output:  h_v ∈ ℝ⁴  (per-node)
  ─────────────────────────────────
  Message Passing (each layer):
    AGG: mean over neighbour feats
    UPD: linear + non-linearity
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"##### Embedding for **{target_name}** (Node {target_node})")
        emb = emb_info["embedding"]
        emb_html = "".join(
            f'<div class="emb-val"><span style="color:#4a4a7a;font-size:0.65rem">dim{i}</span><br>{v:.6f}</div>'
            for i, v in enumerate(emb)
        )
        st.markdown(emb_html, unsafe_allow_html=True)

        # Neighbour info
        nbs = emb_info["neighbours"]
        st.markdown(f"**1-hop neighbours:** {', '.join(STUDENTS[n]['name'] for n in nbs)}")
        two_hop = emb_info["two_hop"]
        st.markdown(f"**2-hop neighbours:** {', '.join(STUDENTS[n]['name'] for n in two_hop)}")

    # Full embedding heatmap
    st.markdown("##### All Node Embeddings (H)")
    fig_emb = plot_embeddings(H)
    st.pyplot(fig_emb, use_container_width=True)

    # Cosine similarity
    st.markdown("##### Embedding Cosine Similarity Matrix")
    H_np = H.detach().numpy()
    H_norm = H_np / (np.linalg.norm(H_np, axis=1, keepdims=True) + 1e-8)
    cos_sim = H_norm @ H_norm.T
    fig_cos = plot_matrix_heatmap(cos_sim, "Cosine Similarity between Node Embeddings",
                                   cmap="viridis", fmt=".2f", figsize=(6, 5))
    st.pyplot(fig_cos, use_container_width=True)


with t4:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 👤 Node Table (Students)")
        df_nodes = pd.DataFrame(data["node_data"])
        st.dataframe(df_nodes, use_container_width=True, hide_index=True)

    with c2:
        st.markdown("#### 🔗 Edge Table (Friendships)")
        df_edges = pd.DataFrame(data["edge_data"])
        st.dataframe(df_edges, use_container_width=True, hide_index=True)

    st.markdown("#### 📊 Node Feature Matrix X (normalised)")
    X_np = data["X"].numpy()
    df_X = pd.DataFrame(X_np,
                          columns=["year (norm)", "GPA (norm)", "dept_id (norm)"],
                          index=[STUDENTS[i]["name"] for i in range(N)])
    st.dataframe(df_X.style.background_gradient(cmap="Purples"), use_container_width=True)

    st.markdown("#### 🧠 Embedding Matrix H")
    H_np2 = H.detach().numpy()
    df_H = pd.DataFrame(H_np2,
                          columns=[f"dim_{i}" for i in range(H_np2.shape[1])],
                          index=[STUDENTS[i]["name"] for i in range(N)])
    st.dataframe(df_H.style.background_gradient(cmap="coolwarm"), use_container_width=True)


with t5:
    st.markdown("### 📖 Theory Reference")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
#### Problem Formulation
**Social Network = Graph G = (V, E)**
- **V** = set of students (nodes)
- **E** = set of friendships (edges)

#### Node Features (X)
Each node v ∈ V has a feature vector:
```
x_v = [year, GPA, dept_id]  ∈ ℝ³
```
Captures student attributes that influence friendship patterns.

#### Edge Features
Each edge (u,v) ∈ E carries:
```
e_uv = [strength, common_courses]  ∈ ℝ²
```

#### Adjacency Matrix A (N×N)
```
A[i,j] = 1  if (i,j) ∈ E
A[i,j] = 0  otherwise
```
Symmetric for undirected graph.

#### Degree Matrix D (N×N)
```
D[i,i] = Σ_j A[i,j]  (degree of node i)
D[i,j] = 0  for i ≠ j
```
        """)

    with col_b:
        st.markdown("""
#### Incidence Matrix B (N×M)
```
B[i,e] = 1  if node i is endpoint of edge e
B[i,e] = 0  otherwise
```
Encodes which nodes participate in which edges.

#### Graph Laplacian L (N×N)
```
L = D - A
```
Properties:
- Symmetric, positive semi-definite
- λ₁ = 0 always (connected graph)
- λ₂ (Fiedler value) measures connectivity
- Used in spectral graph theory

#### GCN Message Passing
At each layer ℓ, every node aggregates neighbour features:
```
h_v^(ℓ) = σ( Σ_{u∈N(v)∪{v}} (1/c_vu) · W^(ℓ) · h_u^(ℓ-1) )
```
Matrix form with symmetric normalisation:
```
H^(ℓ) = σ( D̃⁻¹ᐟ² Ã D̃⁻¹ᐟ² · H^(ℓ-1) · W^(ℓ) )
```
where Ã = A + I  (self-loops added)

**2-layer GCN:**
```
H^(2) = Â · ReLU( Â · X · W₁ ) · W₂
```
Each node's embedding captures its 2-hop neighbourhood.
        """)

    st.markdown("""
---
#### Why Graph Neural Networks for Social Networks?
| Challenge | GNN Solution |
|---|---|
| Node features alone ignore connections | Message passing aggregates neighbour info |
| Variable-degree nodes | Normalised adjacency handles this |
| Long-range dependencies | Deep GCN layers expand receptive field |
| Community detection | Similar nodes cluster in embedding space |
| Link prediction | Dot product of embeddings predicts edges |
| Node classification | MLP head on top of GCN embeddings |
    """)

# Footer
st.markdown("""
<div style="text-align:center;margin-top:32px;padding:16px;border-top:1px solid #1e1e38">
  <span style="font-family:'DM Mono',monospace;font-size:0.72rem;color:#3a3a6a">
    Social Network GNN Lab  ·  NetworkX + PyTorch  ·  Bahdanau-style attention → GCN node embeddings
  </span>
</div>
""", unsafe_allow_html=True)
