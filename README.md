# Lab 8: Social Network GNN & Neural Machine Translation

This repository contains the complete implementation for **Lab 8**, which explores two advanced pillars of modern Artificial Intelligence: **Relational Deep Learning** (via Graph Neural Networks) and **Sequence-to-Sequence Modeling** (via Neural Machine Translation).

---

## 1. Social Network Analysis with GNN

This module focuses on the "Social Network GNN Lab," which transforms student demographic and friendship data into high-dimensional embeddings using a Graph Convolutional Network (GCN).

### 📐 Mathematical Graph Representation
Before the neural network processes the data, the social structure is decomposed into fundamental matrices to capture the network's topology:
* **Adjacency Matrix (A)**: Represents direct connections where $A_{ij} = 1$ if student $i$ and $j$ are friends.
* **Degree Matrix (D)**: A diagonal matrix where $D_{ii}$ represents the total number of friends for student $i$.
* **Laplacian Matrix (L)**: Calculated as $L = D - A$. This matrix is critical for understanding graph connectivity and spectral properties.
* **Incidence Matrix (B)**: A relationship matrix between nodes and edges, where $B_{ie} = 1$ if node $i$ is an endpoint of edge $e$.

### 🧠 GCN Architecture & Message Passing
The project implements a manual **2-layer Graph Convolutional Network** in PyTorch:
1.  **Feature Normalization**: Node features (Year, GPA, Dept) are normalized to $[0,1]$.
2.  **Symmetric Normalization**: The adjacency matrix is modified with self-loops ($\tilde{A} = A + I$) and normalized as $\tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2}$ to prevent gradient explosion.
3.  **Aggregation**: Each layer aggregates features from the neighborhood. A 2-layer depth allows each node to "learn" from its 2-hop neighborhood (friends of friends).

### 📟 Cyber-Terminal Dashboard
The frontend (`app_social_gnn.py`) uses a specialized "Cyber-Terminal" aesthetic to visualize these complex relationships:
* [cite_start]**Topology Blueprint**: Interactive visualization of the student network[cite: 1].
* [cite_start]**Computational Graph**: Shows the specific message-passing flow for a selected target node[cite: 1].
* [cite_start]**Embedding Analysis**: Heatmaps showing cosine similarity between student vectors to identify social clusters[cite: 1].

---

## 2. Neural Machine Translation (NMT)

The NMT module implements an English-to-Hindi translation system, comparing standard recurrent architectures with modern attention mechanisms.

### 🔄 Architecture Comparison
The script (`machine_translation.py`) builds and trains two distinct models:
* **Vanilla Encoder-Decoder**: A standard LSTM Seq2Seq model that relies on a single fixed-length context vector to summarize the entire input sentence.
* **Bahdanau Attention Model**: Implements an attention layer that allows the decoder to "attend" to specific input words at each step of the translation, significantly improving accuracy for longer sentences.

### 📊 Training Workflow
* **Data Preparation**: Includes `<start>` and `<end>` tokenization and sequence padding.
* **Evaluation**: The system generates a `model_comparison.png` file, providing a side-by-side analysis of loss and accuracy curves for both models.

---

## 🚀 Setup and Execution Instructions

### Step 1: Environment Configuration
Ensure you have Python 3.8+ installed. It is recommended to use a virtual environment.

### Step 2: Install Dependencies
Install the required libraries using the provided `requirements.txt`:
```bash
pip install -r requirements.txt
```
*Note: This will install PyTorch (GNN), TensorFlow (NMT), NetworkX, and Streamlit.*

### Step 3: Run the Social Network GNN Dashboard
Launch the interactive terminal to explore the graph embeddings:
```bash
streamlit run app_social_gnn.py
```

### Step 4: Run Machine Translation Training
Execute the NMT script to train the models and generate the performance comparison:
```bash
python machine_translation.py
```

---

## 📁 Project Files Description
* **`social_network_gnn.py`**: The backend engine for graph mathematics and GCN implementation.
* [cite_start]**`app_social_gnn.py`**: The Streamlit-based "Cyber-Terminal" frontend[cite: 1].
* **`machine_translation.py`**: The training pipeline for English-Hindi translation models.
* **`requirements.txt`**: List of all required Python packages.
```
