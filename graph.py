import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------
# INPUTS
# ---------------------------------------------------------
# emb_defs      -> (N, D) numpy array
# emb_anchors   -> (M, D) numpy array
# def_labels    -> list of N definition names
# anchor_labels -> list of M anchor names
# threshold     -> similarity cutoff

threshold = 0.6

# ---------------------------------------------------------
# COMPUTE COSINE SIMILARITY
# ---------------------------------------------------------
sims = cosine_similarity(emb_defs, emb_anchors)  # (N, M)

# ---------------------------------------------------------
# BUILD GRAPH
# ---------------------------------------------------------
G = nx.Graph()

# Add nodes
for d in def_labels:
    G.add_node(d, bipartite=0)

for a in anchor_labels:
    G.add_node(a, bipartite=1)

# Add edges above threshold
for i, d in enumerate(def_labels):
    for j, a in enumerate(anchor_labels):
        if sims[i, j] >= threshold:
            G.add_edge(d, a, weight=sims[i, j])

# ---------------------------------------------------------
# POSITION NODES (Clean Left/Right Layout)
# ---------------------------------------------------------
pos = {}

# Definitions on left
for i, d in enumerate(def_labels):
    pos[d] = (0, -i)

# Anchors on right
for j, a in enumerate(anchor_labels):
    pos[a] = (1, -j)

# ---------------------------------------------------------
# DRAW
# ---------------------------------------------------------
plt.figure(figsize=(8, 10))

# Node colors (grayscale)
def_nodes = [n for n, d in G.nodes(data=True) if d["bipartite"] == 0]
anchor_nodes = [n for n, d in G.nodes(data=True) if d["bipartite"] == 1]

nx.draw_networkx_nodes(G, pos,
                       nodelist=def_nodes,
                       node_color="lightgray",
                       node_size=500)

nx.draw_networkx_nodes(G, pos,
                       nodelist=anchor_nodes,
                       node_color="black",
                       node_size=700)

# Edge thickness scaled by similarity
edges = G.edges(data=True)
edge_widths = [4 * d["weight"] for (_, _, d) in edges]

nx.draw_networkx_edges(G, pos,
                       width=edge_widths,
                       edge_color="gray")

nx.draw_networkx_labels(G, pos,
                        font_size=8,
                        font_color="black")

plt.axis("off")
plt.tight_layout()
plt.savefig("bipartite_similarity_graph.png", dpi=300)
plt.show()