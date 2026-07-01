from pathlib import Path
import numpy as np
import graph_tool.all as gt
import matplotlib.cm as cm
import matplotlib.pyplot as plt

fName = "graph_ER_undirected_instanceNo0000_N1000_Nconnected1000_k5.0_k_max_12_k_cutoff_20_SIsimUNDIRECTED20260602160133.npz"
graph_file = Path(
    "/Users/smorel/Repos/SHAREDsimSIundirected/simulation_outputs/"
    "00_sim_SI/SIsimUNDIRECTED20260602160133/N1000_k5/Graphs/" + fName
)

d = np.load(graph_file)

N = int(d["N_vertices_in_LCC"])
v1 = d["v1_sorted"]
v2 = d["v2_sorted_by_v1"]

edges = np.column_stack([v1, v2])

g = gt.Graph(directed=False)
g.add_vertex(N)
g.add_edge_list(edges)

deg = g.degree_property_map("total")

# Print degree sequence
degree_sequence = [deg[v] for v in g.vertices()]
print("Degree sequence:", degree_sequence)

# Plot degree distribution
plt.figure(figsize=(8, 5))
plt.hist(
    degree_sequence,
    bins=np.arange(0, max(degree_sequence) + 1) - 0.5,
    density=True,
    alpha=0.7,
    color="blue",
)
plt.xlabel("Degree")
plt.ylabel("Fraction of vertices")
plt.title("Degree distribution")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

pos = gt.sfdp_layout(g)

vertex_size = gt.prop_to_size(deg, mi=3, ma=12)

gt.graph_draw(
    g,
    pos=pos,
    vertex_fill_color=deg,
    vcmap=cm.viridis,
    vertex_size=vertex_size,
    edge_pen_width=0.3,
    output_size=(1200, 1200),
    output="graph_N1000.pdf",
)

print("Saved graph_N1000.pdf")
