from pathlib import Path
import matplotlib.pyplot as plt
from Ekkp_calculator import *

sim_ID = "SIsimUNDIRECTED20260525093610"
Nv = "10"
k = "5"

graphs_dir = Path(
    f"/home/lnf/Desktop/00_sim_SI/{sim_ID}/N{Nv}_k{k}/Graphs"
)

edge_check = print_one_graph_edges(
    graphs_dir=graphs_dir,
    filename_tag=sim_ID,
    graph_index=1,
    max_edges=None,
    include_degrees=True
)

check = check_one_graph_Ekk(
    graphs_dir=graphs_dir,
    filename_tag=sim_ID,
    graph_index=1,
    symmetric=True
)