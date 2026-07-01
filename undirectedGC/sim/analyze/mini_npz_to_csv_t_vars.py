import numpy as np
import pandas as pd
from pathlib import Path

# ============================================================
# settings
# ============================================================

base_dir = "/home/lnf/Desktop/00_sim_SI/SIsimUNDIRECTED20260602150453/N50_k5"
curves_dir = Path(f"{base_dir}/Curves")

instance_number = 0
Nr = 10   # number of realizations/processes

filename_tag = "SIsimUNDIRECTED20260602150453"

# ============================================================
# find curve file with given instance_number and Nr
# ============================================================

files_curves = sorted(curves_dir.glob("curves_instanceNo*.npz"))
files_curves = [f for f in files_curves if filename_tag in f.name]

matches = []

for f in files_curves:
    d = np.load(f)

    inst = int(d["instance_number"])
    nproc = int(d["N_processes"])

    if inst == instance_number and nproc == Nr:
        matches.append(f)

if len(matches) == 0:
    print("Available files:")
    for f in files_curves:
        d = np.load(f)
        print(
            f.name,
            "instance_number =", int(d["instance_number"]),
            "N_processes =", int(d["N_processes"])
        )

    raise RuntimeError(
        f"No curve file found for instance_number={instance_number}, "
        f"Nr={Nr}, filename_tag='{filename_tag}'"
    )

if len(matches) > 1:
    print("Warning: multiple matching files found. Using the first one:")
    for f in matches:
        print("   ", f)

curve_file = matches[0]
print("Using:", curve_file)

# ============================================================
# load t and variance of s
# ============================================================

d = np.load(curve_file)

time_grid = d["time_grid"]
var_fractions = d["var_fractions"]

var_s = var_fractions[:, 0]

# ============================================================
# make table and save CSV
# ============================================================

df = pd.DataFrame({
    "t": time_grid,
    "var_s": var_s
})

csv_path = curves_dir / f"var_s_instanceNo{instance_number:04d}_Nr{Nr}_{filename_tag}.csv"

df.to_csv(csv_path, index=False)

print(df)
print("Saved CSV to:", csv_path)