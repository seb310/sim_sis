import numpy as np
import csv
from pathlib import Path


# ============================================================
# paths
# ============================================================

full_process_dir = Path(
    "/home/lnf/Desktop/00_sim_SI/SIsimUNDIRECTED20260604123046/FullProcess"
)

csv_output_dir = full_process_dir / "CSV"
csv_output_dir.mkdir(parents=True, exist_ok=True)


# ============================================================
# convert every full_process_*.npz to csv
#
# CSV format:
# t, vertex_0, vertex_1, ..., vertex_{N-1}
#
# Each row is the full vertex state at that actual raw time.
# ============================================================

full_process_paths = sorted(full_process_dir.glob("full_process_*.npz"))

if len(full_process_paths) == 0:
    raise FileNotFoundError(f"No full_process_*.npz files found in {full_process_dir}")

print(f"Found {len(full_process_paths)} full process files.")

for full_process_path in full_process_paths:
    print(f"Reading: {full_process_path.name}")

    with np.load(full_process_path, allow_pickle=False) as data:
        raw_times = data["raw_times"]
        raw_vertex_states = data["raw_vertex_states"]

        instance_number = int(data["instance_number"])
        process_number = int(data["process_number"])
        N_vertices_in_LCC = int(data["N_vertices_in_LCC"])

    if raw_vertex_states.ndim != 2:
        raise ValueError(
            f"{full_process_path.name}: expected raw_vertex_states to have shape "
            f"(number_of_times, number_of_vertices), got {raw_vertex_states.shape}"
        )

    if len(raw_times) != raw_vertex_states.shape[0]:
        raise ValueError(
            f"{full_process_path.name}: len(raw_times) = {len(raw_times)}, "
            f"but raw_vertex_states.shape[0] = {raw_vertex_states.shape[0]}"
        )

    csv_path = csv_output_dir / (
        f"full_process_instance{instance_number:04d}"
        f"_process{process_number:06d}.csv"
    )

    vertex_headers = [
        f"vertex_{v}" for v in range(raw_vertex_states.shape[1])
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow(["t"] + vertex_headers)

        for t, vertex_state in zip(raw_times, raw_vertex_states):
            writer.writerow([t] + vertex_state.tolist())

    print(f"Saved: {csv_path}")

print("Done.")