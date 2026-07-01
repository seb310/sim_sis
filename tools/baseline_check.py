#!/usr/bin/env python3
"""
Lightweight behavior baseline for the SI variance refactor.

This script is intentionally conservative: it checks syntax, importability of
core helper modules, and internal consistency of the existing Ekk analysis
data. It does not run simulations, generate plots, or import Ekk_tests_v4s.py.
"""

from __future__ import annotations

import compileall
import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "undirectedGC" / "sim" / "run"
EKK_TEST_DIR = ROOT / "undirectedGC" / "sim" / "analyze" / "EkkTest"
SIM_ID = "SIsimUNDIRECTED20260603143153"
BASE_SIM = ROOT / "simulation_outputs" / "00_sim_SI" / SIM_ID
KMAX = 20
REQUIRED_PACKAGES = ("numpy", "matplotlib", "scipy")


@dataclass(frozen=True)
class EkkDataset:
    label: str
    subdir: str
    instance_number: int
    n_processes: int


DATASETS = (
    EkkDataset("SIM 1", "N1000_k5", 0, 1000),
    EkkDataset("SIM 2", "N10000_k5", 0, 10000),
)


def fail(message: str) -> None:
    raise SystemExit(f"[fail] {message}")


def check_dependencies():
    missing = []

    for package in REQUIRED_PACKAGES:
        try:
            importlib.import_module(package)
        except ModuleNotFoundError:
            missing.append(package)

    if missing:
        fail(
            "Missing required Python package(s): "
            + ", ".join(missing)
            + "\n       Run this with the project Python environment, e.g. the "
            + "activated conda env. Once environment.yml exists, recreate the "
            + "environment from that file."
        )

    import numpy as np

    return np


def check_compileall() -> None:
    ok = compileall.compile_dir(
        str(ROOT / "undirectedGC"),
        quiet=1,
        force=False,
    )
    if not ok:
        fail("Python syntax compilation failed under undirectedGC")
    print("[ok] compileall undirectedGC")


def check_imports() -> None:
    sys.path.insert(0, str(RUN_DIR))
    sys.path.insert(0, str(EKK_TEST_DIR))

    modules = (
        "graph_undirected",
        "step_undirected",
        "time_grid",
        "sim_unit_undirected",
        "calculator",
    )

    for module_name in modules:
        try:
            importlib.import_module(module_name)
        except Exception as exc:
            fail(f"Could not import {module_name}: {exc!r}")

    print("[ok] core imports")


def load_graph(
    np, graphs_dir: Path, filename_tag: str, instance_index: int
) -> dict[str, Any]:
    files = sorted(graphs_dir.glob("graph*.npz"))
    files = [f for f in files if filename_tag in f.name]

    if not files:
        fail(f"No graph files found in {graphs_dir} for tag {filename_tag}")
    if instance_index >= len(files):
        fail(
            f"Graph instance index {instance_index} out of range in {graphs_dir}; "
            f"found {len(files)} matching graph file(s)"
        )

    graph_file = files[instance_index]
    d = np.load(graph_file)

    N_GC = int(d["N_vertices_in_LCC"])
    v1 = np.asarray(d["v1_sorted"], dtype=np.int64)
    v2 = np.asarray(d["v2_sorted_by_v1"], dtype=np.int64)

    k_values = np.arange(KMAX + 1, dtype=np.int64)
    deg = np.zeros(N_GC, dtype=np.int64)
    np.add.at(deg, v1, 1)
    np.add.at(deg, v2, 1)

    n_k = np.bincount(deg, minlength=KMAX + 1)
    Pk = n_k / N_GC
    populated = Pk > 0
    total_edges = len(v1)
    total_wedges = np.sum(n_k * (k_values * (k_values - 1) / 2.0))

    return {
        "file": graph_file,
        "N_GC": N_GC,
        "n_k": n_k,
        "Pk": Pk,
        "populated": populated,
        "total_edges": total_edges,
        "total_wedges": total_wedges,
    }


def load_curves(
    np, curves_dir: Path, filename_tag: str, instance_number: int, n_processes: int
):
    files = sorted(curves_dir.glob("curves_instanceNo*.npz"))
    files = [f for f in files if filename_tag in f.name]

    matches = []
    for f in files:
        d = np.load(f)
        if (
            int(d["instance_number"]) == instance_number
            and int(d["N_processes"]) == n_processes
        ):
            matches.append(f)

    if not matches:
        fail(
            f"No curves file found in {curves_dir} for "
            f"instance_number={instance_number}, N_processes={n_processes}, "
            f"tag={filename_tag}"
        )
    if len(matches) > 1:
        print("[warn] Multiple matching curves files found; using the first:")
        for f in matches:
            print(f"       {f}")

    curves_file = matches[0]
    return curves_file, np.load(curves_file)


def compute_phi_fields(np, mean_skm, mean_ikm, Pk):
    phi_s_k_m = np.zeros_like(mean_skm, dtype=float)
    phi_i_k_m = np.zeros_like(mean_ikm, dtype=float)

    np.divide(mean_skm, Pk[None, :, None], out=phi_s_k_m, where=(Pk[None, :, None] > 0))
    np.divide(mean_ikm, Pk[None, :, None], out=phi_i_k_m, where=(Pk[None, :, None] > 0))

    phi_s_k = np.sum(phi_s_k_m, axis=2)
    phi_i_k = np.sum(phi_i_k_m, axis=2)

    return phi_s_k_m, phi_i_k_m, phi_s_k, phi_i_k


def compute_m_moments(np, phi_s_k_m, phi_i_k_m):
    _, K, M = phi_s_k_m.shape
    m_vals = np.arange(M)
    k_vals = np.arange(K)

    m_grid = m_vals[None, None, :]
    mbar_grid = k_vals[None, :, None] - m_grid

    m_phi_s_k = np.sum(m_grid * phi_s_k_m, axis=2)
    m_phi_i_k = np.sum(m_grid * phi_i_k_m, axis=2)
    mbar_phi_s_k = np.sum(mbar_grid * phi_s_k_m, axis=2)
    mbar_phi_i_k = np.sum(mbar_grid * phi_i_k_m, axis=2)

    return m_phi_s_k, m_phi_i_k, mbar_phi_s_k, mbar_phi_i_k


def compute_wedge_counts(np, n_k, phi_s_k_m, phi_i_k_m):
    _, K, M = phi_s_k_m.shape
    m_vals = np.arange(M)
    k_vals = np.arange(K)
    m_grid = m_vals[None, None, :]
    mbar_grid = k_vals[None, :, None] - m_grid

    binom_mbar_2 = np.where(mbar_grid >= 2, mbar_grid * (mbar_grid - 1) / 2.0, 0.0)
    binom_m_2 = np.where(m_grid >= 2, m_grid * (m_grid - 1) / 2.0, 0.0)
    m_mbar = m_grid * mbar_grid

    SSS = np.sum(n_k[None, :, None] * phi_s_k_m * binom_mbar_2, axis=(1, 2))
    SSI = np.sum(n_k[None, :, None] * phi_s_k_m * m_mbar, axis=(1, 2))
    ISI = np.sum(n_k[None, :, None] * phi_s_k_m * binom_m_2, axis=(1, 2))
    SIS = np.sum(n_k[None, :, None] * phi_i_k_m * binom_mbar_2, axis=(1, 2))
    SII = np.sum(n_k[None, :, None] * phi_i_k_m * m_mbar, axis=(1, 2))
    III = np.sum(n_k[None, :, None] * phi_i_k_m * binom_m_2, axis=(1, 2))

    return SSS, SSI, ISI, SIS, SII, III


def check_invalid_km_bins(np, label: str, phi_s_k_m, phi_i_k_m) -> None:
    _, K, M = phi_s_k_m.shape
    k_vals = np.arange(K)[:, None]
    m_vals = np.arange(M)[None, :]
    invalid_mask = m_vals > k_vals

    invalid_s_mass = float(np.max(np.abs(phi_s_k_m[:, invalid_mask])))
    invalid_i_mass = float(np.max(np.abs(phi_i_k_m[:, invalid_mask])))

    check_close(np, f"{label} invalid S k,m mass", invalid_s_mass, 1e-12)
    check_close(np, f"{label} invalid I k,m mass", invalid_i_mass, 1e-12)


def check_close(np, label: str, value: float, tolerance: float) -> None:
    if not np.isfinite(value):
        fail(f"{label} is not finite: {value}")
    if abs(value) > tolerance:
        fail(f"{label}={value:.6e} exceeds tolerance {tolerance:.1e}")


def check_ekk_dataset(np, dataset: EkkDataset) -> None:
    base_dir = BASE_SIM / dataset.subdir
    graphs_dir = base_dir / "Graphs"
    curves_dir = base_dir / "Curves"

    if not graphs_dir.exists():
        fail(f"Missing graphs directory: {graphs_dir}")
    if not curves_dir.exists():
        fail(f"Missing curves directory: {curves_dir}")

    graph = load_graph(np, graphs_dir, SIM_ID, dataset.instance_number)
    curves_file, d = load_curves(
        np,
        curves_dir,
        SIM_ID,
        dataset.instance_number,
        dataset.n_processes,
    )

    phi_s_k_m, phi_i_k_m, phi_s_k, phi_i_k = compute_phi_fields(
        np, d["mean_skm"], d["mean_ikm"], graph["Pk"]
    )
    check_invalid_km_bins(np, dataset.label, phi_s_k_m, phi_i_k_m)

    m_phi_s_k, m_phi_i_k, mbar_phi_s_k, mbar_phi_i_k = compute_m_moments(
        np, phi_s_k_m, phi_i_k_m
    )

    SS = 0.5 * np.sum(graph["n_k"][None, :] * mbar_phi_s_k, axis=1)
    SI = np.sum(graph["n_k"][None, :] * m_phi_s_k, axis=1)
    SI_from_I = np.sum(graph["n_k"][None, :] * mbar_phi_i_k, axis=1)
    II = 0.5 * np.sum(graph["n_k"][None, :] * m_phi_i_k, axis=1)

    wedges = compute_wedge_counts(np, graph["n_k"], phi_s_k_m, phi_i_k_m)
    wedge_sum_fraction = sum(wedges) / graph["total_wedges"]

    pk_error = abs(float(np.sum(graph["Pk"]) - 1.0))
    phi_error = float(
        np.max(
            np.abs(
                phi_s_k[:, graph["populated"]] + phi_i_k[:, graph["populated"]] - 1.0
            )
        )
    )
    si_side_error = float(np.max(np.abs(SI - SI_from_I)))
    edge_sum_error = float(np.max(np.abs(SS + SI + II - graph["total_edges"])))
    wedge_error = float(np.max(np.abs(wedge_sum_fraction - 1.0)))

    check_close(np, f"{dataset.label} sum(Pk)-1", pk_error, 1e-12)
    check_close(np, f"{dataset.label} max phi_s+phi_i-1", phi_error, 1e-10)
    check_close(np, f"{dataset.label} max SI side mismatch", si_side_error, 1e-8)
    check_close(
        np, f"{dataset.label} max edge partition mismatch", edge_sum_error, 1e-8
    )
    check_close(np, f"{dataset.label} max wedge fraction mismatch", wedge_error, 1e-8)

    print(
        f"[ok] {dataset.label} {dataset.subdir}: "
        f"Pk={pk_error:.2e}, phi={phi_error:.2e}, "
        f"SI={si_side_error:.2e}, edges={edge_sum_error:.2e}, "
        f"wedges={wedge_error:.2e}"
    )
    print(f"     graph:  {graph['file'].relative_to(ROOT)}")
    print(f"     curves: {curves_file.relative_to(ROOT)}")


def main() -> None:
    print(f"[info] Python executable: {sys.executable}")
    np = check_dependencies()

    check_compileall()
    check_imports()

    for dataset in DATASETS:
        check_ekk_dataset(np, dataset)

    print("[ok] baseline passed")


if __name__ == "__main__":
    main()
