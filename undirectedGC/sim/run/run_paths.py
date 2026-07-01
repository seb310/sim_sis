from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class RunPaths:
    """Standard output locations and run identifier for one simulation run."""

    output_root: Path
    sim_id: str
    base_outdir: Path
    full_process_dir: Path


def make_run_paths(file_path: str | Path, model_name: str) -> RunPaths:
    """Build the repository-local output paths shared by SI/SIS runner scripts."""

    repo_root = Path(file_path).resolve().parents[3]
    output_root = repo_root / "simulation_outputs"
    timestamp = datetime.now().strftime("%Y_%m_%d_%H%M%S")
    sim_id = f"{model_name}simUNDIRECTED{timestamp}"
    base_outdir = output_root / f"00_sim_{model_name}" / sim_id
    full_process_dir = base_outdir / "FullProcess"

    return RunPaths(
        output_root=output_root,
        sim_id=sim_id,
        base_outdir=base_outdir,
        full_process_dir=full_process_dir,
    )
