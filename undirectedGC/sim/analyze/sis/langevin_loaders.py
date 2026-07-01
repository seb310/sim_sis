import numpy as np
from pathlib import Path

# ==================================================================================
# graph
# ==================================================================================


def load_graph_file(graphs_dir, instance_tag):
    """
    Finds and loads the unique graph file for one instance.

    Parameters
    ----------
    graphs_dir : str or Path
        Path to the Graphs directory.

    instance_tag : str
        Example: "instanceNo0000"

    Returns
    -------
    graph_path : Path
        Path to the selected graph file.

    N : int
        Number of vertices in the LCC.

    v1 : ndarray
        First endpoint array.

    v2 : ndarray
        Second endpoint array.
    """

    graphs_dir = Path(graphs_dir)

    graph_paths = sorted(graphs_dir.glob(f"graph_*_{instance_tag}_*.npz"))

    if len(graph_paths) == 0:
        raise FileNotFoundError(
            f"No graph file found for {instance_tag} in {graphs_dir}"
        )

    if len(graph_paths) > 1:
        raise RuntimeError(
            f"More than one graph file found for {instance_tag}:\n"
            + "\n".join(str(p) for p in graph_paths)
        )

    graph_path = graph_paths[0]

    print(f"Using graph:\n{graph_path}")

    with np.load(graph_path, allow_pickle=False) as graph_data:
        N = int(graph_data["N_vertices_in_LCC"])
        v1 = graph_data["v1_sorted"].astype(np.int64, copy=False)
        v2 = graph_data["v2_sorted_by_v1"].astype(np.int64, copy=False)

    print(f"N = {N}")
    print(f"E = {len(v1)}")

    return graph_path, N, v1, v2


# ==================================================================================
# full simulation
# ==================================================================================


def find_full_process_paths(
    full_process_dir,
    instance_tag,
    n_processes=None,
):
    """
    Finds full_process files for one graph instance.

    Parameters
    ----------
    full_process_dir : str or Path
        Path to the FullProcess directory.

    instance_tag : str
        Example: "instanceNo0000"

    n_processes : int or None
        If int, keep only the first n_processes files.
        If None, keep all matching files.

    Returns
    -------
    full_process_paths : list[Path]
    """

    full_process_dir = Path(full_process_dir)

    all_full_process_paths = sorted(full_process_dir.glob("full_process_*.npz"))

    print(f"Found {len(all_full_process_paths)} total full_process files.")

    full_process_paths_all_instance = [
        p for p in all_full_process_paths if instance_tag in p.name
    ]

    if len(full_process_paths_all_instance) == 0:
        print("\nFirst few files actually found in FullProcess:")
        for p in all_full_process_paths[:20]:
            print(" ", p.name)

        raise FileNotFoundError(
            f"No full_process files found containing {instance_tag} in {full_process_dir}"
        )

    if n_processes is not None:
        if len(full_process_paths_all_instance) < n_processes:
            raise ValueError(
                f"Wanted n_processes = {n_processes}, "
                f"but only found {len(full_process_paths_all_instance)} files "
                f"for {instance_tag}"
            )

        full_process_paths = full_process_paths_all_instance[:n_processes]
    else:
        full_process_paths = full_process_paths_all_instance

    print(f"Using {len(full_process_paths)} full_process files for {instance_tag}.")

    return full_process_paths


def load_snapshot_at_or_before_time(full_process_path, matched_curve_time):
    """
    Loads one full_process file and selects the last raw snapshot with

        raw_time <= matched_curve_time

    Parameters
    ----------
    full_process_path : str or Path
        Path to one full_process_*.npz file.

    matched_curve_time : float
        Time at which we want the latest available raw snapshot.

    Returns
    -------
    loaded : bool
        False if matched_curve_time is before the first raw time.

    snapshot_time : float or None

    snapshot_states : ndarray or None
    """

    full_process_path = Path(full_process_path)

    with np.load(full_process_path, allow_pickle=False) as process_data:
        raw_times = process_data["raw_times"]
        raw_vertex_states = process_data["raw_vertex_states"]

        row_index = int(
            np.searchsorted(raw_times, matched_curve_time, side="right") - 1
        )

        if row_index < 0:
            return False, None, None

        snapshot_time = float(raw_times[row_index])
        snapshot_states = raw_vertex_states[row_index].copy()

    return True, snapshot_time, snapshot_states


def load_snapshots_at_or_before_time(full_process_paths, matched_curve_time):
    """
    Loads snapshots from many full_process files.

    Returns only processes where at least one raw_time <= matched_curve_time.

    Returns
    -------
    snapshot_states_list : list[ndarray]

    snapshot_times : ndarray

    loaded_paths : list[Path]

    skipped_paths : list[Path]
    """

    snapshot_states_list = []
    snapshot_times = []
    loaded_paths = []
    skipped_paths = []

    for full_process_path in full_process_paths:
        loaded, snapshot_time, snapshot_states = load_snapshot_at_or_before_time(
            full_process_path=full_process_path,
            matched_curve_time=matched_curve_time,
        )

        if not loaded:
            skipped_paths.append(Path(full_process_path))
            continue

        snapshot_states_list.append(snapshot_states)
        snapshot_times.append(snapshot_time)
        loaded_paths.append(Path(full_process_path))

    if len(snapshot_states_list) == 0:
        raise RuntimeError(
            "No snapshots were loaded. matched_curve_time is before the first raw time "
            "in all processes."
        )

    snapshot_times = np.asarray(snapshot_times, dtype=np.float64)

    print("\nLoaded snapshots")
    print("----------------")
    print(f"loaded  = {len(loaded_paths)}")
    print(f"skipped = {len(skipped_paths)}")

    return snapshot_states_list, snapshot_times, loaded_paths, skipped_paths


# ==================================================================================
# curves
# ==================================================================================


def find_curve_path(
    curves_dir,
    instance_tag,
    n_processes,
):
    """
    Finds the unique curve file matching instance_tag and Nprocesses tag.

    Parameters
    ----------
    curves_dir : str or Path
        Path to Curves directory.

    instance_tag : str
        Example: "instanceNo0000"

    n_processes : int
        Example: 1000

    Returns
    -------
    curve_path : Path
    """

    curves_dir = Path(curves_dir)
    n_process_tag = f"Nprocesses{n_processes}"

    curve_paths = sorted(
        p
        for p in curves_dir.glob("curves_*.npz")
        if instance_tag in p.name and n_process_tag in p.name
    )

    if len(curve_paths) == 0:
        print("\nCurve files actually found:")
        for p in sorted(curves_dir.glob("curves_*.npz")):
            print(" ", p.name)

        raise FileNotFoundError(
            f"No curve file found containing both {instance_tag} "
            f"and {n_process_tag} in {curves_dir}"
        )

    if len(curve_paths) > 1:
        raise RuntimeError(
            f"More than one curve file found for {instance_tag}, {n_process_tag}:\n"
            + "\n".join(str(p) for p in curve_paths)
        )

    curve_path = curve_paths[0]

    print(f"Using curve file:\n{curve_path}")

    return curve_path


def load_curve_data(curve_path):
    """
    Loads the basic arrays from one curves_*.npz file.

    Returns
    -------
    curve_data_dict : dict
    """

    curve_path = Path(curve_path)

    # Some historical curve files contain object/string metadata arrays.
    # These files are local simulation outputs, so allow pickle here to keep the
    # loader compatible while preserving exact saved arrays.
    with np.load(curve_path, allow_pickle=True) as curve_data:
        out = {key: curve_data[key].copy() for key in curve_data.files}

    return out


def match_approx_time_to_curve_time(curve_path, approx_time):
    """
    Finds the curve time closest to approx_time.

    Parameters
    ----------
    curve_path : str or Path

    approx_time : float

    Returns
    -------
    curve_idx : int

    matched_curve_time : float

    curve_data_dict : dict
        All arrays from the curve file.
    """

    curve_data_dict = load_curve_data(curve_path)

    curve_time_grid = curve_data_dict["time_grid"]

    curve_idx = int(np.argmin(np.abs(curve_time_grid - approx_time)))
    matched_curve_time = float(curve_time_grid[curve_idx])

    print("\nMatched curve time")
    print("------------------")
    print(f"approx_time        = {approx_time}")
    print(f"curve_idx          = {curve_idx}")
    print(f"matched_curve_time = {matched_curve_time}")

    return curve_idx, matched_curve_time, curve_data_dict


def load_curve_and_match_time(
    curves_dir,
    instance_tag,
    n_processes,
    approx_time,
):
    """
    Convenience wrapper:

    1. find curve file
    2. load curve file
    3. match approx_time to closest curve time

    Returns
    -------
    curve_path : Path

    curve_idx : int

    matched_curve_time : float

    curve_data_dict : dict
    """

    curve_path = find_curve_path(
        curves_dir=curves_dir,
        instance_tag=instance_tag,
        n_processes=n_processes,
    )

    curve_idx, matched_curve_time, curve_data_dict = match_approx_time_to_curve_time(
        curve_path=curve_path,
        approx_time=approx_time,
    )

    return curve_path, curve_idx, matched_curve_time, curve_data_dict


def load_full_process_file(full_process_path):
    """
    Loads one full_process_*.npz file completely.

    Returns
    -------
    full_process_data : dict
        Dictionary containing all arrays from the file.
    """

    full_process_path = Path(full_process_path)

    with np.load(full_process_path, allow_pickle=False) as process_data:
        full_process_data = {
            key: process_data[key].copy() for key in process_data.files
        }

    return full_process_data


def load_full_process_files(full_process_paths):
    """
    Loads many full_process_*.npz files completely.
    """

    full_process_data_list = []

    for full_process_path in full_process_paths:
        full_process_data = load_full_process_file(full_process_path)
        full_process_data_list.append(full_process_data)

    print("\nLoaded full process files")
    print("-------------------------")
    print(f"loaded = {len(full_process_data_list)}")

    return full_process_data_list


# ==================================================================================
# AME
# ==================================================================================

import numpy as np
from pathlib import Path


def format_number_for_filename(x):
    """
    Makes filename-safe number strings.

    Examples:
        5     -> "5"
        5.0   -> "5"
        1.0   -> "1.0"
        0.25  -> "0.25"
    """

    x = float(x)

    if x.is_integer():
        if x == 1.0:
            return "1.0"
        else:
            return str(int(x))

    return str(x)


import re


def _to_float_from_filename(s):
    """
    Converts filename number strings like:
        '1.0' -> 1.0
        '1p0' -> 1.0
        '5'   -> 5.0
    """
    return float(str(s).replace("p", "."))


def _npz_scalar(data, key):
    if key not in data.files:
        return None
    value = data[key]
    if np.ndim(value) == 0:
        return value.item()
    return value


def _ame_metadata_matches(path, *, N, beta, gamma):
    with np.load(path, allow_pickle=False) as data:
        file_N = _npz_scalar(data, "N")
        file_beta = _npz_scalar(data, "beta")
        file_gamma = _npz_scalar(data, "gamma")

    if file_N is None or file_beta is None or file_gamma is None:
        return False

    return (
        int(file_N) == int(N)
        and np.isclose(float(file_beta), float(beta))
        and np.isclose(float(file_gamma), float(gamma))
    )


def load_AME_solution(AME_dir, N, lmbd, kmin, kmax, beta, gamma):
    AME_dir = Path(AME_dir).expanduser().resolve()

    print()
    print("Looking for AME files in:")
    print(AME_dir)
    print()
    print("Current working directory:")
    print(Path.cwd())

    if not AME_dir.exists():
        raise FileNotFoundError(f"AME_dir does not exist: {AME_dir}")

    # Recursively find AME solution files.  In normal use AME_dir is already
    # the graph-family-specific directory, so there should be exactly one file.
    candidates = sorted(AME_dir.rglob("ode_solution*.npz"))

    print()
    print(f"Found {len(candidates)} candidate files:")
    for p in candidates:
        print("  ", p.name)

    if len(candidates) == 0:
        raise FileNotFoundError(
            f"No files starting with 'ode_solution' found inside {AME_dir}"
        )

    if len(candidates) == 1:
        matches = candidates
        print()
        print("Using the unique AME file found in this directory.")
    else:
        matches = [
            path
            for path in candidates
            if _ame_metadata_matches(path, N=N, beta=beta, gamma=gamma)
        ]

        if len(matches) == 1:
            print()
            print("Selected AME file by saved metadata.")
        elif len(matches) > 1:
            choices = "\n".join(f"  - {path}" for path in matches)
            raise RuntimeError(
                "Found multiple AME files matching the requested N, beta, and gamma. "
                "Clean the AME directory or keep one solution file per graph output "
                f"directory.\n{choices}"
            )

    wanted_N = int(N)
    wanted_lmbd = float(lmbd)
    wanted_kmin = int(kmin)
    wanted_kmax = int(kmax)
    wanted_beta = float(beta)
    wanted_gamma = float(gamma)

    pattern = re.compile(
        r"ode_solution"
        r"_N(?P<N>[0-9]+)"
        r"_lmbd(?P<lmbd>[0-9]+(?:[.p][0-9]+)?)"
        r"_kmin(?P<kmin>[0-9]+)"
        r"_kmax(?P<kmax>[0-9]+)"
        r"_beta(?P<beta>[0-9]+(?:[.p][0-9]+)?)"
        r"_gamma(?P<gamma>[0-9]+(?:[.p][0-9]+)?)"
    )

    print()
    print("Checking candidates numerically:")
    print("--------------------------------")

    filename_matches = []

    for p in candidates:
        m = pattern.search(p.name)

        if m is None:
            print(f"NO PARSE: {p.name}")
            continue

        file_N = int(m.group("N"))
        file_lmbd = _to_float_from_filename(m.group("lmbd"))
        file_kmin = int(m.group("kmin"))
        file_kmax = int(m.group("kmax"))
        file_beta = _to_float_from_filename(m.group("beta"))
        file_gamma = _to_float_from_filename(m.group("gamma"))

        print(
            f"{p.name}: "
            f"N={file_N}, lmbd={file_lmbd}, "
            f"kmin={file_kmin}, kmax={file_kmax}, "
            f"beta={file_beta}, gamma={file_gamma}"
        )

        if (
            file_N == wanted_N
            and np.isclose(file_lmbd, wanted_lmbd)
            and file_kmin == wanted_kmin
            and file_kmax == wanted_kmax
            and np.isclose(file_beta, wanted_beta)
            and np.isclose(file_gamma, wanted_gamma)
        ):
            filename_matches.append(p)

    if len(matches) == 0:
        matches = filename_matches

    if len(matches) == 0:
        print()
        print("Wanted:")
        print(
            f"N={wanted_N}, lmbd={wanted_lmbd}, "
            f"kmin={wanted_kmin}, kmax={wanted_kmax}, "
            f"beta={wanted_beta}, gamma={wanted_gamma}"
        )

        raise FileNotFoundError(
            f"Found ode_solution files, but none matched the requested parameters N={N} beta={beta} and gamma={gamma}."
        )

    if len(matches) > 1:
        print()
        print("WARNING: multiple matching AME files found. Using the first:")
        for p in matches:
            print("  ", p)

    AME_path = matches[0]

    print()
    print("Using AME file:")
    print(AME_path)

    with np.load(AME_path, allow_pickle=False) as AME_data:
        print()
        print("AME file contains arrays:")
        print(AME_data.files)
        if "graph_model" in AME_data.files:
            print("AME graph_model =", _npz_scalar(AME_data, "graph_model"))
        if "regular_degree" in AME_data.files:
            print("AME regular_degree =", _npz_scalar(AME_data, "regular_degree"))

        t = AME_data["t"]
        s_sol = AME_data["s_sol"]
        i_sol = AME_data["i_sol"]
        s_states = AME_data["s_states"]
        i_states = AME_data["i_states"]

        if "k_values" in AME_data.files:
            k_values = AME_data["k_values"]
        elif "kv" in AME_data.files:
            k_values = AME_data["kv"]
        else:
            k_values = None

        Pk = AME_data["Pk"] if "Pk" in AME_data.files else None

    return AME_path, t, s_sol, i_sol, s_states, i_states, k_values, Pk
