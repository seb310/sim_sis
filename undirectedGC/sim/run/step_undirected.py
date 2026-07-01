"""
Step-level update rules for continuous-time simulations on undirected graphs.

The module maintains the event scheduling and state-update logic used by the
SI, SIS, and voter-model runners. Edge events represent contact processes on
undirected edges; vertex events represent spontaneous state changes such as
SIS recovery. The default edge-rate and contact rules preserve the original
SI/SIS behavior, while the node-voter rules implement degree-weighted
node-update voter dynamics with one clock per discordant undirected edge.
"""

import numpy as np

EDGE_RATE_RULE_STATE = "state"
EDGE_RATE_RULE_NODE_VOTER = "node_voter"

CONTACT_RULE_INFECTION = "infection"
CONTACT_RULE_NODE_VOTER = "node_voter"


def validate_dynamics_rules(
    edge_rate_rule: str, contact_rule: str, voter_rate: float | None
) -> None:
    """Validate how edge clocks are scheduled and how contact events update states.

    edge_rate_rule="state" is the current SI/SIS rule: each undirected edge
    clock rate is read from edge_rates via the edge type (SS, SI, II).

    edge_rate_rule="node_voter" represents node-update voter dynamics with
    one clock per discordant undirected edge, using rate
    q * (1 / k_u + 1 / k_v).

    contact_rule="infection" is the current SI/SIS update rule: on a discordant
    edge, state 1 copies onto state 0.

    contact_rule="node_voter" will choose the copied endpoint with probability
    proportional to 1 / k_target, matching node-update voter dynamics.
    """
    valid_edge_rate_rules = {EDGE_RATE_RULE_STATE, EDGE_RATE_RULE_NODE_VOTER}
    valid_contact_rules = {CONTACT_RULE_INFECTION, CONTACT_RULE_NODE_VOTER}

    if edge_rate_rule not in valid_edge_rate_rules:
        raise ValueError(
            f"Unsupported edge_rate_rule={edge_rate_rule!r}; "
            f"expected one of {sorted(valid_edge_rate_rules)}"
        )
    if contact_rule not in valid_contact_rules:
        raise ValueError(
            f"Unsupported contact_rule={contact_rule!r}; "
            f"expected one of {sorted(valid_contact_rules)}"
        )
    if edge_rate_rule == EDGE_RATE_RULE_NODE_VOTER and voter_rate is None:
        raise ValueError("voter_rate must be provided for node-voter edge rates")
    if (
        contact_rule == CONTACT_RULE_NODE_VOTER
        and edge_rate_rule != EDGE_RATE_RULE_NODE_VOTER
    ):
        raise ValueError(
            "contact_rule='node_voter' requires edge_rate_rule='node_voter'"
        )


# change update rules here
def change_state_by_contact_process(
    vertex_states: np.ndarray,
    not_vertex_states: np.ndarray,
    v_affecting: int,
    v_affected: int,
) -> None:
    """Change the state of v_affected to match v_affecting."""
    vertex_states[v_affected] = vertex_states[v_affecting]
    not_vertex_states[v_affected] = not_vertex_states[v_affecting]


def change_vertex_state_by_vertex_event(
    vertex_states: np.ndarray, vertex: int, state: int
) -> None:
    """Change the state of a vertex to a specified state."""
    vertex_states[vertex] = state


def choose_contact_source_target(
    v1: int,
    v2: int,
    vertex_states: np.ndarray,
    deg: np.ndarray,
    contact_rule: str = CONTACT_RULE_INFECTION,
) -> tuple[int, int]:
    """
    Choose source and target vertices for a contact event.

    For infection dynamics, state 1 is the source and state 0 is the target.
    For node-voter dynamics, the target endpoint is chosen with probability
    proportional to inverse degree.

    Returns
    -------
    tuple[int, int]
        (src, tgt), where tgt copies src.
    """
    s1 = vertex_states[v1]
    s2 = vertex_states[v2]

    if s1 == s2:
        raise ValueError(f"Invalid contact event: s1={s1}, s2={s2}")

    if contact_rule == CONTACT_RULE_INFECTION:
        if s1 == 1:
            src = v1
            tgt = v2
        else:
            src = v2
            tgt = v1

        return src, tgt

    if contact_rule == CONTACT_RULE_NODE_VOTER:
        inv_k1 = 1.0 / deg[v1]
        inv_k2 = 1.0 / deg[v2]
        p_v1_is_target = inv_k1 / (inv_k1 + inv_k2)

        if np.random.random() < p_v1_is_target:
            tgt = v1
            src = v2
        else:
            tgt = v2
            src = v1

        return src, tgt

    raise ValueError(f"Unsupported contact_rule={contact_rule!r}")


# update rules end


def prep_rates(rates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Prepare allowed and inverse rates for vertex or edge events.

    Parameters
    ----------
    rates : np.ndarray
        Array of rates for each vertex or edge type.

    Returns
    -------
    allowed : np.ndarray
        Boolean array indicating which rates are allowed (greater than 0).
    inv_rates : np.ndarray
        Array of inverse rates, with infinity for disallowed rates.
    """
    allowed = rates > 0
    inv_rates = np.full_like(rates, np.inf, dtype=np.float64)
    inv_rates[allowed] = 1.0 / rates[allowed]
    return allowed, inv_rates


def initial_vertex_states_SI(
    N_vertices: int,
    vertices_eligible_for_initial_infection: np.ndarray,
    fraction_per_state_sans_state_0_initial: np.ndarray,
) -> np.ndarray:
    """
    Initialize vertex states for an SI model.
    State 0 is assigned to all vertices first. Fractions for the nonzero states
    then determine how many eligible vertices are randomly assigned to states
    1, 2, ..., n_states - 1.

    Parameters
    ----------
    N_vertices : int
        Total number of vertices in the graph.
    vertices_eligible_for_initial_infection : np.ndarray
        Array of vertex indices eligible for initial infection.
    fraction_per_state_sans_state_0_initial : np.ndarray
        Array of fractions for each state (excluding state 0) to determine the
        number of vertices to be assigned to each state.

    Returns
    -------
    np.ndarray
        Array of vertex states. For SI/SIS usage, state 0 is susceptible and
        state 1 is infected.
    """
    fractions = np.asarray(fraction_per_state_sans_state_0_initial)
    n_states = fractions.size + 1  # include state 0

    vertex_states = np.zeros(N_vertices, dtype=int)  # everything starts as 0

    counts_nonzero = np.round(fractions * N_vertices).astype(int)
    states_nonzero = np.arange(1, n_states)
    post_initial_infection_states = np.repeat(states_nonzero, counts_nonzero)
    np.random.shuffle(post_initial_infection_states)

    chosen_vertices = np.random.choice(
        vertices_eligible_for_initial_infection,
        size=post_initial_infection_states.size,
        replace=False,
    )
    vertex_states[chosen_vertices] = post_initial_infection_states
    return vertex_states


def initial_vertex_states_SI_probability(
    N_vertices: int,
    vertices_eligible_for_initial_infection: np.ndarray,
    fraction_per_state_sans_state_0_initial: np.ndarray,
) -> np.ndarray:
    """
    Initialize vertex states for an SI model using a probabilistic approach.
    Each eligible vertex is independently assigned to state 1 with a probability
    based on the provided fraction.

    Parameters
    ----------
    N_vertices : int
        Total number of vertices in the graph.
    vertices_eligible_for_initial_infection : np.ndarray
        Array of vertex indices eligible for initial infection.
    fraction_per_state_sans_state_0_initial : np.ndarray
        Array of fractions for each state (excluding state 0) to determine the
        probability of a vertex being assigned to state 1.

    Returns
    -------
    np.ndarray
        Array of vertex states, where 0 represents susceptible and 1 represents infected.
    """
    p_infected = float(np.asarray(fraction_per_state_sans_state_0_initial).ravel()[0])

    vertex_states = np.zeros(N_vertices, dtype=int)

    eligible_vertices = np.asarray(vertices_eligible_for_initial_infection)

    infected_mask = np.random.random(size=eligible_vertices.size) < p_infected
    infected_vertices = eligible_vertices[infected_mask]

    vertex_states[infected_vertices] = 1

    return vertex_states


def edge_event_inv_rates(
    edge_types: np.ndarray,
    allowed_edges: np.ndarray,
    inv_edge_rates: np.ndarray,
    edge_rate_rule: str = EDGE_RATE_RULE_STATE,
    voter_rate: float | None = None,
    *,
    v1=None,
    v2=None,
    vertex_states=None,
    deg=None,
) -> np.ndarray:
    """
    Compute the inverse rates for edge events based on the edge types and the
    specified edge rate rule.

    Parameters
    ----------
    edge_types : np.ndarray
        Array of edge types for each edge in the graph.
    allowed_edges : np.ndarray
        Boolean array indicating which edge types are allowed to have events.
    inv_edge_rates : np.ndarray
        Array of inverse rates for each edge type.
    edge_rate_rule : str, optional
        Rule for determining edge event rates. Default is "state".
    voter_rate : float, optional
        Rate for node-voter dynamics. Required if edge_rate_rule is "node_voter".
    v1 : np.ndarray, optional
        First endpoint of each edge event. Required for node-voter edge rates.
    v2 : np.ndarray, optional
        Second endpoint of each edge event. Required for node-voter edge rates.
    vertex_states : np.ndarray, optional
        Array of vertex states. Required if edge_rate_rule is "node_voter".
    deg : np.ndarray, optional
        Array of vertex degrees. Required if edge_rate_rule is "node_voter".

    Returns
    -------
    np.ndarray
        Array of inverse rates for each edge event, with np.inf for disallowed edges.
    """
    validate_dynamics_rules(
        edge_rate_rule=edge_rate_rule,
        contact_rule=CONTACT_RULE_INFECTION,
        voter_rate=voter_rate,
    )

    if edge_rate_rule == EDGE_RATE_RULE_STATE:
        event_inv_rates = np.full(edge_types.shape, np.inf, dtype=np.float64)
        allowed_mask = allowed_edges[edge_types]
        event_inv_rates[allowed_mask] = inv_edge_rates[edge_types[allowed_mask]]
        return event_inv_rates

    if edge_rate_rule == EDGE_RATE_RULE_NODE_VOTER:
        if v1 is None or v2 is None or vertex_states is None or deg is None:
            raise ValueError(
                "v1, v2, vertex_states, and deg must be provided for node-voter edge rates"
            )

        v1 = np.asarray(v1)
        v2 = np.asarray(v2)

        discordant = vertex_states[v1] != vertex_states[v2]
        rates = np.zeros(edge_types.shape, dtype=np.float64)

        rates[discordant] = voter_rate * (
            1.0 / deg[v1[discordant]] + 1.0 / deg[v2[discordant]]
        )

        event_inv_rates = np.full(edge_types.shape, np.inf, dtype=np.float64)
        active = rates > 0.0
        event_inv_rates[active] = 1.0 / rates[active]
        return event_inv_rates


def sample_edge_event_times(inv_rates: np.ndarray, current_time: float) -> np.ndarray:
    """
    Sample edge event times from an exponential distribution based on the provided
    inverse rates. The event times are calculated as the current time plus a random
    sample from the exponential distribution.

    Parameters
    ----------
    inv_rates : np.ndarray
        Array of inverse rates for each edge event. Must be non-negative.
    current_time : float
        The current simulation time.

    Returns
    -------
    np.ndarray
        Array of sampled edge event times, where disallowed events have np.inf.
    """
    event_times = np.full(inv_rates.shape, np.inf, dtype=np.float64)
    allowed_mask = np.isfinite(inv_rates)

    if allowed_mask.any():
        event_times[allowed_mask] = current_time + np.random.exponential(
            scale=inv_rates[allowed_mask],
            size=allowed_mask.sum(),
        )

    return event_times


def find_edge_types(
    v1_sorted: np.ndarray,
    v2_sorted_by_v1: np.ndarray,
    vertex_states: np.ndarray,
    n_states: int,
) -> np.ndarray:
    """
    Compute the edge types for an undirected graph based on the states of the vertices
    connected by each edge. The edge type is determined by the states of the two
    vertices, with the convention that the lower state is assigned to 'a' and the
    higher state to 'b'.

    Parameters
    ----------
    v1_sorted : np.ndarray
        Array of vertex indices for the first vertex of each edge, sorted by v1.
    v2_sorted_by_v1 : np.ndarray
        Array of vertex indices for the second vertex of each edge, sorted by v1.
    vertex_states : np.ndarray
        Array of states for each vertex in the graph.
    n_states : int
        Total number of possible states for the vertices.

    Returns
    -------
    np.ndarray
        Array of edge types, where each edge type is computed as
        b * (b + 1) // 2 + a, with a and b being the states of the two vertices
    """
    v1_states = vertex_states[v1_sorted]
    v2_states = vertex_states[v2_sorted_by_v1]

    a = np.minimum(v1_states, v2_states)
    b = np.maximum(v1_states, v2_states)

    return b * (b + 1) // 2 + a


def init_edge_events(
    edge_types: np.ndarray,
    allowed_edges: np.ndarray,
    inv_edge_rates: np.ndarray,
    edge_rate_rule=EDGE_RATE_RULE_STATE,
    voter_rate=None,
    *,
    v1_sorted=None,
    v2_sorted_by_v1=None,
    vertex_states=None,
    deg=None,
) -> np.ndarray:
    """
    Initialize edge events using the selected edge-rate rule. For "state",
    rates are looked up by edge type. For "node_voter", discordant-edge
    rates depend on endpoint degrees.

    Parameters
    ----------
    edge_types : np.ndarray
        Array of edge types for each edge in the graph.
    allowed_edges : np.ndarray
        Boolean array indicating which edge types are allowed to have events.
    inv_edge_rates : np.ndarray
        Array of inverse rates for each edge type.
    edge_rate_rule : str, optional
        Rule for determining edge event rates. Default is "state".
    voter_rate : float, optional
        Rate for node-voter dynamics. Required if edge_rate_rule is "node_voter".
    v1_sorted : np.ndarray, optional
        First endpoint of each edge event, sorted by v1. Required for node-voter edge rates.
    v2_sorted_by_v1 : np.ndarray, optional
        Second endpoint of each edge event, sorted by v1. Required for node-voter edge rates.
    vertex_states : np.ndarray, optional
        Array of vertex states. Required if edge_rate_rule is "node_voter".
    deg : np.ndarray, optional
        Array of vertex degrees. Required if edge_rate_rule is "node_voter".
    """
    validate_dynamics_rules(
        edge_rate_rule=edge_rate_rule,
        contact_rule=CONTACT_RULE_INFECTION,
        voter_rate=voter_rate,
    )

    E = len(edge_types)
    edge_events = np.zeros((E, 2), dtype=np.float64)
    edge_events[:, 0] = np.arange(E)
    edge_events[:, 1] = np.inf

    event_inv_rates = edge_event_inv_rates(
        edge_types,
        allowed_edges,
        inv_edge_rates,
        edge_rate_rule=edge_rate_rule,
        voter_rate=voter_rate,
        v1=v1_sorted,
        v2=v2_sorted_by_v1,
        vertex_states=vertex_states,
        deg=deg,
    )
    edge_events[:, 1] = sample_edge_event_times(event_inv_rates, current_time=0.0)

    return edge_events


def init_vertex_events(
    vertex_states: np.ndarray,
    allowed_vertices: np.ndarray,
    inv_vertex_rates: np.ndarray,
    N_edges: int,
) -> np.ndarray:
    """
    Initialize vertex events for an undirected graph based on the inverse rates
    for each vertex state.  The event times are sampled from an exponential
    distribution based on the inverse rates for each vertex state.

    Parameters
    ----------
    vertex_states : np.ndarray
        Array of states for each vertex in the graph.
    allowed_vertices : np.ndarray
        Boolean array indicating which vertex states are allowed to have events.
    inv_vertex_rates : np.ndarray
        Array of inverse rates for each vertex state.
    N_edges : int
        Total number of edges in the graph, used to offset vertex event indices.

    Returns
    -------
    np.ndarray
        Array of vertex events, where each row contains the offset event index
        and the corresponding event time. Disallowed events have np.inf as
        their event time.
    """
    N_vertices = len(vertex_states)
    vertex_events = np.zeros((N_vertices, 2), dtype=np.float64)
    vertex_events[:, 0] = N_edges + np.arange(
        N_vertices
    )  # we later concatenate with edge events
    vertex_events[:, 1] = np.inf

    allowed_mask = allowed_vertices[vertex_states]
    vertex_events[allowed_mask, 1] = np.random.exponential(
        scale=inv_vertex_rates[vertex_states[allowed_mask]], size=allowed_mask.sum()
    )

    return vertex_events


def update_vertex_event_time(
    vertex: int,
    vertex_states: np.ndarray,
    events: np.ndarray,
    allowed_vertices: np.ndarray,
    inv_vertex_rates: np.ndarray,
    N_edges: int,
    current_time: float,
) -> None:
    """
    Update the event time for a specific vertex based on its current state.
    The event time is sampled from an exponential distribution using the
    inverse rate for the current vertex state.

    Parameters
    ----------
    vertex : int
        Index of the vertex to update.
    vertex_states : np.ndarray
        Array of states for each vertex in the graph.
    events : np.ndarray
        Combined edge and vertex event array. Vertex event rows are offset by
        N_edges.
    allowed_vertices : np.ndarray
        Boolean array indicating which vertex states are allowed to have events.
    inv_vertex_rates : np.ndarray
        Array of inverse rates for each vertex state.
    N_edges : int
        Total number of edges in the graph, used to offset vertex event indices.
    current_time : float
        Current simulation time.

    Returns
    -------
    None
        The function updates the event time in the `events` array in place.
    """
    idx = N_edges + vertex
    events[idx, 1] = np.inf

    state = vertex_states[vertex]
    if allowed_vertices[state]:
        events[idx, 1] = current_time + np.random.exponential(
            scale=inv_vertex_rates[state]
        )


def undirected_edge_type(a: np.ndarray | int, b: np.ndarray | int) -> np.ndarray | int:
    """
    Compute undirected edge types from one or more pairs of endpoint states.

    Parameters
    ----------
    a : np.ndarray | int
        State or states of the first endpoint.
    b : np.ndarray | int
        State or states of the second endpoint.

    Returns
    -------
    np.ndarray | int
        Edge type or edge types computed as hi * (hi + 1) // 2 + lo.
    """

    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    return hi * (hi + 1) // 2 + lo


def update_km_membership_after_state_change(
    Skm_current: np.ndarray,
    Ikm_current: np.ndarray,
    k_val: int,
    m_val: int,
    old_state: int,
    new_state: int,
) -> None:
    """
    Update the Skm and Ikm membership counts after a vertex changes state.

    Parameters
    ----------
    Skm_current : np.ndarray
        Array representing the current S_km membership counts.
    Ikm_current : np.ndarray
        Array representing the current I_km membership counts.
    k_val : int
        Degree of the vertex.
    m_val : int
        Number of infected neighbors of the vertex.
    old_state : int
        Previous state of the vertex.
    new_state : int
        New state of the vertex.

    Returns
    -------
    None
        The function updates the Skm and Ikm arrays in place.
    """
    if old_state == new_state:
        return

    if old_state == 0:
        Skm_current[k_val, m_val] -= 1
    elif old_state == 1:
        Ikm_current[k_val, m_val] -= 1
    else:
        raise ValueError(f"Unsupported old vertex state: {old_state}")

    if new_state == 0:
        Skm_current[k_val, m_val] += 1
    elif new_state == 1:
        Ikm_current[k_val, m_val] += 1
    else:
        raise ValueError(f"Unsupported new vertex state: {new_state}")


def update_neighbor_km_after_infected_neighbor_delta(
    Skm_current: np.ndarray,
    Ikm_current: np.ndarray,
    deg: np.ndarray,
    m: np.ndarray,
    nbr: np.ndarray,
    vertex_states: np.ndarray,
    infected_neighbor_delta: int,
) -> None:
    """
    Update the Skm and Ikm membership counts for the neighbors of a vertex after
    a change in the number of infected neighbors.

    Parameters
    ----------
    Skm_current : np.ndarray
        Array representing the current S_km membership counts.
    Ikm_current : np.ndarray
        Array representing the current I_km membership counts.
    deg : np.ndarray
        Array representing the degrees of the vertices.
    m : np.ndarray
        Array representing the number of infected neighbors for each vertex.
    nbr : np.ndarray
        Array of neighbor vertex indices.
    vertex_states : np.ndarray
        Array representing the current states of the vertices.
    infected_neighbor_delta : int
        Change in the number of infected neighbors.

    Returns
    -------
    None
        The function updates the Skm and Ikm arrays in place.
    """
    if infected_neighbor_delta == 0 or nbr.size == 0:
        return

    m_old = m[nbr]
    k_vals = deg[nbr]
    m_new = m_old + infected_neighbor_delta

    invalid = (m_new < 0) | (m_new > k_vals)
    if invalid.any():
        bad_vertex = nbr[np.flatnonzero(invalid)[0]]
        raise RuntimeError(
            "Invalid infected-neighbor count update for vertex "
            f"{bad_vertex}: m_old={m[bad_vertex]}, "
            f"delta={infected_neighbor_delta}, "
            f"k={deg[bad_vertex]}"
        )

    S_nbrs = nbr[vertex_states[nbr] == 0]
    I_nbrs = nbr[vertex_states[nbr] == 1]

    k_S_nbrs = deg[S_nbrs]
    m_S_old_nbrs = m[S_nbrs]
    m_S_new_nbrs = m_S_old_nbrs + infected_neighbor_delta

    k_I_nbrs = deg[I_nbrs]
    m_I_old_nbrs = m[I_nbrs]
    m_I_new_nbrs = m_I_old_nbrs + infected_neighbor_delta

    np.add.at(Skm_current, (k_S_nbrs, m_S_old_nbrs), -1)
    np.add.at(Skm_current, (k_S_nbrs, m_S_new_nbrs), +1)
    np.add.at(Ikm_current, (k_I_nbrs, m_I_old_nbrs), -1)
    np.add.at(Ikm_current, (k_I_nbrs, m_I_new_nbrs), +1)

    m[nbr] = m_new


def update_edges_after_vertex_change_undirected(
    vertex: int,
    vertex_states: np.ndarray,
    v2_sorted_by_v1: np.ndarray,
    v1_sorted_by_v2: np.ndarray,
    edge_ids_sorted_by_v2: np.ndarray,
    ptr_v1: np.ndarray,
    ptr_v2: np.ndarray,
    deg: np.ndarray,
    m: np.ndarray,
    edge_types: np.ndarray,
    events: np.ndarray,
    allowed: np.ndarray,
    inv_rates: np.ndarray,
    current_time: float,
    Skm_current: np.ndarray,
    Ikm_current: np.ndarray,
    infected_neighbor_delta: int,
    edge_rate_rule=EDGE_RATE_RULE_STATE,
    voter_rate=None,
) -> None:
    """
    Update the edges and their event times after a vertex changes state in an undirected graph.
    """
    validate_dynamics_rules(
        edge_rate_rule=edge_rate_rule,
        contact_rule=CONTACT_RULE_INFECTION,
        voter_rate=voter_rate,
    )

    # vertex already changed!
    v_state = vertex_states[vertex]

    # =========================================================
    # 1. edges where vertex is v1
    # =========================================================
    s0 = ptr_v1[vertex]
    s1 = ptr_v1[vertex + 1]

    if s1 > s0:
        nbr = v2_sorted_by_v1[s0:s1]
        nbr_states = vertex_states[nbr]

        new_types = undirected_edge_type(v_state, nbr_states)

        edge_types[s0:s1] = new_types

        # reset event times
        events[s0:s1, 1] = np.inf

        event_inv_rates = edge_event_inv_rates(
            new_types,
            allowed,
            inv_rates,
            edge_rate_rule=edge_rate_rule,
            voter_rate=voter_rate,
            v1=np.full_like(nbr, vertex),
            v2=nbr,
            vertex_states=vertex_states,
            deg=deg,
        )
        events[s0:s1, 1] = sample_edge_event_times(
            event_inv_rates, current_time=current_time
        )

        update_neighbor_km_after_infected_neighbor_delta(
            Skm_current,
            Ikm_current,
            deg,
            m,
            nbr,
            vertex_states,
            infected_neighbor_delta,
        )

    # =========================================================
    # 2. edges where vertex is v2
    # =========================================================
    t0, t1 = ptr_v2[vertex], ptr_v2[vertex + 1]

    if t1 > t0:
        nbr = v1_sorted_by_v2[t0:t1]
        e_ids = edge_ids_sorted_by_v2[t0:t1]

        nbr_states = vertex_states[nbr]

        new_types = undirected_edge_type(nbr_states, v_state)

        edge_types[e_ids] = new_types

        event_inv_rates = edge_event_inv_rates(
            new_types,
            allowed,
            inv_rates,
            edge_rate_rule=edge_rate_rule,
            voter_rate=voter_rate,
            v1=nbr,
            v2=np.full_like(nbr, vertex),
            vertex_states=vertex_states,
            deg=deg,
        )
        events[e_ids, 1] = sample_edge_event_times(
            event_inv_rates, current_time=current_time
        )

        update_neighbor_km_after_infected_neighbor_delta(
            Skm_current,
            Ikm_current,
            deg,
            m,
            nbr,
            vertex_states,
            infected_neighbor_delta,
        )

    return


#########################################################################################


def step(
    N_edges: int,
    vertex_states: np.ndarray,
    not_vertex_states: np.ndarray,
    events: np.ndarray,
    edge_types: np.ndarray,
    allowed_edges: np.ndarray,
    inv_edge_rates: np.ndarray,
    allowed_vertices: np.ndarray,
    inv_vertex_rates: np.ndarray,
    v1_sorted: np.ndarray,
    v2_sorted_by_v1: np.ndarray,
    v1_sorted_by_v2: np.ndarray,
    edge_ids_sorted_by_v2: np.ndarray,
    ptr_v1: np.ndarray,
    ptr_v2: np.ndarray,
    deg: np.ndarray,
    m: np.ndarray,
    n_states: int,
    current_time: float,
    current_counts: np.ndarray,
    Skm_current: np.ndarray,
    Ikm_current: np.ndarray,
    edge_rate_rule=EDGE_RATE_RULE_STATE,
    contact_rule=CONTACT_RULE_INFECTION,
    voter_rate=None,
) -> tuple[int, float, np.ndarray]:
    """
    Perform one Gillespie step.

    The next event is selected as the earliest scheduled edge or vertex event.

    Edge events use contact_rule to choose a source and target vertex, then set
    the target state equal to the source state. For infection dynamics, state 1
    copies onto state 0. For node-voter dynamics, the target endpoint is chosen
    with probability proportional to inverse degree.

    Vertex events currently reset the selected vertex to state 0. In SIS this
    represents recovery I -> S.

    Returns
    -------
    tuple[int, float, np.ndarray]
        check, updated simulation time, and updated vertex-state counts.
    """
    validate_dynamics_rules(
        edge_rate_rule=edge_rate_rule,
        contact_rule=contact_rule,
        voter_rate=voter_rate,
    )

    allowed_edge_mask = allowed_edges[edge_types]
    allowed_vertex_mask = allowed_vertices[vertex_states]

    allowed_mask = np.concatenate((allowed_edge_mask, allowed_vertex_mask))

    if not allowed_mask.any():
        return 0, current_time, current_counts

    next_idx = np.argmin(np.where(allowed_mask, events[:, 1], np.inf))
    current_time = events[next_idx, 1]

    # =========================================================
    # EVENT TYPE SELECTION
    # =========================================================

    if next_idx < N_edges:  # edge event
        edge_id = next_idx

        v1 = v1_sorted[edge_id]
        v2 = v2_sorted_by_v1[edge_id]

        src, tgt = choose_contact_source_target(
            v1,
            v2,
            vertex_states,
            deg,
            contact_rule=contact_rule,
        )

        old_state = vertex_states[tgt]
        change_state_by_contact_process(vertex_states, not_vertex_states, src, tgt)
        new_state = vertex_states[tgt]

        # updated vertex is the one that changed state (the target)
        updated_vertex = tgt

    else:
        # vertex event
        vertex = next_idx - N_edges
        old_state = vertex_states[vertex]
        change_vertex_state_by_vertex_event(vertex_states, vertex, 0)
        new_state = vertex_states[vertex]
        updated_vertex = vertex

    k_val = deg[updated_vertex]
    m_val = m[updated_vertex]

    update_km_membership_after_state_change(
        Skm_current, Ikm_current, k_val, m_val, old_state, new_state
    )

    infected_neighbor_delta = new_state - old_state

    # =========================================================
    # vertex event refresh
    # =========================================================
    update_vertex_event_time(
        updated_vertex,
        vertex_states,
        events,
        allowed_vertices,
        inv_vertex_rates,
        N_edges,
        current_time,
    )

    # =========================================================
    # edge updates (UNDIRECTED version)
    # =========================================================
    update_edges_after_vertex_change_undirected(
        updated_vertex,
        vertex_states,
        v2_sorted_by_v1,
        v1_sorted_by_v2,
        edge_ids_sorted_by_v2,
        ptr_v1,
        ptr_v2,
        deg,
        m,
        edge_types,
        events,
        allowed_edges,
        inv_edge_rates,
        current_time,
        Skm_current,
        Ikm_current,
        infected_neighbor_delta,
        edge_rate_rule=edge_rate_rule,
        voter_rate=voter_rate,
    )

    current_counts = np.bincount(vertex_states, minlength=n_states)

    return (1, current_time, current_counts)
