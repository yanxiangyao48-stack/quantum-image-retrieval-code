import re
import time
from typing import Dict, List, Tuple

import kaiwu as kw
import networkx as nx
import numpy as np
from kaiwu.qubo import make


class CIMSolver:
    """Build and solve a graph-similarity QUBO model based on conflict graphs.

    Pipeline:
    1) Extract topological features from two input graphs.
    2) Build a conflict graph from candidate node pairs.
    3) Convert the conflict graph into a QUBO objective.
    4) Convert QUBO to Ising and solve with classical optimizers.
    5) Compute graph-level similarity from the selected node pairs.
    """

    DAGschedulerName = "graph_similarity_scheduler"
    DAGexecutorName = "graph_similarity_executor"
    Owner = "Yanxy"
    Email = ["yanxiangyao21@mails.ucas.ac.cn"]

    _VAR_PATTERN = re.compile(r"\((-?\d+)\s*,\s*(-?\d+)\)")

    def __init__(
        self,
        pump: float = 1.5,
        noise: float = 0.0,
        laps: int = 1000,
        delta_time: float = 0.1,
        normalization: float = 0.9,
        iterations: int = 1000,
        min_sim: float = 0.75,
        distance_threshold: float = 1.0,
        delta: float = 0.5,
    ) -> None:
        # Model hyperparameters used in conflict-graph construction and scoring.
        self.w_sim = 0.5
        self.min_sim = min_sim
        self.distance_threshold = distance_threshold
        self.delta = delta

        # Reserved solver-related parameters (kept for compatibility/future CIM tuning).
        self.pump = pump
        self.noise = noise
        self.laps = laps
        self.delta_time = delta_time
        self.normalization = normalization
        self.iterations = iterations

        # Runtime artifacts created in prepare_model and reused in solve methods.
        self.conflict_graph = None
        self.z_set = None
        self.q_obj = None
        self.cim = None
        self.matrix = None

    def get_node_features(self, graph: nx.Graph) -> Dict[int, Dict[str, float]]:
        """Extract node-level topological features.

        Current feature set:
        - degree
        - clustering coefficient
        """
        features: Dict[int, Dict[str, float]] = {}
        degrees = dict(graph.degree())
        clustering = nx.clustering(graph)

        for node in graph.nodes():
            features[node] = {
                "degree": float(degrees[node]),
                "clustering": float(clustering.get(node, 0.0)),
            }
        return features

    def compute_node_similarity(
        self, features1: Dict[str, float], features2: Dict[str, float]
    ) -> float:
        """Compute node-pair similarity from degree and clustering features.

        Each component is normalized to [0, 1], then averaged.
        """
        sim_degree = 1.0 - abs(features1["degree"] - features2["degree"]) / max(
            features1["degree"], features2["degree"], 1.0
        )
        sim_cluster = 1.0 - abs(features1["clustering"] - features2["clustering"])
        return (sim_degree + sim_cluster) / 2.0

    @staticmethod
    def _lookup_distance(
        shortest_paths: Dict[int, Dict[int, int]], source: int, target: int
    ) -> float:
        # Return +inf when no path is found, so this pair is treated as highly inconsistent.
        return float(shortest_paths.get(source, {}).get(target, np.inf))

    def construct_conflict_graph(self, g1: nx.Graph, g2: nx.Graph) -> nx.Graph:
        """Build conflict graph with candidate node pairs and conflict edges.

        Conflict-graph node:
        - (u, v), where u in g1 and v in g2, if node similarity >= min_sim.

        Conflict-graph edge:
        - Added between (u1, v1) and (u2, v2) if topological-distance difference
          exceeds distance_threshold.
        """
        conflict_graph = nx.Graph()
        features1 = self.get_node_features(g1)
        features2 = self.get_node_features(g2)

        # Precompute shortest paths once for better performance in pair loops.
        shortest_path_g1 = dict(nx.shortest_path_length(g1))
        shortest_path_g2 = dict(nx.shortest_path_length(g2))

        # Step 1: add candidate node pairs according to local topological similarity.
        for u in g1.nodes():
            for v in g2.nodes():
                similarity = self.compute_node_similarity(features1[u], features2[v])
                if similarity >= self.min_sim:
                    conflict_graph.add_node((u, v), weight=similarity)

        # Step 2: add conflict edges for pairwise topological inconsistency.
        nodes = list(conflict_graph.nodes())
        for i in range(len(nodes)):
            u1, v1 = nodes[i]
            for j in range(i + 1, len(nodes)):
                u2, v2 = nodes[j]
                d1 = self._lookup_distance(shortest_path_g1, u1, u2)
                d2 = self._lookup_distance(shortest_path_g2, v1, v2)
                if abs(d1 - d2) > self.distance_threshold:
                    conflict_graph.add_edge(nodes[i], nodes[j], weight=1.0)

        return conflict_graph

    def prepare_model(self, g1: nx.Graph, g2: nx.Graph) -> Tuple[int, int]:
        """Prepare QUBO/Ising model from two graphs.

        Returns:
        - number of conflict-graph nodes
        - number of conflict-graph edges
        """
        self.conflict_graph = self.construct_conflict_graph(g1, g2)
        nodes = list(self.conflict_graph.nodes())
        if not nodes:
            raise ValueError(
                "No candidate node pairs remain after filtering. "
                "Try lowering min_sim or check graph inputs."
            )

        # One binary decision variable for each candidate node pair.
        self.z_set = {n: kw.qubo.Binary(f"z_{n}") for n in nodes}

        # Objective term A (reward): keep high-similarity candidate pairs.
        vertices = kw.qubo.quicksum(
            self.z_set[n] * self.conflict_graph.nodes[n]["weight"] for n in nodes
        )
        # Objective term B (penalty): avoid selecting mutually conflicting pairs.
        edges = kw.qubo.quicksum(
            self.z_set[i] * self.z_set[j] * self.conflict_graph[i][j]["weight"]
            for i, j in self.conflict_graph.edges()
        )

        # Minimize: -reward + 2 * penalty (2 is the conflict penalty multiplier).
        self.q_obj = make(-vertices + 2.0 * edges)

        # Convert QUBO to Ising matrix accepted by Kaiwu solvers.
        self.cim = kw.qubo.qubo_model_to_ising_model(self.q_obj)
        self.matrix = np.asarray(self.cim.get_ising()["ising"], dtype=float)
        return len(nodes), self.conflict_graph.number_of_edges()

    def _ensure_model_ready(self) -> None:
        # Guard against calling solve methods before prepare_model.
        if self.matrix is None or self.cim is None:
            raise RuntimeError(
                "Model is not prepared. Call prepare_model(g1, g2) before solve."
            )

    def compute_graph_similarity(
        self, g1: nx.Graph, g2: nx.Graph, sol_dict: Dict[str, int]
    ) -> float:
        """Compute graph similarity from selected node pairs.

        The solver returns a variable dictionary (e.g., z_(u, v) -> {0,1}).
        We extract all selected pairs and compute coverage on both graphs.
        Final score is a weighted combination of max/min coverage.
        """
        matched_pairs: List[Tuple[int, int]] = []
        for key, value in sol_dict.items():
            if value != 1:
                continue
            # Parse "(u, v)" robustly from variable names like "z_(3, 5)".
            match = self._VAR_PATTERN.search(key)
            if match is None:
                continue
            matched_pairs.append((int(match.group(1)), int(match.group(2))))

        # If no pair is selected, similarity is zero.
        if not matched_pairs:
            return 0.0

        # Coverage measures how many unique nodes are matched on each side.
        coverage_g1 = len({u for u, _ in matched_pairs}) / max(g1.number_of_nodes(), 1)
        coverage_g2 = len({v for _, v in matched_pairs}) / max(g2.number_of_nodes(), 1)
        # Blend max/min coverage using delta.
        return self.delta * max(coverage_g1, coverage_g2) + (1.0 - self.delta) * min(
            coverage_g1, coverage_g2
        )

    def sa_solve(
        self,
        initial_temperature: float = 100.0,
        alpha: float = 0.95,
        cutoff_temperature: float = 1.0,
        iterations_per_t: int = 100,
        size_limit: int = 100,
    ) -> Tuple[Dict[str, int], np.ndarray, float]:
        """Solve Ising model with Simulated Annealing (SA).

        Returns:
        - solution dictionary
        - best state vector
        - runtime (seconds)
        """
        self._ensure_model_ready()
        start_time = time.time()

        # Kaiwu SA optimizer with temperature schedule.
        optimizer = kw.classical.SimulatedAnnealingOptimizer(
            initial_temperature=initial_temperature,
            alpha=alpha,
            cutoff_temperature=cutoff_temperature,
            iterations_per_t=iterations_per_t,
            size_limit=size_limit,
        )
        output = optimizer.solve(self.matrix)
        # Convert solver output into (variable -> 0/1) form.
        sol_dict, best = self.get_solutions(self.cim, self.matrix, output)
        runtime = time.time() - start_time
        return sol_dict, best, runtime

    def tabu_solve(
        self, max_iter: int, size_limit: int = 1
    ) -> Tuple[Dict[str, int], np.ndarray, float]:
        """Solve Ising model with Tabu Search (TS)."""
        self._ensure_model_ready()
        start_time = time.time()

        # Kaiwu Tabu Search optimizer.
        optimizer = kw.classical.TabuSearchOptimizer(
            max_iter=max_iter,
            size_limit=size_limit,
        )
        output = optimizer.solve(self.matrix)
        sol_dict, best = self.get_solutions(self.cim, self.matrix, output)
        runtime = time.time() - start_time
        return sol_dict, best, runtime

    @staticmethod
    def get_solutions(
        cim, matrix: np.ndarray, output
    ) -> Tuple[Dict[str, int], np.ndarray]:
        """Pick the lowest-energy solution and convert it to a variable dictionary.

        Kaiwu returns multiple candidate states and their energies.
        This function keeps the best state (minimum energy).
        """
        sampled = kw.sampler.optimal_sampler(matrix, output, 0, negtail_ff=True)
        if not isinstance(sampled, tuple) or len(sampled) != 2:
            raise ValueError(
                "Invalid output from optimal_sampler: expected (states, energies)."
            )

        states, energies = sampled
        if len(states) == 0 or len(energies) == 0:
            raise ValueError("No candidate solution returned by optimizer.")

        min_energy_index = int(np.argmin(energies))
        best = states[min_energy_index]
        variables = cim.get_variables()
        sol_dict = kw.qubo.get_sol_dict(best, variables)
        return sol_dict, best
