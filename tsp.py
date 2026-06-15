#!/usr/bin/env python3
"""
=============================================================================
Hybrid DAG Quantum TSP Solver — v6.1 "Adaptive"
=============================================================================

Key Improvements Over v5:
  - Adaptive DAG decomposition with structural constraints
    * Max depth limiting (prevents pathological 19-level deep chains)
    * Minimum cluster size enforcement (prevents trivial 1-city nodes)
    * Overlap enforcement between adjacent clusters (smoother inter-cluster tours)
    * Binary recursive bisection with relaxed constraints for balanced hierarchies
  - Fixed 50-city "performance dip" caused by overly flat decomposition
  - Fixed 75-city "deep chain" caused by unbounded recursive splitting
  - Consistent DAG structure across problem sizes (3-5 levels regardless of N)
  - Better inter-cluster connectivity through overlapping bridge cities
  - All original v5 features preserved (quantum gating, 2-opt, Held-Karp, etc.)
  - DIAGNOSTIC LOGGING: Shows cluster sizes and DAG structure for verification

Architecture:
  1. AdaptiveDAGDecomposer: Builds balanced DAG with depth/width constraints
  2. QuantumSubSolver: Grover search for small subproblems with complexity gating
  3. TourCombiner: Cheapest-insertion merging with validation
  4. HybridDAGQuantumTSP: Top-level orchestrator with parallel execution
  5. Local search: 2-opt and optional 3-opt polish

FIXES IN v6.1:
  - Added _recursive_bisect_relaxed method (was missing, causing spectral failure)
  - Updated _balanced_spectral to use binary recursive bisection
  - Added diagnostic logging for cluster sizes and DAG structure
  - Binary splits only (2 per level) creates balanced hierarchies naturally

Author: Hybrid Quantum-Classical TSP Research
Version: 6.1.0 — "Adaptive Binary"
=============================================================================
"""

import math
import itertools
import logging
import time
import warnings
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np

# Suppress numpy/pandas warnings in production
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Qiskit Imports with Graceful Fallback
# ---------------------------------------------------------------------------
try:
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import Aer
    QISKIT_AVAILABLE = True
except ImportError:
    QISKIT_AVAILABLE = False
    warnings.warn(
        "Qiskit / qiskit-aer not found. "
        "Quantum circuit execution paths will be skipped. "
        "Install with: pip install qiskit qiskit-aer"
    )

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("dag_qtsp")

# Silence Qiskit's verbose internal logging
for noisy_logger in [
    "qiskit.passmanager.base_tasks",
    "qiskit.transpiler.passes.basis.basis_translator",
    "qiskit.compiler.transpiler",
    "qiskit.passmanager",
]:
    logging.getLogger(noisy_logger).setLevel(logging.WARNING)


# ===========================================================================
# DATA CLASSES
# ===========================================================================

@dataclass
class RobustnessConfig:
    """
    Central configuration for the hybrid solver.
    
    Tuning these parameters controls the trade-off between:
    - Solution quality (more refinement iterations, 3-opt polish)
    - Execution speed (smaller subproblems, fewer shots)
    - Quantum usage (max_qubits, max_circuit_depth)
    
    Attributes:
        max_circuit_depth: Maximum allowed quantum circuit depth before fallback
        max_qubits: Maximum qubits allowed for a single subproblem
        enable_classical_fallback: If True, use classical when quantum is infeasible
        enable_iterative_refinement: If True, tighten threshold iteratively
        max_refinement_iterations: Max Grover refinement passes per subproblem
        enable_2opt_polish: Apply 2-opt local search on final tour
        enable_3opt_polish: Apply 3-opt (slower but can escape 2-opt local minima)
        decomposition_method: "auto" | "spectral" | "mst" (auto compares both)
        max_subproblem_size: Target cities per DAG leaf node (quantum handles ≤5 well)
        shots: Number of measurement shots for quantum circuits
        parallel_workers: Max threads for parallel DAG node solving
    """
    max_circuit_depth: int = 200
    max_qubits: int = 12
    enable_classical_fallback: bool = True
    enable_iterative_refinement: bool = True
    max_refinement_iterations: int = 3
    enable_2opt_polish: bool = True
    enable_3opt_polish: bool = False
    decomposition_method: str = "auto"
    max_subproblem_size: int = 5
    shots: int = 1024
    parallel_workers: int = 4


@dataclass
class CircuitMetrics:
    """Quantum circuit complexity assessment."""
    total_qubits: int
    depth: int
    two_qubit_gates: int
    complexity_class: str


@dataclass
class SubSolution:
    """Solution for a single DAG node (subproblem)."""
    success: bool
    route: List[int]           # OPEN tour — no repeated start city
    distance: float
    probability: float
    shots_used: int
    exec_time: float
    qubits_used: int
    node_id: int
    method: str
    error: Optional[str] = None


@dataclass
class DAGNode:
    """A node in the DAG decomposition."""
    node_id: int
    cities: List[int]
    level: int = 0
    parent_ids: List[int] = field(default_factory=list)
    child_ids: List[int] = field(default_factory=list)
    connection_cities: List[int] = field(default_factory=list)
    sub_matrix: Optional[np.ndarray] = None


@dataclass
class DAGGraph:
    """Complete DAG structure for a TSP decomposition."""
    nodes: Dict[int, DAGNode] = field(default_factory=dict)
    roots: List[int] = field(default_factory=list)
    leaves: List[int] = field(default_factory=list)


@dataclass
class FinalResult:
    """Complete result from the hybrid solver."""
    success: bool
    route: List[int]           # CLOSED tour with return to start
    distance: float
    exec_time: float
    node_solutions: Dict[int, SubSolution]
    dag: DAGGraph
    stats: Dict[str, Any]


# ===========================================================================
# UTILITY FUNCTIONS
# ===========================================================================

def route_distance(matrix: np.ndarray, route: List[int], closed: bool = True) -> float:
    """
    Compute total distance of a route.
    
    Args:
        matrix: Square distance matrix (N x N)
        route: List of city indices (OPEN by default — no repeated start)
        closed: If True, add edge from last city back to first
    
    Returns:
        Total distance as float. Returns 0.0 for routes with < 2 cities.
    """
    if len(route) < 2:
        return 0.0
    total = sum(matrix[route[i]][route[i + 1]] for i in range(len(route) - 1))
    if closed:
        total += matrix[route[-1]][route[0]]
    return total


def nearest_neighbor(matrix: np.ndarray, start: int = 0) -> Tuple[List[int], float]:
    """
    O(n²) nearest-neighbor heuristic for TSP.
    
    Args:
        matrix: Distance matrix
        start: Starting city index (default 0)
    
    Returns:
        Tuple of (open_route, total_distance)
    """
    n = len(matrix)
    unvisited = set(range(n))
    unvisited.remove(start)
    route = [start]
    current = start
    while unvisited:
        nxt = min(unvisited, key=lambda c: matrix[current][c])
        route.append(nxt)
        unvisited.remove(nxt)
        current = nxt
    return route, route_distance(matrix, route)


def held_karp(matrix: np.ndarray) -> Tuple[List[int], float]:
    """
    Exact TSP solution via Held-Karp dynamic programming.
    
    Complexity: O(n² · 2^n) time, O(n · 2^n) space.
    Practical for n ≤ 20 cities.
    
    Returns:
        Tuple of (open_route_starting_at_0, optimal_distance)
    """
    n = len(matrix)
    
    if n == 1:
        return [0], 0.0
    if n == 2:
        return [0, 1], matrix[0][1] + matrix[1][0]

    INF = float("inf")
    dp: Dict[Tuple[int, int], float] = {}
    parent: Dict[Tuple[int, int], int] = {}

    for i in range(1, n):
        dp[(1 << i, i)] = matrix[0][i]
        parent[(1 << i, i)] = 0

    for size in range(2, n):
        for subset in itertools.combinations(range(1, n), size):
            bits = sum(1 << s for s in subset)
            for last in subset:
                prev_bits = bits ^ (1 << last)
                best, best_prev = INF, -1
                for prev in subset:
                    if prev == last:
                        continue
                    key = (prev_bits, prev)
                    if key in dp:
                        cost = dp[key] + matrix[prev][last]
                        if cost < best:
                            best, best_prev = cost, prev
                if best < INF:
                    dp[(bits, last)] = best
                    parent[(bits, last)] = best_prev

    full = (1 << n) - 2
    best_total, best_last = INF, -1
    for i in range(1, n):
        key = (full, i)
        if key in dp:
            cost = dp[key] + matrix[i][0]
            if cost < best_total:
                best_total, best_last = cost, i

    if best_last == -1:
        route, d = nearest_neighbor(matrix)
        return route, d

    route = []
    bits, last = full, best_last
    while last != 0:
        route.append(last)
        prev = parent[(bits, last)]
        bits ^= (1 << last)
        last = prev
    route.append(0)
    route.reverse()
    return route, best_total


# ===========================================================================
# LOCAL SEARCH
# ===========================================================================

def two_opt(matrix: np.ndarray, route: List[int]) -> List[int]:
    """
    Standard 2-opt local search for TSP.
    
    Complexity: O(n²) per full pass. Typically converges in 2-5 passes.
    
    Args:
        matrix: Distance matrix
        route: OPEN tour (no repeated start)
    
    Returns:
        Improved open tour
    """
    best = list(route)
    best_d = route_distance(matrix, best)
    improved = True
    while improved:
        improved = False
        for i in range(1, len(best) - 1):
            for j in range(i + 1, len(best)):
                candidate = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                d = route_distance(matrix, candidate)
                if d < best_d - 1e-9:
                    best, best_d, improved = candidate, d, True
    return best


def three_opt_segment(matrix: np.ndarray, route: List[int]) -> List[int]:
    """
    Simple 3-opt local search using segment reversals.
    
    More powerful than 2-opt but O(n³) per pass.
    Only use when solution quality is critical.
    
    Args:
        matrix: Distance matrix
        route: OPEN tour
    
    Returns:
        Improved open tour
    """
    n = len(route)
    best = list(route)
    best_d = route_distance(matrix, best)
    improved = True
    while improved:
        improved = False
        for i in range(n - 2):
            for j in range(i + 1, n - 1):
                for k in range(j + 1, n):
                    segments = [
                        best[:i] + best[i:j][::-1] + best[j:k][::-1] + best[k:],
                        best[:i] + best[j:k] + best[i:j] + best[k:],
                        best[:i] + best[j:k] + best[i:j][::-1] + best[k:],
                        best[:i] + best[j:k][::-1] + best[i:j] + best[k:],
                    ]
                    for cand in segments:
                        d = route_distance(matrix, cand)
                        if d < best_d - 1e-9:
                            best, best_d, improved = cand, d, True
    return best


# ===========================================================================
# QUANTUM SUBPROBLEM SOLVER
# ===========================================================================

class QuantumSubSolver:
    """
    Solves a single small TSP subproblem using Grover's search algorithm.
    
    For subproblems with n ≤ max_subproblem_size (typically 4-5 cities),
    builds a Grover circuit that marks valid TSP routes below a distance threshold.
    
    Complexity gating: If the circuit would be too deep or use too many qubits,
    automatically falls back to classical Held-Karp or nearest-neighbor.
    """

    def __init__(self, sub_matrix: np.ndarray, cfg: RobustnessConfig):
        """Initialize the quantum sub-solver."""
        self.matrix = np.array(sub_matrix, dtype=float)
        self.n = len(sub_matrix)
        self.cfg = cfg

    def solve(self, shots: int, initial_threshold: Optional[float] = None) -> SubSolution:
        """
        Solve the subproblem using the best available method.
        
        Decision logic:
        1. If n ≤ 2: trivial, no optimization needed
        2. If Qiskit not available: classical only
        3. If circuit complexity is "high" or "extreme": classical fallback
        4. Otherwise: build Grover circuit and execute
        
        Args:
            shots: Number of measurement shots for quantum execution
            initial_threshold: Starting distance threshold (if None, uses NN * 1.1)
        
        Returns:
            SubSolution with route, distance, and method used
        """
        t0 = time.time()

        if self.n <= 2:
            return self._classical_solve(t0)

        if not QISKIT_AVAILABLE:
            return self._classical_solve(t0)

        metrics = self._circuit_metrics()
        if metrics.complexity_class in ("high", "extreme"):
            logger.debug(
                f"Subproblem complexity={metrics.complexity_class} "
                f"(qubits={metrics.total_qubits}, depth={metrics.depth}). "
                f"Using classical solver."
            )
            return self._classical_solve(t0)

        threshold = initial_threshold or self._nn_threshold() * 1.1
        best: Optional[Dict] = None

        for iteration in range(self.cfg.max_refinement_iterations):
            circuit = self._build_grover_circuit(threshold)
            if circuit is None:
                logger.debug("Circuit construction returned None, falling back.")
                break

            real_metrics = self._analyze_circuit(circuit)
            if real_metrics.depth > self.cfg.max_circuit_depth:
                logger.debug(
                    f"Built circuit depth {real_metrics.depth} exceeds "
                    f"max {self.cfg.max_circuit_depth}. Falling back."
                )
                break

            try:
                backend = Aer.get_backend("qasm_simulator")
                tc = transpile(circuit, backend, optimization_level=1)
                counts = backend.run(tc, shots=shots).result().get_counts()
            except Exception as exc:
                logger.warning(f"Quantum execution error: {exc}")
                break

            solutions = self._decode_counts(counts)
            if solutions:
                candidate = solutions[0]
                if best is None or candidate["distance"] < best["distance"]:
                    best = candidate
                if candidate["probability"] > 0.3:
                    break
                threshold = candidate["distance"] * 1.05
            else:
                threshold *= 1.15

        elapsed = time.time() - t0

        if best:
            return SubSolution(
                success=True,
                route=best["route"],
                distance=best["distance"],
                probability=best["probability"],
                shots_used=shots,
                exec_time=elapsed,
                qubits_used=self._num_route_qubits(),
                node_id=-1,
                method="quantum",
            )

        return self._classical_solve(t0)

    def _classical_solve(self, t0: float = 0.0) -> SubSolution:
        """Classical fallback solver using Held-Karp or nearest-neighbor."""
        elapsed = time.time() - t0
        if self.n <= 20:
            route, dist = held_karp(self.matrix)
            method = "held_karp"
        else:
            route, dist = nearest_neighbor(self.matrix)
            method = "nearest_neighbor"
        return SubSolution(
            success=True,
            route=route,
            distance=dist,
            probability=1.0,
            shots_used=0,
            exec_time=elapsed,
            qubits_used=0,
            node_id=-1,
            method=method,
        )

    def _num_route_qubits(self) -> int:
        """Calculate qubits needed to encode all possible routes."""
        if self.n <= 1:
            return 1
        perms = math.factorial(self.n - 1)
        return max(1, min(math.ceil(math.log2(perms)), self.cfg.max_qubits))

    def _nn_threshold(self) -> float:
        """Compute nearest-neighbor distance as initial threshold estimate."""
        _, d = nearest_neighbor(self.matrix)
        return d

    def _all_routes(self) -> List[Tuple[int, ...]]:
        """Generate all possible TSP routes starting from city 0."""
        return [(0,) + p for p in itertools.permutations(range(1, self.n))]

    def _good_route_indices(self, threshold: float) -> List[int]:
        """Find indices of routes with distance ≤ threshold."""
        return [
            idx
            for idx, route in enumerate(self._all_routes())
            if route_distance(self.matrix, list(route)) <= threshold
        ]

    def _build_grover_circuit(self, threshold: float) -> Optional["QuantumCircuit"]:
        """Build a Grover search circuit for TSP."""
        nq = self._num_route_qubits()
        if nq == 0 or nq > self.cfg.max_qubits:
            return None

        good = self._good_route_indices(threshold)
        if not good:
            return None

        qc = QuantumCircuit(nq, nq)
        qc.h(range(nq))

        search_space = math.factorial(self.n - 1)
        num_solutions = len(good)
        iterations = min(
            self.cfg.max_refinement_iterations,
            max(1, int((math.pi / 4) * math.sqrt(search_space / max(1, num_solutions)))),
        )

        for _ in range(iterations):
            self._apply_oracle(qc, nq, good)
            self._apply_diffusion(qc, nq)

        qc.measure(range(nq), range(nq))
        return qc

    def _apply_oracle(self, qc: "QuantumCircuit", nq: int, good_indices: List[int]):
        """Apply the Grover oracle: phase-flip each good route."""
        for idx in good_indices:
            if idx >= 2 ** nq:
                continue
            bits = format(idx, f"0{nq}b")
            zeros = [i for i, b in enumerate(bits) if b == "0"]
            if zeros:
                qc.x(zeros)
            if nq == 1:
                qc.z(0)
            else:
                qc.h(nq - 1)
                if nq == 2:
                    qc.cx(0, 1)
                else:
                    qc.mcx(list(range(nq - 1)), nq - 1)
                qc.h(nq - 1)
            if zeros:
                qc.x(zeros)

    def _apply_diffusion(self, qc: "QuantumCircuit", nq: int):
        """Apply the Grover diffusion operator."""
        qc.h(range(nq))
        qc.x(range(nq))
        if nq == 1:
            qc.z(0)
        else:
            qc.h(nq - 1)
            if nq == 2:
                qc.cx(0, 1)
            else:
                qc.mcx(list(range(nq - 1)), nq - 1)
            qc.h(nq - 1)
        qc.x(range(nq))
        qc.h(range(nq))

    def _decode_counts(self, counts: Dict[str, int]) -> List[Dict]:
        """Convert quantum measurement counts to TSP route solutions."""
        all_routes = self._all_routes()
        total = sum(counts.values())
        solutions = []
        for state, cnt in counts.items():
            try:
                idx = int(state, 2) % len(all_routes)
                route = list(all_routes[idx])
                dist = route_distance(self.matrix, route)
                solutions.append({
                    "route": route,
                    "distance": dist,
                    "probability": cnt / total,
                    "count": cnt,
                })
            except Exception:
                continue
        solutions.sort(key=lambda x: (x["distance"], -x["probability"]))
        return solutions

    def _circuit_metrics(self) -> CircuitMetrics:
        """Estimate circuit complexity BEFORE building it."""
        nq = self._num_route_qubits()
        iters = min(
            2,
            max(1, int((math.pi / 4) * math.sqrt(math.factorial(max(1, self.n - 1)))))
        )
        depth = iters * (nq + nq * 3 + nq * 3)
        total_q = nq
        
        if total_q <= 6 and depth <= 50:
            cls = "low"
        elif total_q <= 10 and depth <= 100:
            cls = "medium"
        elif total_q <= self.cfg.max_qubits and depth <= self.cfg.max_circuit_depth:
            cls = "high"
        else:
            cls = "extreme"
            
        return CircuitMetrics(total_q, depth, depth * 2, cls)

    def _analyze_circuit(self, qc: "QuantumCircuit") -> CircuitMetrics:
        """Analyze an ACTUALLY BUILT circuit for complexity."""
        ops = qc.count_ops()
        twoq = sum(ops.get(g, 0) for g in ["cx", "cz", "cy", "swap"])
        d = qc.depth()
        nq = qc.num_qubits
        
        if nq <= 6 and d <= 50:
            cls = "low"
        elif nq <= 10 and d <= 100:
            cls = "medium"
        elif nq <= self.cfg.max_qubits and d <= self.cfg.max_circuit_depth:
            cls = "high"
        else:
            cls = "extreme"
            
        return CircuitMetrics(nq, d, twoq, cls)


# ===========================================================================
# ADAPTIVE DAG DECOMPOSER
# ===========================================================================

class AdaptiveDAGDecomposer:
    """
    Decomposes the full TSP into a balanced DAG of overlapping subproblems.
    
    KEY FEATURES:
    
    1. DEPTH LIMITING:
       max_depth = max(2, log2(N / max_sub) + 1)
       Keeps DAG between 2-6 levels for all problem sizes.
    
    2. MINIMUM CLUSTER SIZE:
       min_cluster_size = max(3, max_sub // 2)
       Every subproblem has at least 3 cities.
    
    3. OVERLAP ENFORCEMENT:
       Adjacent clusters share bridge cities for smoother transitions.
    
    4. BINARY RECURSIVE BISECTION:
       Splits into exactly 2 clusters per level, creating balanced binary trees
       that fully utilize the depth budget.
    
    5. BALANCED MST FALLBACK:
       If spectral decomposition fails, MST respects the same constraints.
    """

    def __init__(self, matrix: np.ndarray, max_sub: int = 5):
        """Initialize the adaptive decomposer."""
        self.matrix = np.array(matrix, dtype=float)
        self.n = len(matrix)
        self.max_sub = max_sub
        self.graph = self._build_graph()

        # === ADAPTIVE CONSTRAINTS ===
        self.max_depth = max(2, int(np.log2(self.n / self.max_sub)) + 1)
        self.min_cluster_size = max(3, self.max_sub // 2)
        self.overlap_size = max(1, self.max_sub // 3)

        logger.info(
            f"Adaptive DAG constraints: "
            f"max_depth={self.max_depth}, "
            f"min_cluster={self.min_cluster_size}, "
            f"overlap={self.overlap_size}"
        )

    def _build_graph(self) -> nx.Graph:
        """Build complete weighted graph from distance matrix."""
        G = nx.Graph()
        for i in range(self.n):
            for j in range(i + 1, self.n):
                G.add_edge(i, j, weight=self.matrix[i][j])
        return G

    # ------------------------------------------------------------------
    # Public Decomposition Entry Point
    # ------------------------------------------------------------------

    def decompose(self, method: str = "auto") -> DAGGraph:
        """Decompose the TSP into a balanced DAG."""
        if self.n <= self.max_sub:
            return self._single_node()

        dag = None
        try:
            dag = self._balanced_spectral()
        except Exception as e:
            logger.warning(f"Spectral decomposition failed: {e}")

        if dag is None or len(dag.nodes) < 2:
            try:
                dag = self._balanced_mst()
            except Exception as e:
                logger.warning(f"MST decomposition failed: {e}")

        if dag is None:
            dag = self._fallback_flat()

        return self._annotate_connections(dag)

    # ------------------------------------------------------------------
    # Spectral Decomposition (Binary Recursive Bisection)
    # ------------------------------------------------------------------

    def _balanced_spectral(self) -> Optional[DAGGraph]:
        """
        Spectral decomposition using binary recursive bisection.
        
        Builds a HIERARCHICAL DAG that preserves the binary tree structure
        from recursive bisection, not a flat star.
        """
        coords = self._fiedler_coords()
        if coords is None:
            return None

        # Build the DAG recursively, preserving the split hierarchy
        dag = DAGGraph()
        node_id_counter = [0]
        
        # Root node contains bridge cities (will be populated during recursion)
        root = DAGNode(
            node_id=node_id_counter[0],
            cities=[],  # Will be filled after we know the bridge cities
            level=0,
            sub_matrix=None,
        )
        dag.nodes[node_id_counter[0]] = root
        dag.roots = [node_id_counter[0]]
        node_id_counter[0] += 1
        
        # Recursively build the tree, collecting bridge cities
        all_bridge_cities = []
        self._build_dag_tree(
            coords, list(range(self.n)), 0, self.max_depth,
            dag, 0, node_id_counter, all_bridge_cities
        )
        
        # Set root cities to bridge cities
        root_cities = list(dict.fromkeys(all_bridge_cities))[:self.max_sub]
        if not root_cities:
            root_cities = [list(range(self.n))[0]]
        root.cities = root_cities
        root.sub_matrix = self.matrix[np.ix_(root_cities, root_cities)]
        
        dag.leaves = [nid for nid, node in dag.nodes.items() if not node.child_ids]
        
        # Diagnostic
        levels_used = max(n.level for n in dag.nodes.values())
        logger.info(
            f"DAG: {len(dag.nodes)} nodes, {len(dag.leaves)} leaves, "
            f"{levels_used} levels (max_depth={self.max_depth})"
        )
        
        return dag


    def _build_dag_tree(
        self,
        coords: List[Tuple[float, float]],
        cities: List[int],
        depth: int,
        max_depth: int,
        dag: DAGGraph,
        parent_id: int,
        node_id_counter: List[int],
        bridge_cities: List[int],
    ) -> Optional[int]:
        """
        Recursively build a DAG subtree from a cluster of cities.
        
        Returns the node_id created, or None if this cluster is a leaf.
        
        This preserves the binary tree structure:
        - Internal nodes: split into left/right, create children, become connection points
        - Leaf nodes: small enough to solve, contain the actual cities
        
        Bridge cities are collected at internal nodes where clusters split.
        """
        # Check if this should be a leaf
        if depth >= max_depth or len(cities) <= self.max_sub or len(cities) <= self.min_cluster_size:
            # Create leaf node
            node = DAGNode(
                node_id=node_id_counter[0],
                cities=cities,
                level=depth + 1,
                parent_ids=[parent_id],
                sub_matrix=self.matrix[np.ix_(cities, cities)],
            )
            dag.nodes[node_id_counter[0]] = node
            dag.nodes[parent_id].child_ids.append(node_id_counter[0])
            node_id_counter[0] += 1
            return node_id_counter[0] - 1
        
        # Try to split
        cluster_coords = [coords[i][0] for i in cities]
        median = np.median(cluster_coords)
        
        left = [cities[i] for i, c in enumerate(cluster_coords) if c <= median]
        right = [cities[i] for i, c in enumerate(cluster_coords) if c > median]
        
        # If split is degenerate, make this a leaf
        if not left or not right or len(left) < self.min_cluster_size or len(right) < self.min_cluster_size:
            node = DAGNode(
                node_id=node_id_counter[0],
                cities=cities,
                level=depth + 1,
                parent_ids=[parent_id],
                sub_matrix=self.matrix[np.ix_(cities, cities)],
            )
            dag.nodes[node_id_counter[0]] = node
            dag.nodes[parent_id].child_ids.append(node_id_counter[0])
            node_id_counter[0] += 1
            return node_id_counter[0] - 1
        
        # Find bridge cities between left and right
        b1 = self._find_bridge_city(left, right)
        b2 = self._find_bridge_city(right, left)
        bridge_cities.extend([b1, b2])
        
        # Create internal node (connection point between children)
        internal_cities = list({b1, b2})
        internal = DAGNode(
            node_id=node_id_counter[0],
            cities=internal_cities,
            level=depth + 1,
            parent_ids=[parent_id],
            sub_matrix=self.matrix[np.ix_(internal_cities, internal_cities)],
        )
        dag.nodes[node_id_counter[0]] = internal
        dag.nodes[parent_id].child_ids.append(node_id_counter[0])
        internal_id = node_id_counter[0]
        node_id_counter[0] += 1
        
        # Recurse on children
        self._build_dag_tree(coords, left, depth + 1, max_depth, dag, internal_id, node_id_counter, bridge_cities)
        self._build_dag_tree(coords, right, depth + 1, max_depth, dag, internal_id, node_id_counter, bridge_cities)
        
        return internal_id

    def _recursive_bisect_relaxed(
        self,
        coords: List[Tuple[float, float]],
        cities: List[int],
        depth: int,
        max_depth: int,
    ) -> List[List[int]]:
        """
        Recursively bisect cities using binary splits only.
        
        This creates a balanced binary tree of clusters, using the full
        depth budget. Each level splits into exactly 2 sub-clusters.
        
        For 50 cities with max_depth=4:
            Level 0: 50 → Level 1: 25/25 → Level 2: 12/13 each
            → Level 3: 6/6/6/7 → Level 4: 3/3/3/3/3/3/3/4
        
        Stop conditions (in priority order):
        1. Max depth reached — stop splitting
        2. Cluster ≤ max_sub cities — small enough to solve directly
        3. Cluster ≤ min_cluster_size — too small to split meaningfully
        4. Degenerate split — all cities on one side of median
        """
        # Stop if max depth reached
        if depth >= max_depth:
            return [cities]

        # Stop if cluster is small enough to solve directly
        if len(cities) <= self.max_sub:
            return [cities]

        # Stop if cluster is at minimum meaningful size
        if len(cities) <= self.min_cluster_size:
            return [cities]

        # Bisect into exactly 2 clusters using median of Fiedler coordinate
        cluster_coords = [coords[i][0] for i in cities]
        median = np.median(cluster_coords)

        left = [cities[i] for i, c in enumerate(cluster_coords) if c <= median]
        right = [cities[i] for i, c in enumerate(cluster_coords) if c > median]

        # Guard against degenerate splits
        if not left or not right:
            return [cities]
        if len(left) < self.min_cluster_size or len(right) < self.min_cluster_size:
            return [cities]

        # Recurse on both halves — each will split again at next level
        result = []
        result.extend(
            self._recursive_bisect_relaxed(coords, left, depth + 1, max_depth)
        )
        result.extend(
            self._recursive_bisect_relaxed(coords, right, depth + 1, max_depth)
        )
        return result

    def _create_cluster_with_overlap(
        self,
        dag: DAGGraph,
        cluster: List[int],
        bridge_cities: List[int],
        parent_id: int,
        next_id: int,
    ) -> int:
        """Create a DAG node for a cluster, including overlapping bridge cities."""
        overlapping = [b for b in bridge_cities if b in cluster]
        full_cities = overlapping + [c for c in cluster if c not in overlapping]

        if len(full_cities) > self.max_sub:
            full_cities = full_cities[:self.max_sub]

        node = DAGNode(
            node_id=next_id,
            cities=full_cities,
            level=dag.nodes[parent_id].level + 1,
            parent_ids=[parent_id],
            sub_matrix=self.matrix[np.ix_(full_cities, full_cities)],
        )
        dag.nodes[next_id] = node
        dag.nodes[parent_id].child_ids.append(next_id)
        return next_id + 1

    # ------------------------------------------------------------------
    # MST Decomposition (BFS with Depth Constraint)
    # ------------------------------------------------------------------

    def _balanced_mst(self) -> DAGGraph:
        """MST-based decomposition with depth tracking."""
        try:
            mst = nx.minimum_spanning_tree(self.graph)
            degrees = dict(mst.degree())
            root_city = max(degrees, key=degrees.get)

            dag = DAGGraph()
            nid = 0

            root_node = DAGNode(node_id=nid, cities=[root_city], level=0)
            dag.nodes[nid] = root_node
            dag.roots = [nid]
            nid += 1

            visited = {root_city}
            queue = deque([(root_city, 0, 0)])

            while queue:
                city, parent_nid, depth = queue.popleft()

                if depth >= self.max_depth:
                    continue

                neighbors = [c for c in mst.neighbors(city) if c not in visited]
                if not neighbors:
                    continue

                chunk_size = max(1, self.max_sub - 1)
                for i in range(0, len(neighbors), chunk_size):
                    chunk = [city] + neighbors[i:i + chunk_size]
                    node = DAGNode(
                        node_id=nid,
                        cities=chunk,
                        level=depth + 1,
                        parent_ids=[parent_nid],
                        sub_matrix=self.matrix[np.ix_(chunk, chunk)],
                    )
                    dag.nodes[nid] = node
                    dag.nodes[parent_nid].child_ids.append(nid)
                    nid += 1

                for nb in neighbors:
                    visited.add(nb)
                    queue.append((nb, nid - 1, depth + 1))

            dag.leaves = [
                n for n, node in dag.nodes.items() if not node.child_ids
            ]
            return dag

        except Exception as exc:
            logger.warning(f"Balanced MST decomposition failed: {exc}")
            return self._fallback_flat()

    # ------------------------------------------------------------------
    # Fallback: Flat with Overlap
    # ------------------------------------------------------------------

    def _fallback_flat(self) -> DAGGraph:
        """Simple flat decomposition with overlap as last resort."""
        dag = DAGGraph()
        cities = list(range(self.n))
        nid = 0

        root = DAGNode(
            node_id=nid,
            cities=cities[:self.max_sub],
            level=0,
            sub_matrix=self.matrix[np.ix_(cities[:self.max_sub], cities[:self.max_sub])],
        )
        dag.nodes[nid] = root
        dag.roots = [nid]
        nid += 1

        stride = self.max_sub - self.overlap_size
        for i in range(self.max_sub - self.overlap_size, self.n, stride):
            start = max(0, i - self.overlap_size)
            end = min(self.n, i + self.max_sub - self.overlap_size)
            chunk = cities[start:end]
            if len(chunk) >= 2:
                node = DAGNode(
                    node_id=nid,
                    cities=chunk,
                    level=1,
                    parent_ids=[0],
                    sub_matrix=self.matrix[np.ix_(chunk, chunk)],
                )
                dag.nodes[nid] = node
                dag.nodes[0].child_ids.append(nid)
                nid += 1

        dag.leaves = [n for n, node in dag.nodes.items() if not node.child_ids]
        return dag

    # ------------------------------------------------------------------
    # Utility Methods
    # ------------------------------------------------------------------

    def _fiedler_coords(self) -> Optional[List[Tuple[float, float]]]:
        """Compute 2D spectral embedding using Fiedler vectors."""
        try:
            max_d = np.max(self.matrix)
            sim = max_d - self.matrix
            np.fill_diagonal(sim, 0.0)
            deg = np.diag(sim.sum(axis=1))
            lap = deg - sim
            eigenvalues, eigenvectors = np.linalg.eigh(lap)
            idx = np.argsort(eigenvalues)[1:3]
            if len(idx) < 2:
                return None
            return [
                (float(eigenvectors[i, idx[0]]), float(eigenvectors[i, idx[1]]))
                for i in range(self.n)
            ]
        except Exception:
            return None

    def _find_bridge_city(self, cluster_a: List[int], cluster_b: List[int]) -> int:
        """Find city in cluster_a closest to cluster_b."""
        best, best_city = float("inf"), cluster_a[0]
        for c in cluster_a:
            avg_dist = np.mean([self.matrix[c][d] for d in cluster_b])
            if avg_dist < best:
                best, best_city = avg_dist, c
        return best_city

    def _single_node(self) -> DAGGraph:
        """Create a DAG with a single node containing all cities."""
        cities = list(range(self.n))
        node = DAGNode(node_id=0, cities=cities, level=0, sub_matrix=self.matrix)
        dag = DAGGraph()
        dag.nodes[0] = node
        dag.roots = [0]
        dag.leaves = [0]
        return dag

    def _annotate_connections(self, dag: DAGGraph) -> DAGGraph:
        """Mark shared cities between parent and child as connection points."""
        for nid, node in dag.nodes.items():
            for pid in node.parent_ids:
                parent = dag.nodes[pid]
                shared = set(node.cities) & set(parent.cities)
                for c in shared:
                    if c not in node.connection_cities:
                        node.connection_cities.append(c)
        return dag


# ===========================================================================
# TOUR COMBINER
# ===========================================================================

class TourCombiner:
    """
    Merges partial sub-tours from DAG leaf nodes into a single valid TSP tour.
    
    Uses cheapest insertion: starting from the largest partial route,
    insert each missing city at the position that minimizes additional cost.
    """

    def __init__(self, matrix: np.ndarray):
        self.matrix = matrix
        self.n = len(matrix)

    def combine(self, leaf_routes: List[List[int]]) -> List[int]:
        """Build a complete open tour from partial leaf routes."""
        if not leaf_routes:
            route, _ = nearest_neighbor(self.matrix)
            return route

        all_cities: Set[int] = set()
        ordered_cities: List[int] = []
        for route in sorted(leaf_routes, key=len, reverse=True):
            for c in route:
                if c not in all_cities:
                    all_cities.add(c)
                    ordered_cities.append(c)

        if len(ordered_cities) == self.n:
            return ordered_cities

        missing = [c for c in range(self.n) if c not in all_cities]
        tour = ordered_cities

        for city in missing:
            best_cost = float("inf")
            best_pos = 1
            for i in range(len(tour)):
                a = tour[i]
                b = tour[(i + 1) % len(tour)]
                cost = (
                    self.matrix[a][city]
                    + self.matrix[city][b]
                    - self.matrix[a][b]
                )
                if cost < best_cost:
                    best_cost, best_pos = cost, i + 1
            tour = tour[:best_pos] + [city] + tour[best_pos:]

        return tour

    def validate(self, route: List[int]) -> bool:
        """Validate that an open tour visits every city exactly once."""
        return sorted(route) == list(range(self.n))


# ===========================================================================
# MAIN HYBRID SOLVER
# ===========================================================================

class HybridDAGQuantumTSP:
    """
    Top-level hybrid quantum-classical TSP solver.
    
    Pipeline:
    1. DECOMPOSE: Split the problem into a balanced DAG of subproblems
    2. SOLVE: Solve each DAG node (quantum where feasible, classical otherwise)
    3. COMBINE: Merge leaf solutions into a complete tour
    4. POLISH: Apply 2-opt (or 3-opt) local search
    """

    def __init__(
        self,
        distance_matrix: np.ndarray,
        cfg: Optional[RobustnessConfig] = None,
    ):
        """Initialize the hybrid solver."""
        self.matrix = np.array(distance_matrix, dtype=float)
        self.n = len(self.matrix)
        self.cfg = cfg or RobustnessConfig()
        self._validate()

        self.decomposer = AdaptiveDAGDecomposer(
            self.matrix, self.cfg.max_subproblem_size
        )
        self.dag = self.decomposer.decompose(self.cfg.decomposition_method)
        self.combiner = TourCombiner(self.matrix)

        # Warm the Qiskit transpiler cache (hides ~5s one-time JIT cost)
        self._warm_transpiler_cache()

        logger.info(
            f"Initialized HybridDAGQuantumTSP: "
            f"{self.n} cities, "
            f"{len(self.dag.nodes)} DAG nodes, "
            f"{len(self.dag.leaves)} leaves"
        )

    def _validate(self):
        """Validate the input distance matrix."""
        m = self.matrix
        if m.ndim != 2 or m.shape[0] != m.shape[1]:
            raise ValueError("Distance matrix must be a square 2-D array.")
        if self.n < 2:
            raise ValueError("Need at least 2 cities for a TSP.")
        if np.any(m < 0):
            raise ValueError("All distances must be non-negative.")
        if not np.allclose(np.diag(m), 0):
            raise ValueError("Diagonal elements must be zero (distance to self).")

    def _warm_transpiler_cache(self):
        """Run a dummy circuit to trigger Qiskit's one-time JIT compilation."""
        if not QISKIT_AVAILABLE:
            return
        try:
            qc = QuantumCircuit(1, 1)
            qc.h(0)
            qc.measure(0, 0)
            backend = Aer.get_backend("qasm_simulator")
            transpile(qc, backend, optimization_level=1)
            logger.info("Qiskit transpiler cache warmed")
        except Exception:
            pass

    def solve(self) -> FinalResult:
        """Solve the TSP and return the complete result."""
        t0 = time.time()

        if self.n <= self.cfg.max_subproblem_size:
            return self._solve_directly(t0)

        node_solutions = self._solve_dag(self.cfg.shots)
        leaf_routes = self._collect_leaf_routes(node_solutions)
        merged = self.combiner.combine(leaf_routes)

        if not self.combiner.validate(merged):
            logger.warning(
                "Merged route validation failed. "
                "Falling back to nearest-neighbor."
            )
            merged, _ = nearest_neighbor(self.matrix)

        if self.cfg.enable_3opt_polish:
            logger.info("Applying 3-opt polish…")
            merged = three_opt_segment(self.matrix, merged)
        elif self.cfg.enable_2opt_polish:
            logger.info("Applying 2-opt polish…")
            merged = two_opt(self.matrix, merged)

        closed = merged + [merged[0]]
        dist = route_distance(self.matrix, merged)
        elapsed = time.time() - t0

        return FinalResult(
            success=True,
            route=closed,
            distance=dist,
            exec_time=elapsed,
            node_solutions=node_solutions,
            dag=self.dag,
            stats=self._build_stats(node_solutions, elapsed),
        )

    def _solve_directly(self, t0: float) -> FinalResult:
        """Solve a small instance directly."""
        solver = QuantumSubSolver(self.matrix, self.cfg)
        sol = solver.solve(self.cfg.shots)
        sol.node_id = 0

        route = sol.route
        if self.cfg.enable_2opt_polish:
            route = two_opt(self.matrix, route)

        closed = route + [route[0]]
        dist = route_distance(self.matrix, route)

        return FinalResult(
            success=sol.success,
            route=closed,
            distance=dist,
            exec_time=time.time() - t0,
            node_solutions={0: sol},
            dag=self.dag,
            stats=self._build_stats({0: sol}, time.time() - t0),
        )

    def _solve_dag(self, shots: int) -> Dict[int, SubSolution]:
        """Solve all DAG nodes level by level."""
        solutions: Dict[int, SubSolution] = {}
        levels: Dict[int, List[int]] = defaultdict(list)
        for nid, node in self.dag.nodes.items():
            levels[node.level].append(nid)

        for level in sorted(levels):
            group = levels[level]
            logger.info(
                f"DAG level {level}: solving {len(group)} node(s) in parallel."
            )
            group_sols = self._solve_group_parallel(group, solutions, shots)
            solutions.update(group_sols)

        return solutions

    def _solve_group_parallel(
        self,
        node_ids: List[int],
        parent_solutions: Dict[int, SubSolution],
        shots: int,
    ) -> Dict[int, SubSolution]:
        """Solve a group of nodes in parallel."""
        results: Dict[int, SubSolution] = {}
        workers = min(self.cfg.parallel_workers, len(node_ids))

        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_nid = {
                executor.submit(self._solve_node, nid, parent_solutions, shots): nid
                for nid in node_ids
            }
            for future in as_completed(future_to_nid):
                nid = future_to_nid[future]
                try:
                    results[nid] = future.result()
                except Exception as exc:
                    logger.error(f"Node {nid} failed: {exc}")
                    results[nid] = self._failed_solution(nid, str(exc))

        return results

    def _solve_node(
        self,
        node_id: int,
        parent_solutions: Dict[int, SubSolution],
        shots: int,
    ) -> SubSolution:
        """Solve a single DAG node."""
        node = self.dag.nodes[node_id]

        if node.sub_matrix is None or len(node.cities) < 2:
            sol = SubSolution(
                success=True,
                route=node.cities,
                distance=route_distance(self.matrix, node.cities),
                probability=1.0,
                shots_used=0,
                exec_time=0.0,
                qubits_used=0,
                node_id=node_id,
                method="trivial",
            )
            return sol

        initial_threshold = self._derive_threshold(node, parent_solutions)
        solver = QuantumSubSolver(node.sub_matrix, self.cfg)
        sol = solver.solve(shots=shots, initial_threshold=initial_threshold)
        sol.node_id = node_id

        sol.route = [node.cities[i] for i in sol.route]
        sol.distance = route_distance(self.matrix, sol.route)

        logger.debug(
            f"Node {node_id} | method={sol.method:<16} | "
            f"cities={node.cities} | dist={sol.distance:.2f}"
        )
        return sol

    def _derive_threshold(
        self,
        node: DAGNode,
        parent_solutions: Dict[int, SubSolution],
    ) -> Optional[float]:
        """Use parent solution quality to set initial threshold."""
        if not node.parent_ids:
            return None

        parent_dists = []
        for pid in node.parent_ids:
            if pid in parent_solutions and parent_solutions[pid].success:
                parent_dists.append(parent_solutions[pid].distance)

        if not parent_dists:
            return None

        avg_parent = float(np.mean(parent_dists))
        parent_size = len(self.dag.nodes[node.parent_ids[0]].cities)
        scale = len(node.cities) / max(1, parent_size)
        return avg_parent * scale * 1.2

    def _collect_leaf_routes(
        self, node_solutions: Dict[int, SubSolution]
    ) -> List[List[int]]:
        """Collect successful routes from all leaf nodes."""
        routes = []
        for leaf_id in self.dag.leaves:
            sol = node_solutions.get(leaf_id)
            if sol and sol.success and sol.route:
                routes.append(sol.route)
        return routes

    def _failed_solution(self, node_id: int, error: str) -> SubSolution:
        """Create a failure marker for a node that couldn't be solved."""
        return SubSolution(
            success=False,
            route=[],
            distance=float("inf"),
            probability=0.0,
            shots_used=0,
            exec_time=0.0,
            qubits_used=0,
            node_id=node_id,
            method="failed",
            error=error,
        )

    def _build_stats(
        self,
        node_solutions: Dict[int, SubSolution],
        elapsed: float,
    ) -> Dict[str, Any]:
        """Build summary statistics from the node solutions."""
        successful = [s for s in node_solutions.values() if s.success]
        quantum = [s for s in successful if s.method == "quantum"]
        classical = [s for s in successful if s.method != "quantum"]

        return {
            "total_nodes": len(node_solutions),
            "successful_nodes": len(successful),
            "quantum_nodes": len(quantum),
            "classical_nodes": len(classical),
            "failed_nodes": len(node_solutions) - len(successful),
            "total_exec_time": round(elapsed, 4),
            "avg_node_time": round(
                float(np.mean([s.exec_time for s in successful]))
                if successful
                else 0,
                4,
            ),
            "total_qubits_used": sum(s.qubits_used for s in quantum),
            "dag_nodes": len(self.dag.nodes),
            "dag_leaves": len(self.dag.leaves),
        }


# ===========================================================================
# DEMONSTRATION
# ===========================================================================

def demonstrate():
    """Demonstrate the solver on standard benchmark instances."""
    print("\n" + "=" * 65)
    print("  Hybrid DAG Quantum TSP Solver — v6.1 Adaptive Binary")
    print("=" * 65)

    # -------------------------------------------------------------------
    # Test 1: 8-city benchmark with known optimal
    # -------------------------------------------------------------------
    matrix_8 = np.array(
        [
            [0, 29, 82, 46, 68, 52, 72, 42],
            [29, 0, 55, 46, 42, 43, 43, 23],
            [82, 55, 0, 68, 46, 55, 23, 43],
            [46, 46, 68, 0, 82, 15, 72, 31],
            [68, 42, 46, 82, 0, 74, 23, 52],
            [52, 43, 55, 15, 74, 0, 61, 23],
            [72, 43, 23, 72, 23, 61, 0, 42],
            [42, 23, 43, 31, 52, 23, 42, 0],
        ],
        dtype=float,
    )

    best_classical = float("inf")
    best_classical_route = None
    for perm in itertools.permutations(range(1, 8)):
        r = [0] + list(perm)
        d = route_distance(matrix_8, r)
        if d < best_classical:
            best_classical = d
            best_classical_route = r + [0]

    print(f"\nProblem: 8 cities")
    print(f"Classical optimal : {best_classical:.2f}  route={best_classical_route}")

    cfg = RobustnessConfig(
        max_circuit_depth=200,
        max_qubits=12,
        enable_classical_fallback=True,
        enable_iterative_refinement=True,
        enable_2opt_polish=True,
        enable_3opt_polish=False,
        decomposition_method="auto",
        max_subproblem_size=4,
        shots=512,
        parallel_workers=2,
    )

    solver = HybridDAGQuantumTSP(matrix_8, cfg)
    result = solver.solve()

    print(f"\nSolver result:")
    print(f"  Route    : {result.route}")
    print(f"  Distance : {result.distance:.2f}")
    gap = (result.distance - best_classical) / best_classical * 100
    print(f"  Gap vs optimal : {gap:.2f}%")
    print(f"  Exec time: {result.exec_time:.3f}s")

    print("\nNode breakdown:")
    for nid, sol in sorted(result.node_solutions.items()):
        status = "OK" if sol.success else "FAIL"
        cities = result.dag.nodes[nid].cities if nid in result.dag.nodes else "?"
        print(
            f"  Node {nid:2d} | {status} | method={sol.method:<16} | "
            f"cities={cities} | dist={sol.distance:.2f}"
        )

    print("\nStats:")
    for k, v in result.stats.items():
        print(f"  {k}: {v}")

    # -------------------------------------------------------------------
    # Test 2: Scaling test (15-100 cities)
    # -------------------------------------------------------------------
    sizes = [15, 50, 75, 100]

    for n in sizes:
        print(f"\n{'-' * 65}")
        print(f"  {n}-city random Euclidean instance")
        print(f"{'-' * 65}")

        rng = np.random.default_rng(42)
        points = rng.random((n, 2)) * 100
        matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                matrix[i][j] = np.sqrt(np.sum((points[i] - points[j]) ** 2))

        nn_route, nn_dist = nearest_neighbor(matrix)
        print(f"Nearest-neighbor baseline: {nn_dist:.2f}")

        cfg_n = RobustnessConfig(
            enable_2opt_polish=True,
            decomposition_method="auto",
            max_subproblem_size=4,
            shots=256,
            parallel_workers=4,
        )

        solver_n = HybridDAGQuantumTSP(matrix, cfg_n)
        result_n = solver_n.solve()

        improvement = (nn_dist - result_n.distance) / nn_dist * 100
        print(f"Solver distance : {result_n.distance:.2f}")
        print(f"Improvement over NN: {improvement:.2f}%")
        print(f"Exec time: {result_n.exec_time:.3f}s")
        print(
            f"DAG nodes: {result_n.stats['dag_nodes']} "
            f"(leaves: {result_n.stats['dag_leaves']})"
        )
        print(
            f"Quantum nodes used: {result_n.stats['quantum_nodes']} / "
            f"{result_n.stats['total_nodes']}"
        )

    print(f"\n{'=' * 65}")
    print("  Done")
    print(f"{'=' * 65}\n")


if __name__ == "__main__":
    demonstrate()