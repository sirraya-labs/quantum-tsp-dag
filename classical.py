#!/usr/bin/env python3
"""Test the solver's scaling limits"""

import numpy as np
import time
from tsp import HybridDAGQuantumTSP, RobustnessConfig, nearest_neighbor, route_distance

def test_scaling():
    """Test how the solver performs as city count increases"""
    
    sizes = [10, 20, 30, 50, 75, 100]
    results = []
    
    for n in sizes:
        print(f"\n{'='*60}")
        print(f"Testing {n} cities...")
        print('='*60)
        
        # Generate random Euclidean instance (more realistic)
        rng = np.random.default_rng(42)
        points = rng.random((n, 2)) * 100
        matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                matrix[i][j] = np.sqrt(np.sum((points[i] - points[j])**2))
        
        # Baseline
        nn_start = time.time()
        nn_route, nn_dist = nearest_neighbor(matrix)
        nn_time = time.time() - nn_start
        
        # Configure solver
        cfg = RobustnessConfig(
            enable_2opt_polish=True,
            decomposition_method="auto",
            max_subproblem_size=4,
            shots=256,
            parallel_workers=4,
        )
        
        # Time the solver
        solver_start = time.time()
        try:
            solver = HybridDAGQuantumTSP(matrix, cfg)
            init_time = time.time() - solver_start
            
            solve_start = time.time()
            result = solver.solve()
            solve_time = time.time() - solve_start
            
            total_time = time.time() - solver_start
            improvement = (nn_dist - result.distance) / nn_dist * 100
            
            results.append({
                'cities': n,
                'dag_nodes': len(solver.dag.nodes),
                'dag_leaves': len(solver.dag.leaves),
                'nn_distance': nn_dist,
                'solver_distance': result.distance,
                'improvement_pct': improvement,
                'init_time': init_time,
                'solve_time': solve_time,
                'total_time': total_time,
                'success': result.success,
            })
            
            print(f"  DAG nodes: {len(solver.dag.nodes)}, leaves: {len(solver.dag.leaves)}")
            print(f"  NN baseline: {nn_dist:.2f} ({nn_time:.3f}s)")
            print(f"  Solver: {result.distance:.2f} ({total_time:.3f}s)")
            print(f"  Improvement: {improvement:.2f}%")
            print(f"  Init: {init_time:.3f}s, Solve: {solve_time:.3f}s")
            
        except Exception as e:
            print(f"  FAILED: {e}")
            results.append({
                'cities': n,
                'error': str(e),
                'success': False,
            })
    
    # Summary
    print(f"\n{'='*60}")
    print("SCALING SUMMARY")
    print('='*60)
    print(f"{'Cities':<8} {'Nodes':<8} {'NN Dist':<12} {'Sol Dist':<12} {'Improv':<8} {'Time':<8}")
    print('-'*60)
    for r in results:
        if r.get('success'):
            print(f"{r['cities']:<8} {r['dag_nodes']:<8} {r['nn_distance']:<12.1f} "
                  f"{r['solver_distance']:<12.1f} {r['improvement_pct']:<8.2f} {r['total_time']:<8.3f}")
        else:
            print(f"{r['cities']:<8} FAILED: {r.get('error', 'unknown')}")

if __name__ == "__main__":
    test_scaling()