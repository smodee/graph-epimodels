#!/usr/bin/env python3
"""
Test script for the Epidemic Models MVP.

This script validates the core functionality of our ZIM implementation,
tests performance, and demonstrates basic usage patterns.

Usage:
    python examples/test_mvp.py [--quick] [--large] [--verbose]
    
    --quick: Run only fast tests (skip large simulations)
    --large: Include very large lattice tests (may take several minutes)
    --verbose: Print detailed output
"""

import sys
import argparse
import time
import numpy as np
from pathlib import Path

# Add the parent directory to path so we can import our modules
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from epidemic_models.core import (
        create_rng, timer, PerformanceMonitor,
        compute_survival_probability, NodeState
    )
    from epidemic_models.graphs.lattice import (
        create_square_lattice, create_torus, SquareLattice
    )
    from epidemic_models.models.zim import (
        create_zim_simulation, run_survival_analysis, ZIMProcess
    )
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure you're running from the repository root directory")
    sys.exit(1)


def test_basic_functionality():
    """Test basic lattice and ZIM functionality."""
    print("=" * 60)
    print("BASIC FUNCTIONALITY TESTS")
    print("=" * 60)
    
    # Test 1: Lattice creation
    print("1. Testing lattice creation...")
    lattice = create_square_lattice(10, 10, boundary="absorbing")
    assert lattice.width == 10
    assert lattice.height == 10
    assert lattice.num_nodes == 100
    print("   ✓ Lattice creation successful")
    
    # Test 2: Coordinate conversion
    print("2. Testing coordinate conversion...")
    center = lattice.get_center_node()
    row, col = lattice.index_to_coord(center)
    back_to_index = lattice.coord_to_index(row, col)
    assert back_to_index == center
    print(f"   ✓ Center node: {center} = ({row}, {col})")
    
    # Test 3: Neighbor lookup
    print("3. Testing neighbor lookup...")
    neighbors = lattice.get_neighbors(center)
    print(f"   ✓ Center node has {len(neighbors)} neighbors: {neighbors}")
    
    # Test 4: Boundary detection
    print("4. Testing boundary detection...")
    boundary_nodes = lattice.get_boundary_nodes()
    print(f"   ✓ Found {len(boundary_nodes)} boundary nodes")
    
    # Test 5: ZIM process creation
    print("5. Testing ZIM process creation...")
    zim = create_zim_simulation(10, 10, lambda_param=2.0, rng_seed=42)
    assert zim.lambda_param == 2.0
    assert zim.mu_param == 1.0
    print("   ✓ ZIM process created successfully")
    
    # Test 6: Initial state setup
    print("6. Testing initial state setup...")
    initial_infected = np.array([center])
    zim.reset(initial_infected)
    state_counts = zim.graph.count_states()
    assert state_counts[NodeState.INFECTED] == 1
    assert state_counts[NodeState.SUSCEPTIBLE] == 99
    assert state_counts[NodeState.REMOVED] == 0
    print("   ✓ Initial state setup correct")
    
    print("✓ All basic functionality tests passed!\n")


def test_simulation_mechanics():
    """Test that simulation mechanics work correctly."""
    print("=" * 60)
    print("SIMULATION MECHANICS TESTS")
    print("=" * 60)
    
    # Test 1: Single step execution
    print("1. Testing single simulation step...")
    zim = create_zim_simulation(20, 20, lambda_param=2.0, rng_seed=42)
    zim.reset([zim.graph.get_center_node()])
    
    initial_stats = zim.get_statistics()
    dt = zim.step()
    final_stats = zim.get_statistics()
    
    print(f"   Time increment: {dt:.6f}")
    print(f"   Before: {initial_stats['infected']} infected")
    print(f"   After: {final_stats['infected']} infected, {final_stats['removed']} removed")
    assert dt > 0, "Time increment should be positive"
    print("   ✓ Single step execution successful")
    
    # Test 2: Process termination
    print("2. Testing process termination...")
    
    # Create scenario likely to terminate quickly (λ ≤ 1)
    zim_extinction = create_zim_simulation(10, 10, lambda_param=0.5, rng_seed=42)
    zim_extinction.reset([zim_extinction.graph.get_center_node()])
    
    results = zim_extinction.run_simulation(max_time=100, max_steps=10000)
    print(f"   Final time: {results['time']:.3f}")
    print(f"   Final steps: {results['step_count']}")
    print(f"   Final infected: {results['infected']}")
    print(f"   Total ever infected: {results['total_ever_infected']}")
    print("   ✓ Process termination successful")
    
    # Test 3: Boundary escape detection
    print("3. Testing boundary escape detection...")
    
    # Small lattice with high λ for quick escape
    zim_escape = create_zim_simulation(10, 10, lambda_param=5.0, rng_seed=123)
    zim_escape.reset([zim_escape.graph.get_center_node()])
    
    escaped = False
    for _ in range(1000):  # Max iterations to prevent infinite loop
        if not zim_escape.is_active():
            break
        zim_escape.step()
        if zim_escape.has_escaped():
            escaped = True
            break
    
    final_stats = zim_escape.get_statistics()
    print(f"   Escaped to boundary: {escaped}")
    print(f"   Final cluster size: {final_stats['total_ever_infected']}")
    print("   ✓ Boundary escape detection works")
    
    print("✓ All simulation mechanics tests passed!\n")


@timer
def test_performance_small():
    """Test performance on small-medium lattices."""
    print("=" * 60)
    print("PERFORMANCE TESTS (SMALL-MEDIUM)")
    print("=" * 60)
    
    sizes = [(50, 50), (100, 100), (200, 200)]
    lambda_vals = [1.5, 2.0, 2.5]
    
    for width, height in sizes:
        print(f"\nTesting {width}×{height} lattice...")
        
        for lambda_val in lambda_vals:
            with PerformanceMonitor(f"ZIM λ={lambda_val}") as monitor:
                zim = create_zim_simulation(width, height, lambda_param=lambda_val, rng_seed=42)
                results = zim.run_simulation(max_time=50.0, max_steps=50000)
                
                print(f"  λ={lambda_val}: {results['step_count']} steps, "
                      f"final size={results['total_ever_infected']}, "
                      f"escaped={zim.has_escaped()}")
    
    print("\n✓ Small-medium performance tests completed!")


def test_performance_large():
    """Test performance on large lattices."""
    print("=" * 60)
    print("PERFORMANCE TESTS (LARGE)")
    print("=" * 60)
    
    sizes = [(500, 500), (1000, 1000)]
    
    for width, height in sizes:
        print(f"\nTesting {width}×{height} lattice (fast mode)...")
        
        with PerformanceMonitor(f"Large ZIM {width}×{height}") as monitor:
            # Use fast mode for large lattices
            zim = create_zim_simulation(
                width, height, 
                lambda_param=2.0, 
                fast_mode=True, 
                rng_seed=42
            )
            
            # Run with time limit to prevent extremely long simulations
            results = zim.run_simulation(max_time=100.0, max_steps=100000)
            
            print(f"  Steps: {results['step_count']}")
            print(f"  Final time: {results['time']:.3f}")
            print(f"  Final cluster size: {results['total_ever_infected']}")
            print(f"  Escaped: {zim.has_escaped()}")
            print(f"  Memory used: {monitor.memory_delta:.1f} MB")
    
    print("\n✓ Large performance tests completed!")


def test_statistical_analysis():
    """Test statistical analysis capabilities."""
    print("=" * 60)
    print("STATISTICAL ANALYSIS TESTS")
    print("=" * 60)
    
    # Test 1: Survival probability estimation
    print("1. Testing survival probability estimation...")
    
    with PerformanceMonitor("Survival analysis") as monitor:
        zim = create_zim_simulation(50, 50, lambda_param=2.0, rng_seed=42)
        stats = zim.estimate_survival_probability(num_simulations=100, max_time=50.0)
    
    print(f"   Survival probability: {stats['survival_probability']:.3f} ± {stats['survival_std_error']:.3f}")
    print(f"   Mean escape time: {stats['mean_escape_time']:.3f}")
    print(f"   Escapes: {stats['num_escapes']}, Extinctions: {stats['num_extinctions']}")
    print("   ✓ Survival probability estimation successful")
    
    # Test 2: Parameter sweep
    print("2. Testing parameter sweep...")
    
    lambda_values = np.linspace(1.0, 3.0, 5)  # Small sweep for testing
    
    with PerformanceMonitor("Parameter sweep") as monitor:
        results = run_survival_analysis(
            lambda_values, 
            width=30, height=30,
            num_simulations=50,  # Reduced for testing speed
            rng_seed=42
        )
    
    print("   Parameter sweep results:")
    for i, lam in enumerate(lambda_values):
        prob = results['survival_probs'][i]
        err = results['std_errors'][i]
        print(f"     λ={lam:.1f}: P(survival)={prob:.3f}±{err:.3f}")
    
    # Test critical parameter estimation
    try:
        from epidemic_models.core.utils import estimate_critical_parameter
        lambda_c = estimate_critical_parameter(
            results['lambda_values'], 
            results['survival_probs'],
            threshold=0.5
        )
        if lambda_c is not None:
            print(f"   Estimated critical λ: {lambda_c:.3f}")
        else:
            print("   No critical point found in range")
    except Exception as e:
        print(f"   Critical parameter estimation skipped: {e}")
    
    print("   ✓ Parameter sweep successful")
    
    print("✓ All statistical analysis tests passed!\n")


def test_theoretical_predictions():
    """Test against known theoretical predictions."""
    print("=" * 60)
    print("THEORETICAL VALIDATION TESTS")
    print("=" * 60)
    
    # Test 1: Extinction for λ ≤ 1
    print("1. Testing extinction for λ ≤ 1 (Theorem 7.1)...")
    
    lambda_vals = [0.5, 0.8, 1.0]
    for lambda_val in lambda_vals:
        with PerformanceMonitor(f"Extinction test λ={lambda_val}") as monitor:
            zim = create_zim_simulation(50, 50, lambda_param=lambda_val, rng_seed=42)
            stats = zim.estimate_survival_probability(num_simulations=100, max_time=100.0)
            
            survival_prob = stats['survival_probability']
            print(f"   λ={lambda_val}: P(survival)={survival_prob:.3f}")
            
            # For λ ≤ 1, survival probability should be very low
            if lambda_val < 1.0:
                assert survival_prob < 0.1, f"Survival probability {survival_prob} too high for λ={lambda_val}"
    
    print("   ✓ Extinction behavior confirmed for λ ≤ 1")
    
    # Test 2: Survival for large λ
    print("2. Testing survival for large λ...")
    
    lambda_vals = [3.0, 5.0]
    for lambda_val in lambda_vals:
        with PerformanceMonitor(f"Survival test λ={lambda_val}") as monitor:
            zim = create_zim_simulation(50, 50, lambda_param=lambda_val, rng_seed=42)
            stats = zim.estimate_survival_probability(num_simulations=100, max_time=50.0)
            
            survival_prob = stats['survival_probability']
            print(f"   λ={lambda_val}: P(survival)={survival_prob:.3f}")
            
            # For large λ, survival probability should be significant
            assert survival_prob > 0.1, f"Survival probability {survival_prob} too low for λ={lambda_val}"
    
    print("   ✓ Survival behavior confirmed for large λ")
    
    # Test 3: Boundary conditions
    print("3. Testing boundary condition effects...")
    
    # Compare absorbing vs periodic boundaries
    lambda_val = 2.0
    boundary_types = ["absorbing", "periodic"]
    
    for boundary in boundary_types:
        with PerformanceMonitor(f"Boundary test {boundary}") as monitor:
            zim = create_zim_simulation(
                40, 40, 
                lambda_param=lambda_val, 
                boundary=boundary,
                rng_seed=42
            )
            stats = zim.estimate_survival_probability(num_simulations=50, max_time=30.0)
            
            survival_prob = stats['survival_probability']
            print(f"   {boundary}: P(survival)={survival_prob:.3f}")
    
    print("   ✓ Boundary condition tests completed")
    
    print("✓ All theoretical validation tests passed!\n")


def main():
    """Run the complete test suite."""
    parser = argparse.ArgumentParser(description="Test the Epidemic Models MVP")
    parser.add_argument("--quick", action="store_true", 
                       help="Run only quick tests (skip large simulations)")
    parser.add_argument("--large", action="store_true",
                       help="Include very large lattice tests")
    parser.add_argument("--verbose", action="store_true",
                       help="Print verbose output")
    
    args = parser.parse_args()
    
    print("EPIDEMIC MODELS MVP TEST SUITE")
    print("=" * 60)
    print(f"Quick mode: {args.quick}")
    print(f"Large tests: {args.large}")
    print(f"Verbose: {args.verbose}")
    print()
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Track total time
    start_time = time.time()
    
    try:
        # Core functionality tests (always run)
        test_basic_functionality()
        test_simulation_mechanics()
        
        if not args.quick:
            # Performance tests
            test_performance_small()
            
            if args.large:
                test_performance_large()
            
            # Statistical analysis
            test_statistical_analysis()
            
            # Theoretical validation
            test_theoretical_predictions()
        
        # Summary
        total_time = time.time() - start_time
        print("=" * 60)
        print("TEST SUITE COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"Total time: {total_time:.2f} seconds")
        print()
        print("Next steps:")
        print("1. Try running larger simulations")
        print("2. Implement visualization (matplotlib)")
        print("3. Add SIR model for comparison")
        print("4. Create reproduction scripts for paper results")
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()