"""
Core epidemic modeling framework.

This package provides the foundational classes and utilities for simulating
epidemic processes on graphs. It includes abstract base classes, event
scheduling algorithms, and common utilities.

Main Components:
- Base classes for epidemic processes and graphs
- Gillespie algorithm implementations for stochastic simulation
- Utility functions for coordinates, boundaries, and performance monitoring
- Parameter validation and data analysis helpers

Example:
    >>> from epidemic_models.core import EpidemicProcess, GillespieScheduler
    >>> from epidemic_models.core import create_rng, timer
"""

# Version information
__version__ = "0.1.0"
__author__ = "Samuel Modée, Stein Andreas Bethuelsen, Erik Broman"

# =============================================================================
# Core Base Classes
# =============================================================================

from .base import (
    # Abstract base classes
    EpidemicGraph,
    EpidemicProcess,
    
    # Enums for type safety
    NodeState,
    BoundaryCondition,
)

# =============================================================================
# Event Scheduling
# =============================================================================

from .events import (
    # Event system
    Event,
    EventScheduler,
    EventDrivenProcess,
    
    # Gillespie implementations
    GillespieScheduler,
    SimpleGillespie,
    PerformanceGillespie,
    
    # Convenience functions
    gillespie_step,
)

# =============================================================================
# Utilities
# =============================================================================

from .utils import (
    # Coordinate conversion
    coord_to_index,
    index_to_coord,
    coords_to_indices,
    indices_to_coords,
    
    # Boundary conditions
    apply_periodic_boundary,
    apply_periodic_boundaries,
    is_absorbing_boundary,
    get_boundary_indices,
    
    # Performance monitoring
    timer,
    profile_memory,
    get_memory_usage,
    PerformanceMonitor,
    
    # Random number generation
    create_rng,
    set_global_seed,
    
    # Parameter validation
    validate_epidemic_parameters,
    validate_lattice_size,
    validate_node_list,
    
    # File I/O
    save_simulation_results,
    load_simulation_results,
    
    # Data analysis
    compute_survival_probability,
    estimate_critical_parameter,
)

# =============================================================================
# Public API
# =============================================================================

__all__ = [
    # Version info
    "__version__",
    "__author__",
    
    # Base classes
    "EpidemicGraph",
    "EpidemicProcess", 
    "NodeState",
    "BoundaryCondition",
    
    # Event system
    "Event",
    "EventScheduler",
    "EventDrivenProcess",
    "GillespieScheduler",
    "SimpleGillespie", 
    "PerformanceGillespie",
    "gillespie_step",
    
    # Coordinate utilities
    "coord_to_index",
    "index_to_coord", 
    "coords_to_indices",
    "indices_to_coords",
    
    # Boundary utilities
    "apply_periodic_boundary",
    "apply_periodic_boundaries",
    "is_absorbing_boundary",
    "get_boundary_indices",
    
    # Performance utilities
    "timer",
    "profile_memory",
    "get_memory_usage",
    "PerformanceMonitor",
    
    # Random number utilities
    "create_rng",
    "set_global_seed",
    
    # Validation utilities
    "validate_epidemic_parameters",
    "validate_lattice_size", 
    "validate_node_list",
    
    # I/O utilities
    "save_simulation_results",
    "load_simulation_results",
    
    # Analysis utilities
    "compute_survival_probability",
    "estimate_critical_parameter",
]

# =============================================================================
# Convenience Imports for Common Use Cases
# =============================================================================

def create_simple_simulation(rng_seed=None):
    """
    Create a simple simulation setup with common defaults.
    
    Args:
        rng_seed: Random seed for reproducibility
        
    Returns:
        Tuple of (rng, scheduler) ready for use
        
    Example:
        >>> rng, scheduler = create_simple_simulation(seed=42)
        >>> # Use with your epidemic process
    """
    rng = create_rng(rng_seed)
    scheduler = SimpleGillespie(rng)
    return rng, scheduler


def create_performance_simulation(max_events=10000, rng_seed=None):
    """
    Create a performance-optimized simulation setup.
    
    Args:
        max_events: Maximum number of events to handle
        rng_seed: Random seed for reproducibility
        
    Returns:
        Tuple of (rng, scheduler) optimized for speed
        
    Example:
        >>> rng, scheduler = create_performance_simulation(max_events=50000)
        >>> # Use for large-scale simulations
    """
    rng = create_rng(rng_seed)
    scheduler = PerformanceGillespie(max_events, rng)
    return rng, scheduler


# =============================================================================
# Module-level Configuration
# =============================================================================

# Default parameters for simulations
DEFAULT_CONFIG = {
    "max_time": 1e6,
    "max_steps": 1e6,
    "history_interval": 100,
    "random_seed": None,
    "performance_monitoring": False,
}


def get_default_config():
    """
    Get the default configuration for simulations.
    
    Returns:
        Dictionary with default simulation parameters
    """
    return DEFAULT_CONFIG.copy()


def set_default_config(**kwargs):
    """
    Update the default configuration.
    
    Args:
        **kwargs: Configuration parameters to update
        
    Example:
        >>> set_default_config(max_time=1e5, random_seed=42)
    """
    for key, value in kwargs.items():
        if key in DEFAULT_CONFIG:
            DEFAULT_CONFIG[key] = value
        else:
            available_keys = list(DEFAULT_CONFIG.keys())
            raise ValueError(f"Unknown config key '{key}'. Available: {available_keys}")


# =============================================================================
# Package Information
# =============================================================================

def print_package_info():
    """Print information about the epidemic_models package."""
    print(f"Epidemic Models Package v{__version__}")
    print(f"Authors: {__author__}")
    print()
    print("Core Components:")
    print("  - EpidemicGraph: Abstract base for graph representations")
    print("  - EpidemicProcess: Abstract base for epidemic processes") 
    print("  - GillespieScheduler: Exact stochastic simulation")
    print("  - Utilities: Coordinates, boundaries, performance monitoring")
    print()
    print("Available Models:")
    try:
        from epidemic_models.models import __all__ as model_names
        for model in model_names:
            print(f"  - {model}")
    except ImportError:
        print("  - Models not yet imported")
    print()
    print("Available Graphs:")
    try:
        from epidemic_models.graphs import __all__ as graph_names
        for graph in graph_names:
            print(f"  - {graph}")
    except ImportError:
        print("  - Graphs not yet imported")


# =============================================================================
# Compatibility and Deprecation Warnings
# =============================================================================

import warnings

def _deprecated_import(old_name, new_name):
    """Helper for handling deprecated imports."""
    warnings.warn(
        f"Importing {old_name} is deprecated. Use {new_name} instead.",
        DeprecationWarning,
        stacklevel=2
    )


# =============================================================================
# Runtime Checks
# =============================================================================

def _check_dependencies():
    """Check that required dependencies are available."""
    required = ["numpy"]
    optional = {
        "psutil": "Memory monitoring",
        "matplotlib": "Plotting and visualization", 
        "networkx": "General graph support",
    }
    
    missing_required = []
    missing_optional = []
    
    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            missing_required.append(pkg)
    
    for pkg, purpose in optional.items():
        try:
            __import__(pkg)
        except ImportError:
            missing_optional.append((pkg, purpose))
    
    if missing_required:
        raise ImportError(f"Missing required dependencies: {missing_required}")
    
    if missing_optional:
        warnings.warn(
            "Optional dependencies missing:\n" + 
            "\n".join(f"  - {pkg}: {purpose}" for pkg, purpose in missing_optional)
        )


# Run dependency check on import
_check_dependencies()


# =============================================================================
# Convenience Functions for Quick Start
# =============================================================================

def quick_start_info():
    """Print quick start information."""
    print("Epidemic Models - Quick Start")
    print("=" * 30)
    print()
    print("1. Create a graph:")
    print("   >>> from epidemic_models.graphs import SquareLattice")
    print("   >>> graph = SquareLattice(50, 50)")
    print()
    print("2. Create a process:")
    print("   >>> from epidemic_models.models import ZIMProcess")
    print("   >>> process = ZIMProcess(graph, lambda_param=2.0)")
    print()
    print("3. Run simulation:")
    print("   >>> process.reset(initial_infected=[1225])  # Center node")
    print("   >>> results = process.run_simulation(max_time=100)")
    print("   >>> print(results)")
    print()
    print("4. Analyze results:")
    print("   >>> from epidemic_models.core import compute_survival_probability")
    print("   >>> # Run multiple simulations and analyze...")
    print()
    print("For more examples, see the documentation or examples/ directory.")


# Add quick_start_info to __all__
__all__.append("quick_start_info")
__all__.extend(["print_package_info", "get_default_config", "set_default_config"])
__all__.extend(["create_simple_simulation", "create_performance_simulation"])
