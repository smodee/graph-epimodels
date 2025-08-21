"""
Utility functions for epidemic model simulations.

This module provides common utilities for coordinate conversion,
boundary conditions, performance monitoring, and parameter validation.
"""

import numpy as np
from typing import Tuple, List, Optional, Dict, Any, Union
import time
import functools
from pathlib import Path
import warnings


# =============================================================================
# Coordinate Conversion Utilities
# =============================================================================

def coord_to_index(row: int, col: int, width: int) -> int:
    """
    Convert 2D lattice coordinates to linear index.
    
    Uses row-major ordering: index = row * width + col
    
    Args:
        row: Row coordinate (0-indexed)
        col: Column coordinate (0-indexed)  
        width: Width of the lattice
        
    Returns:
        Linear index
        
    Example:
        >>> coord_to_index(1, 2, 5)  # Row 1, Col 2 in 5-wide grid
        7
    """
    return row * width + col


def index_to_coord(index: int, width: int) -> Tuple[int, int]:
    """
    Convert linear index to 2D lattice coordinates.
    
    Args:
        index: Linear index
        width: Width of the lattice
        
    Returns:
        Tuple of (row, col)
        
    Example:
        >>> index_to_coord(7, 5)  # Index 7 in 5-wide grid
        (1, 2)
    """
    return divmod(index, width)


def coords_to_indices(coords: np.ndarray, width: int) -> np.ndarray:
    """
    Vectorized conversion of coordinate array to indices.
    
    Args:
        coords: Array of shape (N, 2) with (row, col) pairs
        width: Width of the lattice
        
    Returns:
        Array of linear indices
    """
    return coords[:, 0] * width + coords[:, 1]


def indices_to_coords(indices: np.ndarray, width: int) -> np.ndarray:
    """
    Vectorized conversion of indices to coordinates.
    
    Args:
        indices: Array of linear indices
        width: Width of the lattice
        
    Returns:
        Array of shape (N, 2) with (row, col) pairs
    """
    rows, cols = np.divmod(indices, width)
    return np.column_stack([rows, cols])


# =============================================================================
# Boundary Condition Utilities  
# =============================================================================

def apply_periodic_boundary(coord: int, size: int) -> int:
    """
    Apply periodic boundary conditions to a coordinate.
    
    Args:
        coord: Coordinate value (can be negative or >= size)
        size: Size of the dimension
        
    Returns:
        Wrapped coordinate in range [0, size)
        
    Example:
        >>> apply_periodic_boundary(-1, 10)  # Wraps to 9
        9
        >>> apply_periodic_boundary(11, 10)  # Wraps to 1  
        1
    """
    return coord % size


def apply_periodic_boundaries(coords: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """
    Apply periodic boundary conditions to coordinate arrays.
    
    Args:
        coords: Array of shape (N, 2) with (row, col) pairs
        shape: (height, width) of the lattice
        
    Returns:
        Array with wrapped coordinates
    """
    height, width = shape
    wrapped = coords.copy()
    wrapped[:, 0] = wrapped[:, 0] % height
    wrapped[:, 1] = wrapped[:, 1] % width
    return wrapped


def is_absorbing_boundary(row: int, col: int, height: int, width: int) -> bool:
    """
    Check if a position is on the absorbing boundary.
    
    Args:
        row: Row coordinate
        col: Column coordinate  
        height: Height of the lattice
        width: Width of the lattice
        
    Returns:
        True if position is on the boundary
    """
    return row == 0 or row == height - 1 or col == 0 or col == width - 1


def get_boundary_indices(height: int, width: int, boundary_type: str = "all") -> np.ndarray:
    """
    Get indices of boundary nodes.
    
    Args:
        height: Height of the lattice
        width: Width of the lattice
        boundary_type: "all", "north", "south", "east", "west"
        
    Returns:
        Array of boundary node indices
    """
    if boundary_type == "all":
        # Top and bottom rows
        top = np.arange(width)
        bottom = np.arange((height - 1) * width, height * width)
        # Left and right columns (excluding corners already counted)
        left = np.arange(width, (height - 1) * width, width)
        right = np.arange(2 * width - 1, height * width, width)
        return np.concatenate([top, bottom, left, right])
    
    elif boundary_type == "north":
        return np.arange(width)
    elif boundary_type == "south":
        return np.arange((height - 1) * width, height * width)
    elif boundary_type == "west":
        return np.arange(0, height * width, width)
    elif boundary_type == "east":
        return np.arange(width - 1, height * width, width)
    else:
        raise ValueError(f"Unknown boundary_type: {boundary_type}")


# =============================================================================
# Performance Monitoring
# =============================================================================

def timer(func):
    """
    Decorator to time function execution.
    
    Example:
        >>> @timer
        ... def slow_function():
        ...     time.sleep(1)
        >>> slow_function()
        slow_function took 1.0012s
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        print(f"{func.__name__} took {end-start:.4f}s")
        return result
    return wrapper


def profile_memory(func):
    """
    Decorator to monitor memory usage of a function.
    
    Requires psutil: pip install psutil
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            import psutil
            import os
            process = psutil.Process(os.getpid())
            
            mem_before = process.memory_info().rss / 1024 / 1024  # MB
            result = func(*args, **kwargs)
            mem_after = process.memory_info().rss / 1024 / 1024  # MB
            
            print(f"{func.__name__} memory: {mem_before:.1f}MB -> {mem_after:.1f}MB "
                  f"(Δ{mem_after-mem_before:+.1f}MB)")
            return result
        except ImportError:
            warnings.warn("psutil not available, skipping memory profiling")
            return func(*args, **kwargs)
    return wrapper


def get_memory_usage() -> float:
    """
    Get current memory usage in MB.
    
    Returns:
        Memory usage in megabytes, or -1 if psutil unavailable
    """
    try:
        import psutil
        import os
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / 1024 / 1024
    except ImportError:
        return -1.0


class PerformanceMonitor:
    """
    Context manager for monitoring simulation performance.
    
    Example:
        >>> with PerformanceMonitor() as monitor:
        ...     run_simulation()
        >>> print(monitor.elapsed_time)
        1.234
    """
    
    def __init__(self, name: str = "operation"):
        self.name = name
        self.start_time = None
        self.end_time = None
        self.start_memory = None
        self.end_memory = None
    
    def __enter__(self):
        self.start_time = time.perf_counter()
        self.start_memory = get_memory_usage()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.perf_counter()
        self.end_memory = get_memory_usage()
        
        print(f"{self.name} completed in {self.elapsed_time:.4f}s")
        if self.start_memory > 0 and self.end_memory > 0:
            print(f"Memory: {self.start_memory:.1f}MB -> {self.end_memory:.1f}MB "
                  f"(Δ{self.memory_delta:+.1f}MB)")
    
    @property
    def elapsed_time(self) -> float:
        """Time elapsed in seconds."""
        if self.start_time is None or self.end_time is None:
            return 0.0
        return self.end_time - self.start_time
    
    @property
    def memory_delta(self) -> float:
        """Change in memory usage in MB."""
        if self.start_memory is None or self.end_memory is None:
            return 0.0
        return self.end_memory - self.start_memory


# =============================================================================
# Random Number Generation
# =============================================================================

def create_rng(seed: Optional[int] = None) -> np.random.Generator:
    """
    Create a reproducible random number generator.
    
    Args:
        seed: Random seed (None for non-reproducible)
        
    Returns:
        NumPy random generator
    """
    return np.random.Generator(np.random.PCG64(seed))


def set_global_seed(seed: int):
    """
    Set global random seed for reproducibility.
    
    Sets seeds for NumPy and Python random modules.
    
    Args:
        seed: Random seed
    """
    np.random.seed(seed)
    import random
    random.seed(seed)


# =============================================================================
# Parameter Validation
# =============================================================================

def validate_epidemic_parameters(lambda_param: float, 
                                mu_param: float = 1.0,
                                min_value: float = 0.0) -> None:
    """
    Validate epidemic model parameters.
    
    Args:
        lambda_param: Infection rate (λ)
        mu_param: Recovery/removal rate (μ)
        min_value: Minimum allowed value
        
    Raises:
        ValueError: If parameters are invalid
    """
    if lambda_param <= min_value:
        raise ValueError(f"λ must be > {min_value}, got {lambda_param}")
    if mu_param <= min_value:
        raise ValueError(f"μ must be > {min_value}, got {mu_param}")


def validate_lattice_size(height: int, width: int, 
                         min_size: int = 1, max_size: int = 10000) -> None:
    """
    Validate lattice dimensions.
    
    Args:
        height: Lattice height
        width: Lattice width
        min_size: Minimum dimension size
        max_size: Maximum dimension size
        
    Raises:
        ValueError: If dimensions are invalid
    """
    if not isinstance(height, int) or not isinstance(width, int):
        raise ValueError("Lattice dimensions must be integers")
    if height < min_size or width < min_size:
        raise ValueError(f"Lattice dimensions must be >= {min_size}")
    if height > max_size or width > max_size:
        raise ValueError(f"Lattice dimensions must be <= {max_size}")


def validate_node_list(nodes: Union[List[int], np.ndarray], 
                      num_nodes: int) -> np.ndarray:
    """
    Validate and convert node list to array.
    
    Args:
        nodes: List or array of node indices
        num_nodes: Total number of nodes in graph
        
    Returns:
        Validated node array
        
    Raises:
        ValueError: If node indices are invalid
    """
    nodes = np.asarray(nodes, dtype=int)
    
    if nodes.size == 0:
        return nodes
    
    if np.any(nodes < 0) or np.any(nodes >= num_nodes):
        raise ValueError(f"Node indices must be in range [0, {num_nodes})")
    
    if len(np.unique(nodes)) != len(nodes):
        raise ValueError("Duplicate node indices not allowed")
    
    return nodes


# =============================================================================
# File I/O Utilities
# =============================================================================

def save_simulation_results(results: Dict[str, Any], 
                           filename: Union[str, Path],
                           format: str = "npz") -> None:
    """
    Save simulation results to file.
    
    Args:
        results: Dictionary of results to save
        filename: Output filename
        format: File format ("npz", "json", "pickle")
    """
    filename = Path(filename)
    
    if format == "npz":
        # Convert non-array values to arrays for npz format
        arrays = {}
        for key, value in results.items():
            if isinstance(value, np.ndarray):
                arrays[key] = value
            else:
                arrays[key] = np.array([value])
        np.savez_compressed(filename, **arrays)
    
    elif format == "json":
        import json
        # Convert numpy arrays to lists for JSON serialization
        json_data = {}
        for key, value in results.items():
            if isinstance(value, np.ndarray):
                json_data[key] = value.tolist()
            else:
                json_data[key] = value
        
        with open(filename, 'w') as f:
            json.dump(json_data, f, indent=2)
    
    elif format == "pickle":
        import pickle
        with open(filename, 'wb') as f:
            pickle.dump(results, f)
    
    else:
        raise ValueError(f"Unknown format: {format}")


def load_simulation_results(filename: Union[str, Path],
                           format: str = "auto") -> Dict[str, Any]:
    """
    Load simulation results from file.
    
    Args:
        filename: Input filename
        format: File format ("npz", "json", "pickle", "auto")
        
    Returns:
        Dictionary of loaded results
    """
    filename = Path(filename)
    
    if format == "auto":
        format = filename.suffix[1:]  # Remove leading dot
        if format == "json":
            format = "json"
        elif format in ["pkl", "pickle"]:
            format = "pickle"
        else:
            format = "npz"
    
    if format == "npz":
        data = np.load(filename)
        return dict(data)
    
    elif format == "json":
        import json
        with open(filename, 'r') as f:
            return json.load(f)
    
    elif format == "pickle":
        import pickle
        with open(filename, 'rb') as f:
            return pickle.load(f)
    
    else:
        raise ValueError(f"Unknown format: {format}")


# =============================================================================
# Data Analysis Helpers
# =============================================================================

def compute_survival_probability(outcomes: np.ndarray) -> Tuple[float, float]:
    """
    Compute survival probability with confidence interval.
    
    Args:
        outcomes: Boolean array of survival outcomes
        
    Returns:
        Tuple of (probability, standard_error)
    """
    p = np.mean(outcomes)
    n = len(outcomes)
    se = np.sqrt(p * (1 - p) / n) if n > 0 else 0.0
    return p, se


def estimate_critical_parameter(lambda_values: np.ndarray,
                               survival_probs: np.ndarray,
                               threshold: float = 0.5) -> Optional[float]:
    """
    Estimate critical parameter value by interpolation.
    
    Args:
        lambda_values: Array of parameter values
        survival_probs: Array of corresponding survival probabilities
        threshold: Threshold probability for criticality
        
    Returns:
        Estimated critical parameter, or None if not found
    """
    if len(lambda_values) != len(survival_probs):
        raise ValueError("Arrays must have same length")
    
    # Sort by lambda values
    sorted_indices = np.argsort(lambda_values)
    lambdas = lambda_values[sorted_indices]
    probs = survival_probs[sorted_indices]
    
    # Find crossing point
    below_threshold = probs < threshold
    above_threshold = probs >= threshold
    
    if not np.any(below_threshold) or not np.any(above_threshold):
        return None  # No crossing point found
    
    # Find the transition
    transition_idx = np.where(np.diff(below_threshold.astype(int)))[0]
    
    if len(transition_idx) == 0:
        return None
    
    # Use first transition (lowest lambda)
    idx = transition_idx[0]
    
    # Linear interpolation
    x1, y1 = lambdas[idx], probs[idx]
    x2, y2 = lambdas[idx + 1], probs[idx + 1]
    
    if y2 == y1:  # Avoid division by zero
        return (x1 + x2) / 2
    
    # Interpolate to find where probability equals threshold
    critical_lambda = x1 + (threshold - y1) * (x2 - x1) / (y2 - y1)
    return critical_lambda
