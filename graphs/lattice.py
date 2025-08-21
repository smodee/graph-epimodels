"""
Optimized square lattice implementation for epidemic simulations.

This module provides high-performance implementations of square lattices
with different boundary conditions, optimized for large-scale stochastic
simulations on Z².
"""

import numpy as np
from typing import Optional, Tuple, Union, List
import numba

from ..core.base import EpidemicGraph, BoundaryCondition
from ..core.utils import (
    coord_to_index, index_to_coord, validate_lattice_size,
    get_boundary_indices, apply_periodic_boundary
)


@numba.jit(nopython=True, cache=True)
def _get_neighbors_absorbing(index: int, width: int, height: int) -> np.ndarray:
    """
    Fast neighbor lookup for absorbing boundaries (compiled with Numba).
    
    Args:
        index: Linear index of the node
        width: Width of the lattice
        height: Height of the lattice
        
    Returns:
        Array of neighbor indices
    """
    row, col = divmod(index, width)
    neighbors = np.empty(4, dtype=np.int32)
    count = 0
    
    # North neighbor
    if row > 0:
        neighbors[count] = index - width
        count += 1
    
    # South neighbor  
    if row < height - 1:
        neighbors[count] = index + width
        count += 1
    
    # West neighbor
    if col > 0:
        neighbors[count] = index - 1
        count += 1
    
    # East neighbor
    if col < width - 1:
        neighbors[count] = index + 1
        count += 1
    
    return neighbors[:count]


@numba.jit(nopython=True, cache=True)
def _get_neighbors_periodic(index: int, width: int, height: int) -> np.ndarray:
    """
    Fast neighbor lookup for periodic boundaries (compiled with Numba).
    
    Args:
        index: Linear index of the node
        width: Width of the lattice
        height: Height of the lattice
        
    Returns:
        Array of 4 neighbor indices (always 4 for periodic)
    """
    row, col = divmod(index, width)
    neighbors = np.empty(4, dtype=np.int32)
    
    # North neighbor (with wrapping)
    north_row = (row - 1) % height
    neighbors[0] = north_row * width + col
    
    # South neighbor (with wrapping)
    south_row = (row + 1) % height
    neighbors[1] = south_row * width + col
    
    # West neighbor (with wrapping)
    west_col = (col - 1) % width
    neighbors[2] = row * width + west_col
    
    # East neighbor (with wrapping)
    east_col = (col + 1) % width
    neighbors[3] = row * width + east_col
    
    return neighbors


@numba.jit(nopython=True, cache=True)
def _count_neighbors_by_state(neighbors: np.ndarray, 
                             states: np.ndarray, 
                             target_state: int) -> int:
    """
    Count neighbors in a specific state (compiled with Numba).
    
    Args:
        neighbors: Array of neighbor indices
        states: Array of all node states
        target_state: State to count
        
    Returns:
        Number of neighbors in target state
    """
    count = 0
    for i in range(len(neighbors)):
        if states[neighbors[i]] == target_state:
            count += 1
    return count


class SquareLattice(EpidemicGraph):
    """
    High-performance square lattice implementation.
    
    Optimized for epidemic simulations with support for different
    boundary conditions and fast neighbor lookups.
    """
    
    def __init__(self, width: int, height: int, 
                 boundary: BoundaryCondition = BoundaryCondition.ABSORBING):
        """
        Initialize square lattice.
        
        Args:
            width: Width of the lattice (number of columns)
            height: Height of the lattice (number of rows)
            boundary: Boundary condition type
            
        Raises:
            ValueError: If dimensions are invalid
        """
        validate_lattice_size(height, width)
        
        num_nodes = width * height
        super().__init__(num_nodes)
        
        self.width = width
        self.height = height
        self.boundary = boundary
        
        # Pre-compute boundary nodes for performance
        self._boundary_nodes = self._compute_boundary_nodes()
        
        # Pre-compute neighbor counts for each node
        self._neighbor_counts = self._compute_neighbor_counts()
    
    def _compute_boundary_nodes(self) -> np.ndarray:
        """Pre-compute boundary node indices."""
        if self.boundary == BoundaryCondition.ABSORBING:
            return get_boundary_indices(self.height, self.width)
        else:
            # For periodic boundaries, no nodes are "boundary" nodes
            return np.array([], dtype=np.int32)
    
    def _compute_neighbor_counts(self) -> np.ndarray:
        """Pre-compute number of neighbors for each node."""
        counts = np.zeros(self.num_nodes, dtype=np.int8)
        
        for i in range(self.num_nodes):
            if self.boundary == BoundaryCondition.PERIODIC:
                counts[i] = 4  # Always 4 neighbors with periodic boundaries
            else:
                neighbors = self.get_neighbors(i)
                counts[i] = len(neighbors)
        
        return counts
    
    def get_neighbors(self, node_id: int) -> np.ndarray:
        """
        Get neighbors of a node (optimized implementation).
        
        Args:
            node_id: Node index
            
        Returns:
            Array of neighbor indices
        """
        if not 0 <= node_id < self.num_nodes:
            raise ValueError(f"Node ID {node_id} out of range")
        
        if self.boundary == BoundaryCondition.PERIODIC:
            return _get_neighbors_periodic(node_id, self.width, self.height)
        else:  # Absorbing boundaries
            return _get_neighbors_absorbing(node_id, self.width, self.height)
    
    def get_boundary_nodes(self) -> np.ndarray:
        """Get nodes on the lattice boundary."""
        return self._boundary_nodes.copy()
    
    def get_node_degree(self, node_id: int) -> int:
        """Get the degree (number of neighbors) of a node."""
        if not 0 <= node_id < self.num_nodes:
            raise ValueError(f"Node ID {node_id} out of range")
        return self._neighbor_counts[node_id]
    
    def coord_to_index(self, row: int, col: int) -> int:
        """Convert lattice coordinates to linear index."""
        if not (0 <= row < self.height and 0 <= col < self.width):
            raise ValueError(f"Coordinates ({row}, {col}) out of bounds")
        return coord_to_index(row, col, self.width)
    
    def index_to_coord(self, index: int) -> Tuple[int, int]:
        """Convert linear index to lattice coordinates."""
        if not 0 <= index < self.num_nodes:
            raise ValueError(f"Index {index} out of range")
        return index_to_coord(index, self.width)
    
    def get_center_node(self) -> int:
        """Get the index of the center node."""
        center_row = self.height // 2
        center_col = self.width // 2
        return self.coord_to_index(center_row, center_col)
    
    def get_random_nodes(self, count: int, 
                        rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """
        Get random node indices.
        
        Args:
            count: Number of nodes to sample
            rng: Random number generator
            
        Returns:
            Array of random node indices
        """
        if rng is None:
            rng = np.random.default_rng()
        
        return rng.choice(self.num_nodes, size=count, replace=False)
    
    def get_nodes_in_region(self, center_row: int, center_col: int, 
                           radius: int) -> np.ndarray:
        """
        Get all nodes within a square region.
        
        Args:
            center_row: Center row coordinate
            center_col: Center column coordinate
            radius: Radius of the square region
            
        Returns:
            Array of node indices in the region
        """
        nodes = []
        
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                row = center_row + dr
                col = center_col + dc
                
                # Check bounds
                if 0 <= row < self.height and 0 <= col < self.width:
                    nodes.append(self.coord_to_index(row, col))
        
        return np.array(nodes, dtype=np.int32)
    
    def count_neighbors_by_state(self, node_id: int, state: int) -> int:
        """
        Count neighbors of a node in a specific state.
        
        Args:
            node_id: Node to query
            state: State to count (0=S, 1=I, 2=R)
            
        Returns:
            Number of neighbors in the specified state
        """
        neighbors = self.get_neighbors(node_id)
        return _count_neighbors_by_state(neighbors, self.node_states, state)
    
    def get_active_edges(self, infected_state: int = 1, 
                        susceptible_state: int = 0) -> np.ndarray:
        """
        Get all active edges (infected-susceptible pairs).
        
        Args:
            infected_state: Value representing infected state
            susceptible_state: Value representing susceptible state
            
        Returns:
            Array of shape (N, 2) with (infected_node, susceptible_node) pairs
        """
        active_edges = []
        infected_nodes = np.where(self.node_states == infected_state)[0]
        
        for infected_node in infected_nodes:
            neighbors = self.get_neighbors(infected_node)
            susceptible_neighbors = neighbors[
                self.node_states[neighbors] == susceptible_state
            ]
            
            for susceptible_node in susceptible_neighbors:
                active_edges.append([infected_node, susceptible_node])
        
        if active_edges:
            return np.array(active_edges, dtype=np.int32)
        else:
            return np.empty((0, 2), dtype=np.int32)
    
    def visualize_state(self) -> np.ndarray:
        """
        Get 2D array representation for visualization.
        
        Returns:
            2D array of shape (height, width) with node states
        """
        return self.node_states.reshape(self.height, self.width)
    
    def distance_to_boundary(self, node_id: int) -> int:
        """
        Calculate minimum distance to boundary.
        
        Args:
            node_id: Node index
            
        Returns:
            Minimum distance to any boundary
        """
        if self.boundary == BoundaryCondition.PERIODIC:
            return float('inf')  # No boundary in periodic lattice
        
        row, col = self.index_to_coord(node_id)
        
        # Distance to each boundary
        dist_north = row
        dist_south = self.height - 1 - row
        dist_west = col
        dist_east = self.width - 1 - col
        
        return min(dist_north, dist_south, dist_west, dist_east)


class OptimizedSquareLattice(SquareLattice):
    """
    Memory-optimized version for very large lattices.
    
    Uses additional optimizations for memory efficiency at the cost
    of some flexibility. Suitable for lattices with >1M nodes.
    """
    
    def __init__(self, width: int, height: int,
                 boundary: BoundaryCondition = BoundaryCondition.ABSORBING):
        """Initialize optimized lattice."""
        super().__init__(width, height, boundary)
        
        # Use more memory-efficient data types
        self._node_states = self._node_states.astype(np.int8)
        
        # Pre-allocate arrays for repeated use
        self._neighbor_buffer = np.empty(4, dtype=np.int32)
        self._temp_buffer = np.empty(1000, dtype=np.int32)  # For batch operations
    
    def get_neighbors_fast(self, node_id: int) -> int:
        """
        Get neighbor count only (faster than full neighbor array).
        
        Args:
            node_id: Node index
            
        Returns:
            Number of neighbors
        """
        return self._neighbor_counts[node_id]
    
    def count_active_edges_fast(self) -> int:
        """
        Fast count of active edges without creating arrays.
        
        Returns:
            Total number of active edges
        """
        count = 0
        infected_nodes = np.where(self.node_states == 1)[0]
        
        for infected_node in infected_nodes:
            count += self.count_neighbors_by_state(infected_node, 0)
        
        return count


# =============================================================================
# Factory Functions
# =============================================================================

def create_square_lattice(width: int, height: int,
                         boundary: str = "absorbing",
                         optimized: bool = False) -> SquareLattice:
    """
    Factory function to create square lattices.
    
    Args:
        width: Width of the lattice
        height: Height of the lattice  
        boundary: "absorbing" or "periodic"
        optimized: Whether to use memory-optimized version
        
    Returns:
        SquareLattice instance
        
    Example:
        >>> lattice = create_square_lattice(100, 100, boundary="periodic")
        >>> center = lattice.get_center_node()
    """
    boundary_map = {
        "absorbing": BoundaryCondition.ABSORBING,
        "periodic": BoundaryCondition.PERIODIC,
    }
    
    if boundary not in boundary_map:
        raise ValueError(f"Unknown boundary type: {boundary}")
    
    boundary_condition = boundary_map[boundary]
    
    if optimized:
        return OptimizedSquareLattice(width, height, boundary_condition)
    else:
        return SquareLattice(width, height, boundary_condition)


def create_torus(size: int) -> SquareLattice:
    """
    Create a square torus (periodic boundaries).
    
    Args:
        size: Size of the square torus
        
    Returns:
        Square lattice with periodic boundaries
    """
    return create_square_lattice(size, size, boundary="periodic")


def create_large_lattice(width: int, height: int) -> OptimizedSquareLattice:
    """
    Create an optimized lattice for large simulations.
    
    Args:
        width: Width of the lattice
        height: Height of the lattice
        
    Returns:
        Memory-optimized square lattice
    """
    return create_square_lattice(width, height, optimized=True)