"""
Base classes for epidemic processes and graph representations.

This module defines the abstract interfaces that all epidemic models
and graph types must implement.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple
import numpy as np
from enum import Enum


class NodeState(Enum):
    """Standard node states for epidemic processes"""
    SUSCEPTIBLE = 0
    INFECTED = 1
    REMOVED = 2


class BoundaryCondition(Enum):
    """Boundary condition types for lattice graphs"""
    ABSORBING = "absorbing"
    PERIODIC = "periodic"
    REFLECTING = "reflecting"


class EpidemicGraph(ABC):
    """
    Abstract base class for graph representations.
    
    All graph implementations must provide methods for neighbor access,
    boundary detection, and state management.
    """
    
    def __init__(self, num_nodes: int):
        self.num_nodes = num_nodes
        self._node_states = np.zeros(num_nodes, dtype=np.int8)
    
    @property
    def node_states(self) -> np.ndarray:
        """Current state of all nodes"""
        return self._node_states
    
    @node_states.setter
    def node_states(self, states: np.ndarray):
        """Set node states with validation"""
        if len(states) != self.num_nodes:
            raise ValueError(f"Expected {self.num_nodes} states, got {len(states)}")
        self._node_states = states.astype(np.int8)
    
    @abstractmethod
    def get_neighbors(self, node_id: int) -> np.ndarray:
        """
        Get neighbors of a specific node.
        
        Args:
            node_id: The node to find neighbors for
            
        Returns:
            Array of neighbor node IDs
        """
        pass
    
    @abstractmethod
    def get_boundary_nodes(self) -> np.ndarray:
        """
        Get nodes on the graph boundary.
        
        For lattices, this means edge nodes. For general graphs,
        this might be a predefined set of "escape" nodes.
        
        Returns:
            Array of boundary node IDs
        """
        pass
    
    @abstractmethod
    def get_node_degree(self, node_id: int) -> int:
        """
        Get the degree (number of neighbors) of a node.
        
        Args:
            node_id: The node to query
            
        Returns:
            Number of neighbors
        """
        pass
    
    def count_states(self) -> Dict[NodeState, int]:
        """
        Count nodes in each state.
        
        Returns:
            Dictionary mapping states to counts
        """
        unique, counts = np.unique(self._node_states, return_counts=True)
        result = {state: 0 for state in NodeState}
        for state_val, count in zip(unique, counts):
            if state_val < len(NodeState):
                result[NodeState(state_val)] = count
        return result
    
    def get_nodes_in_state(self, state: NodeState) -> np.ndarray:
        """
        Get all nodes currently in a specific state.
        
        Args:
            state: The state to query
            
        Returns:
            Array of node IDs in the specified state
        """
        return np.where(self._node_states == state.value)[0]
    
    def set_node_state(self, node_id: int, state: NodeState):
        """
        Set the state of a specific node.
        
        Args:
            node_id: The node to update
            state: The new state
        """
        if not 0 <= node_id < self.num_nodes:
            raise ValueError(f"Node ID {node_id} out of range [0, {self.num_nodes})")
        self._node_states[node_id] = state.value


class EpidemicProcess(ABC):
    """
    Abstract base class for epidemic processes.
    
    Provides common functionality for time tracking, statistics,
    and the simulation loop interface.
    """
    
    def __init__(self, graph: EpidemicGraph, rng: Optional[np.random.Generator] = None, **params):
        """
        Initialize epidemic process.
        
        Args:
            graph: The graph on which the process runs
            rng: Random number generator (creates new one if None)
            **params: Model-specific parameters
        """
        self.graph = graph
        self.rng = rng if rng is not None else np.random.default_rng()
        self.params = params
        self.time = 0.0
        self.step_count = 0
        self.history = []  # For storing state snapshots
    
    @abstractmethod
    def step(self) -> float:
        """
        Execute one simulation step.
        
        Returns:
            Time increment for this step
        """
        pass
    
    @abstractmethod
    def is_active(self) -> bool:
        """
        Check if the process should continue running.
        
        Returns:
            True if process should continue, False if it has stopped
        """
        pass
    
    @abstractmethod
    def get_active_rate(self) -> float:
        """
        Get the total rate of all possible events.
        
        Used by Gillespie algorithm to determine time increments.
        
        Returns:
            Total event rate
        """
        pass
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get current simulation statistics.
        
        Returns:
            Dictionary with current state information
        """
        state_counts = self.graph.count_states()
        return {
            'time': self.time,
            'step_count': self.step_count,
            'susceptible': state_counts[NodeState.SUSCEPTIBLE],
            'infected': state_counts[NodeState.INFECTED],
            'removed': state_counts[NodeState.REMOVED],
            'total_ever_infected': (
                state_counts[NodeState.INFECTED] + 
                state_counts[NodeState.REMOVED]
            )
        }
    
    def run_simulation(self, max_time: float = float('inf'), 
                      max_steps: int = 10**6,
                      save_history: bool = False,
                      history_interval: int = 100) -> Dict[str, Any]:
        """
        Run the complete simulation.
        
        Args:
            max_time: Maximum simulation time
            max_steps: Maximum number of steps
            save_history: Whether to save state snapshots
            history_interval: Steps between history saves
            
        Returns:
            Final simulation statistics
        """
        self.history = [] if save_history else None
        
        while (self.time < max_time and 
               self.step_count < max_steps and 
               self.is_active()):
            
            # Save history if requested
            if (save_history and 
                self.step_count % history_interval == 0):
                self.history.append({
                    'time': self.time,
                    'step': self.step_count,
                    'states': self.graph.node_states.copy()
                })
            
            # Execute one step
            dt = self.step()
            self.time += dt
            self.step_count += 1
        
        # Save final state if tracking history
        if save_history:
            self.history.append({
                'time': self.time,
                'step': self.step_count,
                'states': self.graph.node_states.copy()
            })
        
        return self.get_statistics()
    
    def reset(self, initial_infected: Optional[np.ndarray] = None):
        """
        Reset the simulation to initial conditions.
        
        Args:
            initial_infected: Nodes to start as infected (if None, keeps current)
        """
        self.time = 0.0
        self.step_count = 0
        self.history = []
        
        if initial_infected is not None:
            # Reset all to susceptible
            self.graph.node_states[:] = NodeState.SUSCEPTIBLE.value
            # Set specified nodes as infected
            for node_id in initial_infected:
                self.graph.set_node_state(node_id, NodeState.INFECTED)
    
    def has_reached_boundary(self) -> bool:
        """
        Check if any infected node has reached the graph boundary.
        
        This is useful for detecting "outbreak" conditions on lattices.
        
        Returns:
            True if infection has reached boundary
        """
        boundary_nodes = self.graph.get_boundary_nodes()
        boundary_states = self.graph.node_states[boundary_nodes]
        return np.any(boundary_states == NodeState.INFECTED.value)
    
    def get_cluster_size(self) -> int:
        """
        Get the total number of nodes ever infected.
        
        Returns:
            Number of nodes in INFECTED or REMOVED state
        """
        stats = self.get_statistics()
        return stats['total_ever_infected']
