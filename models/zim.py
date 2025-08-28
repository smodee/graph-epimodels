"""
Zombie Infection Model (ZIM) implementation.

This module implements the Zombie Infection Model described in Bethuelsen,
Broman & Modée (2024). The ZIM is a variant of the SIR model where infected
individuals (zombies) attempt to bite susceptible neighbors, and susceptible
individuals fight back to kill zombies.

Key differences from SIR:
- Infected nodes don't recover spontaneously
- Recovery happens when susceptible neighbors kill the infected node
- Rate depends on number of susceptible neighbors (kill rate μ × #susceptible)
- Infection rate is λ × #infected_neighbors for susceptible nodes
"""

import numpy as np
from typing import Optional, Dict, Any, Tuple, Union
import numba

from core.base import EpidemicProcess, NodeState
from core.events import SimpleGillespie, PerformanceGillespie
from core.utils import validate_epidemic_parameters, validate_node_list
from graphs.lattice import SquareLattice


@numba.jit(nopython=True, cache=True)
def _compute_edge_rates(infected_nodes: np.ndarray,
                       node_states: np.ndarray,
                       neighbor_counts: np.ndarray,
                       lambda_param: float,
                       mu_param: float) -> np.ndarray:
    """
    Compute rates for all active edges (compiled with Numba).
    
    For each infected node, the total rate is:
    - Infection rate: λ × (number of susceptible neighbors)  
    - Kill rate: μ × (number of susceptible neighbors)
    - Total rate: (λ + μ) × (number of susceptible neighbors)
    
    Args:
        infected_nodes: Array of infected node indices
        node_states: Array of all node states
        neighbor_counts: Pre-computed neighbor counts for each node
        lambda_param: Infection rate (λ)
        mu_param: Kill rate (μ)
        
    Returns:
        Array of rates for each infected node
    """
    rates = np.zeros(len(infected_nodes), dtype=np.float64)
    
    for i in range(len(infected_nodes)):
        node_id = infected_nodes[i]
        
        # Count susceptible neighbors for this infected node
        susceptible_neighbors = 0
        # This would need neighbor lookup - simplified for now
        # In practice, we'd use the lattice's neighbor counting
        susceptible_neighbors = neighbor_counts[node_id]  # Approximation
        
        rates[i] = (lambda_param + mu_param) * susceptible_neighbors
    
    return rates


class ZIMProcess(EpidemicProcess):
    """
    Zombie Infection Model implementation.
    
    The ZIM evolves according to:
    1. Each infected node attempts to infect susceptible neighbors at rate λ
    2. Each infected node is killed by susceptible neighbors at rate μ × #susceptible_neighbors
    3. Total rate for infected node: (λ + μ) × #susceptible_neighbors
    4. Outcome probability: λ/(λ+μ) for infection, μ/(λ+μ) for kill
    """
    
    def __init__(self, 
                 graph: SquareLattice,
                 lambda_param: float,
                 mu_param: float = 1.0,
                 rng: Optional[np.random.Generator] = None):
        """
        Initialize ZIM process.
        
        Args:
            graph: Square lattice to run process on
            lambda_param: Infection rate (λ)
            mu_param: Kill rate (μ) 
            rng: Random number generator
            
        Raises:
            ValueError: If parameters are invalid
        """
        validate_epidemic_parameters(lambda_param, mu_param)
        
        super().__init__(graph, rng, lambda_param=lambda_param, mu_param=mu_param)
        
        self.lambda_param = lambda_param
        self.mu_param = mu_param
        self.infection_probability = lambda_param / (lambda_param + mu_param)
        
        # Performance optimization: choose scheduler based on graph size
        if graph.num_nodes > 100000:  # Large lattice
            self.scheduler = PerformanceGillespie(max_events=graph.num_nodes, rng=rng)
            self._use_performance_mode = True
        else:
            self.scheduler = SimpleGillespie(rng)
            self._use_performance_mode = False
        
        # Pre-allocate arrays for performance
        self._infected_buffer = np.empty(graph.num_nodes, dtype=np.int32)
        self._rates_buffer = np.empty(graph.num_nodes, dtype=np.float64)
        self._neighbors_buffer = np.empty(4, dtype=np.int32)  # Max 4 neighbors on lattice
    
    def _get_infected_nodes(self) -> np.ndarray:
        """Get all currently infected nodes."""
        return np.where(self.graph.node_states == NodeState.INFECTED.value)[0]
    
    def _count_susceptible_neighbors(self, node_id: int) -> int:
        """Count susceptible neighbors of a node."""
        return self.graph.count_neighbors_by_state(node_id, NodeState.SUSCEPTIBLE.value)
    
    def _get_active_rates(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get rates for all infected nodes.
        
        Returns:
            Tuple of (infected_node_indices, rates)
        """
        infected_nodes = self._get_infected_nodes()
        
        if len(infected_nodes) == 0:
            return np.array([], dtype=np.int32), np.array([], dtype=np.float64)
        
        # Use pre-allocated buffer if it's large enough
        if len(infected_nodes) <= len(self._rates_buffer):
            rates = self._rates_buffer[:len(infected_nodes)]
        else:
            rates = np.empty(len(infected_nodes), dtype=np.float64)
        
        # Calculate rate for each infected node
        for i, node_id in enumerate(infected_nodes):
            susceptible_neighbors = self._count_susceptible_neighbors(node_id)
            rates[i] = (self.lambda_param + self.mu_param) * susceptible_neighbors
        
        return infected_nodes, rates
    
    def step(self) -> float:
        """
        Execute one simulation step.
        
        Returns:
            Time increment for this step
        """
        infected_nodes, rates = self._get_active_rates()
        
        if len(infected_nodes) == 0:
            return float('inf')  # No more infected nodes
        
        # Sample next event time and infected node
        if self._use_performance_mode:
            dt, zombie_idx = self.scheduler.step(rates, len(infected_nodes))
        else:
            dt, zombie_idx = self.scheduler.step(rates)
        
        if dt == float('inf'):
            return dt  # No positive rates
        
        zombie_node = infected_nodes[zombie_idx]
        
        # Determine outcome: infection vs kill
        if self.rng.random() < self.infection_probability:
            # Zombie wins - infect a susceptible neighbor
            self._zombie_wins(zombie_node)
        else:
            # Zombie loses - gets killed
            self._zombie_loses(zombie_node)

        # Update time and step count
        self.time += dt
        self.step_count += 1
        
        return dt
    
    def _zombie_wins(self, zombie_node: int):
        """
        Handle zombie victory: infect a random susceptible neighbor.
        
        Args:
            zombie_node: Index of the attacking zombie
        """
        neighbors = self.graph.get_neighbors(zombie_node)
        susceptible_neighbors = neighbors[
            self.graph.node_states[neighbors] == NodeState.SUSCEPTIBLE.value
        ]
        
        if len(susceptible_neighbors) > 0:
            # Randomly choose a susceptible neighbor to infect
            target = self.rng.choice(susceptible_neighbors)
            self.graph.set_node_state(target, NodeState.INFECTED)
    
    def _zombie_loses(self, zombie_node: int):
        """
        Handle zombie defeat: zombie is killed and removed.
        
        Args:
            zombie_node: Index of the zombie that was killed
        """
        self.graph.set_node_state(zombie_node, NodeState.REMOVED)
    
    def is_active(self) -> bool:
        """Check if simulation should continue (any infected nodes remain)."""
        return np.any(self.graph.node_states == NodeState.INFECTED.value)
    
    def get_active_rate(self) -> float:
        """Get total rate of all possible events."""
        _, rates = self._get_active_rates()
        return np.sum(rates)
    
    def has_escaped(self) -> bool:
        """Check if infection has reached the boundary (zombie outbreak)."""
        return self.has_reached_boundary()
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get detailed simulation statistics."""
        base_stats = super().get_statistics()
        
        # Add ZIM-specific statistics
        base_stats.update({
            'lambda': self.lambda_param,
            'mu': self.mu_param,
            'infection_probability': self.infection_probability,
            'has_escaped': self.has_escaped(),
            'active_edges': len(self.graph.get_active_edges()),
            'cluster_on_boundary': self._count_boundary_infected(),
        })
        
        return base_stats
    
    def _count_boundary_infected(self) -> int:
        """Count infected nodes on the boundary."""
        boundary_nodes = self.graph.get_boundary_nodes()
        boundary_states = self.graph.node_states[boundary_nodes]
        return np.sum(boundary_states == NodeState.INFECTED.value)
    
    def estimate_survival_probability(self, num_simulations: int = 1000,
                                    initial_infected: Optional[np.ndarray] = None,
                                    max_time: float = 1000.0) -> Dict[str, float]:
        """
        Estimate survival probability via Monte Carlo simulation.
        
        Args:
            num_simulations: Number of simulation runs
            initial_infected: Initial infected nodes (center if None)
            max_time: Maximum time per simulation
            
        Returns:
            Dictionary with survival statistics
        """
        if initial_infected is None:
            initial_infected = np.array([self.graph.get_center_node()])
        
        survival_outcomes = np.zeros(num_simulations, dtype=bool)
        escape_times = []
        final_sizes = []
        
        for i in range(num_simulations):
            # Reset simulation
            self.reset(initial_infected)
            
            # Run until escape, extinction, or timeout
            results = self.run_simulation(max_time=max_time)
            
            # Record outcomes
            survived = self.has_escaped()
            survival_outcomes[i] = survived
            
            if survived:
                escape_times.append(results['time'])
            
            final_sizes.append(results['total_ever_infected'])
        
        # Compute statistics
        survival_prob = np.mean(survival_outcomes)
        survival_se = np.sqrt(survival_prob * (1 - survival_prob) / num_simulations)
        
        return {
            'survival_probability': survival_prob,
            'survival_std_error': survival_se,
            'mean_escape_time': np.mean(escape_times) if escape_times else np.nan,
            'mean_final_size': np.mean(final_sizes),
            'num_escapes': len(escape_times),
            'num_extinctions': num_simulations - len(escape_times),
        }


class FastZIMProcess(ZIMProcess):
    """
    High-performance ZIM implementation for large lattices.
    
    Uses additional optimizations for maximum speed on large simulations,
    potentially at the cost of some generality.
    """
    
    def __init__(self, graph: SquareLattice, lambda_param: float, mu_param: float = 1.0,
                 rng: Optional[np.random.Generator] = None):
        """Initialize fast ZIM process."""
        super().__init__(graph, lambda_param, mu_param, rng)
        
        # Force performance mode
        self.scheduler = PerformanceGillespie(max_events=graph.num_nodes, rng=rng)
        self._use_performance_mode = True
        
        # Pre-allocate larger buffers
        self._large_buffer = np.empty(min(graph.num_nodes, 100000), dtype=np.int32)
    
    def _get_active_rates_fast(self) -> Tuple[int, np.ndarray]:
        """
        Fast rate calculation using pre-allocated buffers.
        
        Returns:
            Tuple of (num_infected, rates_array)
        """
        # Get infected nodes into pre-allocated buffer
        infected_count = 0
        for i in range(self.graph.num_nodes):
            if self.graph.node_states[i] == NodeState.INFECTED.value:
                if infected_count < len(self._infected_buffer):
                    self._infected_buffer[infected_count] = i
                    infected_count += 1
        
        if infected_count == 0:
            return 0, self._rates_buffer[:0]
        
        # Calculate rates directly into buffer
        for i in range(infected_count):
            node_id = self._infected_buffer[i]
            susceptible_neighbors = self._count_susceptible_neighbors(node_id)
            self._rates_buffer[i] = (self.lambda_param + self.mu_param) * susceptible_neighbors
        
        return infected_count, self._rates_buffer
    
    def step(self) -> float:
        """Fast simulation step using optimized buffers."""
        num_infected, rates = self._get_active_rates_fast()
        
        if num_infected == 0:
            return float('inf')
        
        # Use performance scheduler
        dt, zombie_idx = self.scheduler.step(rates, num_infected)
        
        if dt == float('inf'):
            return dt
        
        zombie_node = self._infected_buffer[zombie_idx]
        
        # Determine outcome and execute
        if self.rng.random() < self.infection_probability:
            self._zombie_wins(zombie_node)
        else:
            self._zombie_loses(zombie_node)

        # Update time and step count
        self.time += dt
        self.step_count += 1
        
        return dt


# =============================================================================
# Factory Functions and Convenience Classes
# =============================================================================

def create_zim_simulation(width: int, height: int,
                         lambda_param: float,
                         mu_param: float = 1.0,
                         boundary: str = "absorbing",
                         initial_infected: Optional[Union[str, np.ndarray]] = "center",
                         fast_mode: bool = False,
                         rng_seed: Optional[int] = None) -> ZIMProcess:
    """
    Factory function to create complete ZIM simulation.
    
    Args:
        width: Lattice width
        height: Lattice height
        lambda_param: Infection rate
        mu_param: Kill rate
        boundary: "absorbing" or "periodic"
        initial_infected: "center", "random", or array of node indices
        fast_mode: Use optimized implementation for large lattices
        rng_seed: Random seed for reproducibility
        
    Returns:
        Configured ZIM process ready to run
        
    Example:
        >>> zim = create_zim_simulation(100, 100, lambda_param=2.0)
        >>> results = zim.run_simulation(max_time=100)
        >>> print(f"Survival: {zim.has_escaped()}")
    """
    from graphs.lattice import create_square_lattice
    from core.utils import create_rng
    
    # Create lattice
    optimized_lattice = width * height > 100000
    lattice = create_square_lattice(width, height, boundary, optimized_lattice)
    
    # Create RNG
    rng = create_rng(rng_seed)
    
    # Create process
    if fast_mode or optimized_lattice:
        process = FastZIMProcess(lattice, lambda_param, mu_param, rng)
    else:
        process = ZIMProcess(lattice, lambda_param, mu_param, rng)
    
    # Set initial conditions
    if isinstance(initial_infected, str):
        if initial_infected == "center":
            infected_nodes = np.array([lattice.get_center_node()])
        elif initial_infected == "random":
            infected_nodes = lattice.get_random_nodes(1, rng)
        else:
            raise ValueError(f"Unknown initial_infected: {initial_infected}")
    else:
        infected_nodes = validate_node_list(initial_infected, lattice.num_nodes)
    
    process.reset(infected_nodes)
    
    return process


def run_survival_analysis(lambda_values: np.ndarray,
                         width: int = 100,
                         height: int = 100,
                         num_simulations: int = 100,
                         mu_param: float = 1.0,
                         **kwargs) -> Dict[str, np.ndarray]:
    """
    Run survival probability analysis across multiple λ values.
    
    Args:
        lambda_values: Array of λ values to test
        width: Lattice width
        height: Lattice height
        num_simulations: Number of simulations per λ value
        mu_param: Kill rate
        **kwargs: Additional arguments for create_zim_simulation
        
    Returns:
        Dictionary with survival probabilities and standard errors
        
    Example:
        >>> lambdas = np.linspace(1.0, 3.0, 21)
        >>> results = run_survival_analysis(lambdas, num_simulations=1000)
        >>> plt.errorbar(lambdas, results['survival_probs'], yerr=results['std_errors'])
    """
    survival_probs = np.zeros(len(lambda_values))
    std_errors = np.zeros(len(lambda_values))
    
    for i, lambda_val in enumerate(lambda_values):
        print(f"Testing λ = {lambda_val:.3f} ({i+1}/{len(lambda_values)})")
        
        # Create simulation
        zim = create_zim_simulation(width, height, lambda_val, mu_param, **kwargs)
        
        # Run analysis
        stats = zim.estimate_survival_probability(num_simulations)
        survival_probs[i] = stats['survival_probability']
        std_errors[i] = stats['survival_std_error']
    
    return {
        'lambda_values': lambda_values,
        'survival_probs': survival_probs,
        'std_errors': std_errors,
        'num_simulations': num_simulations,
    }