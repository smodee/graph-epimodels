"""
Visualization tools for epidemic simulations.

This module provides plotting and animation capabilities for visualizing
epidemic processes on graphs, with special focus on lattice-based models
like ZIM and SIR.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
from typing import Optional, Dict, List, Tuple, Union
import warnings

from core.base import NodeState, EpidemicProcess
from graphs.lattice import SquareLattice


# Color schemes for different models
COLOR_SCHEMES = {
    'zim': {
        'susceptible': '#f0f0f0',    # Light gray
        'infected': '#2d8f2d',       # Green (zombies)
        'removed': '#cc0000',        # Red (dead)
        'boundary': '#333333',       # Dark gray for boundary
        'name': 'ZIM (S=gray, I=green, R=red)'
    },
    'sir': {
        'susceptible': '#ffffff',    # White
        'infected': '#cc0000',       # Red (infected)
        'removed': '#333333',        # Dark gray/black (recovered)
        'boundary': '#666666',       # Medium gray for boundary
        'name': 'SIR (S=white, I=red, R=black)'
    },
    'custom': {
        'susceptible': '#ffffff',
        'infected': '#0066cc',       # Blue
        'removed': '#ff6600',        # Orange
        'boundary': '#000000',       # Black
        'name': 'Custom'
    }
}


class LatticeVisualizer:
    """
    Visualization tools for epidemic processes on square lattices.
    
    Provides high-quality heatmap plotting with configurable color schemes,
    boundary highlighting, and support for publication-ready figures.
    """
    
    def __init__(self, color_scheme: str = 'zim', figsize: Tuple[float, float] = (8, 8)):
        """
        Initialize lattice visualizer.
        
        Args:
            color_scheme: Color scheme ('zim', 'sir', or 'custom')
            figsize: Default figure size (width, height) in inches
        """
        if color_scheme not in COLOR_SCHEMES:
            raise ValueError(f"Unknown color scheme '{color_scheme}'. "
                           f"Available: {list(COLOR_SCHEMES.keys())}")
        
        self.color_scheme = color_scheme
        self.colors = COLOR_SCHEMES[color_scheme]
        self.figsize = figsize
        
        # Create colormap for heatmap
        self._setup_colormap()
    
    def _setup_colormap(self):
        """Setup matplotlib colormap from color scheme."""
        # Map state values to colors
        state_colors = [
            self.colors['susceptible'],  # State 0 (S)
            self.colors['infected'],     # State 1 (I)  
            self.colors['removed']       # State 2 (R)
        ]
        
        # Create discrete colormap
        self.cmap = mcolors.ListedColormap(state_colors)
        self.norm = mcolors.BoundaryNorm(boundaries=[0, 1, 2, 3], ncolors=3)
        
        # Labels for colorbar
        self.state_labels = ['Susceptible', 'Infected', 'Removed']
    
    def plot_state(self, 
                   process: EpidemicProcess,
                   title: Optional[str] = None,
                   show_boundary: bool = True,
                   show_colorbar: bool = True,
                   ax: Optional[plt.Axes] = None,
                   save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot the current state of an epidemic process on a lattice.
        
        Args:
            process: Epidemic process to visualize (must have SquareLattice graph)
            title: Plot title (auto-generated if None)
            show_boundary: Whether to highlight boundary nodes
            show_colorbar: Whether to show color legend
            ax: Matplotlib axes to plot on (creates new figure if None)
            save_path: Path to save figure (optional)
            
        Returns:
            Matplotlib figure object
        """
        if not isinstance(process.graph, SquareLattice):
            raise ValueError("plot_state() requires a SquareLattice graph")
        
        lattice = process.graph
        
        # Get 2D representation of states
        state_grid = lattice.visualize_state()
        
        # Create figure if not provided
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.get_figure()
        
        # Create heatmap
        im = ax.imshow(state_grid, cmap=self.cmap, norm=self.norm, 
                      interpolation='nearest', origin='upper')
        
        # Highlight boundary if requested
        if show_boundary and lattice.boundary.value == 'absorbing':
            self._add_boundary_highlight(ax, lattice, state_grid)
        
        # Set title
        if title is None:
            stats = process.get_statistics()
            title = (f"{self.colors['name']}\n"
                    f"Time: {stats['time']:.2f}, Steps: {stats['step_count']}, "
                    f"I: {stats['infected']}, R: {stats['removed']}")
        
        ax.set_title(title, fontsize=12, pad=20)
        
        # Remove ticks and labels for cleaner look
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Add colorbar if requested
        if show_colorbar:
            self._add_colorbar(fig, im, ax)
        
        # Tight layout
        plt.tight_layout()
        
        # Save if requested
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            
        return fig
    
    def _add_boundary_highlight(self, ax: plt.Axes, lattice: SquareLattice, state_grid: np.ndarray):
        """Add boundary highlighting to the plot."""
        height, width = state_grid.shape
        
        # Add border rectangles to highlight boundary
        boundary_color = self.colors['boundary']
        border_width = 0.05
        
        # Top and bottom borders
        ax.add_patch(Rectangle((-0.5, -0.5), width, border_width, 
                             facecolor=boundary_color, alpha=0.3, zorder=10))
        ax.add_patch(Rectangle((-0.5, height - 0.5 - border_width), width, border_width,
                             facecolor=boundary_color, alpha=0.3, zorder=10))
        
        # Left and right borders  
        ax.add_patch(Rectangle((-0.5, -0.5), border_width, height,
                             facecolor=boundary_color, alpha=0.3, zorder=10))
        ax.add_patch(Rectangle((width - 0.5 - border_width, -0.5), border_width, height,
                             facecolor=boundary_color, alpha=0.3, zorder=10))
    
    def _add_colorbar(self, fig: plt.Figure, im, ax: plt.Axes):
        """Add colorbar with state labels."""
        # Create colorbar
        cbar = fig.colorbar(im, ax=ax, shrink=0.8, aspect=30)
        
        # Set tick positions and labels  
        cbar.set_ticks([0.5, 1.5, 2.5])  # Center of each color region
        cbar.set_ticklabels(self.state_labels)
        cbar.ax.tick_params(labelsize=10)
    
    def plot_comparison(self,
                       processes: List[EpidemicProcess],
                       titles: Optional[List[str]] = None,
                       figsize: Optional[Tuple[float, float]] = None,
                       save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot multiple epidemic states side by side for comparison.
        
        Args:
            processes: List of epidemic processes to compare
            titles: List of titles for each subplot
            figsize: Figure size (auto-sized if None)
            save_path: Path to save figure (optional)
            
        Returns:
            Matplotlib figure object
        """
        n_plots = len(processes)
        if n_plots == 0:
            raise ValueError("At least one process required")
        
        # Auto-generate titles if not provided
        if titles is None:
            titles = [f"Process {i+1}" for i in range(n_plots)]
        elif len(titles) != n_plots:
            raise ValueError(f"Need {n_plots} titles, got {len(titles)}")
        
        # Auto-size figure
        if figsize is None:
            cols = min(n_plots, 3)  # Max 3 columns
            rows = (n_plots + cols - 1) // cols
            figsize = (cols * 6, rows * 6)
        
        # Create subplots
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        if n_plots == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes.flatten()
        else:
            axes = axes.flatten()
        
        # Plot each process
        for i, (process, title) in enumerate(zip(processes, titles)):
            self.plot_state(process, title=title, ax=axes[i], show_colorbar=(i==0))
        
        # Hide unused subplots
        for i in range(n_plots, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            
        return fig
    
    def plot_spread_pattern(self,
                           process: EpidemicProcess,
                           highlight_infected: bool = True,
                           highlight_boundary_infected: bool = True,
                           title: Optional[str] = None,
                           save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot current state with special highlighting for spread analysis.
        
        Args:
            process: Epidemic process to visualize
            highlight_infected: Whether to add borders around infected nodes
            highlight_boundary_infected: Whether to highlight boundary infections
            title: Plot title
            save_path: Path to save figure (optional)
            
        Returns:
            Matplotlib figure object
        """
        if not isinstance(process.graph, SquareLattice):
            raise ValueError("plot_spread_pattern() requires a SquareLattice graph")
        
        fig = self.plot_state(process, title=title, save_path=None)
        ax = fig.gca()
        
        lattice = process.graph
        state_grid = lattice.visualize_state()
        
        # Highlight currently infected nodes
        if highlight_infected:
            infected_positions = np.where(state_grid == NodeState.INFECTED.value)
            for row, col in zip(infected_positions[0], infected_positions[1]):
                rect = Rectangle((col-0.4, row-0.4), 0.8, 0.8, 
                               fill=False, edgecolor='black', linewidth=2, zorder=15)
                ax.add_patch(rect)
        
        # Highlight infected nodes on boundary (escape points)
        if highlight_boundary_infected and lattice.boundary.value == 'absorbing':
            boundary_nodes = lattice.get_boundary_nodes()
            boundary_states = lattice.node_states[boundary_nodes]
            infected_boundary = boundary_nodes[boundary_states == NodeState.INFECTED.value]
            
            for node_idx in infected_boundary:
                row, col = lattice.index_to_coord(node_idx)
                # Add prominent highlighting for boundary escape
                rect = Rectangle((col-0.45, row-0.45), 0.9, 0.9,
                               fill=False, edgecolor='yellow', linewidth=4, zorder=20)
                ax.add_patch(rect)
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            
        return fig
    
    def set_color_scheme(self, scheme: str):
        """Change color scheme and update colormap."""
        if scheme not in COLOR_SCHEMES:
            raise ValueError(f"Unknown color scheme '{scheme}'. "
                           f"Available: {list(COLOR_SCHEMES.keys())}")
        
        self.color_scheme = scheme
        self.colors = COLOR_SCHEMES[scheme]
        self._setup_colormap()


# Convenience functions for quick plotting
def quick_plot(process: EpidemicProcess, **kwargs) -> plt.Figure:
    """
    Quickly plot an epidemic process state.
    
    Args:
        process: Epidemic process to plot
        **kwargs: Additional arguments passed to LatticeVisualizer.plot_state()
        
    Returns:
        Matplotlib figure
    """
    visualizer = LatticeVisualizer()
    return visualizer.plot_state(process, **kwargs)


def plot_survival_curve(lambda_values: np.ndarray,
                       survival_probs: np.ndarray,
                       std_errors: Optional[np.ndarray] = None,
                       title: str = "Survival Probability vs λ",
                       xlabel: str = "Infection rate (λ)",
                       ylabel: str = "P(survival)",
                       save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot survival probability as a function of infection rate.
    
    Args:
        lambda_values: Array of λ values
        survival_probs: Array of survival probabilities
        std_errors: Standard errors for error bars (optional)
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        save_path: Path to save figure (optional)
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if std_errors is not None:
        ax.errorbar(lambda_values, survival_probs, yerr=std_errors,
                   fmt='o-', capsize=5, capthick=2, linewidth=2, markersize=6)
    else:
        ax.plot(lambda_values, survival_probs, 'o-', linewidth=2, markersize=6)
    
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)
    
    # Add horizontal line at 0.5 for reference
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def save_visualization_demo(save_dir: str = "examples/figures/"):
    """
    Create demonstration plots showing visualization capabilities.
    
    Args:
        save_dir: Directory to save demonstration figures
    """
    try:
        from pathlib import Path
        from models.zim import create_zim_simulation
        
        # Create save directory
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        # Create visualizer
        visualizer = LatticeVisualizer(color_scheme='zim')
        
        print("Generating visualization examples...")
        
        # Example 1: Different λ values
        lambda_vals = [0.8, 1.5, 3.0]
        processes = []
        
        for lam in lambda_vals:
            zim = create_zim_simulation(30, 30, lambda_param=lam, rng_seed=42)
            # Run for a bit to see some spread
            zim.run_simulation(max_time=20.0, max_steps=1000)
            processes.append(zim)
        
        titles = [f"λ = {lam}" for lam in lambda_vals]
        fig = visualizer.plot_comparison(processes, titles=titles,
                                       save_path=f"{save_dir}/lambda_comparison.png")
        plt.close(fig)
        
        # Example 2: Spread pattern analysis
        zim_spread = create_zim_simulation(40, 40, lambda_param=2.5, rng_seed=123)
        zim_spread.run_simulation(max_time=30.0, max_steps=2000)
        
        fig = visualizer.plot_spread_pattern(zim_spread, 
                                           title="ZIM Spread Pattern (λ=2.5)",
                                           save_path=f"{save_dir}/spread_pattern.png")
        plt.close(fig)
        
        print(f"Saved demonstration figures to {save_dir}")
        
    except ImportError as e:
        print(f"Could not create demo: {e}")
        print("Make sure ZIM model is available")


# Set matplotlib defaults for publication quality
plt.rcParams.update({
    'font.size': 12,
    'axes.linewidth': 1.2,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.major.size': 6,
    'ytick.major.size': 6,
    'figure.dpi': 100,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})
