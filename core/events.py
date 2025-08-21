"""
Event scheduling and time evolution for epidemic processes.

This module implements the Gillespie algorithm for exact stochastic simulation
of continuous-time Markov processes.
"""

import numpy as np
from typing import Dict, List, Callable, Any, Optional, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod


@dataclass
class Event:
    """
    Represents a single event in the simulation.
    
    Attributes:
        event_type: String identifier for the event type
        rate: Current rate of this event occurring
        handler: Function to execute when event fires
        data: Additional data needed by the handler
    """
    event_type: str
    rate: float
    handler: Callable
    data: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.data is None:
            self.data = {}


class EventScheduler(ABC):
    """Abstract base for event scheduling algorithms."""
    
    @abstractmethod
    def schedule_next_event(self, events: List[Event]) -> Tuple[float, Event]:
        """
        Determine the next event to occur and when.
        
        Args:
            events: List of possible events with their current rates
            
        Returns:
            Tuple of (time_increment, chosen_event)
        """
        pass


class GillespieScheduler(EventScheduler):
    """
    Gillespie algorithm for exact stochastic simulation.
    
    This implements the standard Gillespie direct method for simulating
    continuous-time Markov processes.
    """
    
    def __init__(self, rng: Optional[np.random.Generator] = None):
        """
        Initialize the Gillespie scheduler.
        
        Args:
            rng: Random number generator (creates new one if None)
        """
        self.rng = rng if rng is not None else np.random.default_rng()
    
    def schedule_next_event(self, events: List[Event]) -> Tuple[float, Event]:
        """
        Use Gillespie algorithm to select next event.
        
        Args:
            events: List of possible events with their current rates
            
        Returns:
            Tuple of (time_increment, chosen_event)
            
        Raises:
            ValueError: If no events have positive rates
        """
        if not events:
            raise ValueError("No events provided")
        
        # Calculate total rate
        rates = np.array([event.rate for event in events])
        total_rate = np.sum(rates)
        
        if total_rate <= 0:
            raise ValueError("No events have positive rates")
        
        # Sample time to next event (exponential distribution)
        time_increment = self.rng.exponential(1.0 / total_rate)
        
        # Sample which event occurs (weighted by rates)
        cumulative_rates = np.cumsum(rates)
        random_threshold = self.rng.random() * total_rate
        event_index = np.searchsorted(cumulative_rates, random_threshold)
        
        # Handle edge case where random number equals total_rate
        event_index = min(event_index, len(events) - 1)
        
        return time_increment, events[event_index]
    
    def next_event_time(self, total_rate: float) -> float:
        """
        Sample just the time to next event (for simple cases).
        
        Args:
            total_rate: Total rate of all possible events
            
        Returns:
            Time increment to next event
        """
        if total_rate <= 0:
            return float('inf')
        return self.rng.exponential(1.0 / total_rate)
    
    def choose_event(self, rates: np.ndarray) -> int:
        """
        Choose an event index based on rates (for simple cases).
        
        Args:
            rates: Array of event rates
            
        Returns:
            Index of chosen event
        """
        total_rate = np.sum(rates)
        if total_rate <= 0:
            raise ValueError("No positive rates")
        
        cumulative_rates = np.cumsum(rates)
        random_threshold = self.rng.random() * total_rate
        event_index = np.searchsorted(cumulative_rates, random_threshold)
        
        return min(event_index, len(rates) - 1)


class EventDrivenProcess:
    """
    Base class for event-driven simulations.
    
    This provides a framework for processes that can be decomposed
    into discrete events with associated rates.
    """
    
    def __init__(self, scheduler: EventScheduler):
        """
        Initialize event-driven process.
        
        Args:
            scheduler: Event scheduling algorithm to use
        """
        self.scheduler = scheduler
        self.event_handlers = {}
        self.time = 0.0
        self.step_count = 0
    
    def register_event_handler(self, event_type: str, handler: Callable):
        """
        Register a handler function for an event type.
        
        Args:
            event_type: String identifier for the event
            handler: Function to call when event occurs
        """
        self.event_handlers[event_type] = handler
    
    def get_current_events(self) -> List[Event]:
        """
        Get list of all possible events with current rates.
        
        Must be implemented by subclasses.
        
        Returns:
            List of Event objects representing possible transitions
        """
        raise NotImplementedError("Subclasses must implement get_current_events")
    
    def step(self) -> float:
        """
        Execute one event-driven simulation step.
        
        Returns:
            Time increment for this step
        """
        # Get current possible events
        events = self.get_current_events()
        
        if not events:
            return float('inf')  # No more events possible
        
        # Schedule next event
        try:
            dt, chosen_event = self.scheduler.schedule_next_event(events)
        except ValueError:
            return float('inf')  # No positive rates
        
        # Execute the event
        chosen_event.handler(**chosen_event.data)
        
        # Update time and step count
        self.time += dt
        self.step_count += 1
        
        return dt


class SimpleGillespie:
    """
    Simplified Gillespie implementation for high-performance simulations.
    
    This is optimized for cases where events can be handled with
    simple rate arrays rather than full Event objects.
    """
    
    def __init__(self, rng: Optional[np.random.Generator] = None):
        """
        Initialize simple Gillespie scheduler.
        
        Args:
            rng: Random number generator (creates new one if None)
        """
        self.rng = rng if rng is not None else np.random.default_rng()
    
    def step(self, rates: np.ndarray) -> Tuple[float, int]:
        """
        Perform one Gillespie step with simple rate array.
        
        Args:
            rates: Array of event rates
            
        Returns:
            Tuple of (time_increment, event_index)
        """
        total_rate = np.sum(rates)
        
        if total_rate <= 0:
            return float('inf'), -1
        
        # Sample time increment
        dt = self.rng.exponential(1.0 / total_rate)
        
        # Sample event
        cumulative_rates = np.cumsum(rates)
        random_threshold = self.rng.random() * total_rate
        event_index = np.searchsorted(cumulative_rates, random_threshold)
        event_index = min(event_index, len(rates) - 1)
        
        return dt, event_index


class PerformanceGillespie:
    """
    High-performance Gillespie implementation using pre-allocated arrays.
    
    This version minimizes memory allocations for maximum speed
    in tight simulation loops.
    """
    
    def __init__(self, max_events: int, rng: Optional[np.random.Generator] = None):
        """
        Initialize performance-optimized Gillespie scheduler.
        
        Args:
            max_events: Maximum number of events to handle
            rng: Random number generator (creates new one if None)
        """
        self.rng = rng if rng is not None else np.random.default_rng()
        self.max_events = max_events
        
        # Pre-allocate arrays for performance
        self._rates = np.zeros(max_events, dtype=np.float64)
        self._cumulative = np.zeros(max_events, dtype=np.float64)
    
    def step(self, rates: np.ndarray, num_active: int) -> Tuple[float, int]:
        """
        Perform one Gillespie step with minimal allocations.
        
        Args:
            rates: Array of event rates (only first num_active elements used)
            num_active: Number of active events
            
        Returns:
            Tuple of (time_increment, event_index)
        """
        if num_active <= 0:
            return float('inf'), -1
        
        # Copy rates to pre-allocated array
        self._rates[:num_active] = rates[:num_active]
        
        # Calculate total rate
        total_rate = np.sum(self._rates[:num_active])
        
        if total_rate <= 0:
            return float('inf'), -1
        
        # Sample time increment
        dt = self.rng.exponential(1.0 / total_rate)
        
        # Calculate cumulative rates in-place
        np.cumsum(self._rates[:num_active], out=self._cumulative[:num_active])
        
        # Sample event
        random_threshold = self.rng.random() * total_rate
        event_index = np.searchsorted(self._cumulative[:num_active], random_threshold)
        event_index = min(event_index, num_active - 1)
        
        return dt, event_index


# Convenience function for basic Gillespie simulation
def gillespie_step(rates: np.ndarray, 
                  rng: Optional[np.random.Generator] = None) -> Tuple[float, int]:
    """
    Convenience function for a single Gillespie step.
    
    Args:
        rates: Array of event rates
        rng: Random number generator (creates new one if None)
        
    Returns:
        Tuple of (time_increment, event_index)
    """
    if rng is None:
        rng = np.random.default_rng()
    
    scheduler = SimpleGillespie(rng)
    return scheduler.step(rates)
