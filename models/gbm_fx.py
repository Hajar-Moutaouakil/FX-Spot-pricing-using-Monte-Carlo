"""
FX dynamics under risk-neutral measure using Geometric Brownian Motion.
"""
import numpy as np

class GBMFX:
    def __init__(self, spot, domestic_rate, foreign_rate, volatility, seed=None):
        """
        Initialize GBM FX model.
        
        Parameters:
        -----------
        spot : float
            Current spot FX rate
        domestic_rate : float
            Domestic (USD) risk-free rate
        foreign_rate : float
            Foreign (EUR) risk-free rate
        volatility : float
            FX volatility
        seed : int, optional
            Random seed for reproducibility
        """
        self.S0 = spot
        self.r_d = domestic_rate
        self.r_f = foreign_rate
        self.sigma = volatility
        self.drift = domestic_rate - foreign_rate  # Risk-neutral drift
        
        if seed is not None:
            np.random.seed(seed)
    
    def simulate_paths(self, fixing_times, num_paths, antithetic=False):
        """
        Simulate FX rate paths at fixing times.
        
        Parameters:
        -----------
        fixing_times : array
            Times at which to simulate FX rates
        num_paths : int
            Number of simulation paths
        antithetic : bool
            Whether to use antithetic variates
        
        Returns:
        --------
        paths : ndarray
            Array of shape (num_paths, num_fixings) with simulated FX rates
        """
        num_fixings = len(fixing_times)
        
        if antithetic and num_paths % 2 != 0:
            num_paths += 1
        
        # Calculate time steps
        times_with_zero = np.concatenate([[0], fixing_times])
        dt = np.diff(times_with_zero)
        
        # Generate random numbers
        if antithetic:
            Z = np.random.standard_normal((num_paths // 2, num_fixings))
            Z = np.vstack([Z, -Z])
        else:
            Z = np.random.standard_normal((num_paths, num_fixings))
        
        # Initialize paths
        paths = np.zeros((num_paths, num_fixings))
        S = np.full(num_paths, self.S0)
        
        # Simulate each fixing
        for i in range(num_fixings):
            S = S * np.exp((self.drift - 0.5 * self.sigma**2) * dt[i] + 
                          self.sigma * np.sqrt(dt[i]) * Z[:, i])
            paths[:, i] = S
        
        return paths