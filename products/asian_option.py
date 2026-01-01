"""
Asian option payoff calculation.
"""
import numpy as np

class AsianOption:
    def __init__(self, strike, option_type="call"):
        """
        Initialize Asian option.
        
        Parameters:
        -----------
        strike : float
            Strike price
        option_type : str
            "call" or "put"
        """
        self.strike = strike
        self.option_type = option_type.lower()
        
        if self.option_type not in ["call", "put"]:
            raise ValueError("option_type must be 'call' or 'put'")
    
    def calculate_payoff(self, paths):
        """
        Calculate Asian option payoff for each path.
        
        Parameters:
        -----------
        paths : ndarray
            Array of shape (num_paths, num_fixings) with FX rates
        
        Returns:
        --------
        payoffs : ndarray
            Payoff for each path
        """
        # Calculate arithmetic average of fixings for each path
        avg_rate = np.mean(paths, axis=1)
        
        # Calculate payoff
        if self.option_type == "call":
            payoffs = np.maximum(avg_rate - self.strike, 0)
        else:  # put
            payoffs = np.maximum(self.strike - avg_rate, 0)
        
        return payoffs