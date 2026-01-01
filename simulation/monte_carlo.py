"""
Monte Carlo estimator and pricing engine.
"""
import numpy as np

class MonteCarloPricer:
    def __init__(self, discount_rate, maturity):
        """
        Initialize Monte Carlo pricer.
        
        Parameters:
        -----------
        discount_rate : float
            Domestic risk-free rate for discounting
        maturity : float
            Time to maturity
        """
        self.discount_rate = discount_rate
        self.maturity = maturity
        self.discount_factor = np.exp(-discount_rate * maturity)
    
    def price(self, payoffs):
        """
        Calculate option price from payoffs.
        
        Parameters:
        -----------
        payoffs : ndarray
            Undiscounted payoffs for each path
        
        Returns:
        --------
        price : float
            Discounted option price
        std_error : float
            Standard error of the estimate
        """
        discounted_payoffs = payoffs * self.discount_factor
        price = np.mean(discounted_payoffs)
        std_error = np.std(discounted_payoffs) / np.sqrt(len(payoffs))
        
        return price, std_error
    
    def convergence_analysis(self, payoffs, num_steps=20):
        """
        Analyze convergence of Monte Carlo estimate.
        
        Parameters:
        -----------
        payoffs : ndarray
            All simulated payoffs
        num_steps : int
            Number of sample sizes to test
        
        Returns:
        --------
        sample_sizes : ndarray
            Sample sizes tested
        prices : ndarray
            Estimated prices at each sample size
        std_errors : ndarray
            Standard errors at each sample size
        """
        total_paths = len(payoffs)
        sample_sizes = np.logspace(2, np.log10(total_paths), num_steps, dtype=int)
        sample_sizes = np.unique(sample_sizes)
        
        prices = np.zeros(len(sample_sizes))
        std_errors = np.zeros(len(sample_sizes))
        
        for i, n in enumerate(sample_sizes):
            subset = payoffs[:n]
            prices[i], std_errors[i] = self.price(subset)
        
        return sample_sizes, prices, std_errors