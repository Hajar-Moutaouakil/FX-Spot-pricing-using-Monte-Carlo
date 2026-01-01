"""
Module for generating fixing dates following FX market conventions.
"""
import numpy as np
from datetime import datetime, timedelta

class FixingSchedule:
    def __init__(self, maturity, num_fixings):
        """
        Generate fixing schedule.
        
        Parameters:
        -----------
        maturity : float
            Time to maturity in years
        num_fixings : int
            Number of fixing observations
        """
        self.maturity = maturity
        self.num_fixings = num_fixings
        self.fixing_times = self._generate_fixing_times()
    
    def _generate_fixing_times(self):
        """
        Generate equally spaced fixing times.
        In practice, these would be business days.
        """
        return np.linspace(self.maturity / self.num_fixings, 
                          self.maturity, 
                          self.num_fixings)
    
    def get_fixing_times(self):
        """Return array of fixing times."""
        return self.fixing_times
    
    def get_time_deltas(self):
        """Return time increments between fixings."""
        times_with_zero = np.concatenate([[0], self.fixing_times])
        return np.diff(times_with_zero)