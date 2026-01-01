"""
Configuration module for Asian option pricing.
Defines all market and contract parameters.
"""

from market_data.fx_data import FXMarketData

class Config:
    # Market parameters (live)
    SPOT_FX = FXMarketData.get_eur_usd_spot()

    # Rates (still assumptions or approximations)
    DOMESTIC_RATE = 0.045
    FOREIGN_RATE = 0.035

    # Volatility (model assumption)
    VOLATILITY = 0.12

    # Contract parameters
    STRIKE = 1.08
    MATURITY = 1.0
    NUM_FIXINGS = 12
    OPTION_TYPE = "call"

    # Simulation
    NUM_PATHS = 100_000
    RANDOM_SEED = 42
    ANTITHETIC = True
    
    # Analysis parameters
    NUM_CONVERGENCE_STEPS = 20  # Steps for convergence analysis