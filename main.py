from config import *
from dates.fixing_schedule import FixingSchedule
from models.gbm_fx import GBMFX
from products.asian_option import AsianOption
from simulation.monte_carlo import MonteCarloPricer

"""
Main orchestration script for Asian option pricing.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

def main():
    # Load configuration
    config = Config()
    
    print("=" * 70)
    print("ASIAN OPTION MONTE CARLO PRICER")
    print("=" * 70)
    print(f"\nMarket Parameters:")
    print(f"  Spot FX (EUR/USD):      {config.SPOT_FX:.4f}")
    print(f"  Domestic Rate (USD):    {config.DOMESTIC_RATE:.2%}")
    print(f"  Foreign Rate (EUR):     {config.FOREIGN_RATE:.2%}")
    print(f"  Volatility:             {config.VOLATILITY:.2%}")
    
    print(f"\nContract Parameters:")
    print(f"  Option Type:            {config.OPTION_TYPE.upper()}")
    print(f"  Strike:                 {config.STRIKE:.4f}")
    print(f"  Maturity:               {config.MATURITY:.2f} years")
    print(f"  Number of Fixings:      {config.NUM_FIXINGS}")
    
    print(f"\nSimulation Parameters:")
    print(f"  Number of Paths:        {config.NUM_PATHS:,}")
    print(f"  Antithetic Variates:    {config.ANTITHETIC}")
    print(f"  Random Seed:            {config.RANDOM_SEED}")
    
    # Generate fixing schedule
    print("\n" + "-" * 70)
    print("Generating fixing schedule...")
    schedule = FixingSchedule(config.MATURITY, config.NUM_FIXINGS)
    fixing_times = schedule.get_fixing_times()
    print(f"First fixing: {fixing_times[0]:.4f} years")
    print(f"Last fixing:  {fixing_times[-1]:.4f} years")
    
    # Initialize FX model
    print("\n" + "-" * 70)
    print("Initializing GBM FX model...")
    fx_model = GBMFX(
        spot=config.SPOT_FX,
        domestic_rate=config.DOMESTIC_RATE,
        foreign_rate=config.FOREIGN_RATE,
        volatility=config.VOLATILITY,
        seed=config.RANDOM_SEED
    )
    print(f"Risk-neutral drift: {fx_model.drift:.4f}")
    
    # Simulate paths
    print("\n" + "-" * 70)
    print("Simulating FX paths...")
    paths = fx_model.simulate_paths(
        fixing_times=fixing_times,
        num_paths=config.NUM_PATHS,
        antithetic=config.ANTITHETIC
    )
    print(f"Paths shape: {paths.shape}")
    print(f"Mean final FX rate: {np.mean(paths[:, -1]):.4f}")
    print(f"Std final FX rate:  {np.std(paths[:, -1]):.4f}")
    
    # Calculate payoffs
    print("\n" + "-" * 70)
    print("Calculating Asian option payoffs...")
    option = AsianOption(strike=config.STRIKE, option_type=config.OPTION_TYPE)
    payoffs = option.calculate_payoff(paths)
    print(f"Mean payoff:        {np.mean(payoffs):.6f}")
    print(f"Std payoff:         {np.std(payoffs):.6f}")
    print(f"Payoffs in-the-money: {np.sum(payoffs > 0):,} ({100*np.sum(payoffs > 0)/len(payoffs):.2f}%)")
    
    # Price option
    print("\n" + "-" * 70)
    print("Pricing option...")
    pricer = MonteCarloPricer(
        discount_rate=config.DOMESTIC_RATE,
        maturity=config.MATURITY
    )
    price, std_error = pricer.price(payoffs)
    
    print(f"\nOPTION PRICE: {price:.6f}")
    print(f"Standard Error: {std_error:.6f}")
    print(f"95% Confidence Interval: [{price - 1.96*std_error:.6f}, {price + 1.96*std_error:.6f}]")
    
    # Convergence analysis
    print("\n" + "-" * 70)
    print("Performing convergence analysis...")
    sample_sizes, prices_conv, std_errors_conv = pricer.convergence_analysis(
        payoffs, 
        num_steps=config.NUM_CONVERGENCE_STEPS
    )
    
    # Create visualizations
    print("\n" + "-" * 70)
    print("Generating visualizations...")
    
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)
    
    # 1. Sample FX paths
    ax1 = fig.add_subplot(gs[0, :2])
    num_sample_paths = min(100, config.NUM_PATHS)
    for i in range(num_sample_paths):
        ax1.plot(fixing_times, paths[i, :], alpha=0.3, linewidth=0.5, color='steelblue')
    ax1.plot(fixing_times, np.mean(paths, axis=0), 'r-', linewidth=2, label='Mean path')
    ax1.axhline(y=config.STRIKE, color='green', linestyle='--', linewidth=2, label=f'Strike: {config.STRIKE}')
    ax1.axhline(y=config.SPOT_FX, color='orange', linestyle='--', linewidth=1.5, label=f'Spot: {config.SPOT_FX}')
    ax1.set_xlabel('Time (years)', fontsize=10)
    ax1.set_ylabel('FX Rate (EUR/USD)', fontsize=10)
    ax1.set_title(f'Simulated FX Paths (showing {num_sample_paths} of {config.NUM_PATHS:,})', fontsize=12, fontweight='bold')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    
    # 2. Payoff distribution
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.hist(payoffs, bins=50, density=True, alpha=0.7, color='skyblue', edgecolor='black')
    ax2.axvline(x=np.mean(payoffs), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(payoffs):.4f}')
    ax2.set_xlabel('Payoff', fontsize=10)
    ax2.set_ylabel('Density', fontsize=10)
    ax2.set_title('Payoff Distribution', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Convergence plot
    ax3 = fig.add_subplot(gs[1, :2])
    ax3.semilogx(sample_sizes, prices_conv, 'b-', linewidth=2, marker='o', markersize=4)
    ax3.fill_between(sample_sizes, 
                      prices_conv - 1.96*std_errors_conv, 
                      prices_conv + 1.96*std_errors_conv,
                      alpha=0.3, color='blue', label='95% CI')
    ax3.axhline(y=price, color='red', linestyle='--', linewidth=2, label=f'Final Price: {price:.6f}')
    ax3.set_xlabel('Number of Paths', fontsize=10)
    ax3.set_ylabel('Estimated Price', fontsize=10)
    ax3.set_title('Monte Carlo Convergence', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Standard error convergence
    ax4 = fig.add_subplot(gs[1, 2])
    theoretical_se = std_errors_conv[0] * np.sqrt(sample_sizes[0] / sample_sizes)
    ax4.loglog(sample_sizes, std_errors_conv, 'b-', linewidth=2, marker='o', markersize=4, label='Actual SE')
    ax4.loglog(sample_sizes, theoretical_se, 'r--', linewidth=2, label='Theoretical (1/√N)')
    ax4.set_xlabel('Number of Paths', fontsize=10)
    ax4.set_ylabel('Standard Error', fontsize=10)
    ax4.set_title('Standard Error Convergence', fontsize=12, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3, which='both')
    
    # 5. Average FX rate distribution
    ax5 = fig.add_subplot(gs[2, 0])
    avg_fx_rates = np.mean(paths, axis=1)
    ax5.hist(avg_fx_rates, bins=50, density=True, alpha=0.7, color='lightcoral', edgecolor='black')
    ax5.axvline(x=config.STRIKE, color='green', linestyle='--', linewidth=2, label=f'Strike: {config.STRIKE}')
    ax5.axvline(x=np.mean(avg_fx_rates), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(avg_fx_rates):.4f}')
    ax5.set_xlabel('Average FX Rate', fontsize=10)
    ax5.set_ylabel('Density', fontsize=10)
    ax5.set_title('Distribution of Averaged Rates', fontsize=12, fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. Terminal FX distribution
    ax6 = fig.add_subplot(gs[2, 1])
    terminal_fx = paths[:, -1]
    ax6.hist(terminal_fx, bins=50, density=True, alpha=0.7, color='lightgreen', edgecolor='black')
    ax6.axvline(x=np.mean(terminal_fx), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(terminal_fx):.4f}')
    forward_fx = config.SPOT_FX * np.exp((config.DOMESTIC_RATE - config.FOREIGN_RATE) * config.MATURITY)
    ax6.axvline(x=forward_fx, color='blue', linestyle='--', linewidth=2, label=f'Forward: {forward_fx:.4f}')
    ax6.set_xlabel('Terminal FX Rate', fontsize=10)
    ax6.set_ylabel('Density', fontsize=10)
    ax6.set_title('Terminal FX Distribution', fontsize=12, fontweight='bold')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    # 7. Statistics table
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.axis('off')
    
    stats_data = [
        ['Metric', 'Value'],
        ['', ''],
        ['Option Price', f'{price:.6f}'],
        ['Standard Error', f'{std_error:.6f}'],
        ['95% CI Lower', f'{price - 1.96*std_error:.6f}'],
        ['95% CI Upper', f'{price + 1.96*std_error:.6f}'],
        ['', ''],
        ['ITM Probability', f'{100*np.sum(payoffs > 0)/len(payoffs):.2f}%'],
        ['Mean Payoff', f'{np.mean(payoffs):.6f}'],
        ['Payoff Std Dev', f'{np.std(payoffs):.6f}'],
        ['', ''],
        ['Avg FX (mean)', f'{np.mean(avg_fx_rates):.4f}'],
        ['Terminal FX (mean)', f'{np.mean(terminal_fx):.4f}'],
        ['Forward FX', f'{forward_fx:.4f}'],
    ]
    
    table = ax7.table(cellText=stats_data, cellLoc='left', loc='center',
                      colWidths=[0.6, 0.4])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # Style header row
    for i in range(2):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style data rows
    for i in range(1, len(stats_data)):
        for j in range(2):
            if stats_data[i][0] == '':
                table[(i, j)].set_facecolor('#f0f0f0')
            else:
                table[(i, j)].set_facecolor('#ffffff' if i % 2 == 0 else '#f9f9f9')
    
    ax7.set_title('Summary Statistics', fontsize=12, fontweight='bold', pad=20)
    
    plt.suptitle('Asian Option Monte Carlo Pricing Analysis', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    plt.savefig('asian_option_analysis.png', dpi=300, bbox_inches='tight')
    print("Visualization saved as 'asian_option_analysis.png'")
    
    print("\n" + "=" * 70)
    print("Pricing complete!")
    print("=" * 70)
    
    return price, std_error, paths, payoffs

if __name__ == "__main__":
    main()
    plt.show()
