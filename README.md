# delta-hedging-simulator

A Python project that simulates discrete Delta hedging of a European option position, decomposes the hedging error into Gamma and Theta contributions, and compares hedge performance across different rebalancing frequencies.

## Overview

This project implements:

1. **Black-Scholes pricing and Greeks**: closed-form price, Delta, Gamma, Vega, Theta, Rho, and Psi for European calls and puts.
2. **Discrete Delta hedging**: simulates rebalancing a stock hedge against a short/long option position over a sequence of stock prices, tracking option P&L, stock P&L, and net hedged P&L.
3. **Gamma-Theta attribution**: approximates the Delta-hedged P&L using second-order (Gamma) and time-decay (Theta) terms, and measures the residual attribution error.
4. **Rebalancing rate comparison**: simulates a stock price series via geometric Brownian motion and compares hedge performance (mean absolute P&L, risk reduction vs. naked position) across several rebalancing frequencies.

## Repository Structure

```
.
├── functions.py                    # Black-Scholes pricing and Greeks
├── delta_hedging.py                 # Discrete Delta hedge simulation
├── hedge_rebalancing.py             # GBM path simulation + rebalancing rate comparison
├── hedging_attribution_error.py     # Gamma-Theta P&L attribution
├── main.py                          # Runs the full pipeline end-to-end
│
├── functions.ipynb                  # Notebook version of functions.py
├── delta_hedging.ipynb              # Notebook version of delta_hedging.py
├── hedge_rebalancing.ipynb          # Notebook version of hedge_rebalancing.py
├── hedging_attribution_error.ipynb  # Notebook version of hedging_attribution_error.py
├── main.ipynb                       # Notebook that runs the full pipeline
│
├── delta_hedge_results.xls          # Day-by-day Delta hedge output
├── attribution_results.xls          # Gamma/Theta attribution results
├── rebalancing_rate_summary.xls     # Summary stats across rebalancing rates
│
├── delta_vs_underlying.png          # Delta vs. underlying stock price
├── hedge_error_over_time.png        # Delta-hedged P&L across trading days
├── pnl_distribution.png             # Naked vs. hedged P&L distributions
└── rebalancing_rate_vs_error.png    # Mean absolute hedged P&L vs. rebalancing rate
```

Each module has two forms:
- **Scripts (`.py`)** — plain Python modules, functionally identical to the notebooks below but meant for import/CLI use rather than interactive exploration.
- **Notebooks (`.ipynb`)** — same logic as the scripts, presented in Jupyter notebook form for step-by-step exploration.
