# delta-hedging-simulator

A Python project that simulates discrete Delta hedging of a European option position, decomposes the hedging error into Gamma and Theta contributions, and compares hedge performance across different rebalancing frequencies.

## Overview

This project implements:

1. **Black-Scholes pricing and Greeks**: closed-form price, Delta, Gamma, Vega, Theta, Rho, and Psi for European calls and puts.
2. **Discrete Delta hedging**: simulates rebalancing a stock hedge against a short/long option position over a sequence of stock prices, tracking option P&L, stock P&L, and net hedged P&L.
3. **Gamma-Theta attribution**: approximates the Delta-hedged P&L using second-order (Gamma) and time-decay (Theta) terms, and measures the residual attribution error.
4. **Rebalancing rate comparison**: simulates a stock price series via geometric Brownian motion and compares hedge performance (mean absolute P&L, risk reduction vs. naked position) across several rebalancing frequencies.

