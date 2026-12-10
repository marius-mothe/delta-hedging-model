# Delta Hedging Model

A Python study of discrete Delta hedging for European options, in two parts.

Part I hedges an option on a single price path, decomposes the hedged P&L into Gamma and Theta, and compares rebalancing rates. Part II builds a complete self-financing hedge (option premium, cash account, dividends and trading costs) and runs it over 10,000 Monte Carlo paths to test four hypotheses about hedging error, volatility mismatch and transaction costs.

## Papers

- [Part I: Quantitative Option Replication and Discrete Delta Hedging Model](Part_I_Delta_Hedging.pdf)
- [Part II: A Monte Carlo Study](Part_II_Delta_Hedging.pdf)

## Key results (Part II)

All results are for a short position in 100 three-month European calls (S0 = 41, K = 40, r = 8%, σ = 30%), simulated over 10,000 paths.

| Question | Result |
|---|---|
| How fast does hedging error fall with more rebalancing? | At close to 1/√N. Moving from daily rebalancing to four times a day halves the standard deviation, from 25.5 to 13.0. |
| What drives the P&L when volatility is mispriced? | A Gamma-weighted realised variance term, which explains 99% of the variation in hedged P&L (R² = 0.991). |
| Should the hedge use implied or realised volatility? | Both give the same average loss (−38.4). Hedging at realised volatility cuts the standard deviation from 17.6 to 7.4, but requires knowing that volatility in advance. |
| How often should the hedge be rebalanced with trading costs? | The best frequency falls in proportion to the cost rate. It is four times a day at 0.05% costs and roughly every two days at 0.50%. |

![Hedging error against number of rebalances](ouput/hedging_error_scaling.png)

![Cost plus risk against number of rebalances](ouput/transaction_cost_objective.png)

## What the code does

1. **Black-Scholes pricing and Greeks.** Closed-form prices and Delta, Gamma, Vega, Theta, Rho and Psi for European calls and puts.
2. **Discrete Delta hedging (Part I).** Rebalances a stock hedge against an option position and tracks option, stock and hedged P&L.
3. **Gamma-Theta attribution (Part I).** Explains the hedged P&L with second-order Gamma and Theta terms and measures what is left.
4. **Self-financing Monte Carlo hedge (Part II).** Simulates price paths at one volatility, hedges them at another, and returns the P&L of every path.
5. **Model validation (Part II).** Checks put-call parity, Greeks against finite differences, the Monte Carlo price against Black-Scholes, and a zero-P&L result for a frictionless hedge.
6. **Experiments (Part II).** Hedging error scaling, volatility mismatch, implied versus realised volatility hedging, and transaction costs with the Leland (1985) adjusted hedge.

## How to run

```bash
pip install numpy pandas scipy matplotlib
cd "python code"
python main.py
```

`main.py` runs every experiment with fixed random seeds, prints all tables and saves every CSV and chart. Each module in `python code/` has a matching notebook in `notebooks/`.

## Repository layout

| Folder or file | Contents |
|---|---|
| `python code/` | All modules. `main.py` runs everything. |
| `notebooks/` | One notebook per module. |
| `ouput/` | Every table (CSV) and chart used in the papers, plus `results_summary.md` with the headline numbers. |
| `Part_I_Delta_Hedging.pdf`, `Part_II_Delta_Hedging.pdf` | The two research papers. |

## Author

Marius Mothe
