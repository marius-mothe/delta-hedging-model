import numpy as np
import pandas as pd
import functions as fn


def simulate_stock_path(
    S0,
    mu,
    sigma,
    trading_days,
    trading_days_per_year,
    seed,
):
    """Generate one geometric-Brownian-motion stock-price path."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / trading_days_per_year
    shocks = rng.standard_normal(trading_days)
    prices = [float(S0)]

    for shock in shocks:
        next_price = prices[-1] * np.exp(
            (mu - 0.5 * sigma**2) * dt
            + sigma * np.sqrt(dt) * shock
        )
        prices.append(next_price)

    return np.array(prices)


def option_price_and_delta(
    S,
    K,
    r,
    T,
    sigma,
    q,
    option_type,
):
    """Return option value and Delta before or at maturity."""
    option_type = option_type.lower()

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")

    if T <= 0:
        if option_type == "call":
            price = max(S - K, 0.0)
            delta = 1.0 if S > K else 0.0
        else:
            price = max(K - S, 0.0)
            delta = -1.0 if S < K else 0.0
        return float(price), float(delta)

    if option_type == "call":
        price = fn.bs_call(S, K, r, T, sigma, q)
        delta = fn.call_delta(S, K, r, T, sigma, q)
    else:
        price = fn.bs_put(S, K, r, T, sigma, q)
        delta = fn.put_delta(S, K, r, T, sigma, q)

    return float(price), float(delta)


def run_rebalancing_hedge(
    stock_prices,
    K,
    r,
    sigma,
    q,
    T0,
    number_of_options,
    option_type,
    rebalancing_rate,
    trading_days_per_year,
):
    """Run one discrete Delta hedge at a chosen rebalancing rate."""
    if rebalancing_rate < 1:
        raise ValueError("rebalancing_rate must be at least 1.")

    stock_prices = np.asarray(stock_prices, dtype=float)

    if stock_prices.ndim != 1 or len(stock_prices) < 2:
        raise ValueError(
            "stock_prices must be one-dimensional with at least two values."
        )

    rows = []
    shares_held = None

    for i, S in enumerate(stock_prices):
        T = max(T0 - i / trading_days_per_year, 0.0)
        option_price, delta = option_price_and_delta(
            S,
            K,
            r,
            T,
            sigma,
            q,
            option_type,
        )

        final_observation = i == len(stock_prices) - 1
        rebalance = (i == 0) or (
            i % rebalancing_rate == 0 and not final_observation
        )

        if rebalance:
            shares_held = -number_of_options * delta

        rows.append(
            {
                "Day": i,
                "Stock Price": S,
                "Time to Maturity": T,
                "Option Price": option_price,
                "Delta": delta,
                "Rebalance": rebalance,
                "Shares Held": shares_held,
            }
        )

    hedge = pd.DataFrame(rows)
    hedge["Option Position Value"] = (
        hedge["Option Price"] * number_of_options
    )
    hedge["Shares Traded"] = hedge["Shares Held"].diff()
    hedge.loc[0, "Shares Traded"] = hedge.loc[0, "Shares Held"]
    hedge["Stock Change"] = hedge["Stock Price"].diff()
    hedge["Option P&L"] = hedge["Option Position Value"].diff()
    hedge["Stock P&L"] = (
        hedge["Shares Held"].shift(1)
        * hedge["Stock Change"]
    )
    hedge["Delta-Hedged P&L"] = (
        hedge["Option P&L"]
        + hedge["Stock P&L"]
    )
    hedge["Absolute Naked P&L"] = hedge["Option P&L"].abs()
    hedge["Absolute Hedged P&L"] = hedge["Delta-Hedged P&L"].abs()
    hedge["Rebalancing Rate"] = rebalancing_rate

    return hedge


def summarise_hedge(hedge):
    """Summarise one rebalancing-rate experiment."""
    pnl = hedge["Delta-Hedged P&L"].dropna()
    naked_pnl = hedge["Option P&L"].dropna()
    mean_abs_hedged = pnl.abs().mean()
    mean_abs_naked = naked_pnl.abs().mean()

    if mean_abs_naked == 0:
        risk_reduction = np.nan
    else:
        risk_reduction = 1 - mean_abs_hedged / mean_abs_naked

    summary = {
        "Rebalancing Rate (Days)": int(hedge["Rebalancing Rate"].iloc[0]),
        "Number of Rebalances": int(hedge["Rebalance"].sum()),
        "Mean Hedged P&L": pnl.mean(),
        "Mean Absolute Hedged P&L": mean_abs_hedged,
        "Std Dev Hedged P&L": pnl.std(ddof=1),
        "Max Absolute Hedged P&L": pnl.abs().max(),
        "Total Hedged P&L": pnl.sum(),
        "Mean Absolute Naked P&L": mean_abs_naked,
        "Risk Reduction vs Naked": risk_reduction,
    }

    return summary


def compare_rebalancing_rates(
    stock_prices,
    rebalancing_rates,
    K,
    r,
    sigma,
    q,
    T0,
    number_of_options,
    option_type,
    trading_days_per_year,
):
    """Compare several rebalancing rates on the same stock-price path."""
    summaries = []
    hedge_results = {}

    for rebalancing_rate in rebalancing_rates:
        hedge = run_rebalancing_hedge(
            stock_prices,
            K,
            r,
            sigma,
            q,
            T0,
            number_of_options,
            option_type,
            rebalancing_rate,
            trading_days_per_year,
        )
        hedge_results[rebalancing_rate] = hedge
        summaries.append(summarise_hedge(hedge))

    summary = pd.DataFrame(summaries)
    summary = summary.sort_values("Rebalancing Rate (Days)")
    summary = summary.reset_index(drop=True)

    return summary, hedge_results
