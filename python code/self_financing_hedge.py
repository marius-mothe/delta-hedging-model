import numpy as np
import pandas as pd
from scipy.stats import norm
import functions as fn


def validate_simulation_inputs(
    number_of_paths,
    steps,
    rebalancing_rate,
):
    """Validate the path, step and rebalancing inputs of a simulation."""
    if number_of_paths < 2:
        raise ValueError("number_of_paths must be at least 2.")
    if steps < 1:
        raise ValueError("steps must be at least 1.")
    if rebalancing_rate < 1:
        raise ValueError("rebalancing_rate must be at least 1.")
    if steps % rebalancing_rate != 0:
        raise ValueError("steps must be a multiple of rebalancing_rate.")


def simulate_gbm_paths(
    S0,
    mu,
    sigma,
    T0,
    steps,
    number_of_paths,
    seed,
):
    """Simulate geometric-Brownian-motion paths of shape (paths, steps + 1)."""
    rng = np.random.default_rng(seed)
    dt = T0 / steps
    shocks = rng.standard_normal((number_of_paths, steps))
    log_increments = (
        (mu - 0.5 * sigma**2) * dt
        + sigma * np.sqrt(dt) * shocks
    )
    cumulative_log_increments = np.cumsum(log_increments, axis=1)
    starting_column = np.zeros((number_of_paths, 1))
    log_paths = np.hstack((starting_column, cumulative_log_increments))
    stock_paths = S0 * np.exp(log_paths)
    return stock_paths


def time_to_maturity_grid(T0, steps):
    """Return the time to maturity at each of the steps + 1 dates."""
    dt = T0 / steps
    time_to_maturity = T0 - np.arange(steps + 1) * dt
    time_to_maturity[-1] = 0.0
    return time_to_maturity


def option_values_and_deltas(
    stock_paths,
    K,
    r,
    time_to_maturity,
    sigma,
    q,
    option_type,
):
    """Return option values and Deltas on every path and date."""
    option_type = option_type.lower()

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")

    live_prices = stock_paths[:, :-1]
    live_maturities = time_to_maturity[:-1]
    terminal_prices = stock_paths[:, -1]

    if option_type == "call":
        live_values = fn.bs_call(live_prices, K, r, live_maturities, sigma, q)
        live_deltas = fn.call_delta(live_prices, K, r, live_maturities, sigma, q)
        terminal_values = np.maximum(terminal_prices - K, 0.0)
        terminal_deltas = np.where(terminal_prices > K, 1.0, 0.0)
    else:
        live_values = fn.bs_put(live_prices, K, r, live_maturities, sigma, q)
        live_deltas = fn.put_delta(live_prices, K, r, live_maturities, sigma, q)
        terminal_values = np.maximum(K - terminal_prices, 0.0)
        terminal_deltas = np.where(terminal_prices < K, -1.0, 0.0)

    option_values = np.column_stack((live_values, terminal_values))
    deltas = np.column_stack((live_deltas, terminal_deltas))
    return option_values, deltas


def realised_volatility(stock_paths, T0):
    """Calculate the annualised realised volatility of each path."""
    steps = stock_paths.shape[1] - 1
    dt = T0 / steps
    log_returns = np.diff(np.log(stock_paths), axis=1)
    return log_returns.std(axis=1, ddof=1) / np.sqrt(dt)


def run_self_financing_hedge(
    stock_paths,
    K,
    r,
    T0,
    hedge_sigma,
    q,
    number_of_options,
    option_type,
    rebalancing_rate,
    transaction_cost_rate,
):
    """Run a self-financing Delta hedge on every simulated path."""
    # Conventions: premium received or paid at t0 with cash set so the
    # portfolio starts at zero; cash accrues at exp(r * dt); shares held earn
    # shares * S_t * (exp(q * dt) - 1) in dividends; trades happen every
    # rebalancing_rate steps and never at maturity; costs are
    # transaction_cost_rate * |shares traded| * S; at maturity the option
    # settles at its payoff and the shares are valued at S_T without a cost.
    stock_paths = np.asarray(stock_paths, dtype=float)

    if stock_paths.ndim != 2 or stock_paths.shape[1] < 2:
        raise ValueError(
            "stock_paths must have shape (number_of_paths, steps + 1)."
        )
    if transaction_cost_rate < 0:
        raise ValueError("transaction_cost_rate must not be negative.")

    number_of_paths = stock_paths.shape[0]
    steps = stock_paths.shape[1] - 1
    validate_simulation_inputs(number_of_paths, steps, rebalancing_rate)

    dt = T0 / steps
    time_to_maturity = time_to_maturity_grid(T0, steps)
    option_values, deltas = option_values_and_deltas(
        stock_paths,
        K,
        r,
        time_to_maturity,
        hedge_sigma,
        q,
        option_type,
    )

    step_index = np.arange(steps + 1)
    last_rebalance_step = steps - rebalancing_rate
    rebalance_step_index = np.minimum(
        (step_index // rebalancing_rate) * rebalancing_rate,
        last_rebalance_step,
    )
    target_shares = -number_of_options * deltas
    shares_held = target_shares[:, rebalance_step_index]
    shares_traded = np.diff(shares_held, axis=1, prepend=0.0)
    trading_costs = (
        transaction_cost_rate
        * np.abs(shares_traded)
        * stock_paths
    )

    cash_growth = np.exp(r * dt)
    dividend_factor = np.exp(q * dt) - 1.0
    cash = (
        -number_of_options * option_values[:, 0]
        - shares_traded[:, 0] * stock_paths[:, 0]
        - trading_costs[:, 0]
    )

    for i in range(1, steps + 1):
        dividends = shares_held[:, i - 1] * stock_paths[:, i] * dividend_factor
        cash = (
            cash * cash_growth
            + dividends
            - shares_traded[:, i] * stock_paths[:, i]
            - trading_costs[:, i]
        )

    terminal_pnl = (
        number_of_options * option_values[:, -1]
        + shares_held[:, -1] * stock_paths[:, -1]
        + cash
    )
    discount_factor = np.exp(-r * T0)
    cost_discount_factors = np.exp(-r * (T0 - time_to_maturity))
    pv_trading_costs = (trading_costs * cost_discount_factors).sum(axis=1)

    results = pd.DataFrame(
        {
            "Path": np.arange(number_of_paths),
            "Terminal Stock Price": stock_paths[:, -1],
            "Realised Volatility": realised_volatility(stock_paths, T0),
            "Terminal Hedged P&L": terminal_pnl,
            "PV Hedged P&L": discount_factor * terminal_pnl,
            "Transaction Costs": trading_costs.sum(axis=1),
            "PV Transaction Costs": pv_trading_costs,
        }
    )
    results["Number of Rebalances"] = steps // rebalancing_rate

    return results


def simulate_self_financing_hedge(
    S0,
    K,
    r,
    T0,
    hedge_sigma,
    path_sigma,
    q,
    mu,
    number_of_options,
    option_type,
    number_of_paths,
    steps,
    rebalancing_rate,
    transaction_cost_rate,
    seed,
):
    """Simulate GBM paths at path_sigma and hedge them at hedge_sigma."""
    validate_simulation_inputs(number_of_paths, steps, rebalancing_rate)
    stock_paths = simulate_gbm_paths(
        S0,
        mu,
        path_sigma,
        T0,
        steps,
        number_of_paths,
        seed,
    )
    results = run_self_financing_hedge(
        stock_paths,
        K,
        r,
        T0,
        hedge_sigma,
        q,
        number_of_options,
        option_type,
        rebalancing_rate,
        transaction_cost_rate,
    )
    return results


def summarise_pnl(pnl):
    """Summarise a P&L sample with its mean, std, 95% CI and quantiles."""
    pnl = np.asarray(pnl, dtype=float)
    number_of_paths = len(pnl)
    mean_pnl = pnl.mean()
    std_pnl = pnl.std(ddof=1)
    z_value = norm.ppf(0.975)
    standard_error = std_pnl / np.sqrt(number_of_paths)

    summary = {
        "Number of Paths": number_of_paths,
        "Mean P&L": mean_pnl,
        "Mean P&L CI Lower": mean_pnl - z_value * standard_error,
        "Mean P&L CI Upper": mean_pnl + z_value * standard_error,
        "Std P&L": std_pnl,
        "Mean Absolute P&L": np.abs(pnl).mean(),
        "5% Quantile P&L": np.quantile(pnl, 0.05),
        "95% Quantile P&L": np.quantile(pnl, 0.95),
    }

    return summary
