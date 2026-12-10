import numpy as np
import pandas as pd
import functions as fn
import self_financing_hedge as sfh
import volatility_mismatch as vm


def leland_volatility(
    sigma,
    transaction_cost_rate,
    rebalancing_interval,
    number_of_options,
):
    """Return the Leland (1985) adjusted volatility for a hedged position.

    Convention: transaction_cost_rate k is the one-way proportional cost, so a
    share bought and later sold costs 2k (Leland's round-trip cost). The Leland
    number is A = sqrt(2 / pi) * 2k / (sigma * sqrt(rebalancing_interval)) and
    the adjusted variance is sigma^2 * (1 + A) for a short option position
    (number_of_options < 0) and sigma^2 * (1 - A) for a long option position.
    Equivalently sigma_L^2 = sigma^2 +/- k * sigma * sqrt(8 / (pi * dt)).
    Checked against secondary statements of Leland (1985), not the original.
    """
    if transaction_cost_rate < 0:
        raise ValueError("transaction_cost_rate must not be negative.")
    if rebalancing_interval <= 0:
        raise ValueError("rebalancing_interval must be greater than zero.")
    if number_of_options == 0:
        raise ValueError("number_of_options must not be zero.")

    leland_number = (
        np.sqrt(2 / np.pi)
        * 2
        * transaction_cost_rate
        / (sigma * np.sqrt(rebalancing_interval))
    )

    if number_of_options < 0:
        adjusted_variance = sigma**2 * (1 + leland_number)
    else:
        adjusted_variance = sigma**2 * (1 - leland_number)

    if adjusted_variance <= 0:
        raise ValueError(
            "The Leland number is at least 1, so the adjusted variance "
            "of a long position is not positive."
        )

    return np.sqrt(adjusted_variance)


def summarise_cost_run(
    results,
    transaction_cost_rate,
    hedge_name,
    hedge_sigma,
    premium_adjustment,
    risk_aversion,
):
    """Summarise costs, P&L risk and the cost-plus-risk objective of one run."""
    pnl_at_market_price = results["PV Hedged P&L"] + premium_adjustment
    mean_cost = results["PV Transaction Costs"].mean()
    std_pnl = pnl_at_market_price.std(ddof=1)

    cost_summary = {
        "Transaction Cost Rate": transaction_cost_rate,
        "Number of Rebalances": int(results["Number of Rebalances"].iloc[0]),
        "Hedge": hedge_name,
        "Hedge Volatility": hedge_sigma,
        "Mean PV Transaction Costs": mean_cost,
        "Mean PV P&L": pnl_at_market_price.mean(),
        "Std PV P&L": std_pnl,
        "Objective": mean_cost + risk_aversion * std_pnl,
        "Mean PV P&L at Hedge Price": results["PV Hedged P&L"].mean(),
    }

    return cost_summary


def run_transaction_cost_experiment(
    S0,
    K,
    r,
    T0,
    sigma,
    q,
    mu,
    number_of_options,
    option_type,
    number_of_paths,
    steps,
    numbers_of_rebalances,
    transaction_cost_rates,
    risk_aversion,
    seed,
):
    """Compare Black-Scholes and Leland hedges across costs and rebalances."""
    for number_of_rebalances in numbers_of_rebalances:
        if steps % number_of_rebalances != 0:
            raise ValueError(
                "Every number of rebalances must divide steps exactly."
            )

    stock_paths = sfh.simulate_gbm_paths(
        S0,
        mu,
        sigma,
        T0,
        steps,
        number_of_paths,
        seed,
    )
    market_value = vm.black_scholes_value(S0, K, r, T0, sigma, q, option_type)
    rows = []

    for transaction_cost_rate in transaction_cost_rates:
        for number_of_rebalances in numbers_of_rebalances:
            rebalancing_rate = steps // number_of_rebalances
            rebalancing_interval = T0 / number_of_rebalances
            hedge_sigmas = {
                "Black-Scholes": sigma,
                "Leland": leland_volatility(
                    sigma,
                    transaction_cost_rate,
                    rebalancing_interval,
                    number_of_options,
                ),
            }

            for hedge_name, hedge_sigma in hedge_sigmas.items():
                results = sfh.run_self_financing_hedge(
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
                hedge_value = vm.black_scholes_value(
                    S0,
                    K,
                    r,
                    T0,
                    hedge_sigma,
                    q,
                    option_type,
                )
                # The engine charges the premium at the hedge vol; the option
                # is sold at the market (sigma) price in every comparison.
                premium_adjustment = (
                    number_of_options * (hedge_value - market_value)
                )
                rows.append(
                    summarise_cost_run(
                        results,
                        transaction_cost_rate,
                        hedge_name,
                        hedge_sigma,
                        premium_adjustment,
                        risk_aversion,
                    )
                )

    cost_summary = pd.DataFrame(rows)
    return cost_summary.round(4)


def find_optimal_rebalancing(cost_summary):
    """Return the objective-minimising rebalances for each cost and hedge."""
    optimal_index = cost_summary.groupby(
        ["Transaction Cost Rate", "Hedge"]
    )["Objective"].idxmin()
    optimal_rebalancing = cost_summary.loc[optimal_index].copy()
    smallest_rebalances = cost_summary["Number of Rebalances"].min()
    largest_rebalances = cost_summary["Number of Rebalances"].max()
    optimal_rebalancing["Interior Optimum"] = (
        (optimal_rebalancing["Number of Rebalances"] > smallest_rebalances)
        & (optimal_rebalancing["Number of Rebalances"] < largest_rebalances)
    )
    return optimal_rebalancing.reset_index(drop=True)


def summarise_leland_residual(
    cost_summary,
    S0,
    K,
    r,
    T0,
    sigma,
    q,
    number_of_options,
    option_type,
):
    """Compare the Leland hedge P&L at its own price with the initial trade cost."""
    option_type = option_type.lower()

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")

    if option_type == "call":
        initial_delta = fn.call_delta(S0, K, r, T0, sigma, q)
    else:
        initial_delta = fn.put_delta(S0, K, r, T0, sigma, q)

    leland_rows = cost_summary[cost_summary["Hedge"] == "Leland"]
    rows = []

    for transaction_cost_rate, group in leland_rows.groupby(
        "Transaction Cost Rate"
    ):
        most_frequent = group.loc[group["Number of Rebalances"].idxmax()]
        initial_trade_cost = (
            transaction_cost_rate
            * abs(number_of_options * initial_delta)
            * S0
        )
        rows.append(
            {
                "Transaction Cost Rate": transaction_cost_rate,
                "Number of Rebalances": int(most_frequent["Number of Rebalances"]),
                "Leland Volatility": most_frequent["Hedge Volatility"],
                "Mean PV P&L at Leland Price": (
                    most_frequent["Mean PV P&L at Hedge Price"]
                ),
                "Initial Trade Cost": initial_trade_cost,
            }
        )

    return pd.DataFrame(rows).round(4)
