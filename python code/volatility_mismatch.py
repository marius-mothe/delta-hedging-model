import numpy as np
import pandas as pd
from scipy.stats import linregress
import functions as fn
import self_financing_hedge as sfh


def predicted_volatility_pnl(
    stock_paths,
    K,
    r,
    T0,
    implied_sigma,
    realised_sigma,
    q,
    number_of_options,
):
    """Calculate the PV of the Gamma-weighted volatility-mismatch P&L."""
    steps = stock_paths.shape[1] - 1
    dt = T0 / steps
    time_to_maturity = sfh.time_to_maturity_grid(T0, steps)
    elapsed_time = T0 - time_to_maturity[:-1]
    live_prices = stock_paths[:, :-1]
    gamma = fn.call_put_gamma(
        live_prices,
        K,
        r,
        time_to_maturity[:-1],
        implied_sigma,
        q,
    )
    step_pnl_per_option = (
        0.5
        * gamma
        * live_prices**2
        * (realised_sigma**2 - implied_sigma**2)
        * dt
    )
    discounted_step_pnl = step_pnl_per_option * np.exp(-r * elapsed_time)
    return number_of_options * discounted_step_pnl.sum(axis=1)


def predicted_path_variance_pnl(
    stock_paths,
    K,
    r,
    T0,
    implied_sigma,
    q,
    number_of_options,
):
    """Calculate the PV of the Gamma P&L using each step's squared return."""
    steps = stock_paths.shape[1] - 1
    dt = T0 / steps
    time_to_maturity = sfh.time_to_maturity_grid(T0, steps)
    elapsed_time = T0 - time_to_maturity[:-1]
    live_prices = stock_paths[:, :-1]
    simple_returns = np.diff(stock_paths, axis=1) / live_prices
    gamma = fn.call_put_gamma(
        live_prices,
        K,
        r,
        time_to_maturity[:-1],
        implied_sigma,
        q,
    )
    step_pnl_per_option = (
        0.5
        * gamma
        * live_prices**2
        * (simple_returns**2 - implied_sigma**2 * dt)
    )
    discounted_step_pnl = step_pnl_per_option * np.exp(-r * elapsed_time)
    return number_of_options * discounted_step_pnl.sum(axis=1)


def run_volatility_mismatch(
    S0,
    K,
    r,
    T0,
    implied_sigma,
    realised_sigmas,
    q,
    mu,
    number_of_options,
    option_type,
    number_of_paths,
    steps,
    rebalancing_rate,
    seed,
):
    """Hedge at implied vol on paths simulated at each realised vol."""
    if rebalancing_rate != 1:
        raise ValueError(
            "The predicted P&L assumes rebalancing at every step."
        )

    pnl_tables = []

    for realised_sigma in realised_sigmas:
        stock_paths = sfh.simulate_gbm_paths(
            S0,
            mu,
            realised_sigma,
            T0,
            steps,
            number_of_paths,
            seed,
        )
        results = sfh.run_self_financing_hedge(
            stock_paths,
            K,
            r,
            T0,
            implied_sigma,
            q,
            number_of_options,
            option_type,
            rebalancing_rate,
            0.0,
        )
        results["Path Volatility"] = realised_sigma
        results["Implied Volatility"] = implied_sigma
        results["Predicted P&L"] = predicted_volatility_pnl(
            stock_paths,
            K,
            r,
            T0,
            implied_sigma,
            realised_sigma,
            q,
            number_of_options,
        )
        results["Predicted Path Variance P&L"] = predicted_path_variance_pnl(
            stock_paths,
            K,
            r,
            T0,
            implied_sigma,
            q,
            number_of_options,
        )
        pnl_tables.append(results)

    mismatch_results = pd.concat(pnl_tables, ignore_index=True)
    return mismatch_results


def regress_actual_on_predicted(actual_pnl, predicted_pnl):
    """Regress actual on predicted P&L and return slope, intercept and R²."""
    fit = linregress(predicted_pnl, actual_pnl)

    regression = {
        "Slope": fit.slope,
        "Slope Standard Error": fit.stderr,
        "Intercept": fit.intercept,
        "Intercept Standard Error": fit.intercept_stderr,
        "R Squared": fit.rvalue**2,
        "Number of Paths": len(actual_pnl),
    }

    return regression


def summarise_mismatch_regressions(mismatch_results):
    """Summarise the pooled and per-volatility regressions of actual P&L."""
    rows = []
    predictors = {
        "Predicted P&L": "Predicted P&L (model volatility)",
        "Predicted Path Variance P&L": "Predicted P&L (path realised variance)",
    }
    groups = [("All", mismatch_results)]

    for path_sigma, group in mismatch_results.groupby("Path Volatility"):
        groups.append((path_sigma, group))

    for predictor, predictor_label in predictors.items():
        for group_name, group in groups:
            row = {"Predictor": predictor_label, "Path Volatility": group_name}

            if group[predictor].std(ddof=1) > 0:
                regression = regress_actual_on_predicted(
                    group["PV Hedged P&L"],
                    group[predictor],
                )
                row.update(regression)
            else:
                row["Number of Paths"] = len(group)

            rows.append(row)

    regression_summary = pd.DataFrame(rows)
    return regression_summary.round(4)


def summarise_mismatch_by_volatility(
    mismatch_results,
    S0,
    K,
    r,
    T0,
    q,
    number_of_options,
    option_type,
):
    """Summarise mean actual and predicted P&L for each path volatility."""
    option_type = option_type.lower()

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")

    rows = []

    for path_sigma, group in mismatch_results.groupby("Path Volatility"):
        implied_sigma = group["Implied Volatility"].iloc[0]

        if option_type == "call":
            realised_value = fn.bs_call(S0, K, r, T0, path_sigma, q)
            implied_value = fn.bs_call(S0, K, r, T0, implied_sigma, q)
        else:
            realised_value = fn.bs_put(S0, K, r, T0, path_sigma, q)
            implied_value = fn.bs_put(S0, K, r, T0, implied_sigma, q)

        rows.append(
            {
                "Path Volatility": path_sigma,
                "Mean Realised Volatility": group["Realised Volatility"].mean(),
                "Mean PV Hedged P&L": group["PV Hedged P&L"].mean(),
                "Std PV Hedged P&L": group["PV Hedged P&L"].std(ddof=1),
                "Mean Predicted P&L": group["Predicted P&L"].mean(),
                "Mean Predicted Path Variance P&L": (
                    group["Predicted Path Variance P&L"].mean()
                ),
                "Price Difference P&L": (
                    number_of_options * (realised_value - implied_value)
                ),
            }
        )

    mismatch_summary = pd.DataFrame(rows)
    return mismatch_summary.round(4)


def black_scholes_value(S, K, r, T, sigma, q, option_type):
    """Return the Black-Scholes value of a European call or put."""
    option_type = option_type.lower()

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")

    if option_type == "call":
        return fn.bs_call(S, K, r, T, sigma, q)
    return fn.bs_put(S, K, r, T, sigma, q)


def theoretical_realised_hedge_pnl(
    S0,
    K,
    r,
    T0,
    implied_sigma,
    realised_sigma,
    q,
    number_of_options,
    option_type,
):
    """Return the PV P&L n * (V(realised) - V(implied)) of a realised-vol hedge."""
    implied_value = black_scholes_value(
        S0,
        K,
        r,
        T0,
        implied_sigma,
        q,
        option_type,
    )
    realised_value = black_scholes_value(
        S0,
        K,
        r,
        T0,
        realised_sigma,
        q,
        option_type,
    )
    return number_of_options * (realised_value - implied_value)


def run_hedge_volatility_comparison(
    S0,
    K,
    r,
    T0,
    implied_sigma,
    realised_sigma,
    q,
    mu,
    number_of_options,
    option_type,
    number_of_paths,
    steps,
    rebalancing_rate,
    seed,
):
    """Hedge the same paths at implied and at realised vol, sold at implied."""
    stock_paths = sfh.simulate_gbm_paths(
        S0,
        mu,
        realised_sigma,
        T0,
        steps,
        number_of_paths,
        seed,
    )
    implied_results = sfh.run_self_financing_hedge(
        stock_paths,
        K,
        r,
        T0,
        implied_sigma,
        q,
        number_of_options,
        option_type,
        rebalancing_rate,
        0.0,
    )
    realised_results = sfh.run_self_financing_hedge(
        stock_paths,
        K,
        r,
        T0,
        realised_sigma,
        q,
        number_of_options,
        option_type,
        rebalancing_rate,
        0.0,
    )
    # The engine charges the premium at the hedge vol; the option trades at
    # implied vol, so the realised-vol hedge is credited the premium difference.
    premium_adjustment = theoretical_realised_hedge_pnl(
        S0,
        K,
        r,
        T0,
        implied_sigma,
        realised_sigma,
        q,
        number_of_options,
        option_type,
    )

    comparison = pd.DataFrame(
        {
            "Path": implied_results["Path"],
            "Implied Volatility Hedge P&L": implied_results["PV Hedged P&L"],
            "Realised Volatility Hedge P&L": (
                realised_results["PV Hedged P&L"] + premium_adjustment
            ),
        }
    )
    comparison["Drift"] = mu
    comparison["Number of Rebalances"] = steps // rebalancing_rate

    return comparison


def summarise_hedge_volatility_comparison(comparison, theoretical_pnl):
    """Summarise the implied-vol and realised-vol hedge P&L distributions."""
    rows = []
    hedges = {
        "Implied Volatility": "Implied Volatility Hedge P&L",
        "Realised Volatility": "Realised Volatility Hedge P&L",
    }

    for hedge_name, column in hedges.items():
        summary = sfh.summarise_pnl(comparison[column])
        rows.append(
            {
                "Drift": comparison["Drift"].iloc[0],
                "Number of Rebalances": comparison["Number of Rebalances"].iloc[0],
                "Hedge Volatility": hedge_name,
                "Mean PV P&L": summary["Mean P&L"],
                "Mean CI Lower": summary["Mean P&L CI Lower"],
                "Mean CI Upper": summary["Mean P&L CI Upper"],
                "Std PV P&L": summary["Std P&L"],
                "5% Quantile PV P&L": summary["5% Quantile P&L"],
                "95% Quantile PV P&L": summary["95% Quantile P&L"],
                "Theoretical PV P&L": theoretical_pnl,
            }
        )

    return pd.DataFrame(rows).round(4)


def paired_drift_shift(comparison_base, comparison_shifted, column):
    """Return the paired mean shift in P&L between two drifts on common shocks."""
    differences = (
        comparison_shifted[column].to_numpy()
        - comparison_base[column].to_numpy()
    )
    summary = sfh.summarise_pnl(differences)

    drift_shift = {
        "Hedge": column,
        "Base Drift": comparison_base["Drift"].iloc[0],
        "Shifted Drift": comparison_shifted["Drift"].iloc[0],
        "Number of Rebalances": comparison_base["Number of Rebalances"].iloc[0],
        "Mean Shift": summary["Mean P&L"],
        "Shift CI Lower": summary["Mean P&L CI Lower"],
        "Shift CI Upper": summary["Mean P&L CI Upper"],
    }

    return drift_shift
