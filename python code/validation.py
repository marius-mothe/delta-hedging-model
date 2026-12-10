import numpy as np
import pandas as pd
from scipy.stats import norm
import functions as fn
import self_financing_hedge as sfh


def put_call_parity_check(S, K, r, T, sigma, q):
    """Return call and put prices and the put-call parity difference."""
    call_price = fn.bs_call(S, K, r, T, sigma, q)
    put_price = fn.bs_put(S, K, r, T, sigma, q)
    parity_left = call_price - put_price
    parity_right = S * np.exp(-q * T) - K * np.exp(-r * T)

    parity_check = {
        "Call Price": call_price,
        "Put Price": put_price,
        "Parity Difference": parity_left - parity_right,
    }

    return parity_check


def greek_finite_difference_check(
    stock_prices,
    K,
    r,
    T,
    sigma,
    q,
    price_bump,
    sigma_bump,
    time_bump,
):
    """Compare analytical Greeks with central finite differences."""
    S = np.asarray(stock_prices, dtype=float)
    S_up = S + price_bump
    S_down = S - price_bump

    call_value = fn.bs_call(S, K, r, T, sigma, q)
    put_value = fn.bs_put(S, K, r, T, sigma, q)

    call_delta_difference = (
        fn.bs_call(S_up, K, r, T, sigma, q)
        - fn.bs_call(S_down, K, r, T, sigma, q)
    ) / (2 * price_bump)
    put_delta_difference = (
        fn.bs_put(S_up, K, r, T, sigma, q)
        - fn.bs_put(S_down, K, r, T, sigma, q)
    ) / (2 * price_bump)
    gamma_difference = (
        fn.bs_call(S_up, K, r, T, sigma, q)
        - 2 * call_value
        + fn.bs_call(S_down, K, r, T, sigma, q)
    ) / price_bump**2
    vega_difference = (
        fn.bs_call(S, K, r, T, sigma + sigma_bump, q)
        - fn.bs_call(S, K, r, T, sigma - sigma_bump, q)
    ) / (2 * sigma_bump)
    call_theta_difference = -(
        fn.bs_call(S, K, r, T + time_bump, sigma, q)
        - fn.bs_call(S, K, r, T - time_bump, sigma, q)
    ) / (2 * time_bump)
    put_theta_difference = -(
        fn.bs_put(S, K, r, T + time_bump, sigma, q)
        - fn.bs_put(S, K, r, T - time_bump, sigma, q)
    ) / (2 * time_bump)

    comparisons = [
        ("Call Delta", fn.call_delta(S, K, r, T, sigma, q), call_delta_difference),
        ("Put Delta", fn.put_delta(S, K, r, T, sigma, q), put_delta_difference),
        ("Gamma", fn.call_put_gamma(S, K, r, T, sigma, q), gamma_difference),
        ("Vega", fn.call_put_vega(S, K, r, T, sigma, q), vega_difference),
        ("Call Theta", fn.call_theta(S, K, r, T, sigma, q), call_theta_difference),
        ("Put Theta", fn.put_theta(S, K, r, T, sigma, q), put_theta_difference),
    ]

    rows = []
    for greek, analytical, finite_difference in comparisons:
        absolute_difference = np.abs(analytical - finite_difference)
        rows.append(
            {
                "Greek": greek,
                "Max Absolute Difference": absolute_difference.max(),
                "Max Absolute Analytical Value": np.abs(analytical).max(),
            }
        )

    return pd.DataFrame(rows)


def monte_carlo_price_check(
    S0,
    K,
    r,
    T,
    sigma,
    q,
    number_of_paths,
    confidence_level,
    seed,
):
    """Price a European call by risk-neutral Monte Carlo with a CI."""
    terminal_prices = sfh.simulate_gbm_paths(
        S0,
        r - q,
        sigma,
        T,
        1,
        number_of_paths,
        seed,
    )[:, -1]
    discounted_payoffs = np.exp(-r * T) * np.maximum(terminal_prices - K, 0.0)
    monte_carlo_price = discounted_payoffs.mean()
    standard_error = discounted_payoffs.std(ddof=1) / np.sqrt(number_of_paths)
    z_value = norm.ppf(0.5 + confidence_level / 2)
    black_scholes_price = fn.bs_call(S0, K, r, T, sigma, q)
    lower = monte_carlo_price - z_value * standard_error
    upper = monte_carlo_price + z_value * standard_error

    price_check = {
        "Black-Scholes Price": black_scholes_price,
        "Monte Carlo Price": monte_carlo_price,
        "Standard Error": standard_error,
        "CI Lower": lower,
        "CI Upper": upper,
        "Black-Scholes Inside CI": bool(lower <= black_scholes_price <= upper),
    }

    return price_check


def self_financing_check(
    S0,
    K,
    r,
    T0,
    sigma,
    q,
    number_of_options,
    option_type,
    number_of_paths,
    steps_list,
    seed,
):
    """Check that a frictionless sigma-matched hedge has P&L close to zero."""
    rows = []

    for steps in steps_list:
        results = sfh.simulate_self_financing_hedge(
            S0,
            K,
            r,
            T0,
            sigma,
            sigma,
            q,
            r,
            number_of_options,
            option_type,
            number_of_paths,
            steps,
            1,
            0.0,
            seed,
        )
        summary = sfh.summarise_pnl(results["PV Hedged P&L"])
        rows.append(
            {
                "Number of Rebalances": steps,
                "Mean PV Hedged P&L": summary["Mean P&L"],
                "Mean CI Lower": summary["Mean P&L CI Lower"],
                "Mean CI Upper": summary["Mean P&L CI Upper"],
                "Std PV Hedged P&L": summary["Std P&L"],
            }
        )

    return pd.DataFrame(rows)
