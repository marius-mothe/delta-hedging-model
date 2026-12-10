import numpy as np
import pandas as pd
from scipy.stats import norm, kurtosis, linregress
from scipy.stats import t as student_t
import self_financing_hedge as sfh


def std_confidence_interval(pnl, confidence_level):
    """Calculate a kurtosis-adjusted confidence interval for the P&L std."""
    pnl = np.asarray(pnl, dtype=float)
    number_of_paths = len(pnl)
    std_pnl = pnl.std(ddof=1)
    pnl_kurtosis = kurtosis(pnl, fisher=False, bias=False)
    z_value = norm.ppf(0.5 + confidence_level / 2)
    std_standard_error = (
        std_pnl
        * np.sqrt((pnl_kurtosis - 1) / (4 * number_of_paths))
    )
    lower = std_pnl - z_value * std_standard_error
    upper = std_pnl + z_value * std_standard_error
    return lower, upper


def run_rebalancing_experiment(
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
    seed,
):
    """Hedge the same simulated paths at several numbers of rebalances."""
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

    hedge_results = {}
    for number_of_rebalances in numbers_of_rebalances:
        rebalancing_rate = steps // number_of_rebalances
        hedge_results[number_of_rebalances] = sfh.run_self_financing_hedge(
            stock_paths,
            K,
            r,
            T0,
            sigma,
            q,
            number_of_options,
            option_type,
            rebalancing_rate,
            0.0,
        )

    return hedge_results


def summarise_scaling(hedge_results, confidence_level):
    """Summarise terminal hedged P&L for each number of rebalances."""
    rows = []

    for number_of_rebalances, results in hedge_results.items():
        pnl = results["Terminal Hedged P&L"]
        summary = sfh.summarise_pnl(pnl)
        std_lower, std_upper = std_confidence_interval(pnl, confidence_level)
        rows.append(
            {
                "Number of Rebalances": number_of_rebalances,
                "Mean Terminal Hedged P&L": summary["Mean P&L"],
                "Mean CI Lower": summary["Mean P&L CI Lower"],
                "Mean CI Upper": summary["Mean P&L CI Upper"],
                "Std Terminal Hedged P&L": summary["Std P&L"],
                "Std CI Lower": std_lower,
                "Std CI Upper": std_upper,
                "Mean Absolute Terminal Hedged P&L": summary["Mean Absolute P&L"],
            }
        )

    scaling_summary = pd.DataFrame(rows)
    scaling_summary = scaling_summary.sort_values("Number of Rebalances")
    scaling_summary = scaling_summary.reset_index(drop=True)

    return scaling_summary.round(4)


def fit_log_log_slope(scaling_summary, confidence_level):
    """Fit log(std) on log(number of rebalances) and return the slope."""
    log_rebalances = np.log(scaling_summary["Number of Rebalances"])
    log_std = np.log(scaling_summary["Std Terminal Hedged P&L"])
    fit = linregress(log_rebalances, log_std)
    degrees_of_freedom = len(log_rebalances) - 2
    t_value = student_t.ppf(0.5 + confidence_level / 2, degrees_of_freedom)

    slope_fit = {
        "Slope": fit.slope,
        "Slope CI Lower": fit.slope - t_value * fit.stderr,
        "Slope CI Upper": fit.slope + t_value * fit.stderr,
        "Slope Standard Error": fit.stderr,
        "Intercept": fit.intercept,
        "R Squared": fit.rvalue**2,
        "Number of Points": len(log_rebalances),
    }

    return pd.Series(slope_fit).round(4)


def local_log_log_slopes(scaling_summary):
    """Return the log-log slope of std between consecutive numbers of rebalances."""
    rebalances = scaling_summary["Number of Rebalances"].to_numpy()
    std_pnl = scaling_summary["Std Terminal Hedged P&L"].to_numpy()
    local_slopes = (
        np.diff(np.log(std_pnl))
        / np.diff(np.log(rebalances))
    )

    slopes = pd.DataFrame(
        {
            "From N": rebalances[:-1],
            "To N": rebalances[1:],
            "Local Slope": local_slopes,
        }
    )

    return slopes.round(4)
