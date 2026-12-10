from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import functions as fn
import delta_hedging as dh
import hedging_attribution_error as hae
import hedge_rebalancing as hr
import self_financing_hedge as sfh
import hedging_error_scaling as hes
import volatility_mismatch as vm
import validation as val
import transaction_costs as tc


def main():
    closing_stock_prices = [41.0, 42.5, 39.5, 37.0, 40.0, 40.0]
    days_remaining = [91, 90, 89, 88, 87, 86]
    K = 40.0
    r = 0.08
    sigma = 0.30
    q = 0.00
    number_of_options = -100
    option_type = "call"
    days_per_year = 365

    S0 = 41.0
    mu = 0.08
    trading_days = 60
    trading_days_per_year = 252
    seed = 42
    T0 = trading_days / trading_days_per_year
    rebalancing_rates = [1, 2, 5, 10]
    selected_rebalancing_rate = 5

    study_trading_days = 63
    study_T0 = study_trading_days / trading_days_per_year
    number_of_paths = 10000
    confidence_level = 0.95
    scaling_steps = 252
    numbers_of_rebalances = [1, 3, 7, 9, 21, 63, 126, 252]
    implied_sigma = sigma
    realised_sigmas = [0.20, 0.25, 0.30, 0.35, 0.40]
    mismatch_steps = study_trading_days
    mismatch_rebalancing_rate = 1
    validation_stock_prices = np.linspace(30.0, 55.0, 26)
    price_bump = 0.01
    sigma_bump = 0.0001
    time_bump = 0.00001
    validation_steps_list = [63, 252, 1008]
    comparison_realised_sigma = 0.35
    comparison_drifts = [r, 0.15]
    comparison_steps_list = [63, 1008]
    transaction_cost_rates = [0.0005, 0.001, 0.005]
    cost_steps = 1008
    cost_numbers_of_rebalances = [
        1, 2, 3, 4, 6, 7, 9, 12, 14, 18, 21, 28, 36, 42, 63, 84, 126, 252,
        504, 1008,
    ]
    risk_aversion = 1.0
    large_n_threshold = 21

    outputs_directory = Path(__file__).resolve().parent.parent / "outputs"
    outputs_directory.mkdir(exist_ok=True)

    call_price = fn.bs_call(S0, K, r, T0, sigma, q)
    put_price = fn.bs_put(S0, K, r, T0, sigma, q)
    parity_left = call_price - put_price
    parity_right = S0 * np.exp(-q * T0) - K * np.exp(-r * T0)

    print("BLACK-SCHOLES VALIDATION")
    print(f"Call price: {call_price:.6f}")
    print(f"Put price: {put_price:.6f}")
    print(f"Put-call parity difference: {parity_left - parity_right:.12f}")

    hedge = dh.delta_hedge(
        closing_stock_prices,
        days_remaining,
        K,
        r,
        sigma,
        q,
        number_of_options,
        option_type,
        days_per_year,
    )
    hedge_table = dh.hedge_summary(hedge)
    hedge_stats = dh.hedge_statistics(hedge)

    print("\nDELTA HEDGE")
    print(hedge_table.to_string())
    print("\nDELTA HEDGE STATISTICS")
    print(hedge_stats.to_string())

    attribution = hae.hedging_error_attribution(
        hedge,
        K,
        r,
        sigma,
        q,
        number_of_options,
        option_type,
    )
    attribution_table = hae.attribution_summary(attribution)
    attribution_stats = hae.attribution_metrics(attribution)

    print("\nGAMMA-THETA ATTRIBUTION")
    print(attribution_table.to_string())
    print("\nATTRIBUTION METRICS")
    print(attribution_stats.to_string())

    stock_prices = hr.simulate_stock_path(
        S0,
        mu,
        sigma,
        trading_days,
        trading_days_per_year,
        seed,
    )

    rebalancing_summary, rebalancing_results = hr.compare_rebalancing_rates(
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
    )

    print("\nREBALANCING RATE COMPARISON")
    print(rebalancing_summary.round(4).to_string(index=False))

    selected_hedge = rebalancing_results[selected_rebalancing_rate]
    print(f"\nSELECTED REBALANCING RATE: {selected_rebalancing_rate} DAYS")
    print(selected_hedge.head(12).round(4).to_string(index=False))

    hedge.to_csv(outputs_directory / "delta_hedge_results.csv", index=False)
    attribution.to_csv(outputs_directory / "attribution_results.csv", index=False)
    rebalancing_summary.to_csv(
        outputs_directory / "rebalancing_rate_summary.csv",
        index=False,
    )

    plot_data = selected_hedge.dropna(
        subset=["Option P&L", "Delta-Hedged P&L"]
    )
    plt.figure(figsize=(8, 5))
    plt.hist(
        plot_data["Option P&L"],
        bins=12,
        alpha=0.6,
        label="Naked Option P&L",
    )
    plt.hist(
        plot_data["Delta-Hedged P&L"],
        bins=12,
        alpha=0.6,
        label="Delta-Hedged P&L",
    )
    plt.title("P&L Distribution")
    plt.xlabel("Daily P&L")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outputs_directory / "pnl_distribution.png", dpi=150)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(
        selected_hedge["Day"],
        selected_hedge["Delta-Hedged P&L"],
        marker="o",
        markersize=3,
    )
    plt.axhline(0.0, linewidth=1)
    plt.title("Hedge Error Over Time")
    plt.xlabel("Trading Day")
    plt.ylabel("Delta-Hedged P&L")
    plt.tight_layout()
    plt.savefig(outputs_directory / "hedge_error_over_time.png", dpi=150)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.scatter(selected_hedge["Stock Price"], selected_hedge["Delta"])
    plt.title("Delta vs Underlying Price")
    plt.xlabel("Underlying Price")
    plt.ylabel("Delta")
    plt.tight_layout()
    plt.savefig(outputs_directory / "delta_vs_underlying.png", dpi=150)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(
        rebalancing_summary["Rebalancing Rate (Days)"],
        rebalancing_summary["Mean Absolute Hedged P&L"],
        marker="o",
    )
    plt.title("Rebalancing Rate vs Mean Absolute Hedged P&L")
    plt.xlabel("Rebalancing Rate (Trading Days)")
    plt.ylabel("Mean Absolute Hedged P&L")
    plt.tight_layout()
    plt.savefig(outputs_directory / "rebalancing_rate_vs_error.png", dpi=150)
    plt.show()

    parity_check = val.put_call_parity_check(S0, K, r, study_T0, sigma, q)
    greek_check = val.greek_finite_difference_check(
        validation_stock_prices,
        K,
        r,
        study_T0,
        sigma,
        q,
        price_bump,
        sigma_bump,
        time_bump,
    )
    price_check = val.monte_carlo_price_check(
        S0,
        K,
        r,
        study_T0,
        sigma,
        q,
        number_of_paths,
        confidence_level,
        seed,
    )
    self_financing_check = val.self_financing_check(
        S0,
        K,
        r,
        study_T0,
        sigma,
        q,
        number_of_options,
        option_type,
        number_of_paths,
        validation_steps_list,
        seed,
    )

    print("\nMODEL VALIDATION")
    print(f"Put-call parity difference: {parity_check['Parity Difference']:.12f}")
    for _, row in greek_check.iterrows():
        print(
            f"{row['Greek']} max absolute finite-difference difference: "
            f"{row['Max Absolute Difference']:.12f}"
        )
    print(f"Black-Scholes call price: {price_check['Black-Scholes Price']:.6f}")
    print(
        f"Monte Carlo call price: {price_check['Monte Carlo Price']:.6f} "
        f"(95% CI {price_check['CI Lower']:.6f} to {price_check['CI Upper']:.6f})"
    )
    print(
        "Black-Scholes price inside Monte Carlo CI: "
        f"{price_check['Black-Scholes Inside CI']}"
    )
    print("\nSELF-FINANCING CHECK")
    print(self_financing_check.round(4).to_string(index=False))

    greek_check.to_csv(outputs_directory / "validation_greeks.csv", index=False)
    self_financing_check.to_csv(
        outputs_directory / "validation_self_financing.csv",
        index=False,
    )

    scaling_results = hes.run_rebalancing_experiment(
        S0,
        K,
        r,
        study_T0,
        sigma,
        q,
        mu,
        number_of_options,
        option_type,
        number_of_paths,
        scaling_steps,
        numbers_of_rebalances,
        seed,
    )
    scaling_summary = hes.summarise_scaling(scaling_results, confidence_level)
    scaling_slope = hes.fit_log_log_slope(scaling_summary, confidence_level)
    local_slopes = hes.local_log_log_slopes(scaling_summary)
    large_n_summary = scaling_summary[
        scaling_summary["Number of Rebalances"] >= large_n_threshold
    ]
    large_n_slope = hes.fit_log_log_slope(large_n_summary, confidence_level)

    print("\nHEDGING ERROR SCALING")
    print(scaling_summary.to_string(index=False))
    print("\nLOG-LOG SLOPE OF STD AGAINST NUMBER OF REBALANCES")
    print(scaling_slope.to_string())
    print("\nLOCAL LOG-LOG SLOPES")
    print(local_slopes.to_string(index=False))
    print(f"\nLOG-LOG SLOPE FOR N >= {large_n_threshold}")
    print(large_n_slope.to_string())

    scaling_summary.to_csv(
        outputs_directory / "hedging_error_scaling.csv",
        index=False,
    )
    scaling_slope.to_csv(
        outputs_directory / "hedging_error_scaling_slope.csv",
        header=["Value"],
    )
    local_slopes.to_csv(
        outputs_directory / "hedging_error_scaling_local_slopes.csv",
        index=False,
    )
    large_n_slope.to_csv(
        outputs_directory / "hedging_error_scaling_slope_large_n.csv",
        header=["Value"],
    )

    fitted_std = (
        np.exp(scaling_slope["Intercept"])
        * scaling_summary["Number of Rebalances"] ** scaling_slope["Slope"]
    )
    reference_std = (
        scaling_summary["Std Terminal Hedged P&L"].iloc[-1]
        * (
            scaling_summary["Number of Rebalances"]
            / scaling_summary["Number of Rebalances"].iloc[-1]
        ) ** -0.5
    )
    std_error_bars = [
        scaling_summary["Std Terminal Hedged P&L"]
        - scaling_summary["Std CI Lower"],
        scaling_summary["Std CI Upper"]
        - scaling_summary["Std Terminal Hedged P&L"],
    ]
    plt.figure(figsize=(8, 5))
    plt.errorbar(
        scaling_summary["Number of Rebalances"],
        scaling_summary["Std Terminal Hedged P&L"],
        yerr=std_error_bars,
        fmt="o",
        capsize=3,
        label="Monte Carlo Std (95% CI)",
    )
    plt.plot(
        scaling_summary["Number of Rebalances"],
        fitted_std,
        label=(
            f"Fitted Slope {scaling_slope['Slope']:.3f} "
            f"(95% CI {scaling_slope['Slope CI Lower']:.3f} "
            f"to {scaling_slope['Slope CI Upper']:.3f})"
        ),
    )
    plt.plot(
        scaling_summary["Number of Rebalances"],
        reference_std,
        linestyle="--",
        label="Reference Slope -0.5",
    )
    plt.xscale("log")
    plt.yscale("log")
    plt.title("Std of Terminal Hedged P&L vs Number of Rebalances")
    plt.xlabel("Number of Rebalances")
    plt.ylabel("Std of Terminal Hedged P&L")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outputs_directory / "hedging_error_scaling.png", dpi=150)
    plt.show()

    mismatch_results = vm.run_volatility_mismatch(
        S0,
        K,
        r,
        study_T0,
        implied_sigma,
        realised_sigmas,
        q,
        mu,
        number_of_options,
        option_type,
        number_of_paths,
        mismatch_steps,
        mismatch_rebalancing_rate,
        seed,
    )
    mismatch_regressions = vm.summarise_mismatch_regressions(mismatch_results)
    mismatch_summary = vm.summarise_mismatch_by_volatility(
        mismatch_results,
        S0,
        K,
        r,
        study_T0,
        q,
        number_of_options,
        option_type,
    )

    print("\nVOLATILITY MISMATCH REGRESSIONS")
    print(mismatch_regressions.to_string(index=False))
    print("\nVOLATILITY MISMATCH BY PATH VOLATILITY")
    print(mismatch_summary.to_string(index=False))

    mismatch_regressions.to_csv(
        outputs_directory / "volatility_mismatch_regressions.csv",
        index=False,
    )
    mismatch_summary.to_csv(
        outputs_directory / "volatility_mismatch_by_volatility.csv",
        index=False,
    )

    pooled_regressions = mismatch_regressions[
        mismatch_regressions["Path Volatility"] == "All"
    ].set_index("Predictor")
    predicted_regression = pooled_regressions.loc[
        "Predicted P&L (model volatility)"
    ]
    path_variance_regression = pooled_regressions.loc[
        "Predicted P&L (path realised variance)"
    ]

    pnl_limits = [
        min(
            mismatch_results["PV Hedged P&L"].min(),
            mismatch_results["Predicted Path Variance P&L"].min(),
        ),
        max(
            mismatch_results["PV Hedged P&L"].max(),
            mismatch_results["Predicted Path Variance P&L"].max(),
        ),
    ]

    plt.figure(figsize=(8, 5))
    for path_sigma, group in mismatch_results.groupby("Path Volatility"):
        plt.scatter(
            group["Predicted P&L"],
            group["PV Hedged P&L"],
            s=2,
            alpha=0.3,
            label=f"Realised Volatility {path_sigma:.2f}",
        )
    plt.plot(pnl_limits, pnl_limits, color="black", label="45-Degree Line")
    plt.title(
        f"Actual vs Predicted P&L (Slope {predicted_regression['Slope']:.3f}, "
        f"R² {predicted_regression['R Squared']:.3f})"
    )
    plt.xlabel("Predicted P&L (PV)")
    plt.ylabel("Actual PV Hedged P&L")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outputs_directory / "volatility_mismatch_scatter.png", dpi=150)
    plt.show()

    plt.figure(figsize=(8, 5))
    for path_sigma, group in mismatch_results.groupby("Path Volatility"):
        plt.scatter(
            group["Predicted Path Variance P&L"],
            group["PV Hedged P&L"],
            s=2,
            alpha=0.3,
            label=f"Realised Volatility {path_sigma:.2f}",
        )
    plt.plot(pnl_limits, pnl_limits, color="black", label="45-Degree Line")
    plt.title(
        "Actual vs Path-Variance Predicted P&L "
        f"(Slope {path_variance_regression['Slope']:.3f}, "
        f"R² {path_variance_regression['R Squared']:.3f})"
    )
    plt.xlabel("Predicted Path Variance P&L (PV)")
    plt.ylabel("Actual PV Hedged P&L")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        outputs_directory / "volatility_mismatch_path_variance_scatter.png",
        dpi=150,
    )
    plt.show()

    theoretical_comparison_pnl = vm.theoretical_realised_hedge_pnl(
        S0,
        K,
        r,
        study_T0,
        implied_sigma,
        comparison_realised_sigma,
        q,
        number_of_options,
        option_type,
    )
    comparisons = {}
    comparison_tables = []

    for comparison_steps in comparison_steps_list:
        for drift in comparison_drifts:
            comparison = vm.run_hedge_volatility_comparison(
                S0,
                K,
                r,
                study_T0,
                implied_sigma,
                comparison_realised_sigma,
                q,
                drift,
                number_of_options,
                option_type,
                number_of_paths,
                comparison_steps,
                1,
                seed,
            )
            comparisons[(drift, comparison_steps)] = comparison
            comparison_tables.append(
                vm.summarise_hedge_volatility_comparison(
                    comparison,
                    theoretical_comparison_pnl,
                )
            )

    comparison_summary = pd.concat(comparison_tables, ignore_index=True)
    drift_shift_rows = []

    for comparison_steps in comparison_steps_list:
        for column in [
            "Implied Volatility Hedge P&L",
            "Realised Volatility Hedge P&L",
        ]:
            drift_shift_rows.append(
                vm.paired_drift_shift(
                    comparisons[(comparison_drifts[0], comparison_steps)],
                    comparisons[(comparison_drifts[1], comparison_steps)],
                    column,
                )
            )

    drift_shift = pd.DataFrame(drift_shift_rows).round(4)

    print("\nHEDGE VOLATILITY COMPARISON")
    print(
        "Theoretical PV P&L n(V(realised) - V(implied)): "
        f"{theoretical_comparison_pnl:.4f}"
    )
    print(comparison_summary.to_string(index=False))
    print("\nPAIRED MEAN SHIFT FROM HIGHER DRIFT")
    print(drift_shift.to_string(index=False))

    comparison_summary.to_csv(
        outputs_directory / "hedge_volatility_comparison.csv",
        index=False,
    )
    drift_shift.to_csv(
        outputs_directory / "hedge_volatility_drift_shift.csv",
        index=False,
    )

    for drift in comparison_drifts:
        comparison = comparisons[(drift, comparison_steps_list[0])]
        plt.figure(figsize=(8, 5))
        plt.hist(
            comparison["Implied Volatility Hedge P&L"],
            bins=60,
            alpha=0.6,
            label="Hedged at Implied Volatility",
        )
        plt.hist(
            comparison["Realised Volatility Hedge P&L"],
            bins=60,
            alpha=0.6,
            label="Hedged at Realised Volatility",
        )
        plt.axvline(
            theoretical_comparison_pnl,
            color="black",
            label="n(V(Realised) - V(Implied))",
        )
        plt.title(
            f"PV Hedged P&L, Realised {comparison_realised_sigma:.2f} vs "
            f"Implied {implied_sigma:.2f}, Drift {drift:.2f}"
        )
        plt.xlabel("PV Hedged P&L")
        plt.ylabel("Count")
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            outputs_directory / f"hedge_volatility_comparison_mu_{drift:.2f}.png",
            dpi=150,
        )
        plt.show()

    cost_summary = tc.run_transaction_cost_experiment(
        S0,
        K,
        r,
        study_T0,
        sigma,
        q,
        mu,
        number_of_options,
        option_type,
        number_of_paths,
        cost_steps,
        cost_numbers_of_rebalances,
        transaction_cost_rates,
        risk_aversion,
        seed,
    )
    optimal_rebalancing = tc.find_optimal_rebalancing(cost_summary)
    leland_residual = tc.summarise_leland_residual(
        cost_summary,
        S0,
        K,
        r,
        study_T0,
        sigma,
        q,
        number_of_options,
        option_type,
    )

    print("\nTRANSACTION COSTS")
    print(cost_summary.to_string(index=False))
    print("\nOPTIMAL NUMBER OF REBALANCES")
    print(optimal_rebalancing.to_string(index=False))
    print("\nLELAND HEDGE AT LELAND PRICE")
    print(leland_residual.to_string(index=False))

    cost_summary.to_csv(
        outputs_directory / "transaction_costs.csv",
        index=False,
    )
    optimal_rebalancing.to_csv(
        outputs_directory / "transaction_costs_optimal.csv",
        index=False,
    )
    leland_residual.to_csv(
        outputs_directory / "transaction_costs_leland_residual.csv",
        index=False,
    )

    black_scholes_costs = cost_summary[cost_summary["Hedge"] == "Black-Scholes"]
    plt.figure(figsize=(8, 5))
    for transaction_cost_rate, group in black_scholes_costs.groupby(
        "Transaction Cost Rate"
    ):
        minimum = group.loc[group["Objective"].idxmin()]
        line = plt.plot(
            group["Number of Rebalances"],
            group["Objective"],
            marker="o",
            markersize=3,
            label=f"k = {transaction_cost_rate}",
        )
        plt.scatter(
            minimum["Number of Rebalances"],
            minimum["Objective"],
            s=120,
            marker="*",
            color=line[0].get_color(),
            zorder=3,
        )
    plt.xscale("log")
    plt.title(f"Mean Cost + {risk_aversion:g} x Std of P&L vs Number of Rebalances")
    plt.xlabel("Number of Rebalances")
    plt.ylabel("Objective (PV)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outputs_directory / "transaction_cost_objective.png", dpi=150)
    plt.show()

    plt.figure(figsize=(8, 5))
    for (transaction_cost_rate, hedge_name), group in cost_summary.groupby(
        ["Transaction Cost Rate", "Hedge"]
    ):
        plt.plot(
            group["Number of Rebalances"],
            group["Objective"],
            linestyle="-" if hedge_name == "Black-Scholes" else "--",
            label=f"{hedge_name}, k = {transaction_cost_rate}",
        )
    plt.xscale("log")
    plt.title("Objective vs Number of Rebalances, Black-Scholes and Leland Hedges")
    plt.xlabel("Number of Rebalances")
    plt.ylabel("Objective (PV)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        outputs_directory / "transaction_cost_leland_comparison.png",
        dpi=150,
    )
    plt.show()

    summary_lines = [
        "# Results Summary",
        "",
        "Generated by `python main.py` from `python code/`. Numbers only.",
        "",
        "## Validation",
        "",
        f"- Put-call parity difference: {parity_check['Parity Difference']:.3e}",
        "- Max absolute Greek vs finite-difference difference: "
        f"{greek_check['Max Absolute Difference'].max():.3e}",
        f"- Black-Scholes call price: {price_check['Black-Scholes Price']:.4f}; "
        f"Monte Carlo: {price_check['Monte Carlo Price']:.4f} "
        f"(95% CI {price_check['CI Lower']:.4f} to {price_check['CI Upper']:.4f})",
        "- Frictionless sigma-matched hedge, mean PV hedged P&L at "
        f"{validation_steps_list[-1]} rebalances: "
        f"{self_financing_check['Mean PV Hedged P&L'].iloc[-1]:.4f} "
        f"(95% CI {self_financing_check['Mean CI Lower'].iloc[-1]:.4f} to "
        f"{self_financing_check['Mean CI Upper'].iloc[-1]:.4f}); std "
        f"{self_financing_check['Std PV Hedged P&L'].iloc[-1]:.4f}",
        "",
        "## H1: Hedging error scaling",
        "",
        f"- Log-log slope of std against N: {scaling_slope['Slope']:.4f} "
        f"(95% CI {scaling_slope['Slope CI Lower']:.4f} to "
        f"{scaling_slope['Slope CI Upper']:.4f}), "
        f"R² {scaling_slope['R Squared']:.4f}",
        f"- Std at N = {numbers_of_rebalances[0]}: "
        f"{scaling_summary['Std Terminal Hedged P&L'].iloc[0]:.4f}; "
        f"at N = {numbers_of_rebalances[-1]}: "
        f"{scaling_summary['Std Terminal Hedged P&L'].iloc[-1]:.4f}",
        f"- Log-log slope of std against N for N >= {large_n_threshold}: "
        f"{large_n_slope['Slope']:.4f} "
        f"(95% CI {large_n_slope['Slope CI Lower']:.4f} to "
        f"{large_n_slope['Slope CI Upper']:.4f}), "
        f"R² {large_n_slope['R Squared']:.4f}",
    ]
    for _, row in local_slopes.iterrows():
        summary_lines.append(
            f"- Local slope from N = {int(row['From N'])} to "
            f"N = {int(row['To N'])}: {row['Local Slope']:.4f}"
        )
    summary_lines += [
        "",
        "## H2: Volatility mismatch",
        "",
        "- Pooled regression of actual on Predicted P&L (model volatility): slope "
        f"{predicted_regression['Slope']:.4f}, intercept "
        f"{predicted_regression['Intercept']:.4f}, "
        f"R² {predicted_regression['R Squared']:.4f}",
        "- Pooled regression of actual on Predicted P&L (path realised "
        "variance): slope "
        f"{path_variance_regression['Slope']:.4f}, intercept "
        f"{path_variance_regression['Intercept']:.4f}, "
        f"R² {path_variance_regression['R Squared']:.4f}",
        "",
        "## H3: Hedging at implied vs realised volatility",
        "",
        f"- Theoretical PV P&L n(V(realised) - V(implied)): "
        f"{theoretical_comparison_pnl:.4f}",
    ]
    for _, row in comparison_summary.iterrows():
        summary_lines.append(
            f"- Drift {row['Drift']:.2f}, {row['Number of Rebalances']} "
            f"rebalances, {row['Hedge Volatility']} hedge: mean "
            f"{row['Mean PV P&L']:.4f}, std {row['Std PV P&L']:.4f}, "
            f"5%/95% quantiles {row['5% Quantile PV P&L']:.4f} / "
            f"{row['95% Quantile PV P&L']:.4f}"
        )
    for _, row in drift_shift.iterrows():
        summary_lines.append(
            f"- Paired mean shift, drift {row['Base Drift']:.2f} to "
            f"{row['Shifted Drift']:.2f}, {row['Number of Rebalances']} "
            f"rebalances, {row['Hedge']}: {row['Mean Shift']:.4f} "
            f"(95% CI {row['Shift CI Lower']:.4f} to {row['Shift CI Upper']:.4f})"
        )
    summary_lines += [
        "",
        "## H4: Transaction costs",
        "",
        f"- Objective: mean PV cost + {risk_aversion:g} x std of PV P&L",
    ]
    for _, row in optimal_rebalancing.iterrows():
        summary_lines.append(
            f"- k = {row['Transaction Cost Rate']}, {row['Hedge']} hedge: "
            f"optimal N = {row['Number of Rebalances']}, objective "
            f"{row['Objective']:.4f}, mean cost "
            f"{row['Mean PV Transaction Costs']:.4f}, std "
            f"{row['Std PV P&L']:.4f}, interior optimum "
            f"{row['Interior Optimum']}"
        )
    for _, row in leland_residual.iterrows():
        summary_lines.append(
            f"- k = {row['Transaction Cost Rate']}, Leland hedge at "
            f"{int(row['Number of Rebalances'])} rebalances sold at the Leland "
            f"price: mean PV P&L {row['Mean PV P&L at Leland Price']:.4f}; "
            f"initial trade cost {row['Initial Trade Cost']:.4f}"
        )
    summary_lines += [
        "",
        "## Figures",
        "",
        "- `pnl_distribution.png`: daily naked and Delta-hedged P&L, "
        "one path, 5-day rebalancing.",
        "- `hedge_error_over_time.png`: daily Delta-hedged P&L over time, "
        "one path, 5-day rebalancing.",
        "- `delta_vs_underlying.png`: call Delta against the underlying price.",
        "- `rebalancing_rate_vs_error.png`: mean absolute daily hedged P&L "
        "against rebalancing rate, one path.",
        "- `hedging_error_scaling.png`: std of terminal hedged P&L against "
        "number of rebalances (log-log), fitted line and slope -0.5 reference.",
        "- `volatility_mismatch_scatter.png`: actual PV hedged P&L against "
        "predicted P&L, by realised volatility, with 45-degree line.",
        "- `volatility_mismatch_path_variance_scatter.png`: actual PV hedged "
        "P&L against path-variance predicted P&L, with 45-degree line.",
        "- `hedge_volatility_comparison_mu_0.08.png`: PV P&L of implied-vol "
        "and realised-vol hedges, daily rebalancing, drift 0.08.",
        "- `hedge_volatility_comparison_mu_0.15.png`: PV P&L of implied-vol "
        "and realised-vol hedges, daily rebalancing, drift 0.15.",
        "- `transaction_cost_objective.png`: cost-plus-risk objective against "
        "number of rebalances for each k, Black-Scholes hedge, minima marked.",
        "- `transaction_cost_leland_comparison.png`: objective against number "
        "of rebalances, Black-Scholes and Leland hedges.",
        "",
        "## Tables",
        "",
        "- `delta_hedge_results.csv`",
        "- `attribution_results.csv`",
        "- `rebalancing_rate_summary.csv`",
        "- `validation_greeks.csv`",
        "- `validation_self_financing.csv`",
        "- `hedging_error_scaling.csv`",
        "- `hedging_error_scaling_slope.csv`",
        "- `hedging_error_scaling_local_slopes.csv`",
        "- `hedging_error_scaling_slope_large_n.csv`",
        "- `volatility_mismatch_regressions.csv`",
        "- `volatility_mismatch_by_volatility.csv`",
        "- `hedge_volatility_comparison.csv`",
        "- `hedge_volatility_drift_shift.csv`",
        "- `transaction_costs.csv`",
        "- `transaction_costs_optimal.csv`",
        "- `transaction_costs_leland_residual.csv`",
        "",
    ]
    (outputs_directory / "results_summary.md").write_text("\n".join(summary_lines))


if __name__ == "__main__":
    main()
