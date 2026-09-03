from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import functions as fn
import delta_hedging as dh
import hedging_attribution_error as hae
import hedge_rebalancing as hr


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

    outputs_directory = Path("outputs")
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


if __name__ == "__main__":
    main()
