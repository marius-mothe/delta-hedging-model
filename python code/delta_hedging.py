import pandas as pd
import functions as fn


def validate_hedge_inputs(closing_stock_prices, days_remaining):
    """Validate the stock-price and maturity paths used by the hedge."""
    if len(closing_stock_prices) != len(days_remaining):
        raise ValueError(
            "closing_stock_prices and days_remaining must have the same length."
        )
    if len(closing_stock_prices) < 2:
        raise ValueError("At least two observations are required.")
    if any(day <= 0 for day in days_remaining):
        raise ValueError("All days_remaining values must be greater than zero.")


def delta_hedge(
    closing_stock_prices,
    days_remaining,
    K,
    r,
    sigma,
    q,
    number_of_options,
    option_type,
    days_per_year,
):
    """Run a discrete Delta hedge for a European call or put position."""
    validate_hedge_inputs(closing_stock_prices, days_remaining)
    option_type = option_type.lower()

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")

    hedge = pd.DataFrame(
        {
            "Stock Price": closing_stock_prices,
            "Days Remaining": days_remaining,
        }
    )

    hedge["T"] = hedge["Days Remaining"] / float(days_per_year)

    if option_type == "call":
        hedge["Option Price"] = fn.bs_call(
            hedge["Stock Price"], K, r, hedge["T"], sigma, q
        )
        hedge["Delta"] = fn.call_delta(
            hedge["Stock Price"], K, r, hedge["T"], sigma, q
        )
    else:
        hedge["Option Price"] = fn.bs_put(
            hedge["Stock Price"], K, r, hedge["T"], sigma, q
        )
        hedge["Delta"] = fn.put_delta(
            hedge["Stock Price"], K, r, hedge["T"], sigma, q
        )

    hedge["Option Position Value"] = (
        number_of_options * hedge["Option Price"]
    )
    hedge["Shares Held"] = -number_of_options * hedge["Delta"]
    hedge["Shares Traded"] = hedge["Shares Held"].diff()
    hedge.loc[0, "Shares Traded"] = hedge.loc[0, "Shares Held"]

    hedge["Option P&L"] = hedge["Option Position Value"].diff()
    hedge["Stock Change"] = hedge["Stock Price"].diff()
    hedge["Stock P&L"] = (
        hedge["Shares Held"].shift(1)
        * hedge["Stock Change"]
    )
    hedge["Delta-Hedged P&L"] = (
        hedge["Option P&L"]
        + hedge["Stock P&L"]
    )
    hedge["Naked Option P&L"] = hedge["Option P&L"]

    return hedge


def hedge_summary(hedge):
    """Return the principal hedge columns."""
    columns = [
        "Stock Price",
        "Days Remaining",
        "Option Price",
        "Delta",
        "Shares Held",
        "Shares Traded",
        "Option P&L",
        "Stock P&L",
        "Delta-Hedged P&L",
    ]
    return hedge[columns].round(3)


def hedge_statistics(hedge):
    """Compare naked-option and Delta-hedged P&L statistics."""
    pnl_data = hedge.dropna(
        subset=["Naked Option P&L", "Delta-Hedged P&L"]
    )

    statistics = pd.DataFrame(
        {
            "Naked Option": [
                pnl_data["Naked Option P&L"].mean(),
                pnl_data["Naked Option P&L"].std(ddof=1),
                pnl_data["Naked Option P&L"].abs().mean(),
            ],
            "Delta-Hedged": [
                pnl_data["Delta-Hedged P&L"].mean(),
                pnl_data["Delta-Hedged P&L"].std(ddof=1),
                pnl_data["Delta-Hedged P&L"].abs().mean(),
            ],
        },
        index=[
            "Average Daily P&L",
            "Standard Deviation of Daily P&L",
            "Average Absolute Daily P&L",
        ],
    )

    return statistics.round(3)
