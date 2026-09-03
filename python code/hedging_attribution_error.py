import pandas as pd
import functions as fn


def hedging_error_attribution(
    hedge,
    K,
    r,
    sigma,
    q,
    number_of_options,
    option_type,
):
    """Approximate Delta-hedged P&L with Gamma and Theta contributions."""
    option_type = option_type.lower()

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")

    required_columns = ["Stock Price", "T", "Delta-Hedged P&L"]
    missing_columns = []

    for column in required_columns:
        if column not in hedge.columns:
            missing_columns.append(column)

    if missing_columns:
        raise ValueError(
            f"The hedge dataframe is missing these columns: {missing_columns}"
        )

    attribution = hedge.copy()

    attribution["Gamma"] = fn.call_put_gamma(
        attribution["Stock Price"],
        K,
        r,
        attribution["T"],
        sigma,
        q,
    )

    if option_type == "call":
        attribution["Theta"] = fn.call_theta(
            attribution["Stock Price"],
            K,
            r,
            attribution["T"],
            sigma,
            q,
        )
    else:
        attribution["Theta"] = fn.put_theta(
            attribution["Stock Price"],
            K,
            r,
            attribution["T"],
            sigma,
            q,
        )

    attribution["Previous Gamma"] = attribution["Gamma"].shift(1)
    attribution["Previous Theta"] = attribution["Theta"].shift(1)
    attribution["Stock Change"] = attribution["Stock Price"].diff()
    attribution["Time Step"] = (
        attribution["T"].shift(1)
        - attribution["T"]
    )

    valid_time_steps = attribution["Time Step"].dropna()
    if (valid_time_steps < 0).any():
        raise ValueError("Time to maturity must not increase between observations.")

    attribution["Gamma P&L per Option"] = (
        0.5
        * attribution["Previous Gamma"]
        * attribution["Stock Change"] ** 2
    )
    attribution["Theta P&L per Option"] = (
        attribution["Previous Theta"]
        * attribution["Time Step"]
    )
    attribution["Gamma + Theta P&L per Option"] = (
        attribution["Gamma P&L per Option"]
        + attribution["Theta P&L per Option"]
    )

    attribution["Gamma P&L"] = (
        attribution["Gamma P&L per Option"]
        * number_of_options
    )
    attribution["Theta P&L"] = (
        attribution["Theta P&L per Option"]
        * number_of_options
    )
    attribution["Predicted Hedged P&L"] = (
        attribution["Gamma + Theta P&L per Option"]
        * number_of_options
    )
    attribution["Attribution Error"] = (
        attribution["Delta-Hedged P&L"]
        - attribution["Predicted Hedged P&L"]
    )
    attribution["Absolute Attribution Error"] = (
        attribution["Attribution Error"].abs()
    )

    return attribution


def attribution_summary(attribution):
    """Return the principal Gamma-Theta attribution columns."""
    columns = [
        "Stock Price",
        "Delta-Hedged P&L",
        "Gamma P&L",
        "Theta P&L",
        "Predicted Hedged P&L",
        "Attribution Error",
        "Absolute Attribution Error",
    ]
    return attribution[columns].round(3)


def attribution_metrics(attribution):
    """Return summary statistics for the attribution residual."""
    valid_rows = attribution.dropna(
        subset=[
            "Delta-Hedged P&L",
            "Predicted Hedged P&L",
            "Attribution Error",
        ]
    )

    metrics = pd.DataFrame(
        {
            "Value": [
                valid_rows["Delta-Hedged P&L"].mean(),
                valid_rows["Predicted Hedged P&L"].mean(),
                valid_rows["Attribution Error"].mean(),
                valid_rows["Absolute Attribution Error"].mean(),
                valid_rows["Attribution Error"].std(ddof=1),
            ]
        },
        index=[
            "Average Actual Hedged P&L",
            "Average Predicted Hedged P&L",
            "Average Attribution Error",
            "Average Absolute Attribution Error",
            "Standard Deviation of Attribution Error",
        ],
    )

    return metrics.round(4)
