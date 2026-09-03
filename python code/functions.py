import numpy as np
from scipy.stats import norm


def cal_d1_d2(S, K, r, T, sigma, q):
    """Calculate the Black-Scholes d1 and d2 terms."""
    d1 = (
        np.log(S / K)
        + (r - q + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def bs_call(S, K, r, T, sigma, q):
    """Calculate the Black-Scholes price of a European call."""
    d1, d2 = cal_d1_d2(S, K, r, T, sigma, q)
    call_price = (
        S * np.exp(-q * T) * norm.cdf(d1)
        - K * np.exp(-r * T) * norm.cdf(d2)
    )
    return call_price


def bs_put(S, K, r, T, sigma, q):
    """Calculate the Black-Scholes price of a European put."""
    d1, d2 = cal_d1_d2(S, K, r, T, sigma, q)
    put_price = (
        K * np.exp(-r * T) * norm.cdf(-d2)
        - S * np.exp(-q * T) * norm.cdf(-d1)
    )
    return put_price


def call_delta(S, K, r, T, sigma, q):
    """Calculate European call Delta."""
    d1, _ = cal_d1_d2(S, K, r, T, sigma, q)
    delta = np.exp(-q * T) * norm.cdf(d1)
    return delta


def put_delta(S, K, r, T, sigma, q):
    """Calculate European put Delta."""
    d1, _ = cal_d1_d2(S, K, r, T, sigma, q)
    delta = -np.exp(-q * T) * norm.cdf(-d1)
    return delta


def call_put_gamma(S, K, r, T, sigma, q):
    """Calculate Gamma for a European call or put."""
    d1, _ = cal_d1_d2(S, K, r, T, sigma, q)
    gamma = (
        np.exp(-q * T)
        * norm.pdf(d1)
        / (S * sigma * np.sqrt(T))
    )
    return gamma


def call_put_vega(S, K, r, T, sigma, q):
    """Calculate Vega for a European call or put."""
    d1, _ = cal_d1_d2(S, K, r, T, sigma, q)
    vega = (
        S
        * np.exp(-q * T)
        * np.sqrt(T)
        * norm.pdf(d1)
    )
    return vega


def call_theta(S, K, r, T, sigma, q):
    """Calculate annualized calendar-time Theta for a European call."""
    d1, d2 = cal_d1_d2(S, K, r, T, sigma, q)
    theta = (
        -S * np.exp(-q * T) * norm.pdf(d1) * sigma
        / (2 * np.sqrt(T))
        - r * K * np.exp(-r * T) * norm.cdf(d2)
        + q * S * np.exp(-q * T) * norm.cdf(d1)
    )
    return theta


def put_theta(S, K, r, T, sigma, q):
    """Calculate annualized calendar-time Theta for a European put."""
    d1, d2 = cal_d1_d2(S, K, r, T, sigma, q)
    theta = (
        -S * np.exp(-q * T) * norm.pdf(d1) * sigma
        / (2 * np.sqrt(T))
        + r * K * np.exp(-r * T) * norm.cdf(-d2)
        - q * S * np.exp(-q * T) * norm.cdf(-d1)
    )
    return theta


def call_rho(S, K, r, T, sigma, q):
    """Calculate European call Rho."""
    _, d2 = cal_d1_d2(S, K, r, T, sigma, q)
    rho = K * T * np.exp(-r * T) * norm.cdf(d2)
    return rho


def put_rho(S, K, r, T, sigma, q):
    """Calculate European put Rho."""
    _, d2 = cal_d1_d2(S, K, r, T, sigma, q)
    rho = -K * T * np.exp(-r * T) * norm.cdf(-d2)
    return rho


def call_psi(S, K, r, T, sigma, q):
    """Calculate call Psi, sensitivity to continuous dividend yield."""
    d1, _ = cal_d1_d2(S, K, r, T, sigma, q)
    psi = -S * T * np.exp(-q * T) * norm.cdf(d1)
    return psi


def put_psi(S, K, r, T, sigma, q):
    """Calculate put Psi, sensitivity to continuous dividend yield."""
    d1, _ = cal_d1_d2(S, K, r, T, sigma, q)
    psi = S * T * np.exp(-q * T) * norm.cdf(-d1)
    return psi
