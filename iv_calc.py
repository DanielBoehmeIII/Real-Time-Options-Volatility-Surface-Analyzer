"""
Implied Volatility Calculator
Computes implied volatility using Black-Scholes formula with numerical optimization.
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import norm
from typing import Optional, Union
from datetime import datetime


class IVCalculator:
    """Calculate implied volatility from option prices using Black-Scholes."""
    
    def __init__(self, risk_free_rate: float = 0.05):
        """
        Initialize IV calculator.
        
        Parameters:
        -----------
        risk_free_rate : float
            Risk-free interest rate (annualized, default 5%)
        """
        self.risk_free_rate = risk_free_rate
        self.epsilon = 1e-6  # Convergence tolerance
    
    def black_scholes_price(self, S: float, K: float, T: float, r: float,
                           sigma: float, option_type: str = 'call') -> float:
        """
        Calculate Black-Scholes option price.
        
        Parameters:
        -----------
        S : float
            Current spot price
        K : float
            Strike price
        T : float
            Time to expiration (years)
        r : float
            Risk-free rate
        sigma : float
            Volatility
        option_type : str
            'call' or 'put'
        
        Returns:
        --------
        float
            Option price
        """
        if T <= 0:
            # At expiration
            if option_type == 'call':
                return max(S - K, 0)
            else:
                return max(K - S, 0)
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        if option_type == 'call':
            price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        else:
            price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        
        return max(price, 0.0)
    
    def black_scholes_vega(self, S: float, K: float, T: float, r: float,
                          sigma: float) -> float:
        """
        Calculate Black-Scholes vega (sensitivity to volatility).
        
        Parameters:
        -----------
        S : float
            Current spot price
        K : float
            Strike price
        T : float
            Time to expiration (years)
        r : float
            Risk-free rate
        sigma : float
            Volatility
        
        Returns:
        --------
        float
            Vega
        """
        if T <= 0 or sigma <= 0:
            return 0.0
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        vega = S * norm.pdf(d1) * np.sqrt(T)
        return vega
    
    def implied_volatility(self, market_price: float, S: float, K: float,
                          T: float, r: float, option_type: str = 'call',
                          method: str = 'brent') -> Optional[float]:
        """
        Calculate implied volatility using numerical optimization.
        
        Parameters:
        -----------
        market_price : float
            Observed market price
        S : float
            Current spot price
        K : float
            Strike price
        T : float
            Time to expiration (years)
        r : float
            Risk-free rate
        option_type : str
            'call' or 'put'
        method : str
            'brent' (Brent's method) or 'newton' (Newton-Raphson)
        
        Returns:
        --------
        float or None
            Implied volatility, or None if calculation fails
        """
        # Handle edge cases
        if T <= 0:
            # At expiration, IV is undefined
            return None
        
        if market_price <= 0:
            return None
        
        # Intrinsic value bounds
        if option_type == 'call':
            intrinsic = max(S - K, 0)
            upper_bound = S
        else:
            intrinsic = max(K - S, 0)
            upper_bound = K * np.exp(-r * T)
        
        if market_price < intrinsic:
            # Market price below intrinsic (arbitrage)
            return None
        
        if market_price > upper_bound:
            # Market price above theoretical maximum
            return None
        
        # Objective function: difference between BS price and market price
        def objective(sigma):
            try:
                bs_price = self.black_scholes_price(S, K, T, r, sigma, option_type)
                return abs(bs_price - market_price)
            except:
                return np.inf
        
        # Use Brent's method (robust and fast)
        try:
            if method == 'brent':
                # Brent's method requires function with opposite signs at bounds
                def f(sigma):
                    bs_price = self.black_scholes_price(S, K, T, r, sigma, option_type)
                    return bs_price - market_price
                
                # Find bounds where function changes sign
                sigma_low, sigma_high = 0.001, 5.0
                
                # Ensure function has opposite signs at bounds
                if f(sigma_low) * f(sigma_high) > 0:
                    # Try to find a better upper bound
                    for sigma_test in [1.0, 2.0, 3.0, 5.0]:
                        if f(sigma_low) * f(sigma_test) < 0:
                            sigma_high = sigma_test
                            break
                
                if f(sigma_low) * f(sigma_high) > 0:
                    # Fallback to minimization
                    result = minimize_scalar(objective, bounds=(0.001, 5.0), method='bounded')
                    return result.x if result.success else None
                
                iv = brentq(f, sigma_low, sigma_high, xtol=1e-6, maxiter=100)
                return iv
                
            elif method == 'newton':
                # Newton-Raphson method
                sigma = 0.2  # Initial guess
                for _ in range(50):
                    price = self.black_scholes_price(S, K, T, r, sigma, option_type)
                    vega = self.black_scholes_vega(S, K, T, r, sigma)
                    
                    if abs(vega) < 1e-8:
                        break
                    
                    error = price - market_price
                    if abs(error) < self.epsilon:
                        return sigma
                    
                    sigma = sigma - error / vega
                    sigma = max(0.001, min(5.0, sigma))  # Bound
                
                return None
            else:
                raise ValueError(f"Unknown method: {method}")
                
        except Exception as e:
            return None
    
    def calculate_iv_from_dataframe(self, df: pd.DataFrame, 
                                   price_col: str = 'lastPrice',
                                   spot_col: str = 'spot',
                                   strike_col: str = 'strike',
                                   expiration_col: str = 'expiration',
                                   option_type_col: str = 'optionType',
                                   r: Optional[float] = None) -> pd.DataFrame:
        """
        Calculate implied volatility for all options in a DataFrame.
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with options data
        price_col : str
            Column name for market price
        spot_col : str
            Column name for spot price
        strike_col : str
            Column name for strike price
        expiration_col : str
            Column name for expiration date
        option_type_col : str
            Column name for option type ('call' or 'put')
        r : float, optional
            Risk-free rate (overrides instance default)
        
        Returns:
        --------
        pd.DataFrame
            DataFrame with added 'impliedVolatility' column
        """
        df = df.copy()
        r = r if r is not None else self.risk_free_rate
        
        # Convert expiration to datetime if string
        if df[expiration_col].dtype == 'object':
            exp_dates = pd.to_datetime(df[expiration_col])
        else:
            exp_dates = df[expiration_col]
        
        current_date = pd.Timestamp.now()
        time_to_exp = (exp_dates - current_date).dt.days / 365.0
        
        ivs = []
        
        for idx, row in df.iterrows():
            S = row[spot_col]
            K = row[strike_col]
            T = time_to_exp.iloc[idx] if isinstance(time_to_exp, pd.Series) else time_to_exp
            market_price = row[price_col]
            option_type = row[option_type_col].lower()
            
            if T <= 0:
                ivs.append(None)
                continue
            
            iv = self.implied_volatility(market_price, S, K, T, r, option_type)
            ivs.append(iv)
        
        df['impliedVolatility'] = ivs
        df['timeToExpiration'] = time_to_exp.values if isinstance(time_to_exp, pd.Series) else time_to_exp
        
        return df
    
    def calculate_greeks(self, S: float, K: float, T: float, r: float,
                        sigma: float, option_type: str = 'call') -> dict:
        """
        Calculate option Greeks using Black-Scholes.
        
        Parameters:
        -----------
        S : float
            Current spot price
        K : float
            Strike price
        T : float
            Time to expiration (years)
        r : float
            Risk-free rate
        sigma : float
            Volatility
        option_type : str
            'call' or 'put'
        
        Returns:
        --------
        dict
            Dictionary with delta, gamma, vega, theta, rho
        """
        if T <= 0:
            return {
                'delta': 1.0 if (option_type == 'call' and S > K) or 
                                (option_type == 'put' and S < K) else 0.0,
                'gamma': 0.0,
                'vega': 0.0,
                'theta': 0.0,
                'rho': 0.0
            }
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        # Delta
        if option_type == 'call':
            delta = norm.cdf(d1)
        else:
            delta = -norm.cdf(-d1)
        
        # Gamma (same for calls and puts)
        gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
        
        # Vega (same for calls and puts)
        vega = S * norm.pdf(d1) * np.sqrt(T) / 100  # Per 1% vol change
        
        # Theta (per day)
        if option_type == 'call':
            theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) -
                     r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
        else:
            theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) +
                     r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
        
        # Rho
        if option_type == 'call':
            rho = K * T * np.exp(-r * T) * norm.cdf(d2) / 100  # Per 1% rate change
        else:
            rho = -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100
        
        return {
            'delta': delta,
            'gamma': gamma,
            'vega': vega,
            'theta': theta,
            'rho': rho
        }


if __name__ == "__main__":
    # Example usage
    calc = IVCalculator(risk_free_rate=0.05)
    
    # Test IV calculation
    S = 100.0
    K = 105.0
    T = 0.25
    r = 0.05
    sigma = 0.20
    
    # Calculate theoretical price
    price = calc.black_scholes_price(S, K, T, r, sigma, 'call')
    print(f"Theoretical Call Price: ${price:.4f}")
    
    # Calculate implied volatility from price
    iv = calc.implied_volatility(price, S, K, T, r, 'call')
    print(f"Implied Volatility: {iv:.4f} (expected: {sigma:.4f})")
    
    # Calculate Greeks
    greeks = calc.calculate_greeks(S, K, T, r, sigma, 'call')
    print("\nGreeks:")
    for greek, value in greeks.items():
        print(f"  {greek}: {value:.4f}")
