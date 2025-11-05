"""
Volatility Surface Analytics
Compute smile skew, vol shifts, and Greeks estimation grids.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from iv_calc import IVCalculator


class VolatilityAnalytics:
    """Compute analytics on volatility surfaces."""
    
    def __init__(self, risk_free_rate: float = 0.05):
        """
        Initialize analytics module.
        
        Parameters:
        -----------
        risk_free_rate : float
            Risk-free interest rate
        """
        self.risk_free_rate = risk_free_rate
        self.iv_calc = IVCalculator(risk_free_rate)
    
    def calculate_smile_skew(self, df: pd.DataFrame, strike_col: str = 'strike',
                            iv_col: str = 'impliedVolatility',
                            spot_col: str = 'spot',
                            expiration_col: str = 'expiration') -> pd.DataFrame:
        """
        Calculate volatility smile skew metrics.
        
        Skew metrics:
        - Put-Call Skew: (IV_Put - IV_Call) at same moneyness
        - Risk Reversal: IV(OTM Call) - IV(OTM Put)
        - Butterfly: (IV(OTM Call) + IV(OTM Put)) / 2 - IV(ATM)
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with options data
        strike_col : str
            Column name for strike price
        iv_col : str
            Column name for implied volatility
        spot_col : str
            Column name for spot price
        expiration_col : str
            Column name for expiration date
        
        Returns:
        --------
        pd.DataFrame
            DataFrame with skew metrics per expiration
        """
        results = []
        
        spot = df[spot_col].iloc[0]
        expirations = df[expiration_col].unique()
        
        for exp in expirations:
            exp_data = df[df[expiration_col] == exp].copy()
            
            # Filter valid IVs
            valid_data = exp_data[
                (exp_data[iv_col].notna()) & 
                (exp_data[iv_col] > 0) & 
                (exp_data[iv_col] < 5)
            ].copy()
            
            if len(valid_data) == 0:
                continue
            
            valid_data['moneyness'] = valid_data[strike_col] / spot
            
            # Find ATM IV
            atm_idx = np.argmin(np.abs(valid_data['moneyness'] - 1.0))
            atm_strike = valid_data[strike_col].iloc[atm_idx]
            atm_iv = valid_data[iv_col].iloc[atm_idx]
            
            # Separate calls and puts
            calls = valid_data[valid_data['optionType'].str.lower() == 'call'].copy()
            puts = valid_data[valid_data['optionType'].str.lower() == 'put'].copy()
            
            # OTM levels (25 delta equivalents)
            otm_call_moneyness = 1.05  # 5% OTM call
            otm_put_moneyness = 0.95   # 5% OTM put
            
            # Find closest strikes
            if len(calls) > 0:
                call_idx = np.argmin(np.abs(calls['moneyness'] - otm_call_moneyness))
                otm_call_iv = calls[iv_col].iloc[call_idx]
            else:
                otm_call_iv = None
            
            if len(puts) > 0:
                put_idx = np.argmin(np.abs(puts['moneyness'] - otm_put_moneyness))
                otm_put_iv = puts[iv_col].iloc[put_idx]
            else:
                otm_put_iv = None
            
            # Calculate skew metrics
            risk_reversal = None
            butterfly = None
            put_call_skew = None
            
            if otm_call_iv is not None and otm_put_iv is not None:
                risk_reversal = otm_call_iv - otm_put_iv
                butterfly = (otm_call_iv + otm_put_iv) / 2 - atm_iv
            
            # Calculate average skew (put IV - call IV at similar moneyness)
            if len(calls) > 0 and len(puts) > 0:
                # Match by moneyness
                put_call_diffs = []
                for _, put_row in puts.iterrows():
                    put_moneyness = put_row['moneyness']
                    put_iv = put_row[iv_col]
                    
                    # Find closest call
                    call_diffs = np.abs(calls['moneyness'] - put_moneyness)
                    if len(call_diffs) > 0 and call_diffs.min() < 0.02:  # Within 2%
                        closest_call_idx = call_diffs.idxmin()
                        call_iv = calls.loc[closest_call_idx, iv_col]
                        put_call_diffs.append(put_iv - call_iv)
                
                if put_call_diffs:
                    put_call_skew = np.mean(put_call_diffs)
            
            results.append({
                'expiration': exp,
                'atm_iv': atm_iv,
                'atm_strike': atm_strike,
                'otm_call_iv': otm_call_iv,
                'otm_put_iv': otm_put_iv,
                'risk_reversal': risk_reversal,
                'butterfly': butterfly,
                'put_call_skew': put_call_skew,
                'spot': spot
            })
        
        return pd.DataFrame(results)
    
    def calculate_vol_shifts(self, df_before: pd.DataFrame, df_after: pd.DataFrame,
                            strike_col: str = 'strike',
                            iv_col: str = 'impliedVolatility',
                            expiration_col: str = 'expiration',
                            spot_col: str = 'spot') -> pd.DataFrame:
        """
        Calculate volatility surface shifts before and after an event.
        
        Parameters:
        -----------
        df_before : pd.DataFrame
            Options data before event
        df_after : pd.DataFrame
            Options data after event
        strike_col : str
            Column name for strike price
        iv_col : str
            Column name for implied volatility
        expiration_col : str
            Column name for expiration date
        spot_col : str
            Column name for spot price
        
        Returns:
        --------
        pd.DataFrame
            DataFrame with vol shift metrics
        """
        shifts = []
        
        # Get common expirations
        expirations_before = set(df_before[expiration_col].unique())
        expirations_after = set(df_after[expiration_col].unique())
        common_expirations = expirations_before & expirations_after
        
        spot_before = df_before[spot_col].iloc[0]
        spot_after = df_after[spot_col].iloc[0]
        
        for exp in common_expirations:
            before_data = df_before[df_before[expiration_col] == exp].copy()
            after_data = df_after[df_after[expiration_col] == exp].copy()
            
            # Filter valid IVs
            before_valid = before_data[
                (before_data[iv_col].notna()) & 
                (before_data[iv_col] > 0) & 
                (before_data[iv_col] < 5)
            ].copy()
            
            after_valid = after_data[
                (after_data[iv_col].notna()) & 
                (after_data[iv_col] > 0) & 
                (after_data[iv_col] < 5)
            ].copy()
            
            if len(before_valid) == 0 or len(after_valid) == 0:
                continue
            
            # Normalize by moneyness for comparison
            before_valid['moneyness'] = before_valid[strike_col] / spot_before
            after_valid['moneyness'] = after_valid[strike_col] / spot_after
            
            # Match strikes by moneyness
            moneyness_levels = sorted(set(before_valid['moneyness'].tolist() + 
                                         after_valid['moneyness'].tolist()))
            
            for moneyness in moneyness_levels:
                before_matches = before_valid[
                    np.abs(before_valid['moneyness'] - moneyness) < 0.02
                ]
                after_matches = after_valid[
                    np.abs(after_valid['moneyness'] - moneyness) < 0.02
                ]
                
                if len(before_matches) > 0 and len(after_matches) > 0:
                    before_iv = before_matches[iv_col].mean()
                    after_iv = after_matches[iv_col].mean()
                    
                    iv_change = after_iv - before_iv
                    iv_change_pct = (iv_change / before_iv) * 100 if before_iv > 0 else 0
                    
                    strikes_before = before_matches[strike_col].mean()
                    strikes_after = after_matches[strike_col].mean()
                    
                    shifts.append({
                        'expiration': exp,
                        'moneyness': moneyness,
                        'strike_before': strikes_before,
                        'strike_after': strikes_after,
                        'iv_before': before_iv,
                        'iv_after': after_iv,
                        'iv_change': iv_change,
                        'iv_change_pct': iv_change_pct,
                        'spot_before': spot_before,
                        'spot_after': spot_after,
                        'spot_change': spot_after - spot_before,
                        'spot_change_pct': ((spot_after - spot_before) / spot_before) * 100
                    })
        
        return pd.DataFrame(shifts)
    
    def calculate_greeks_grid(self, df: pd.DataFrame, strike_col: str = 'strike',
                             expiration_col: str = 'expiration',
                             spot_col: str = 'spot',
                             iv_col: str = 'impliedVolatility',
                             option_type_col: str = 'optionType',
                             time_to_exp_col: str = 'timeToExpiration') -> pd.DataFrame:
        """
        Calculate Greeks grid for all options in DataFrame.
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with options data
        strike_col : str
            Column name for strike price
        iv_col : str
            Column name for implied volatility
        spot_col : str
            Column name for spot price
        expiration_col : str
            Column name for expiration date
        option_type_col : str
            Column name for option type
        time_to_exp_col : str
            Column name for time to expiration
        
        Returns:
        --------
        pd.DataFrame
            DataFrame with Greeks (delta, gamma, vega, theta, rho)
        """
        greeks_data = []
        
        for idx, row in df.iterrows():
            S = row[spot_col]
            K = row[strike_col]
            T = row[time_to_exp_col] if time_to_exp_col in df.columns else (
                (pd.to_datetime(row[expiration_col]) - pd.Timestamp.now()).days / 365.0
            )
            sigma = row[iv_col]
            option_type = row[option_type_col].lower()
            
            if pd.isna(sigma) or sigma <= 0 or T <= 0:
                continue
            
            greeks = self.iv_calc.calculate_greeks(
                S, K, T, self.risk_free_rate, sigma, option_type
            )
            
            greeks_data.append({
                'strike': K,
                'expiration': row[expiration_col],
                'timeToExpiration': T,
                'optionType': option_type,
                'impliedVolatility': sigma,
                'delta': greeks['delta'],
                'gamma': greeks['gamma'],
                'vega': greeks['vega'],
                'theta': greeks['theta'],
                'rho': greeks['rho'],
                'spot': S
            })
        
        return pd.DataFrame(greeks_data)
    
    def calculate_skew_over_time(self, df_list: List[pd.DataFrame],
                                timestamps: List[datetime],
                                strike_col: str = 'strike',
                                iv_col: str = 'impliedVolatility',
                                spot_col: str = 'spot',
                                expiration_col: str = 'expiration') -> pd.DataFrame:
        """
        Calculate smile skew metrics over time.
        
        Parameters:
        -----------
        df_list : list
            List of DataFrames with options data at different times
        timestamps : list
            List of timestamps corresponding to each DataFrame
        strike_col : str
            Column name for strike price
        iv_col : str
            Column name for implied volatility
        spot_col : str
            Column name for spot price
        expiration_col : str
            Column name for expiration date
        
        Returns:
        --------
        pd.DataFrame
            DataFrame with skew metrics over time
        """
        if len(df_list) != len(timestamps):
            raise ValueError("df_list and timestamps must have same length")
        
        time_series_skew = []
        
        for df, timestamp in zip(df_list, timestamps):
            skew_df = self.calculate_smile_skew(
                df, strike_col=strike_col, iv_col=iv_col,
                spot_col=spot_col, expiration_col=expiration_col
            )
            
            if len(skew_df) > 0:
                # Add timestamp and take average across expirations
                skew_df['timestamp'] = timestamp
                
                # Average metrics across expirations
                avg_metrics = {
                    'timestamp': timestamp,
                    'avg_atm_iv': skew_df['atm_iv'].mean(),
                    'avg_risk_reversal': skew_df['risk_reversal'].mean() if skew_df['risk_reversal'].notna().any() else None,
                    'avg_butterfly': skew_df['butterfly'].mean() if skew_df['butterfly'].notna().any() else None,
                    'avg_put_call_skew': skew_df['put_call_skew'].mean() if skew_df['put_call_skew'].notna().any() else None,
                    'spot': skew_df['spot'].iloc[0]
                }
                
                time_series_skew.append(avg_metrics)
        
        return pd.DataFrame(time_series_skew)


if __name__ == "__main__":
    # Example usage
    from fetch_data import OptionsDataFetcher
    from iv_calc import IVCalculator
    
    # Generate mock data
    fetcher = OptionsDataFetcher()
    data = fetcher.fetch("SPY", mock=True, spot=100.0, num_strikes=20, num_expirations=5)
    
    # Calculate IVs
    calc = IVCalculator()
    data = calc.calculate_iv_from_dataframe(data)
    
    # Analytics
    analytics = VolatilityAnalytics()
    
    # Smile skew
    skew = analytics.calculate_smile_skew(data)
    print("Smile Skew Metrics:")
    print(skew)
    
    # Greeks grid
    greeks = analytics.calculate_greeks_grid(data)
    print("\nGreeks Grid (sample):")
    print(greeks.head(10))
    
    # Vol shifts (simulate before/after)
    data_before = data.copy()
    data_after = data.copy()
    data_after['impliedVolatility'] = data_after['impliedVolatility'] * 1.1  # 10% vol increase
    data_after['spot'] = data_after['spot'] * 0.95  # 5% spot decrease
    
    shifts = analytics.calculate_vol_shifts(data_before, data_after)
    print("\nVolatility Shifts:")
    print(shifts.head(10))
