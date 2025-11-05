"""
Volatility Surface Fitting
Implements SABR and SVI (Stochastic Volatility Inspired) models for fitting volatility surfaces.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize, differential_evolution
from typing import Dict, Tuple, Optional, List
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class SABRModel:
    """
    Stochastic Alpha Beta Rho (SABR) model for volatility smile.
    
    The SABR model describes the evolution of forward rates with stochastic volatility:
    dF = alpha * F^beta * dW1
    dalpha = nu * alpha * dW2
    where dW1 and dW2 are correlated Brownian motions.
    """
    
    def __init__(self):
        """Initialize SABR model."""
        self.alpha = None  # Volatility parameter
        self.beta = None   # Skew parameter (0 <= beta <= 1)
        self.rho = None    # Correlation (-1 <= rho <= 1)
        self.nu = None     # Volatility of volatility (vol-of-vol)
        self.fitted = False
    
    def sabr_volatility(self, F: float, K: float, T: float, 
                       alpha: float, beta: float, rho: float, nu: float) -> float:
        """
        Calculate SABR implied volatility.
        
        Parameters:
        -----------
        F : float
            Forward price
        K : float
            Strike price
        T : float
            Time to expiration (years)
        alpha : float
            Volatility parameter
        beta : float
            Skew parameter
        rho : float
            Correlation
        nu : float
            Volatility of volatility
        
        Returns:
        --------
        float
            Implied volatility
        """
        if abs(F - K) < 1e-6:
            # At-the-money approximation
            z = nu / alpha * F**(1 - beta) * np.sqrt(T)
            if abs(z) < 1e-6:
                return alpha / F**(1 - beta)
            
            x = np.log((np.sqrt(1 - 2*rho*z + z**2) + z - rho) / (1 - rho))
            if abs(x) < 1e-6:
                return alpha / F**(1 - beta)
            
            return alpha / F**(1 - beta) * (1 + 
                ((1 - beta)**2 / 24 * alpha**2 / (F**(2 - 2*beta)) +
                 0.25 * rho * beta * nu * alpha / (F**(1 - beta)) +
                 (2 - 3*rho**2) / 24 * nu**2) * T)
        else:
            # General case
            z = nu / alpha * (F * K)**((1 - beta) / 2) * np.log(F / K)
            
            if abs(z) < 1e-6:
                # ATM approximation
                return alpha / (F**(1 - beta)) * (1 + 
                    ((1 - beta)**2 / 24 * alpha**2 / (F**(2 - 2*beta)) +
                     0.25 * rho * beta * nu * alpha / (F**(1 - beta)) +
                     (2 - 3*rho**2) / 24 * nu**2) * T)
            
            x = np.log((np.sqrt(1 - 2*rho*z + z**2) + z - rho) / (1 - rho))
            
            if abs(x) < 1e-6:
                return alpha / (F**(1 - beta)) * (1 + 
                    ((1 - beta)**2 / 24 * alpha**2 / (F**(2 - 2*beta)) +
                     0.25 * rho * beta * nu * alpha / (F**(1 - beta)) +
                     (2 - 3*rho**2) / 24 * nu**2) * T)
            
            # Full SABR formula
            num = alpha * (1 + 
                ((1 - beta)**2 / 24 * alpha**2 / ((F * K)**(1 - beta)) +
                 0.25 * rho * beta * nu * alpha / ((F * K)**((1 - beta) / 2)) +
                 (2 - 3*rho**2) / 24 * nu**2) * T)
            
            denom = (F * K)**((1 - beta) / 2) * (1 + (1 - beta)**2 / 24 * 
                    (np.log(F / K))**2 + (1 - beta)**4 / 1920 * (np.log(F / K))**4)
            
            return num / denom * z / x
    
    def fit(self, strikes: np.ndarray, ivs: np.ndarray, forward: float,
           time_to_exp: float, initial_params: Optional[Dict] = None,
           bounds: Optional[Dict] = None) -> Dict:
        """
        Calibrate SABR model parameters to observed implied volatilities.
        
        Parameters:
        -----------
        strikes : np.ndarray
            Strike prices
        ivs : np.ndarray
            Observed implied volatilities
        forward : float
            Forward price
        time_to_exp : float
            Time to expiration (years)
        initial_params : dict, optional
            Initial parameter guesses
        bounds : dict, optional
            Parameter bounds
        
        Returns:
        --------
        dict
            Fitted parameters and calibration metrics
        """
        # Filter out invalid data
        valid_mask = (ivs > 0) & (ivs < 5) & (strikes > 0) & np.isfinite(ivs)
        strikes = strikes[valid_mask]
        ivs = ivs[valid_mask]
        
        if len(strikes) < 4:
            raise ValueError("Need at least 4 valid data points for SABR calibration")
        
        # Default initial parameters
        if initial_params is None:
            initial_params = {
                'alpha': np.median(ivs) * forward**(0.5),
                'beta': 0.5,
                'rho': -0.3,
                'nu': 0.5
            }
        
        # Default bounds
        if bounds is None:
            bounds = {
                'alpha': (0.001, 5.0),
                'beta': (0.0, 1.0),
                'rho': (-0.99, 0.99),
                'nu': (0.01, 5.0)
            }
        
        # Objective function: sum of squared errors
        def objective(params):
            alpha, beta, rho, nu = params
            try:
                predicted_ivs = np.array([
                    self.sabr_volatility(forward, K, time_to_exp, alpha, beta, rho, nu)
                    for K in strikes
                ])
                errors = predicted_ivs - ivs
                return np.sum(errors**2)
            except:
                return np.inf
        
        # Optimization
        initial = [initial_params['alpha'], initial_params['beta'], 
                   initial_params['rho'], initial_params['nu']]
        opt_bounds = [bounds['alpha'], bounds['beta'], bounds['rho'], bounds['nu']]
        
        try:
            result = differential_evolution(
                objective,
                bounds=opt_bounds,
                maxiter=1000,
                popsize=15,
                seed=42
            )
            
            if result.success:
                self.alpha, self.beta, self.rho, self.nu = result.x
                self.fitted = True
                
                # Calculate fit metrics
                predicted_ivs = np.array([
                    self.sabr_volatility(forward, K, time_to_exp, 
                                       self.alpha, self.beta, self.rho, self.nu)
                    for K in strikes
                ])
                
                mse = np.mean((predicted_ivs - ivs)**2)
                mae = np.mean(np.abs(predicted_ivs - ivs))
                max_error = np.max(np.abs(predicted_ivs - ivs))
                
                return {
                    'alpha': self.alpha,
                    'beta': self.beta,
                    'rho': self.rho,
                    'nu': self.nu,
                    'mse': mse,
                    'mae': mae,
                    'max_error': max_error,
                    'success': True
                }
            else:
                return {'success': False, 'message': 'Optimization failed'}
                
        except Exception as e:
            return {'success': False, 'message': str(e)}
    
    def predict(self, strikes: np.ndarray, forward: float, 
               time_to_exp: float) -> np.ndarray:
        """
        Predict implied volatilities for given strikes.
        
        Parameters:
        -----------
        strikes : np.ndarray
            Strike prices
        forward : float
            Forward price
        time_to_exp : float
            Time to expiration (years)
        
        Returns:
        --------
        np.ndarray
            Predicted implied volatilities
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before prediction")
        
        return np.array([
            self.sabr_volatility(forward, K, time_to_exp,
                               self.alpha, self.beta, self.rho, self.nu)
            for K in strikes
        ])


class SVIModel:
    """
    Stochastic Volatility Inspired (SVI) model for volatility smile.
    
    The SVI parameterization models implied variance as a function of log-moneyness:
    w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))
    where k = log(K/F) is log-moneyness.
    """
    
    def __init__(self):
        """Initialize SVI model."""
        self.a = None  # Vertical shift
        self.b = None  # Angle (steepness)
        self.rho = None  # Skew
        self.m = None  # Horizontal shift
        self.sigma = None  # Smoothness
        self.fitted = False
    
    def svi_volatility(self, log_moneyness: float, a: float, b: float,
                      rho: float, m: float, sigma: float) -> float:
        """
        Calculate SVI implied volatility (as variance).
        
        Parameters:
        -----------
        log_moneyness : float
            log(K/F) where K is strike and F is forward
        a : float
            Vertical shift parameter
        b : float
            Angle parameter
        rho : float
            Skew parameter
        m : float
            Horizontal shift parameter
        sigma : float
            Smoothness parameter
        
        Returns:
        --------
        float
            Total implied variance (not volatility)
        """
        k = log_moneyness
        variance = a + b * (rho * (k - m) + np.sqrt((k - m)**2 + sigma**2))
        return max(variance, 0.0)  # Variance must be non-negative
    
    def fit(self, strikes: np.ndarray, ivs: np.ndarray, forward: float,
           time_to_exp: float, initial_params: Optional[Dict] = None,
           bounds: Optional[Dict] = None) -> Dict:
        """
        Calibrate SVI model parameters to observed implied volatilities.
        
        Parameters:
        -----------
        strikes : np.ndarray
            Strike prices
        ivs : np.ndarray
            Observed implied volatilities
        forward : float
            Forward price
        time_to_exp : float
            Time to expiration (years)
        initial_params : dict, optional
            Initial parameter guesses
        bounds : dict, optional
            Parameter bounds
        
        Returns:
        --------
        dict
            Fitted parameters and calibration metrics
        """
        # Filter out invalid data
        valid_mask = (ivs > 0) & (ivs < 5) & (strikes > 0) & np.isfinite(ivs)
        strikes = strikes[valid_mask]
        ivs = ivs[valid_mask]
        
        if len(strikes) < 5:
            raise ValueError("Need at least 5 valid data points for SVI calibration")
        
        # Convert to log-moneyness and total variance
        log_moneyness = np.log(strikes / forward)
        total_variance = (ivs**2) * time_to_exp
        
        # Default initial parameters
        if initial_params is None:
            # Estimate from data
            atm_idx = np.argmin(np.abs(log_moneyness))
            atm_var = total_variance[atm_idx]
            
            initial_params = {
                'a': atm_var * 0.5,
                'b': atm_var * 0.1,
                'rho': -0.5,
                'm': 0.0,
                'sigma': 0.1
            }
        
        # Default bounds
        if bounds is None:
            bounds = {
                'a': (-0.1, 1.0),
                'b': (0.001, 2.0),
                'rho': (-0.99, 0.99),
                'm': (-1.0, 1.0),
                'sigma': (0.001, 1.0)
            }
        
        # Objective function: sum of squared errors in variance
        def objective(params):
            a, b, rho, m, sigma = params
            try:
                predicted_variance = np.array([
                    self.svi_volatility(k, a, b, rho, m, sigma)
                    for k in log_moneyness
                ])
                errors = predicted_variance - total_variance
                return np.sum(errors**2)
            except:
                return np.inf
        
        # Optimization
        initial = [initial_params['a'], initial_params['b'], initial_params['rho'],
                   initial_params['m'], initial_params['sigma']]
        opt_bounds = [bounds['a'], bounds['b'], bounds['rho'], bounds['m'], bounds['sigma']]
        
        try:
            result = differential_evolution(
                objective,
                bounds=opt_bounds,
                maxiter=1000,
                popsize=15,
                seed=42
            )
            
            if result.success:
                self.a, self.b, self.rho, self.m, self.sigma = result.x
                self.fitted = True
                
                # Calculate fit metrics
                predicted_variance = np.array([
                    self.svi_volatility(k, self.a, self.b, self.rho, self.m, self.sigma)
                    for k in log_moneyness
                ])
                predicted_ivs = np.sqrt(predicted_variance / time_to_exp)
                
                mse = np.mean((predicted_ivs - ivs)**2)
                mae = np.mean(np.abs(predicted_ivs - ivs))
                max_error = np.max(np.abs(predicted_ivs - ivs))
                
                return {
                    'a': self.a,
                    'b': self.b,
                    'rho': self.rho,
                    'm': self.m,
                    'sigma': self.sigma,
                    'mse': mse,
                    'mae': mae,
                    'max_error': max_error,
                    'success': True
                }
            else:
                return {'success': False, 'message': 'Optimization failed'}
                
        except Exception as e:
            return {'success': False, 'message': str(e)}
    
    def predict(self, strikes: np.ndarray, forward: float,
               time_to_exp: float) -> np.ndarray:
        """
        Predict implied volatilities for given strikes.
        
        Parameters:
        -----------
        strikes : np.ndarray
            Strike prices
        forward : float
            Forward price
        time_to_exp : float
            Time to expiration (years)
        
        Returns:
        --------
        np.ndarray
            Predicted implied volatilities
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before prediction")
        
        log_moneyness = np.log(strikes / forward)
        total_variance = np.array([
            self.svi_volatility(k, self.a, self.b, self.rho, self.m, self.sigma)
            for k in log_moneyness
        ])
        
        return np.sqrt(total_variance / time_to_exp)


class VolatilitySurfaceFitter:
    """
    Fit volatility surfaces across multiple expirations using SABR or SVI models.
    """
    
    def __init__(self, model_type: str = 'sabr'):
        """
        Initialize surface fitter.
        
        Parameters:
        -----------
        model_type : str
            'sabr' or 'svi'
        """
        self.model_type = model_type.lower()
        if self.model_type not in ['sabr', 'svi']:
            raise ValueError("model_type must be 'sabr' or 'svi'")
        
        self.models = {}  # Store fitted models per expiration
        self.fitted = False
    
    def fit_surface(self, df: pd.DataFrame, forward_col: str = 'spot',
                   strike_col: str = 'strike', iv_col: str = 'impliedVolatility',
                   expiration_col: str = 'expiration',
                   time_to_exp_col: str = 'timeToExpiration') -> Dict:
        """
        Fit volatility surface across multiple expirations.
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with options data
        forward_col : str
            Column name for forward/spot price
        strike_col : str
            Column name for strike price
        iv_col : str
            Column name for implied volatility
        expiration_col : str
            Column name for expiration date
        time_to_exp_col : str
            Column name for time to expiration
        
        Returns:
        --------
        dict
            Calibration results for each expiration
        """
        results = {}
        
        # Group by expiration
        expirations = df[expiration_col].unique()
        
        for exp in expirations:
            exp_data = df[df[expiration_col] == exp].copy()
            
            # Filter valid IVs
            valid_data = exp_data[
                (exp_data[iv_col].notna()) & 
                (exp_data[iv_col] > 0) & 
                (exp_data[iv_col] < 5)
            ]
            
            if len(valid_data) < 4:
                continue
            
            strikes = valid_data[strike_col].values
            ivs = valid_data[iv_col].values
            forward = valid_data[forward_col].iloc[0]
            time_to_exp = valid_data[time_to_exp_col].iloc[0]
            
            # Create and fit model
            if self.model_type == 'sabr':
                model = SABRModel()
            else:
                model = SVIModel()
            
            fit_result = model.fit(strikes, ivs, forward, time_to_exp)
            
            if fit_result.get('success', False):
                self.models[exp] = model
                results[exp] = fit_result
        
        self.fitted = len(self.models) > 0
        
        return results
    
    def predict_surface(self, strikes: np.ndarray, expirations: List,
                       forward: float, times_to_exp: np.ndarray) -> pd.DataFrame:
        """
        Predict volatility surface for given strikes and expirations.
        
        Parameters:
        -----------
        strikes : np.ndarray
            Strike prices
        expirations : list
            Expiration dates
        forward : float
            Forward price
        times_to_exp : np.ndarray
            Times to expiration (years)
        
        Returns:
        --------
        pd.DataFrame
            Predicted volatility surface
        """
        if not self.fitted:
            raise ValueError("Surface must be fitted before prediction")
        
        surface_data = []
        
        for exp, T in zip(expirations, times_to_exp):
            if exp in self.models:
                model = self.models[exp]
                predicted_ivs = model.predict(strikes, forward, T)
                
                for strike, iv in zip(strikes, predicted_ivs):
                    surface_data.append({
                        'strike': strike,
                        'expiration': exp,
                        'timeToExpiration': T,
                        'impliedVolatility': iv
                    })
        
        return pd.DataFrame(surface_data)


if __name__ == "__main__":
    # Example usage
    from fetch_data import OptionsDataFetcher
    from iv_calc import IVCalculator
    
    # Generate mock data
    fetcher = OptionsDataFetcher()
    data = fetcher.fetch("SPY", mock=True, spot=100.0, num_strikes=15, num_expirations=3)
    
    # Calculate IVs
    calc = IVCalculator()
    data = calc.calculate_iv_from_dataframe(data)
    
    # Fit SABR surface
    fitter = VolatilitySurfaceFitter(model_type='sabr')
    results = fitter.fit_surface(data)
    
    print("SABR Calibration Results:")
    for exp, result in results.items():
        print(f"\nExpiration: {exp}")
        print(f"  Parameters: alpha={result['alpha']:.4f}, beta={result['beta']:.4f}, "
              f"rho={result['rho']:.4f}, nu={result['nu']:.4f}")
        print(f"  MAE: {result['mae']:.6f}")
    
    # Fit SVI surface
    fitter_svi = VolatilitySurfaceFitter(model_type='svi')
    results_svi = fitter_svi.fit_surface(data)
    
    print("\n\nSVI Calibration Results:")
    for exp, result in results_svi.items():
        print(f"\nExpiration: {exp}")
        print(f"  Parameters: a={result['a']:.4f}, b={result['b']:.4f}, "
              f"rho={result['rho']:.4f}, m={result['m']:.4f}, sigma={result['sigma']:.4f}")
        print(f"  MAE: {result['mae']:.6f}")
