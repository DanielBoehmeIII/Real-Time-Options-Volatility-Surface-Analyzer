"""
Options Chain Data Fetcher
Supports Polygon.io, Yahoo Finance, and mock CSV data sources.
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List
from datetime import datetime, timedelta
import os


class OptionsDataFetcher:
    """Fetch options chain data from multiple sources."""
    
    def __init__(self, source: str = "yahoo", api_key: Optional[str] = None):
        """
        Initialize data fetcher.
        
        Parameters:
        -----------
        source : str
            Data source: 'yahoo', 'polygon', or 'csv'
        api_key : str, optional
            API key for Polygon.io (required if source='polygon')
        """
        self.source = source.lower()
        self.api_key = api_key
        
        if self.source == "polygon" and not api_key:
            raise ValueError("API key required for Polygon.io")
    
    def fetch_yahoo(self, symbol: str, expiration: Optional[str] = None) -> pd.DataFrame:
        """Fetch options chain from Yahoo Finance."""
        try:
            import yfinance as yf
            ticker = yf.Ticker(symbol)
            
            if expiration:
                exp_date = pd.to_datetime(expiration)
                exp_dates = ticker.options
                closest_exp = min(exp_dates, key=lambda x: abs(pd.to_datetime(x) - exp_date))
                chain = ticker.option_chain(closest_exp)
            else:
                # Get nearest expiration
                exp_dates = ticker.options
                if not exp_dates:
                    raise ValueError(f"No options data available for {symbol}")
                chain = ticker.option_chain(exp_dates[0])
            
            # Combine calls and puts
            calls = chain.calls.copy()
            puts = chain.puts.copy()
            calls['optionType'] = 'call'
            puts['optionType'] = 'put'
            
            df = pd.concat([calls, puts], ignore_index=True)
            df['expiration'] = exp_dates[0] if not expiration else closest_exp
            df['underlying'] = symbol
            
            # Get current stock price
            stock_info = ticker.history(period="1d")
            if not stock_info.empty:
                current_price = stock_info['Close'].iloc[-1]
            else:
                current_price = (df['strike'].iloc[0] + df['strike'].iloc[-1]) / 2
            
            df['spot'] = current_price
            
            return df
            
        except Exception as e:
            raise ValueError(f"Error fetching Yahoo Finance data: {e}")
    
    def fetch_polygon(self, symbol: str, expiration: Optional[str] = None) -> pd.DataFrame:
        """Fetch options chain from Polygon.io."""
        try:
            from polygon import RESTClient
            
            client = RESTClient(self.api_key)
            
            # Get options contracts
            if expiration:
                exp_date = datetime.strptime(expiration, "%Y-%m-%d")
                contracts = list(client.list_options_contracts(
                    underlying_ticker=symbol,
                    expiration_date_gte=exp_date - timedelta(days=7),
                    expiration_date_lte=exp_date + timedelta(days=7),
                    limit=1000
                ))
            else:
                contracts = list(client.list_options_contracts(
                    underlying_ticker=symbol,
                    expiration_date_gte=datetime.now(),
                    limit=1000
                ))
            
            if not contracts:
                raise ValueError(f"No options contracts found for {symbol}")
            
            # Fetch quotes for contracts
            data = []
            for contract in contracts[:500]:  # Limit to avoid rate limits
                try:
                    quote = client.get_previous_close_agg(contract.ticker)
                    if quote:
                        data.append({
                            'contractSymbol': contract.ticker,
                            'strike': contract.strike_price,
                            'expiration': contract.expiration_date.strftime("%Y-%m-%d"),
                            'optionType': 'call' if contract.exercise_style == 'american' else 'call',
                            'lastPrice': quote.close if hasattr(quote, 'close') else quote.last,
                            'bid': quote.close if hasattr(quote, 'bid') else None,
                            'ask': quote.close if hasattr(quote, 'ask') else None,
                            'volume': quote.volume if hasattr(quote, 'volume') else 0,
                            'openInterest': 0,
                            'underlying': symbol
                        })
                except:
                    continue
            
            df = pd.DataFrame(data)
            if df.empty:
                raise ValueError("No market data available")
            
            # Get current stock price
            stock_quote = client.get_previous_close_agg(symbol)
            df['spot'] = stock_quote.close if stock_quote else df['strike'].median()
            
            return df
            
        except Exception as e:
            raise ValueError(f"Error fetching Polygon.io data: {e}")
    
    def fetch_csv(self, filepath: str) -> pd.DataFrame:
        """Load options chain from CSV file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"CSV file not found: {filepath}")
        
        df = pd.read_csv(filepath)
        
        # Validate required columns
        required_cols = ['strike', 'expiration', 'optionType', 'lastPrice', 'spot']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        return df
    
    def generate_mock_data(self, symbol: str, spot: float = 100.0, 
                          num_strikes: int = 20, num_expirations: int = 5) -> pd.DataFrame:
        """
        Generate mock options chain data for testing.
        
        Parameters:
        -----------
        symbol : str
            Underlying symbol
        spot : float
            Current spot price
        num_strikes : int
            Number of strikes per expiration
        num_expirations : int
            Number of expiration dates
        """
        data = []
        base_date = datetime.now()
        
        for exp_idx in range(num_expirations):
            expiration = (base_date + timedelta(days=30 * (exp_idx + 1))).strftime("%Y-%m-%d")
            days_to_exp = (pd.to_datetime(expiration) - base_date).days
            time_to_exp = days_to_exp / 365.0
            
            # Generate strikes around spot
            strike_range = spot * 0.3
            strikes = np.linspace(spot - strike_range, spot + strike_range, num_strikes)
            
            for strike in strikes:
                # Simple mock IV using SVI-like pattern
                moneyness = np.log(strike / spot)
                iv = 0.20 + 0.05 * moneyness**2 + 0.02 * np.exp(-time_to_exp * 2)
                
                # Mock option prices using Black-Scholes approximation
                for option_type in ['call', 'put']:
                    if option_type == 'call':
                        intrinsic = max(spot - strike, 0)
                    else:
                        intrinsic = max(strike - spot, 0)
                    
                    time_value = spot * iv * np.sqrt(time_to_exp) * 0.4
                    price = intrinsic + time_value
                    
                    data.append({
                        'strike': strike,
                        'expiration': expiration,
                        'optionType': option_type,
                        'lastPrice': max(price, 0.01),
                        'bid': price * 0.99,
                        'ask': price * 1.01,
                        'volume': np.random.randint(0, 1000),
                        'openInterest': np.random.randint(0, 5000),
                        'impliedVolatility': iv,
                        'spot': spot,
                        'underlying': symbol
                    })
        
        return pd.DataFrame(data)
    
    def fetch(self, symbol: str, expiration: Optional[str] = None, 
              filepath: Optional[str] = None, mock: bool = False,
              **mock_kwargs) -> pd.DataFrame:
        """
        Main fetch method that routes to appropriate data source.
        
        Parameters:
        -----------
        symbol : str
            Underlying symbol
        expiration : str, optional
            Expiration date (YYYY-MM-DD)
        filepath : str, optional
            Path to CSV file (if source='csv')
        mock : bool
            Generate mock data instead of fetching
        mock_kwargs : dict
            Additional arguments for mock data generation
        """
        if mock:
            return self.generate_mock_data(symbol, **mock_kwargs)
        
        if self.source == "yahoo":
            return self.fetch_yahoo(symbol, expiration)
        elif self.source == "polygon":
            return self.fetch_polygon(symbol, expiration)
        elif self.source == "csv":
            if not filepath:
                raise ValueError("filepath required for CSV source")
            return self.fetch_csv(filepath)
        else:
            raise ValueError(f"Unknown data source: {self.source}")


if __name__ == "__main__":
    # Example usage
    fetcher = OptionsDataFetcher(source="yahoo")
    
    # Try to fetch real data, fallback to mock
    try:
        data = fetcher.fetch("SPY", mock=False)
        print(f"Fetched {len(data)} options contracts")
        print(data.head())
    except:
        print("Using mock data for demonstration...")
        data = fetcher.fetch("SPY", mock=True)
        print(f"Generated {len(data)} mock options contracts")
        print(data.head())
