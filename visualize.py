"""
Volatility Surface Visualization
Dynamic plotting using Plotly for interactive volatility surfaces.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Optional, List, Dict
from datetime import datetime


class VolatilitySurfaceVisualizer:
    """Create interactive visualizations of volatility surfaces."""
    
    def __init__(self):
        """Initialize visualizer."""
        pass
    
    def plot_surface_3d(self, df: pd.DataFrame, strike_col: str = 'strike',
                       expiration_col: str = 'expiration',
                       iv_col: str = 'impliedVolatility',
                       title: str = "Volatility Surface",
                       show_fitted: bool = False,
                       fitted_df: Optional[pd.DataFrame] = None) -> go.Figure:
        """
        Create 3D surface plot of volatility surface.
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with options data
        strike_col : str
            Column name for strike price
        expiration_col : str
            Column name for expiration date
        iv_col : str
            Column name for implied volatility
        title : str
            Plot title
        show_fitted : bool
            Whether to show fitted surface
        fitted_df : pd.DataFrame, optional
            Fitted surface data
        
        Returns:
        --------
        go.Figure
            Plotly figure object
        """
        # Convert expiration to numeric (days to expiration)
        if df[expiration_col].dtype == 'object':
            exp_dates = pd.to_datetime(df[expiration_col])
            current_date = pd.Timestamp.now()
            days_to_exp = (exp_dates - current_date).dt.days
        else:
            days_to_exp = df[expiration_col]
        
        # Create pivot table for surface
        pivot = df.pivot_table(
            values=iv_col,
            index=strike_col,
            columns=days_to_exp,
            aggfunc='mean'
        )
        
        strikes = pivot.index.values
        expirations_days = pivot.columns.values
        
        # Create meshgrid
        X, Y = np.meshgrid(expirations_days, strikes)
        Z = pivot.values
        
        # Create 3D surface
        fig = go.Figure()
        
        # Observed surface
        fig.add_trace(go.Surface(
            x=X,
            y=Y,
            z=Z,
            colorscale='Viridis',
            name='Observed IV',
            showscale=True,
            colorbar=dict(title="Implied Volatility")
        ))
        
        # Fitted surface if provided
        if show_fitted and fitted_df is not None:
            pivot_fitted = fitted_df.pivot_table(
                values=iv_col,
                index=strike_col,
                columns=days_to_exp,
                aggfunc='mean'
            )
            
            Z_fitted = pivot_fitted.values
            X_fitted, Y_fitted = np.meshgrid(pivot_fitted.columns.values, pivot_fitted.index.values)
            
            fig.add_trace(go.Surface(
                x=X_fitted,
                y=Y_fitted,
                z=Z_fitted,
                colorscale='Plasma',
                name='Fitted IV',
                showscale=False,
                opacity=0.7
            ))
        
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title='Days to Expiration',
                yaxis_title='Strike Price',
                zaxis_title='Implied Volatility',
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.2)
                )
            ),
            height=700,
            width=1000
        )
        
        return fig
    
    def plot_smile_curves(self, df: pd.DataFrame, expiration_dates: Optional[List] = None,
                         strike_col: str = 'strike', expiration_col: str = 'expiration',
                         iv_col: str = 'impliedVolatility', spot_col: str = 'spot',
                         title: str = "Volatility Smile") -> go.Figure:
        """
        Plot volatility smile curves for different expirations.
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with options data
        expiration_dates : list, optional
            Specific expiration dates to plot (if None, plots all)
        strike_col : str
            Column name for strike price
        expiration_col : str
            Column name for expiration date
        iv_col : str
            Column name for implied volatility
        spot_col : str
            Column name for spot price
        title : str
            Plot title
        
        Returns:
        --------
        go.Figure
            Plotly figure object
        """
        fig = go.Figure()
        
        if expiration_dates is None:
            expiration_dates = df[expiration_col].unique()
        
        spot = df[spot_col].iloc[0] if spot_col in df.columns else None
        
        for exp in expiration_dates:
            exp_data = df[df[expiration_col] == exp].copy()
            exp_data = exp_data.sort_values(strike_col)
            
            # Filter valid data
            valid_data = exp_data[
                (exp_data[iv_col].notna()) & 
                (exp_data[iv_col] > 0) & 
                (exp_data[iv_col] < 5)
            ]
            
            if len(valid_data) == 0:
                continue
            
            strikes = valid_data[strike_col].values
            ivs = valid_data[iv_col].values
            
            # Plot as moneyness if spot available
            if spot:
                moneyness = strikes / spot
                x_axis = moneyness
                x_title = 'Strike / Spot (Moneyness)'
            else:
                x_axis = strikes
                x_title = 'Strike Price'
            
            fig.add_trace(go.Scatter(
                x=x_axis,
                y=ivs,
                mode='lines+markers',
                name=f'Exp: {exp}',
                line=dict(width=2),
                marker=dict(size=6)
            ))
        
        if spot:
            # Add vertical line at ATM
            fig.add_vline(
                x=1.0,
                line_dash="dash",
                line_color="gray",
                annotation_text="ATM",
                annotation_position="top"
            )
        
        fig.update_layout(
            title=title,
            xaxis_title=x_title,
            yaxis_title='Implied Volatility',
            height=600,
            width=900,
            hovermode='x unified',
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01
            )
        )
        
        return fig
    
    def plot_term_structure(self, df: pd.DataFrame, strike_col: str = 'strike',
                          expiration_col: str = 'expiration',
                          iv_col: str = 'impliedVolatility',
                          spot_col: str = 'spot',
                          title: str = "Volatility Term Structure") -> go.Figure:
        """
        Plot volatility term structure (IV vs. time to expiration).
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with options data
        strike_col : str
            Column name for strike price
        expiration_col : str
            Column name for expiration date
        iv_col : str
            Column name for implied volatility
        spot_col : str
            Column name for spot price
        title : str
            Plot title
        
        Returns:
        --------
        go.Figure
            Plotly figure object
        """
        fig = go.Figure()
        
        # Convert expiration to time to expiration
        if df[expiration_col].dtype == 'object':
            exp_dates = pd.to_datetime(df[expiration_col])
            current_date = pd.Timestamp.now()
            time_to_exp = (exp_dates - current_date).dt.days / 365.0
        else:
            time_to_exp = df[expiration_col] / 365.0
        
        spot = df[spot_col].iloc[0] if spot_col in df.columns else None
        
        # Group by moneyness buckets
        if spot:
            df['moneyness'] = df[strike_col] / spot
            moneyness_buckets = {
                'OTM Put (80-90%)': (0.80, 0.90),
                'OTM Put (90-95%)': (0.90, 0.95),
                'ATM (95-105%)': (0.95, 1.05),
                'OTM Call (105-110%)': (1.05, 1.10),
                'OTM Call (110-120%)': (1.10, 1.20)
            }
        else:
            # Use strike ranges if no spot
            strikes = df[strike_col].values
            strike_range = (strikes.max() - strikes.min()) / 5
            moneyness_buckets = {
                'Low Strike': (strikes.min(), strikes.min() + strike_range),
                'Mid-Low Strike': (strikes.min() + strike_range, strikes.min() + 2*strike_range),
                'ATM': (strikes.min() + 2*strike_range, strikes.min() + 3*strike_range),
                'Mid-High Strike': (strikes.min() + 3*strike_range, strikes.min() + 4*strike_range),
                'High Strike': (strikes.min() + 4*strike_range, strikes.max())
            }
        
        for bucket_name, (low, high) in moneyness_buckets.items():
            if spot:
                mask = (df['moneyness'] >= low) & (df['moneyness'] < high)
            else:
                mask = (df[strike_col] >= low) & (df[strike_col] < high)
            
            bucket_data = df[mask].copy()
            bucket_data['timeToExp'] = time_to_exp[mask.values] if isinstance(time_to_exp, pd.Series) else time_to_exp
            
            # Group by expiration and average IV
            term_structure = bucket_data.groupby('timeToExp')[iv_col].mean().reset_index()
            term_structure = term_structure.sort_values('timeToExp')
            
            if len(term_structure) > 0:
                fig.add_trace(go.Scatter(
                    x=term_structure['timeToExp'],
                    y=term_structure[iv_col],
                    mode='lines+markers',
                    name=bucket_name,
                    line=dict(width=2),
                    marker=dict(size=6)
                ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Time to Expiration (Years)',
            yaxis_title='Implied Volatility',
            height=600,
            width=900,
            hovermode='x unified',
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01
            )
        )
        
        return fig
    
    def plot_greeks_grid(self, greeks_df: pd.DataFrame, 
                        strike_col: str = 'strike',
                        expiration_col: str = 'expiration',
                        greek_col: str = 'delta',
                        title: str = "Greeks Grid") -> go.Figure:
        """
        Plot heatmap of Greeks across strikes and expirations.
        
        Parameters:
        -----------
        greeks_df : pd.DataFrame
            DataFrame with Greeks data
        strike_col : str
            Column name for strike price
        expiration_col : str
            Column name for expiration date
        greek_col : str
            Column name for Greek to plot
        title : str
            Plot title
        
        Returns:
        --------
        go.Figure
            Plotly figure object
        """
        # Convert expiration to numeric
        if greeks_df[expiration_col].dtype == 'object':
            exp_dates = pd.to_datetime(greeks_df[expiration_col])
            current_date = pd.Timestamp.now()
            days_to_exp = (exp_dates - current_date).dt.days
        else:
            days_to_exp = greeks_df[expiration_col]
        
        # Create pivot table
        pivot = greeks_df.pivot_table(
            values=greek_col,
            index=strike_col,
            columns=days_to_exp,
            aggfunc='mean'
        )
        
        fig = go.Figure(data=go.Heatmap(
            z=pivot.values,
            x=pivot.columns.values,
            y=pivot.index.values,
            colorscale='RdYlBu',
            colorbar=dict(title=greek_col.capitalize()),
            text=pivot.values,
            texttemplate='%{text:.3f}',
            textfont={"size": 8}
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Days to Expiration',
            yaxis_title='Strike Price',
            height=600,
            width=900
        )
        
        return fig
    
    def plot_surface_contour(self, df: pd.DataFrame, strike_col: str = 'strike',
                           expiration_col: str = 'expiration',
                           iv_col: str = 'impliedVolatility',
                           title: str = "Volatility Surface Contour") -> go.Figure:
        """
        Create 2D contour plot of volatility surface.
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with options data
        strike_col : str
            Column name for strike price
        expiration_col : str
            Column name for expiration date
        iv_col : str
            Column name for implied volatility
        title : str
            Plot title
        
        Returns:
        --------
        go.Figure
            Plotly figure object
        """
        # Convert expiration to numeric
        if df[expiration_col].dtype == 'object':
            exp_dates = pd.to_datetime(df[expiration_col])
            current_date = pd.Timestamp.now()
            days_to_exp = (exp_dates - current_date).dt.days
        else:
            days_to_exp = df[expiration_col]
        
        # Create pivot table
        pivot = df.pivot_table(
            values=iv_col,
            index=strike_col,
            columns=days_to_exp,
            aggfunc='mean'
        )
        
        fig = go.Figure(data=go.Contour(
            z=pivot.values,
            x=pivot.columns.values,
            y=pivot.index.values,
            colorscale='Viridis',
            colorbar=dict(title="Implied Volatility"),
            contours=dict(
                start=0.05,
                end=0.50,
                size=0.01
            )
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Days to Expiration',
            yaxis_title='Strike Price',
            height=600,
            width=900
        )
        
        return fig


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
    
    # Visualize
    viz = VolatilitySurfaceVisualizer()
    
    # 3D surface
    fig_3d = viz.plot_surface_3d(data, title="SPY Volatility Surface")
    fig_3d.show()
    
    # Smile curves
    fig_smile = viz.plot_smile_curves(data, title="SPY Volatility Smile")
    fig_smile.show()
    
    # Term structure
    fig_term = viz.plot_term_structure(data, title="SPY Volatility Term Structure")
    fig_term.show()
