"""
Dash Web Dashboard for Real-Time Options Volatility Surface Analysis
Interactive web interface for visualizing and analyzing volatility surfaces.
"""

import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go

from fetch_data import OptionsDataFetcher
from iv_calc import IVCalculator
from surface_fit import VolatilitySurfaceFitter
from visualize import VolatilitySurfaceVisualizer
from analytics import VolatilityAnalytics

# Initialize Dash app with Bootstrap theme
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Options Volatility Surface Analyzer"

# Initialize components
fetcher = OptionsDataFetcher()
iv_calc = IVCalculator(risk_free_rate=0.05)
visualizer = VolatilitySurfaceVisualizer()
analytics_module = VolatilityAnalytics()

# Global data storage
current_data = None
current_symbol = "SPY"


def create_navbar():
    """Create navigation bar."""
    return dbc.Navbar(
        dbc.Container([
            dbc.NavbarBrand("Options Volatility Surface Analyzer", className="ms-2"),
            dbc.Nav([
                dbc.NavItem(dbc.NavLink("Surface", href="#")),
                dbc.NavItem(dbc.NavLink("Analytics", href="#")),
                dbc.NavItem(dbc.NavLink("Greeks", href="#")),
            ], navbar=True)
        ]),
        color="dark",
        dark=True,
        className="mb-4"
    )


def create_controls():
    """Create control panel."""
    return dbc.Card([
        dbc.CardHeader("Controls"),
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    dbc.Label("Symbol"),
                    dbc.Input(
                        id="symbol-input",
                        type="text",
                        value="SPY",
                        placeholder="Enter ticker symbol",
                        className="mb-2"
                    )
                ], width=4),
                dbc.Col([
                    dbc.Label("Data Source"),
                    dcc.Dropdown(
                        id="data-source",
                        options=[
                            {"label": "Mock Data", "value": "mock"},
                            {"label": "Yahoo Finance", "value": "yahoo"},
                            {"label": "Polygon.io", "value": "polygon"}
                        ],
                        value="mock",
                        className="mb-2"
                    )
                ], width=4),
                dbc.Col([
                    dbc.Label("Model Type"),
                    dcc.Dropdown(
                        id="model-type",
                        options=[
                            {"label": "SABR", "value": "sabr"},
                            {"label": "SVI", "value": "svi"}
                        ],
                        value="sabr",
                        className="mb-2"
                    )
                ], width=4)
            ]),
            dbc.Row([
                dbc.Col([
                    dbc.Label("Spot Price"),
                    dbc.Input(
                        id="spot-input",
                        type="number",
                        value=100.0,
                        step=1.0,
                        className="mb-2"
                    )
                ], width=4),
                dbc.Col([
                    dbc.Label("Number of Strikes"),
                    dbc.Input(
                        id="num-strikes",
                        type="number",
                        value=20,
                        min=5,
                        max=50,
                        step=5,
                        className="mb-2"
                    )
                ], width=4),
                dbc.Col([
                    dbc.Label("Number of Expirations"),
                    dbc.Input(
                        id="num-expirations",
                        type="number",
                        value=5,
                        min=1,
                        max=10,
                        step=1,
                        className="mb-2"
                    )
                ], width=4)
            ]),
            dbc.Row([
                dbc.Col([
                    dbc.Button(
                        "Load Data",
                        id="load-button",
                        color="primary",
                        className="w-100 mt-3"
                    )
                ], width=12)
            ])
        ])
    ], className="mb-4")


def create_metrics_cards():
    """Create metrics summary cards."""
    return dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H5("ATM IV", className="card-title"),
                    html.H2(id="atm-iv", children="--"),
                ])
            ])
        ], width=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H5("Risk Reversal", className="card-title"),
                    html.H2(id="risk-reversal", children="--"),
                ])
            ])
        ], width=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H5("Butterfly", className="card-title"),
                    html.H2(id="butterfly", children="--"),
                ])
            ])
        ], width=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H5("Contracts", className="card-title"),
                    html.H2(id="num-contracts", children="--"),
                ])
            ])
        ], width=3)
    ], className="mb-4")


# App layout
app.layout = dbc.Container([
    create_navbar(),
    
    html.H2("Real-Time Options Volatility Surface Analysis", className="mb-4"),
    
    create_controls(),
    create_metrics_cards(),
    
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("3D Volatility Surface"),
                dbc.CardBody([
                    dcc.Graph(id="surface-3d")
                ])
            ])
        ], width=12)
    ], className="mb-4"),
    
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Volatility Smile"),
                dbc.CardBody([
                    dcc.Graph(id="smile-plot")
                ])
            ])
        ], width=6),
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Term Structure"),
                dbc.CardBody([
                    dcc.Graph(id="term-structure")
                ])
            ])
        ], width=6)
    ], className="mb-4"),
    
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Greeks - Delta"),
                dbc.CardBody([
                    dcc.Graph(id="greeks-delta")
                ])
            ])
        ], width=6),
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Greeks - Gamma"),
                dbc.CardBody([
                    dcc.Graph(id="greeks-gamma")
                ])
            ])
        ], width=6)
    ], className="mb-4"),
    
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Greeks - Vega"),
                dbc.CardBody([
                    dcc.Graph(id="greeks-vega")
                ])
            ])
        ], width=6),
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Greeks - Theta"),
                dbc.CardBody([
                    dcc.Graph(id="greeks-theta")
                ])
            ])
        ], width=6)
    ], className="mb-4"),
    
    dcc.Store(id="data-store"),
    dcc.Interval(
        id="interval-component",
        interval=60000,  # Update every 60 seconds
        n_intervals=0,
        disabled=True
    )
    
], fluid=True)


@app.callback(
    [Output("data-store", "data"),
     Output("num-contracts", "children")],
    [Input("load-button", "n_clicks")],
    [State("symbol-input", "value"),
     State("data-source", "value"),
     State("spot-input", "value"),
     State("num-strikes", "value"),
     State("num-expirations", "value")]
)
def load_data(n_clicks, symbol, data_source, spot, num_strikes, num_expirations):
    """Load options data."""
    if n_clicks is None:
        return None, "--"
    
    try:
        if data_source == "mock":
            fetcher.source = "yahoo"  # Use yahoo as base, but generate mock
            data = fetcher.fetch(
                symbol or "SPY",
                mock=True,
                spot=spot or 100.0,
                num_strikes=num_strikes or 20,
                num_expirations=num_expirations or 5
            )
        else:
            fetcher.source = data_source
            data = fetcher.fetch(symbol or "SPY", mock=False)
        
        # Calculate IVs
        data = iv_calc.calculate_iv_from_dataframe(data)
        
        # Store globally
        global current_data, current_symbol
        current_data = data
        current_symbol = symbol or "SPY"
        
        return data.to_dict("records"), len(data)
        
    except Exception as e:
        return None, f"Error: {str(e)}"


@app.callback(
    [Output("surface-3d", "figure"),
     Output("smile-plot", "figure"),
     Output("term-structure", "figure"),
     Output("atm-iv", "children"),
     Output("risk-reversal", "children"),
     Output("butterfly", "children")],
    [Input("data-store", "data"),
     Input("model-type", "value")]
)
def update_plots(data_dict, model_type):
    """Update all plots when data changes."""
    if data_dict is None:
        empty_fig = go.Figure()
        empty_fig.add_annotation(
            text="Load data to see visualizations",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )
        return empty_fig, empty_fig, empty_fig, "--", "--", "--"
    
    try:
        data = pd.DataFrame(data_dict)
        
        # 3D Surface
        fig_3d = visualizer.plot_surface_3d(data, title=f"{current_symbol} Volatility Surface")
        
        # Smile curves
        fig_smile = visualizer.plot_smile_curves(data, title=f"{current_symbol} Volatility Smile")
        
        # Term structure
        fig_term = visualizer.plot_term_structure(data, title=f"{current_symbol} Volatility Term Structure")
        
        # Calculate metrics
        skew_df = analytics_module.calculate_smile_skew(data)
        if len(skew_df) > 0:
            atm_iv = f"{skew_df['atm_iv'].mean():.2%}"
            risk_rev = skew_df['risk_reversal'].mean()
            risk_rev_str = f"{risk_rev:.4f}" if pd.notna(risk_rev) else "--"
            butterfly = skew_df['butterfly'].mean()
            butterfly_str = f"{butterfly:.4f}" if pd.notna(butterfly) else "--"
        else:
            atm_iv = "--"
            risk_rev_str = "--"
            butterfly_str = "--"
        
        return fig_3d, fig_smile, fig_term, atm_iv, risk_rev_str, butterfly_str
        
    except Exception as e:
        empty_fig = go.Figure()
        empty_fig.add_annotation(
            text=f"Error: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )
        return empty_fig, empty_fig, empty_fig, "--", "--", "--"


@app.callback(
    [Output("greeks-delta", "figure"),
     Output("greeks-gamma", "figure"),
     Output("greeks-vega", "figure"),
     Output("greeks-theta", "figure")],
    [Input("data-store", "data")]
)
def update_greeks(data_dict):
    """Update Greeks plots."""
    if data_dict is None:
        empty_fig = go.Figure()
        empty_fig.add_annotation(
            text="Load data to see Greeks",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )
        return empty_fig, empty_fig, empty_fig, empty_fig
    
    try:
        data = pd.DataFrame(data_dict)
        
        # Calculate Greeks
        greeks_df = analytics_module.calculate_greeks_grid(data)
        
        if len(greeks_df) == 0:
            empty_fig = go.Figure()
            empty_fig.add_annotation(
                text="No valid Greeks data",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
            return empty_fig, empty_fig, empty_fig, empty_fig
        
        # Plot each Greek
        fig_delta = visualizer.plot_greeks_grid(
            greeks_df, greek_col="delta", title="Delta"
        )
        fig_gamma = visualizer.plot_greeks_grid(
            greeks_df, greek_col="gamma", title="Gamma"
        )
        fig_vega = visualizer.plot_greeks_grid(
            greeks_df, greek_col="vega", title="Vega"
        )
        fig_theta = visualizer.plot_greeks_grid(
            greeks_df, greek_col="theta", title="Theta"
        )
        
        return fig_delta, fig_gamma, fig_vega, fig_theta
        
    except Exception as e:
        empty_fig = go.Figure()
        empty_fig.add_annotation(
            text=f"Error: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )
        return empty_fig, empty_fig, empty_fig, empty_fig


if __name__ == "__main__":
    print("\n" + "="*60)
    print("Options Volatility Surface Analyzer - Web Dashboard")
    print("="*60)
    print("\nStarting server on http://127.0.0.1:8050")
    print("Press Ctrl+C to stop\n")
    
    app.run_server(debug=True, host="127.0.0.1", port=8050)
