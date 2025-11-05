# Real-Time Options Volatility Surface Analyzer

A comprehensive quantitative finance tool for analyzing options volatility surfaces, designed for quant research teams. This tool ingests options chain data, computes implied volatilities, fits volatility surface models (SABR and SVI), and provides interactive visualizations and analytics.

## Features

- **Multi-Source Data Ingestion**: Support for Polygon.io, Yahoo Finance, and mock CSV data
- **Implied Volatility Calculation**: Black-Scholes based IV computation with numerical optimization
- **Volatility Surface Fitting**: SABR and SVI model calibration
- **Interactive Visualizations**: 3D surfaces, smile curves, term structures using Plotly
- **Analytics**: Smile skew metrics, volatility shifts, Greeks estimation grids
- **Web Dashboard**: Lightweight Dash interface for real-time analysis
- **Educational Notebook**: Comprehensive Jupyter notebook with mathematical foundations

## Installation

### Prerequisites

- Python 3.8+
- pip package manager

### Setup

1. Clone or navigate to the project directory:
```bash
cd "Real-Time Options Volatility Surface Analyzer"
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Optional: API Keys

For live data feeds:
- **Polygon.io**: Sign up at [polygon.io](https://polygon.io) and set your API key:
  ```python
  fetcher = OptionsDataFetcher(source="polygon", api_key="YOUR_API_KEY")
  ```

- **Yahoo Finance**: No API key required (free, but rate-limited)

## Quick Start

### 1. Basic Usage (Mock Data)

```python
from fetch_data import OptionsDataFetcher
from iv_calc import IVCalculator
from visualize import VolatilitySurfaceVisualizer

# Fetch mock options data
fetcher = OptionsDataFetcher()
data = fetcher.fetch("SPY", mock=True, spot=100.0, num_strikes=20, num_expirations=5)

# Calculate implied volatilities
calc = IVCalculator(risk_free_rate=0.05)
data = calc.calculate_iv_from_dataframe(data)

# Visualize
viz = VolatilitySurfaceVisualizer()
fig = viz.plot_surface_3d(data, title="SPY Volatility Surface")
fig.show()
```

### 2. Real Data (Yahoo Finance)

```python
fetcher = OptionsDataFetcher(source="yahoo")
data = fetcher.fetch("AAPL", mock=False)
data = calc.calculate_iv_from_dataframe(data)
```

### 3. Surface Fitting

```python
from surface_fit import VolatilitySurfaceFitter

# Fit SABR model
fitter = VolatilitySurfaceFitter(model_type='sabr')
results = fitter.fit_surface(data)

print("Calibration Results:")
for exp, result in results.items():
    print(f"{exp}: α={result['alpha']:.4f}, β={result['beta']:.4f}")
```

### 4. Analytics

```python
from analytics import VolatilityAnalytics

analytics = VolatilityAnalytics()

# Calculate smile skew
skew = analytics.calculate_smile_skew(data)
print(skew)

# Calculate Greeks
greeks = analytics.calculate_greeks_grid(data)
print(greeks.head())
```

### 5. Web Dashboard

```bash
python dashboard.py
```

Then open your browser to `http://127.0.0.1:8050`

### 6. Jupyter Notebook

```bash
jupyter notebook analyze_surface.ipynb
```

## Project Structure

```
.
├── fetch_data.py          # Options chain data fetching (Polygon/Yahoo/CSV)
├── iv_calc.py            # Black-Scholes IV calculation
├── surface_fit.py        # SABR and SVI model fitting
├── visualize.py          # Plotly visualizations
├── analytics.py          # Skew metrics, vol shifts, Greeks
├── dashboard.py          # Dash web dashboard
├── analyze_surface.ipynb # Educational notebook with math
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## Modules

### `fetch_data.py`

**OptionsDataFetcher**: Fetches options chain data from multiple sources.

**Methods:**
- `fetch()`: Main method to get options data
- `fetch_yahoo()`: Yahoo Finance integration
- `fetch_polygon()`: Polygon.io integration
- `fetch_csv()`: Load from CSV file
- `generate_mock_data()`: Generate synthetic options data for testing

### `iv_calc.py`

**IVCalculator**: Computes implied volatility from option prices.

**Methods:**
- `black_scholes_price()`: Calculate theoretical option price
- `implied_volatility()`: Extract IV from market price (Brent's method or Newton-Raphson)
- `calculate_iv_from_dataframe()`: Batch IV calculation
- `calculate_greeks()`: Compute option Greeks (delta, gamma, vega, theta, rho)

### `surface_fit.py`

**SABRModel**: Stochastic Alpha Beta Rho model for volatility smile.
**SVIModel**: Stochastic Volatility Inspired parameterization.
**VolatilitySurfaceFitter**: Fits surfaces across multiple expirations.

**Methods:**
- `fit()`: Calibrate model parameters to observed IVs
- `predict()`: Generate implied volatilities for given strikes

### `visualize.py`

**VolatilitySurfaceVisualizer**: Creates interactive Plotly visualizations.

**Methods:**
- `plot_surface_3d()`: 3D volatility surface
- `plot_smile_curves()`: Volatility smile for multiple expirations
- `plot_term_structure()`: IV vs. time to expiration
- `plot_greeks_grid()`: Heatmap of Greeks
- `plot_surface_contour()`: 2D contour plot

### `analytics.py`

**VolatilityAnalytics**: Computes quantitative metrics.

**Methods:**
- `calculate_smile_skew()`: Risk reversal, butterfly, put-call skew
- `calculate_vol_shifts()`: Before/after event volatility changes
- `calculate_greeks_grid()`: Greeks for all options
- `calculate_skew_over_time()`: Time series of skew metrics

## Mathematical Foundations

### Black-Scholes Model

Call option price:
$$C(S, K, T, r, \sigma) = S \cdot N(d_1) - K e^{-rT} \cdot N(d_2)$$

where:
- $d_1 = \frac{\ln(S/K) + (r + \sigma^2/2)T}{\sigma\sqrt{T}}$
- $d_2 = d_1 - \sigma\sqrt{T}$

### SABR Model

Forward rate dynamics:
$$dF_t = \alpha_t F_t^{\beta} dW_1$$
$$d\alpha_t = \nu \alpha_t dW_2$$

See `analyze_surface.ipynb` for detailed mathematical derivations.

### SVI Model

Total variance:
$$w(k) = a + b\left(\rho(k-m) + \sqrt{(k-m)^2 + \sigma^2}\right)$$

where $k = \ln(K/F)$ is log-moneyness.

## Analytics Metrics

### Smile Skew

- **Risk Reversal**: $\sigma_{OTM Call} - \sigma_{OTM Put}$
- **Butterfly**: $\frac{\sigma_{OTM Call} + \sigma_{OTM Put}}{2} - \sigma_{ATM}$
- **Put-Call Skew**: Average difference between put and call IV at similar moneyness

### Greeks

- **Delta** ($\Delta$): Price sensitivity
- **Gamma** ($\Gamma$): Delta sensitivity
- **Vega** ($\nu$): Volatility sensitivity
- **Theta** ($\Theta$): Time decay
- **Rho** ($\rho$): Interest rate sensitivity

## Example Workflows

### 1. Analyze Current Market Conditions

```python
# Fetch current data
fetcher = OptionsDataFetcher(source="yahoo")
data = fetcher.fetch("SPY")
data = calc.calculate_iv_from_dataframe(data)

# Analyze skew
analytics = VolatilityAnalytics()
skew = analytics.calculate_smile_skew(data)
print(f"Current Risk Reversal: {skew['risk_reversal'].mean():.4f}")

# Visualize
viz.plot_smile_curves(data).show()
```

### 2. Compare Models

```python
# Fit both models
sabr_fitter = VolatilitySurfaceFitter(model_type='sabr')
svi_fitter = VolatilitySurfaceFitter(model_type='svi')

sabr_results = sabr_fitter.fit_surface(data)
svi_results = svi_fitter.fit_surface(data)

# Compare fit quality
for exp in sabr_results.keys():
    sabr_mae = sabr_results[exp]['mae']
    svi_mae = svi_results[exp]['mae']
    print(f"{exp}: SABR MAE={sabr_mae:.6f}, SVI MAE={svi_mae:.6f}")
```

### 3. Monitor Volatility Shifts

```python
# Before event
data_before = fetcher.fetch("SPY")

# After event (re-fetch)
data_after = fetcher.fetch("SPY")

# Calculate shifts
shifts = analytics.calculate_vol_shifts(data_before, data_after)
print(shifts[['iv_change', 'iv_change_pct']].describe())
```

## Performance Considerations

- **IV Calculation**: Brent's method is robust but slower than Newton-Raphson for large datasets
- **Surface Fitting**: Differential evolution is global but can be slow; consider using initial parameter estimates
- **Real-Time Updates**: Mock data is instant; live data depends on API rate limits

## Limitations

- Black-Scholes assumes constant volatility (used for IV extraction, not pricing)
- SABR/SVI are approximations; may not fit all market conditions
- Live data feeds subject to rate limits and availability
- Greeks assume Black-Scholes dynamics (may differ in reality)

## Future Enhancements

- [ ] Heston stochastic volatility model
- [ ] Local volatility models
- [ ] Real-time streaming data integration
- [ ] Portfolio Greeks aggregation
- [ ] Historical backtesting
- [ ] Automated trading signals
- [ ] Database integration for historical surfaces

## Contributing

This is a quant research tool. Suggestions for improvements:
- Additional volatility models
- Better calibration algorithms
- More data sources
- Performance optimizations

## License

This project is for educational and research purposes.

## References

- Black, F., & Scholes, M. (1973). The pricing of options and corporate liabilities.
- Hagan, P. S., et al. (2002). Managing smile risk. Wilmott Magazine.
- Gatheral, J., & Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces.

## Contact

For questions or issues, please refer to the code documentation or the Jupyter notebook for detailed explanations.

---

**Built for Quantitative Research Teams** | *Professional-grade options volatility analysis*
