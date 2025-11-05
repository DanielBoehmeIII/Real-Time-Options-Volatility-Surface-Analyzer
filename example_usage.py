"""
Example Usage Script
Demonstrates basic functionality of the Options Volatility Surface Analyzer.
"""

from fetch_data import OptionsDataFetcher
from iv_calc import IVCalculator
from surface_fit import VolatilitySurfaceFitter
from visualize import VolatilitySurfaceVisualizer
from analytics import VolatilityAnalytics

def main():
    print("="*60)
    print("Options Volatility Surface Analyzer - Example Usage")
    print("="*60)
    
    # 1. Fetch Options Data
    print("\n1. Fetching options data...")
    fetcher = OptionsDataFetcher()
    data = fetcher.fetch("SPY", mock=True, spot=100.0, num_strikes=20, num_expirations=5)
    print(f"   ✓ Loaded {len(data)} options contracts")
    
    # 2. Calculate Implied Volatilities
    print("\n2. Calculating implied volatilities...")
    calc = IVCalculator(risk_free_rate=0.05)
    data = calc.calculate_iv_from_dataframe(data)
    valid_ivs = data['impliedVolatility'].notna().sum()
    print(f"   ✓ Calculated {valid_ivs} implied volatilities")
    print(f"   Average IV: {data['impliedVolatility'].mean():.2%}")
    
    # 3. Fit Volatility Surface
    print("\n3. Fitting volatility surface (SABR model)...")
    fitter = VolatilitySurfaceFitter(model_type='sabr')
    results = fitter.fit_surface(data)
    print(f"   ✓ Fitted {len(results)} expiration(s)")
    for exp, result in list(results.items())[:2]:
        print(f"   {exp}: α={result['alpha']:.4f}, β={result['beta']:.4f}, "
              f"MAE={result['mae']:.6f}")
    
    # 4. Calculate Analytics
    print("\n4. Calculating analytics...")
    analytics = VolatilityAnalytics()
    
    # Smile skew
    skew = analytics.calculate_smile_skew(data)
    if len(skew) > 0:
        print(f"   ✓ Smile skew metrics calculated")
        print(f"   Average ATM IV: {skew['atm_iv'].mean():.2%}")
        if skew['risk_reversal'].notna().any():
            print(f"   Average Risk Reversal: {skew['risk_reversal'].mean():.4f}")
    
    # Greeks
    greeks = analytics.calculate_greeks_grid(data)
    print(f"   ✓ Calculated Greeks for {len(greeks)} options")
    print(f"   Average Delta: {greeks['delta'].mean():.4f}")
    print(f"   Average Gamma: {greeks['gamma'].mean():.6f}")
    print(f"   Average Vega: {greeks['vega'].mean():.4f}")
    
    # 5. Visualize (optional - uncomment to show plots)
    print("\n5. Creating visualizations...")
    viz = VolatilitySurfaceVisualizer()
    
    # Uncomment to display plots:
    # fig_3d = viz.plot_surface_3d(data, title="SPY Volatility Surface")
    # fig_3d.show()
    
    # fig_smile = viz.plot_smile_curves(data, title="SPY Volatility Smile")
    # fig_smile.show()
    
    print("   ✓ Visualization functions ready (plots commented out)")
    
    print("\n" + "="*60)
    print("Example completed successfully!")
    print("="*60)
    print("\nNext steps:")
    print("  - Run 'python dashboard.py' for web interface")
    print("  - Open 'analyze_surface.ipynb' for detailed analysis")
    print("  - Modify this script to use real data sources")

if __name__ == "__main__":
    main()
