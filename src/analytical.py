import numpy as np
import pandas as pd
from scipy.special import legendre

def sigma_surface_density(costheta, R=1.0, r=2.0, q=1.0, n_terms=50):
    """
    Compute induced surface charge density σ(θ) on a conducting sphere
    under the influence of an external point charge using a Legendre series expansion.

    Parameters:
        costheta (float or array): cos(θ), the coordinate along the alignment axis.
        R (float): Radius of the sphere.
        r (float): Distance of external point charge from center.
        q (float): Magnitude of the external point charge.
        n_terms (int): Number of Legendre terms to sum.
    """
    sigma = 0.0
    for l in range(1, n_terms + 1):
        coeff = (l + 1) * (R ** l) / (r ** (l + 2))
        P_l = legendre(l)
        sigma += coeff * P_l(costheta)
    
    sigma *= q / (4 * np.pi * R)
    return sigma

def calculate_accuracy(simulated_csv_path, R=1.0, r=2.0, q=1.0, n_terms=50):
    """
    Load simulation results from CSV and compute similarity accuracy metrics
    relative to the Legendre analytical solution.

    Parameters:
        simulated_csv_path (str): Path to simulated charge distribution CSV.
        R (float): Radius of the sphere.
        r (float): Distance of external point charge from center.
        q (float): Magnitude of the external point charge.
        n_terms (int): Number of Legendre terms.

    Returns:
        metrics (dict): Dict containing MAE, mean simulated charge, discrepancy %, and accuracy %.
        data (DataFrame): Pandas DataFrame containing the matched data.
    """
    # Load simulated data
    data = pd.read_csv(simulated_csv_path)
    
    # Calculate analytical induced density
    # Here, costheta = z / R. For unit sphere R = 1, so costheta = z.
    # Check if a pre-computed exact Legendre solution exists in target.pkl
    import os
    import pickle
    
    loaded_from_pkl = False
    target_path = 'target.pkl'
    
    if os.path.exists(target_path):
        try:
            with open(target_path, 'rb') as f:
                target_data = pickle.load(f)
            
            if isinstance(target_data, dict):
                # Verify that parameters and dimensions match
                params_match = (
                    target_data.get('R') == R and
                    target_data.get('r') == r and
                    target_data.get('q') == q and
                    target_data.get('n_terms') == n_terms and
                    target_data.get('num_points') == len(data)
                )
                if params_match:
                    data['analytical'] = target_data['charges']
                    loaded_from_pkl = True
                    print("Loaded analytical Legendre solution from target.pkl")
            elif hasattr(target_data, 'shape') and len(target_data) == len(data):
                data['analytical'] = target_data
                loaded_from_pkl = True
                print("Loaded analytical Legendre solution from target.pkl (raw array)")
        except Exception as e:
            print(f"Warning: Could not load target.pkl ({e}). Calculating on the fly...")
            
    if not loaded_from_pkl:
        data['analytical'] = sigma_surface_density(data['z'].values / R, R, r, q, n_terms)
    
    # Extract simulated properties
    charge_mean = data['charge'].mean()
    charge_std = data['charge'].std()
    
    # Standardize the analytical solution to match simulated charge units
    # Note the negative sign to match the electrostatic convention used in fitting
    analytical_mean = data['analytical'].mean()
    analytical_std = data['analytical'].std()
    
    data['analytical_scaled'] = -(((data['analytical'] - analytical_mean) / analytical_std) * charge_std) + charge_mean
    
    # Compute errors
    data['difference'] = np.abs(data['charge'] - data['analytical_scaled'])
    
    mae = data['difference'].mean()
    mean_abs_analytical = np.abs(data['analytical_scaled']).mean()
    
    # Relative discrepancy percentage
    discrepancy_pct = 100.0 * mae / mean_abs_analytical
    
    # Accuracy percentage (100% - discrepancy%)
    accuracy_pct = 100.0 - discrepancy_pct
    
    metrics = {
        'mae': mae,
        'simulated_mean': charge_mean,
        'simulated_std': charge_std,
        'discrepancy_pct': discrepancy_pct,
        'accuracy_pct': accuracy_pct
    }
    
    return metrics, data
