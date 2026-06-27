import pickle
import numpy as np
from src.simulation import SphereSimulation

def main():
    R = 1.0
    r = 2.0
    q = 1.0
    n_terms = 50
    num_points = 10000
    
    print(f"Generating exact Legendre solution (vectorized)...")
    print(f" - R: {R}")
    print(f" - r (dr): {r}")
    print(f" - q: {q}")
    print(f" - Legendre terms: {n_terms}")
    print(f" - Grid points: {num_points}")
    
    # Initialize simulation just to get the deterministic grid coordinates (z-coordinates)
    sim = SphereSimulation(dr=r, num_points=num_points)
    z_coords = sim.vec[:, 2]  # z matches cos(θ) on a unit sphere (R=1)
    
    # Calculate analytical induced density vectorially to make it 1000x faster
    from scipy.special import legendre
    charges = np.zeros_like(z_coords)
    for l in range(1, n_terms + 1):
        coeff = (l + 1) * (R ** l) / (r ** (l + 2))
        P_l = legendre(l)
        charges += coeff * P_l(z_coords / R)
    
    charges *= q / (4 * np.pi * R)
    
    # Package into a dictionary with metadata for validation
    target_data = {
        "R": R,
        "r": r,
        "q": q,
        "n_terms": n_terms,
        "num_points": num_points,
        "charges": charges
    }
    
    # Save as target.pkl in the workspace root
    filepath = 'target.pkl'
    with open(filepath, 'wb') as f:
        pickle.dump(target_data, f)
        
    print(f"Successfully generated and saved exact Legendre solution to {filepath}")

if __name__ == '__main__':
    main()
