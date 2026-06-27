import numpy as np
import pandas as pd

class SphereSimulation:
    def __init__(self, dr=2.0, num_points=10000, data=None):
        """
        Simulation of induced charge distribution on a unit sphere (R = 1)
        under the influence of an external point charge on the Z-axis.
        
        Parameters:
            dr (float): Distance of external point charge from the center (dr > 1).
            num_points (int): Number of discretization points on the sphere.
            data (DataFrame): Optional pre-existing data containing 'x', 'y', 'z', and 'charge'.
        """
        self.dr = dr
        self.num_points = num_points
        self.epsilon = 1e-8  # Small value to avoid division by zero
        self.potential_values = {}
        
        if data is None:
            self.vec = self._generate_points_on_sphere(self.num_points)
            self.char = np.zeros((self.num_points, 1))
        else:
            self.vec = data[['x', 'y', 'z']].values
            self.char = data['charge'].values.reshape(-1, 1)
            self.num_points = len(self.vec)
            
        self.iterations_done = 0
        
        # External charge at (0, 0, dr) with magnitude 10000 (1e4)
        self.point = {"X": 0.0, "Y": 0.0, "Z": float(self.dr), "Charge": 1e4}
        
        # Distance from external charge to each point on the sphere surface
        self.point_dis = np.sqrt(
            (self.vec[:, 0] - self.point['X'])**2 + 
            (self.vec[:, 1] - self.point['Y'])**2 + 
            (self.vec[:, 2] - self.point['Z'])**2
        ) + self.epsilon
        self.point_dis = self.point_dis.reshape(-1, 1)
        
        # Pairwise distance matrix between all points on the sphere
        # dispoints[i, j] is the Euclidean distance between point i and point j
        self.dis_points = np.sqrt(
            np.sum((self.vec[:, np.newaxis, :] - self.vec[np.newaxis, :, :])**2, axis=2)
        )

    def _generate_points_on_sphere(self, n_points):
        """
        Generate uniformly distributed points on a unit sphere surface
        using Fibonacci lattice mapping.
        """
        indices = np.arange(0, n_points, dtype=float) + 0.5
        phi = np.arccos(1 - 2 * indices / n_points)
        theta = np.pi * (1 + 5**0.5) * indices
        
        x = np.cos(theta) * np.sin(phi)
        y = np.sin(theta) * np.sin(phi)
        z = np.cos(phi)
        
        return np.column_stack([x, y, z])

    def calculate_potential(self):
        """
        Calculate total potential energy on the sphere's surface.
        V_total = sum(q_i * Q_ext / d_ext_i) + sum_{i < j} (q_i * q_j / d_ij)
        """
        # Potential due to the external charge
        potential = np.sum(self.char / self.point_dis) * self.point['Charge']
        
        # Potential due to self-interaction between surface charges
        i, j = np.triu_indices(self.num_points, k=1)
        interaction_potential = np.sum(
            self.char[i].flatten() * self.char[j].flatten() / self.dis_points[i, j]
        )
        potential += interaction_potential
        return potential

    def calculate_charge_gradient(self, reg_param):
        """
        Compute gradient of potential energy at each point on the sphere surface.
        Used directionally for charge relaxation (gradient descent).
        """
        gradient = np.zeros((self.num_points, 1))
        # Contribution from external charge
        gradient += self.point['Charge'] / self.point_dis
        
        # Contribution from self-interaction terms
        with np.errstate(divide='ignore'):
            interaction_term = self.char.T / self.dis_points
        # Set diagonal to 0 since a point charge doesn't interact with itself
        np.fill_diagonal(interaction_term, 0)
        
        gradient += np.sum(interaction_term, axis=1, keepdims=True)
        # L2 Regularization term to limit extreme charge values
        gradient += self.char * reg_param
        # Center the gradient to ensure net charge remains zero (neutral sphere constraint)
        gradient -= np.mean(gradient)
        return gradient

    def fit_charge(self, iterations=10, reg_param=0.1, learning_rate=0.01, print_every=10):
        """
        Run the relaxation optimization loop using gradient descent to find
        equilibrium charge distribution on the sphere surface.
        """
        potential = self.calculate_potential()
        print(f"Initial Potential: {potential:.6f}")
        
        for i in range(self.iterations_done, self.iterations_done + iterations):
            grads = self.calculate_charge_gradient(reg_param)
            self.char -= learning_rate * grads
            
            if i % print_every == 0 or i == (self.iterations_done + iterations - 1):
                prev_potential = potential
                potential = self.calculate_potential()
                self.potential_values[i] = potential
                change = prev_potential - potential
                grad_norm = np.linalg.norm(grads)
                print(f"Iteration {i:3d} | Potential: {potential:12.4f} | Change: {change:12.4f} | Gradient Norm: {grad_norm:12.4f}")
                
        self.iterations_done += iterations
        print(f"Final Potential after {self.iterations_done} iterations: {potential:.6f}")

    def save_charge_distribution(self, filepath='charge_distribution.csv'):
        """
        Save the simulation results to a CSV file.
        """
        df = pd.DataFrame(np.hstack([self.vec, self.char]), columns=['x', 'y', 'z', 'charge'])
        df.to_csv(filepath, index=False)
        print(f"Saved charge distribution to {filepath}")
