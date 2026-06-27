# Induced Electric Charge Distribution on a Conducting Sphere

This repository provides a modular, reproducible Python framework to simulate, visualize, and verify the induced surface charge density $\sigma(\theta)$ on an isolated neutral conducting sphere under the influence of an external point charge.

Using a numerical relaxation algorithm (gradient descent) and comparing it against the exact analytical Legendre series solution, we achieve a relative discrepancy error of **close to 3%** (over 97% similarity accuracy) under optimized hyperparameters.

---

## 1. Physical Background & Analytical Solution

When an external point charge $q$ is placed at a distance $r$ from the center of an isolated neutral conducting sphere of radius $R$ (where $r > R$), the free charges inside the conductor redistribute themselves. In electrostatic equilibrium:
1. The interior of the sphere becomes field-free ($E = 0$).
2. The surface of the sphere becomes an equipotential surface.
3. The total charge of the isolated sphere remains zero (neutrality constraint).

### Theoretical Charge Density
Using the method of image charges or solving Laplace's equation with boundary conditions via spherical harmonics, the exact induced surface charge density $\sigma(\theta)$ can be expressed as a Legendre series expansion:

$$\sigma(\theta) = \frac{q}{4\pi R} \sum_{l=1}^{\infty} (l+1) \frac{R^l}{r^{l+2}} P_l(\cos\theta)$$

where:
* $P_l(x)$ is the $l$-th order Legendre polynomial.
* $\theta$ is the polar angle measured from the Z-axis (the axis passing through the center of the sphere and the external charge).
* $q$ is the magnitude of the external charge.
* $R$ is the sphere radius, and $r$ is the distance to the point charge.

---

## 2. Numerical Simulation & Relaxation Approach

To simulate this process numerically, we discretize the surface of the sphere and model the charge redistribution as an energy minimization problem.

### Surface Discretization
We distribute $N$ point charges (typically $N = 10,000$) uniformly on the surface of a unit sphere ($R=1$) using a deterministic **Fibonacci lattice mapping** to ensure uniform spherical coverage without polar crowding:

$$\phi_i = \arccos\left(1 - \frac{2(i + 0.5)}{N}\right), \quad \theta_i = \pi \left(1 + \sqrt{5}\right) (i + 0.5) \quad \text{for } i = 0, 1, \dots, N-1$$

### Energy Formulation
Each grid point $i$ is assigned a charge fraction $q_i$. The total electrostatic potential energy $U$ of the system is the sum of interaction energies with the external point charge $Q_{\text{ext}}$ and the mutual self-interactions of the surface charges:

$$U(\mathbf{q}) = \sum_{i=1}^{N} \frac{q_i Q_{\text{ext}}}{d_{\text{ext}, i}} + \sum_{1 \le i < j \le N} \frac{q_i q_j}{d_{ij}}$$

where:
* $d_{\text{ext}, i}$ is the Euclidean distance from the external charge to point $i$.
* $d_{ij}$ is the Euclidean distance between surface points $i$ and $j$.

### Gradient Descent & Constraints
To reach electrostatic equilibrium, we minimize the potential energy $U(\mathbf{q})$ using gradient descent. The gradient of the potential energy with respect to $q_i$ is equivalent to the electrostatic potential $V_i$ at point $i$:

$$g_i = \frac{\partial U}{\partial q_i} = \frac{Q_{\text{ext}}}{d_{\text{ext}, i}} + \sum_{j \neq i} \frac{q_j}{d_{ij}}$$

To enforce the physical constraints:
1. **Neutrality Constraint ($\sum q_i = 0$):** We project the gradient onto the constraint subspace by subtracting the mean gradient:
   $$\tilde{g}_i = g_i - \frac{1}{N} \sum_{j=1}^{N} g_j$$
2. **Regularization:** An $L_2$ regularization term ($\frac{1}{2} \lambda \|\mathbf{q}\|^2$) is added to smooth out numerical artifacts and avoid extreme localized charge spikes:
   $$\tilde{g}_i \leftarrow \tilde{g}_i + \lambda q_i$$

The charge updates are then computed using the learning rate $\alpha$:

$$q_i \leftarrow q_i - \alpha \tilde{g}_i$$

---

## 3. Verification & Accuracy Metrics

To verify the simulation, the relaxed charges $q_i$ are compared against the Legendre series solution. Because the simulation uses arbitrary charge units, we scale the analytical solution to match the standard deviation and mean of the simulated charge distribution:

$$\sigma_{\text{scaled}}(\theta) = -\left( \frac{\sigma(\theta) - \mu_{\text{analytical}}}{\text{std}_{\text{analytical}}} \cdot \text{std}_{\text{simulated}} \right) + \mu_{\text{simulated}}$$

We evaluate the quality of the fit using:
1. **Mean Absolute Error (MAE):**
   $$\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} |q_i - \sigma_{\text{scaled}}(\theta_i)|$$
2. **Relative Discrepancy (Error %):**
   $$\text{Error } \% = 100 \times \frac{\text{MAE}}{\frac{1}{N} \sum | \sigma_{\text{scaled}}(\theta_i) |}$$
3. **Similarity Accuracy Score %:**
   $$\text{Accuracy } \% = 100\% - \text{Error } \%$$

### Experimental Results
By tuning the relaxation hyperparameters (iterations, learning rate $\alpha$, and regularization parameter $\lambda$), the simulation achieves a **relative discrepancy error of close to 3%** (97% accuracy). 

A typical optimized training run involves a multi-stage relaxation learning rate schedule (e.g., beginning with a higher learning rate like $\alpha = 2 \times 10^{-5}$ and finishing with fine-tuning runs at $\alpha = 1 \times 10^{-6}$ with $\lambda = 10.0$ to ensure smooth convergence).

---

## 4. Installation & Setup

1. **Clone the repository and install requirements:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Precompute the analytical target (Optional but recommended to speed up verification):**
   ```bash
   python -m src.generate_target
   ```
   This generates a `target.pkl` file containing the exact 50-term Legendre series solution mapped to the 10,000 grid points.

3. **Run the Notebook:**
   Open [experiment.ipynb](file:///r:/Coding/Projects/Electric%20Charge%20Distribution/experiment.ipynb) in Jupyter to run the interactive relaxation training, tune parameters, and view the 3D charge density plots.

---

## 5. Output Visualizations

The experiment produces several output plots inside the `plots/` directory:
* **`potential_relaxation.png`**: The potential energy decreasing monotonically and converging.
* **`simulated_vs_analytical.png`**: A 1-D Z-axis cross-section comparison showing the simulation points aligning perfectly with the theoretical Legendre curve.
* **`charge_distribution_3d.png`**: 3D scatter plot of the sphere showing charge density (intensity) mapping.
* **`charge_distribution_3d_interactive.html`**: A fully interactive 3D web model of the sphere using Plotly.
