import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import differential_evolution, minimize
from scipy.special import kv, gamma as gamma_func
import itertools
import heapq


class KernelFunctions:
    """Kernel functions class"""
    
    @staticmethod
    def squared_exponential(X1, X2, sigma_sq, length_scale):
        """
        Squared exponential kernel function (RBF kernel)
        K_SE(x_i, x_j) = σ² * exp(-||x_i - x_j||² / (2 * l²))
        """
        distances_squared = cdist(X1, X2, 'sqeuclidean')
        K = sigma_sq * np.exp(-distances_squared / (2 * length_scale**2))
        return K
    
    @staticmethod
    def matern(X1, X2, sigma_sq, length_scale, nu=1.5):
        """
        Matérn kernel function
        nu: smoothness parameter; common values are 0.5, 1.5, and 2.5
        """
        distances = cdist(X1, X2, 'euclidean')
        distances = np.maximum(distances, 1e-10)  # avoid division by zero
        
        if nu == 0.5:
            # reduces to the exponential kernel
            K = sigma_sq * np.exp(-distances / length_scale)
        elif nu == 1.5:
            sqrt3_d = np.sqrt(3) * distances / length_scale
            K = sigma_sq * (1 + sqrt3_d) * np.exp(-sqrt3_d)
        elif nu == 2.5:
            sqrt5_d = np.sqrt(5) * distances / length_scale
            K = sigma_sq * (1 + sqrt5_d + (5 * distances**2) / (3 * length_scale**2)) * np.exp(-sqrt5_d)
        else:
            # general Matérn kernel
            scaled_dist = np.sqrt(2 * nu) * distances / length_scale
            K = sigma_sq * (2**(1-nu) / gamma_func(nu)) * (scaled_dist**nu) * kv(nu, scaled_dist)
            K[distances == 0] = sigma_sq  # diagonal elements
        
        return K


class ScoringFunctions:
    """Scoring functions class"""
    
    @staticmethod
    def energy_score(samples, y, beta=1.0):
        """
        Compute the Energy Score
        
        Parameters:
            samples: sample data, shape (m, n_locations)
            y: observed data, shape (n_locations,)
            beta: exponent parameter, usually 1.0
        
        Returns:
            energy_score: scalar value
            term1: first term
            term2: second term
        """
        m = 50
        
        # First term: 2/m * Σ||x_j - y||^β
        d1 = np.linalg.norm(samples - y[None, :], axis=1) ** beta
        term1 = (2.0 / m) * np.sum(d1)
        
        # Second term: 1/(m(m-1)) * ΣΣ||x_j - x_k||^β (j≠k)
        D = cdist(samples, samples)
        sum_dist = np.sum(D ** beta) - np.sum(np.diag(D ** beta))
        term2 = (1.0 / (m * (m - 1))) * sum_dist
        
        return term1 - term2, term1, term2
    
    @staticmethod
    def variogram_score(samples, y, locations, p=1.0, weight_type='exp', bandwidth=None):
        """
        Compute the Variogram Score
        
        S_V^(p)(P^θ, y) := Σ w_ij (|y_i - y_j|^p - E[|X_i - X_j|^p])^2
        
        Parameters:
            samples: sample data, shape (m, n_locations)
            y: observed data, shape (n_locations,)
            locations: site coordinates, shape (n_locations, 2)
            p: exponent parameter
            weight_type: weight type ('uniform', 'inverse', 'exp', 'gaussian')
            bandwidth: bandwidth parameter (used for exp and gaussian weights)
        
        Returns:
            variogram_score: scalar value
        """
        n = y.shape[0]
        
        # Compute the distance matrix between sites
        distances = cdist(locations, locations, 'euclidean')
        
        # Compute the weight matrix based on distance
        if weight_type == 'uniform':
            # Uniform weights (all site pairs are equally important)
            weights = np.ones((n, n)) / (n * (n - 1))
            np.fill_diagonal(weights, 0)
            
        elif weight_type == 'inverse':
            # Inverse-distance weights: w_ij = 1/d_ij (closer pairs receive larger weights)
            weights = 1.0 / (distances + 1e-10)  # avoid division by zero
            np.fill_diagonal(weights, 0)
            weights = weights / np.sum(weights)  # normalise
            
        elif weight_type == 'exp':
            # Negative exponential weights: w_ij = exp(-d_ij/h)
            if bandwidth is None:
                # Use the median distance as the default bandwidth
                bandwidth = np.median(distances[distances > 0])
            weights = np.exp(-distances / bandwidth)
            np.fill_diagonal(weights, 0)
            weights = weights / np.sum(weights)
            
        elif weight_type == 'gaussian':
            # Gaussian weights: w_ij = exp(-d_ij^2/(2*h^2))
            if bandwidth is None:
                bandwidth = np.median(distances[distances > 0])
            weights = np.exp(-distances**2 / (2 * bandwidth**2))
            np.fill_diagonal(weights, 0)
            weights = weights / np.sum(weights)
            
        else:
            raise ValueError(f"Unknown weight type: {weight_type}")
        
        # Compute pairwise differences in the observations |y_i - y_j|^p
        y_diff = np.abs(y[:, None] - y[None, :]) ** p
        
        # Compute the expected pairwise differences in the samples E[|X_i - X_j|^p]
        # Optimisation: use matrix operations rather than loops
        expected_diff = np.zeros((n, n))
        for i in range(n):
            for j in range(i+1, n):  # only compute the upper triangle
                diff_ij = np.abs(samples[:, i] - samples[:, j]) ** p
                expected_diff[i, j] = np.mean(diff_ij)
                expected_diff[j, i] = expected_diff[i, j]  # symmetric matrix
        
        # Compute the variogram score
        score = np.sum(weights * (y_diff - expected_diff) ** 2)
        
        return score


class GPBCSampler:
    """Max-and-Smooth Gaussian Process Distribution model"""
    
    def __init__(self, locations, n_samples=1, jitter=1e-6, seed=42):
        """
        Initialize the MGPD model
        
        Parameters:
            locations: location coordinates, shape (n_locations, 2)
            n_samples: number of samples
            jitter: regularisation term
            seed: random seed
        """
        self.locations = locations
        self.n_locations = locations.shape[0]
        self.n_samples = n_samples
        self.jitter = jitter
        self.seed = seed
        
        np.random.seed(seed)
        
        self.mean_vector = np.zeros(self.n_locations)
        self.kernel_functions = KernelFunctions()
        self.scoring_functions = ScoringFunctions()
    
    def generate_samples(self, sigma_squared, length_scale, sigma, gamma, 
                        kernel_type='squared_exponential', nu=1.5):
        """
        Generate MGPD samples
        
        Parameters:
            sigma_squared: GP covariance amplitude
            length_scale: GP correlation length
            sigma: Box-Cox scale parameter
            gamma: Box-Cox shape parameter
            kernel_type: kernel type ('squared_exponential' or 'matern')
            nu: smoothness parameter of the Matérn kernel
        
        Returns:
            samples: shape (n_samples, n_locations)
        """
        # Select the kernel function
        if kernel_type == 'squared_exponential':
            covariance_matrix = self.kernel_functions.squared_exponential(
                self.locations, self.locations, sigma_squared, length_scale
            )
        elif kernel_type == 'matern':
            covariance_matrix = self.kernel_functions.matern(
                self.locations, self.locations, sigma_squared, length_scale, nu
            )
        else:
            raise ValueError(f"Unknown kernel type: {kernel_type}")
        
        # Add regularisation
        covariance_with_jitter = covariance_matrix + self.jitter * np.eye(self.n_locations)
        '''
        # Sample from the Gaussian process
        T_samples = np.random.multivariate_normal(
            self.mean_vector, covariance_with_jitter, size=self.n_samples
        )
        '''
        
        # Eigen-decompose the covariance matrix: C = Q Λ Q^T, C^{1/2} = Q Λ^{1/2} Q^T
        eigvals, eigvecs = np.linalg.eigh(covariance_with_jitter)
        # Numerical stabilisation: avoid negative eigenvalues
        eigvals_clipped = np.clip(eigvals, a_min=0.0, a_max=None)
        sqrt_cov = eigvecs @ np.diag(np.sqrt(eigvals_clipped)) @ eigvecs.T  # (n_locations, n_locations)
        
        # Generate a fixed set of standard normal samples Z ~ N(0, I), shape (n_samples, n_locations)
        Z = np.random.normal(loc=0.0, scale=1.0, size=(self.n_samples, self.n_locations))
        
        # Obtain the new T: T = C^{1/2} * Z^T (implemented as T = Z @ C^{1/2})
        T_samples = Z @ sqrt_cov  # (n_samples, n_locations)
        
        # If a non-zero mean is needed, add self.mean_vector here:
        # T_samples = T_samples + self.mean_vector[None, :]
        
        # Generate perturbation terms
        E_samples = np.random.exponential(scale=1.0, size=(self.n_samples, self.n_locations))

        # Compute X0 = E + T - MAX(T)
        X0_samples = E_samples + T_samples - np.max(T_samples, axis=1, keepdims=True)
        
        # Box-Cox transformation: X = σ * (exp(γ*X₀) - 1) / γ
        X_samples = sigma * (np.exp(gamma * X0_samples) - 1) / gamma
        
        return X_samples


class GPBCOptimizer:
    """GPBC model parameter optimizer"""
    
    def __init__(self, model, observations_list, score_type='energy', 
                 score_weights=None, kernel_type='squared_exponential', nu=1.5,
                 variogram_weight_type='exp', variogram_bandwidth=None):
        """
        Initialize the optimizer
        
        Parameters:
            model: MGPDModel instance
            observations_list: list of observations, each element has shape (n_locations,)
            score_type: score type ('energy', 'variogram', or 'weighted')
            score_weights: weights for each scoring function when score_type='weighted' [alpha1, alpha2]
            kernel_type: Kernel type
            nu: Matérn kernel parameter
            variogram_weight_type: weight type for the Variogram Score
                                  ('uniform', 'inverse', 'exp', 'gaussian')
            variogram_bandwidth: bandwidth parameter for the Variogram Score (None means automatic selection)
        """
        self.model = model
        self.observations_list = observations_list
        self.n_days = len(observations_list)
        self.score_type = score_type
        self.kernel_type = kernel_type
        self.nu = nu
        self.variogram_weight_type = variogram_weight_type
        self.variogram_bandwidth = variogram_bandwidth
        
        if score_type == 'weighted':
            self.score_weights = score_weights if score_weights is not None else [0.5, 0.5]
        else:
            self.score_weights = None
    
    def compute_total_score(self, params):
        """
        Compute the total score (sum of scores across multiple days)
        
        Parameters:
            params: [sigma_squared, length_scale, sigma, gamma]
        
        Returns:
            total_score: sum of scores across all days
        """
        sigma_squared, length_scale, sigma, gamma = params
        
        # Parameter validity check
        if sigma_squared <= 0 or length_scale <= 0 or sigma <= 0 or gamma <= 0:
            return 1e10
        
        try:
            samples = self.model.generate_samples(
                sigma_squared, length_scale, sigma, gamma,
                kernel_type=self.kernel_type, nu=self.nu
            )
            
            # Compute the score for each day and accumulate
            total_score = 0.0
            
            for day_idx, observation in enumerate(self.observations_list):
                if self.score_type == 'energy':
                    score, _, _ = self.model.scoring_functions.energy_score(
                        samples, observation, beta=1.0
                    )
                elif self.score_type == 'variogram':
                    score = self.model.scoring_functions.variogram_score(
                        samples, observation, self.model.locations, p=1.0,
                        weight_type=self.variogram_weight_type,
                        bandwidth=self.variogram_bandwidth
                    )
                elif self.score_type == 'weighted':
                    # Weighted combination
                    energy_score, _, _ = self.model.scoring_functions.energy_score(
                        samples, observation, beta=1.0
                    )
                    variogram_score = self.model.scoring_functions.variogram_score(
                        samples, observation, self.model.locations, p=1.0,
                        weight_type=self.variogram_weight_type,
                        bandwidth=self.variogram_bandwidth
                    )
                    score = (self.score_weights[0] * energy_score + 
                            self.score_weights[1] * variogram_score)
                else:
                    raise ValueError(f"Unknown score type: {self.score_type}")
                
                total_score += score
            
            return total_score
            
        except Exception as e:
            print(f"Computation failed: {e}")
            return 1e10
    
    def optimize_differential_evolution(self, bounds, maxiter=10, popsize=10):
        """Optimize using the differential evolution algorithm"""
        print("\nRunning global optimization with differential evolution...")
        print(f"Number of observation days: {self.n_days}")
        print(f"Score type: {self.score_type}")
        if self.score_type == 'weighted':
            print(f"Score weights: Energy={self.score_weights[0]:.2f}, Variogram={self.score_weights[1]:.2f}")
        if self.score_type in ['variogram', 'weighted']:
            print(f"Variogram weight type: {self.variogram_weight_type}")
            if self.variogram_bandwidth is not None:
                print(f"Variogram bandwidth: {self.variogram_bandwidth:.2f}")
        print(f"Kernel type: {self.kernel_type}")
        
        result = differential_evolution(
            self.compute_total_score,
            bounds,
            seed=self.model.seed,
            maxiter=maxiter,
            popsize=popsize,
            disp=True,
            workers=1
        )
        
        return result
    
    def optimize_nelder_mead(self, initial_params, maxiter=10):
        """Optimize locally using the Nelder-Mead algorithm"""
        print("\nRunning local optimization with Nelder-Mead...")
        
        result = minimize(
            self.compute_total_score,
            x0=initial_params,
            method='Nelder-Mead',
            options={
                'maxiter': maxiter,
                'xatol': 1e-4,
                'fatol': 1e-4,
                'disp': True
            }
        )
        
        return result
    
    def grid_search_top_k(self, bounds, step=0.1, k=10, max_evals=20000):
        """
        Grid/random search for optimal parameters
        
        Parameters:
            bounds: parameter bounds
            step: grid step size
            k: return the top k optimal points
            max_evals: maximum number of evaluations
        
        Returns:
            top_k_results: [(score, params), ...]
        """
        print("\n" + "=" * 60)
        print(f"Grid/random search (step size={step}, Top {k})")
        print("=" * 60)
        
        # Build the parameter grid
        param_ranges = [np.arange(b[0], b[1] + 1e-9, step) for b in bounds]
        
        total_combinations = 1
        for r in param_ranges:
            total_combinations *= len(r)
        
        print(f"Total number of parameter combinations: {total_combinations:,.0f}")
        
        # Use a heap to maintain the top-k results
        top_k_heap = []

        def evaluate_and_update(params):
            score = self.compute_total_score(params)
            if len(top_k_heap) < k:
                heapq.heappush(top_k_heap, (-score, tuple(params)))
            elif score < -top_k_heap[0][0]:
                heapq.heapreplace(top_k_heap, (-score, tuple(params)))
        
        if total_combinations <= max_evals:
            print(f"Running full grid search ({total_combinations:,.0f} points)...")
            for i, params_tuple in enumerate(itertools.product(*param_ranges)):
                params = np.array(params_tuple)
                evaluate_and_update(params)
                if (i + 1) % 1000 == 0:
                    print(f"  evaluated {i+1}/{total_combinations} points...")
        else:
            print(f"Too many combinations; running random sampling ({max_evals:,.0f} samples)...")
            for i in range(max_evals):
                random_params = [r[np.random.randint(len(r))] for r in param_ranges]
                evaluate_and_update(np.array(random_params))
                if (i + 1) % 10000 == 0:
                    print(f"  sampled {i+1}/{max_evals} samples...")
        
        # Convert to a sorted list
        sorted_top_k = sorted([(-s, np.array(p)) for s, p in top_k_heap], key=lambda x: x[0])
        
        return sorted_top_k


def main():
    """Main function"""
    
    print("=" * 60)
    print("Step 1: Generate simulated data")
    print("=" * 60)
    
    # Generate location coordinates
    n_locations = 100
    np.random.seed(42)
    longitudes = np.random.uniform(-180, 180, n_locations)
    latitudes = np.random.uniform(-90, 90, n_locations)
    locations = np.column_stack([longitudes, latitudes])
    
    print(f"Generated {n_locations} locations")

    # Create the GPBC sampler
    model = GPBCSampler(locations, n_samples=1, jitter=1e-6, seed=42)

    print("\n" + "=" * 60)
    print("Step 2: Generate multi-day observation data")
    print("=" * 60)
    
    # Generate observations for multiple days (3 days are generated here as an example)
    n_days = 3
    initial_params = [2.0, 1.5, 1.0, 0.5]  # [sigma_squared, length_scale, sigma, gamma]
    
    observations_list = []
    for day in range(n_days):
        samples = model.generate_samples(*initial_params, kernel_type='squared_exponential')
        observation = np.mean(samples, axis=0)  # Use the mean as the observation
        observations_list.append(observation)
    
    print(f"Generated {n_days} days of observation data")
    
    print("\n" + "=" * 60)
    print("Step 3: Compute the initial score")
    print("=" * 60)
    
    # Create the optimizer (different scoring methods and weight types can be selected)
    optimizer = GPBCOptimizer(
        model, 
        observations_list,
        score_type='weighted',  # options: 'energy', 'variogram', 'weighted'
        score_weights=[0.6, 0.4],  # weights for Energy and Variogram
        kernel_type='matern',  # options: 'squared_exponential', 'matern'
        nu=1.5,  # Matérn kernel parameter
        variogram_weight_type='exp',  # Variogram weight type: 'uniform', 'inverse', 'exp', 'gaussian'
        variogram_bandwidth=None  # None means automatic selection (use the median distance)
    )
    
    initial_score = optimizer.compute_total_score(initial_params)
    print(f"Initial parameters: {initial_params}")
    print(f"Initial total score (across {n_days} days): {initial_score:.6f}")
    
    print("\n" + "=" * 60)
    print("Step 4: Parameter optimization")
    print("=" * 60)
    
    # Define parameter bounds
    bounds = [
       (3, 5),      # sigma_squared
       (1, 1.5),        # length_scale
       (0.5, 1),      # sigma
       (0.01, 0.6)      # gamma
    ]
    
    # Differential evolution optimization
    de_result = optimizer.optimize_differential_evolution(bounds, maxiter=200, popsize=10)
    
    print("\nDifferential evolution optimization completed!")
    print(f"Optimal parameters: {de_result.x}")
    print(f"Optimal score: {de_result.fun:.6f}")
    print(f"Improvement: {initial_score - de_result.fun:.6f}")
    
    # Nelder-Mead local optimization
    nm_result = optimizer.optimize_nelder_mead(de_result.x, maxiter=200)
    
    print("\nNelder-Mead optimization completed!")
    print(f"Optimal parameters: {nm_result.x}")
    print(f"Optimal score: {nm_result.fun:.6f}")
    print(f"Further improvement: {de_result.fun - nm_result.fun:.6f}")
    
    # Grid search (optional)
    # top_k_results = optimizer.grid_search_top_k(bounds, step=0.5, k=10, max_evals=10000)
    # print("\nTop 10 optimal parameters from grid search:")
    # for i, (score, params) in enumerate(top_k_results, 1):
    #     print(f"  {i}. Score: {score:.6f} | params: {params}")
    
    print("\n" + "=" * 60)
    print("Optimization completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()