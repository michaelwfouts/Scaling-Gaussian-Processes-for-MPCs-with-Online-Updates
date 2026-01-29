import time
import pandas as pd
import numpy as np
from datetime import datetime
from scipy.optimize import minimize
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.cluster import MiniBatchKMeans

import time # For time-related functions like sleep
import numpy as np # For numerical operations, especially with arrays
from collections import deque # For efficiently storing a history of readings

import torch
import gpytorch
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

class TankSimulator:
    def __init__(self, time_step, initial_height_1_inches, initial_height_2_inches,
                 reading_delay_steps=0,
                 a1=0.10, a2=0.04, A1=11.79, A2=11.79, g=386.1,
                 max_inflow=6.77,
                 noise_mean=None, noise_std=None):
        """
        Initializes the tank simulator, using heights and all other parameters in inches.
        
        Parameters:
        - time_step: The duration of each simulation step in seconds.
        - initial_height_1_inches: The starting height for Tank 1 in inches.
        - initial_height_2_inches: The starting height for Tank 2 in inches.
        - reading_delay_steps: The number of time steps to delay the sensor reading.
        - a1, a2: Cross-sectional areas of the outlet holes (in^2).
        - A1, A2: Cross-sectional areas of the tanks (in^2).
        - g: Acceleration due to gravity (in/s^2).
        - max_inflow: Maximum inflow rate (in^3/s) when valve is fully open.
        - noise_mean: Mean of the normal distribution for sensor noise (None = no noise).
        - noise_std: Standard deviation of the normal distribution for sensor noise (None = no noise).
        """
        self.time_step = time_step
        self.reading_delay_steps = reading_delay_steps
        
        # All physics parameters are now defined in inches
        self.a1 = a1
        self.a2 = a2
        self.A1 = A1
        self.A2 = A2
        self.g = g
        self.max_inflow = max_inflow

        # Noise parameters for sensor readings
        self.noise_mean = noise_mean
        self.noise_std = noise_std

        self.h1 = initial_height_1_inches
        self.h2 = initial_height_2_inches
        
        # Ensure initial physical heights are not negative
        self.h1 = max(0, self.h1)
        self.h2 = max(0, self.h2)

        self.last_percent_open = 0 

        # Initialize a deque to store a history of height readings in inches
        self.height_history = deque(
            [(self.h1, self.h2)] * (self.reading_delay_steps + 1),
            maxlen=self.reading_delay_steps + 1
        )

    def update_state(self):
        """
        Calculates the new physical tank heights based on the last valve input and time elapsed.
        All calculations are now performed using inches.
        """
        # Calculate inflow (q_in) based on the linear valve profile.
        # The valve percentage is normalized from 0-100 to 0-1.
        q_in = self.max_inflow * (self.last_percent_open / 100)
        
        # Calculate outflow from Tank 1 (q_out_1)
        # Using Torricelli's Law: Q = a * sqrt(2gh)
        q_out_1 = self.a1 * np.sqrt(2 * self.g * self.h1) if self.h1 > 0 else 0
        
        # Calculate outflow from Tank 2 (q_out_2)
        q_out_2 = self.a2 * np.sqrt(2 * self.g * self.h2) if self.h2 > 0 else 0
        
        # Calculate the change in height for each tank
        dh1_dt = (q_in - q_out_1) / self.A1
        dh2_dt = (q_out_1 - q_out_2) / self.A2
        
        # Update the physical heights
        self.h1 += dh1_dt * self.time_step
        self.h2 += dh2_dt * self.time_step
        
        # Ensure heights do not fall below zero
        self.h1 = max(0, self.h1)
        self.h2 = max(0, self.h2)

        # After updating the physical state, store the new heights in the history
        self.height_history.append((self.h1, self.h2))

    def read_heights(self):
        """
        Simulates reading from the tank sensors, returning heights in inches.
        Returns the height from the history, simulating a delay.
        Adds sensor noise if noise_mean and noise_std are specified.
        """
        self.update_state() # Always advance the simulation first

        # Get the delayed physical heights in inches from the history
        delayed_h1_in, delayed_h2_in = self.height_history[0]

        # Add noise if both noise_mean and noise_std are specified
        if self.noise_mean is not None and self.noise_std is not None:
            noise_h1 = np.random.normal(self.noise_mean, self.noise_std)
            noise_h2 = np.random.normal(self.noise_mean, self.noise_std)
            delayed_h1_in += noise_h1
            delayed_h2_in += noise_h2
            # Ensure Positive Values
            delayed_h1_in = max(0, delayed_h1_in)
            delayed_h2_in = max(0, delayed_h2_in)

        return delayed_h1_in, delayed_h2_in

    def set_valve_percent(self, percent_open):
        """
        Sets the inlet valve opening percentage.
        The value is clipped to be between 0 and 100.
        """
        self.last_percent_open = max(0, min(percent_open, 100))

class MPCController:
    """
    A Model Predictive Control (MPC) implementation for a simulated cascaded tank system.
    """
    def __init__(self, model_tank1, model_tank2, setpoint, Np, Nc, Q2, R, time_step):
        """
        Initializes the MPC controller.
        
        Args:
            model_tank1 (callable): Trained model for Tank 1.
            model_tank2 (callable): Trained model for Tank 2.
            setpoint (float): The target height for Tank 2 in inches.
            Np (int): Prediction horizon.
            Nc (int): Control horizon.
            Q2 (float): Penalty weight for Tank 2 height error.
            R (float): Penalty weight for control effort.
            time_step (float): The simulation time step in seconds.
        """
        self.model_tank1 = model_tank1
        self.model_tank2 = model_tank2
        self.setpoint = setpoint
        self.Q2 = np.array([[Q2]])
        self.R = np.array([[R]])
        self.Np = Np
        self.Nc = Nc
        self.time_step = time_step
        self.last_valve_percent = 0
        self.predicted_trajectory = None
        self.predicted_uncertainty = None

    def predict_state(self, x, u_sequence):
        """
        Predicts the future state trajectory and its uncertainty.

        Args:
            x (list or np.ndarray): Current state [h1, h2].
            u_sequence (np.ndarray): Control input sequence.

        Returns:
            tuple: Predicted state trajectory and the corresponding uncertainty.
        """
        h1, h2 = x[0], x[1]
        state_trajectory = np.zeros((self.Np + 1, 2))
        uncertainty_trajectory = np.zeros((self.Np + 1, 2))
        
        state_trajectory[0] = [h1, h2]
        uncertainty_trajectory[0] = [0, 0]  # Initial uncertainty is zero
        
        for i in range(self.Np):
            u_val = u_sequence[i] if i < self.Nc else u_sequence[-1]
            u_scalar = u_val.item()
            
            input_dh1 = np.array([[u_scalar, h1, h2]])
            input_dh2 = np.array([[u_scalar, h1, h2]])
            
            # Use return_std=True to get the standard deviation of the prediction
            dh1_dt, dh1_std = self.model_tank1.predict(input_dh1, return_std=True)
            dh2_dt, dh2_std = self.model_tank2.predict(input_dh2, return_std=True)
            
            h1_next = h1 + self.time_step * dh1_dt[0]
            h2_next = h2 + self.time_step * dh2_dt[0]
            
            state_trajectory[i + 1] = [h1_next, h2_next]
            uncertainty_trajectory[i + 1] = [dh1_std[0], dh2_std[0]]
            
            h1, h2 = h1_next, h2_next
        
        return state_trajectory, uncertainty_trajectory

    def cost_function(self, u_sequence, x):
        """
        The cost function to minimize.
        """
        u_sequence = u_sequence.reshape(self.Nc, 1)
        
        # Predict the state trajectory and ignore uncertainty for cost calculation
        state_trajectory, _ = self.predict_state(x, u_sequence)
        
        cost = 0
        for i in range(self.Np):
            h2_diff = state_trajectory[i][1] - self.setpoint
            
            if i < self.Nc:
                u_effort = u_sequence[i]
            else:
                u_effort = u_sequence[-1]
            
            cost += h2_diff**2 * self.Q2[0][0] + u_effort**2 * self.R[0][0]
        # print(cost)
        
        return cost

    def update(self, current_state):
        """
        Calculates and returns the optimal control signal.
        """
        # u_initial_guess = np.full(self.Nc, self.last_valve_percent)
        # u_initial_guess = np.full(self.Nc, 75)
        # Define candidate valve percentages for the initial guess
        candidate_percentages = np.linspace(0, 100, 11)
        
        # Dictionary to store costs for each candidate
        candidate_costs = {}
        
        # 1. Evaluate the cost function for each candidate initial guess
        for percent in candidate_percentages:
            # Create a sequence where all control inputs are the same percentage
            u_candidate = np.full(self.Nc, percent)
            
            # Calculate the cost for this candidate
            cost = self.cost_function(u_candidate, current_state)
            candidate_costs[percent] = cost
        
        # 2. Find the candidate with the lowest cost
        best_initial_guess_percent = min(candidate_costs, key=candidate_costs.get)
        
        # 3. Use the best candidate as the initial guess for the full optimization
        u_initial_guess = np.full(self.Nc, best_initial_guess_percent)

        bounds = [(0, 100)] * self.Nc
        
        result = minimize(
            self.cost_function,
            u_initial_guess,
            args=(current_state,),
            method='SLSQP',
            bounds=bounds
        )

        if result.success:
            optimal_valve_percent = result.x[0]
            self.last_valve_percent = optimal_valve_percent
            
            # Store the predicted trajectory and uncertainty for later printing
            self.predicted_trajectory, self.predicted_uncertainty = self.predict_state(current_state, result.x)
            
            return optimal_valve_percent
        else:
            print("⚠️ MPC optimization failed. Reverting to last successful control signal.")
            return self.last_valve_percent

    def get_uncertainties(self):
        """
        Returns the most recently calculated uncertainty trajectory.
        """
        return self.predicted_uncertainty
    
    def update_setpoint(self, new_setpoint):
        """
        Update setpoint of the controller.  Needed to prevent class data 
        from being erased when the class was recreated for each new setpoint.
        """

        self.setpoint = new_setpoint

    def get_dh_prediction(self, x):
        """
        Returns the most recently calculated dh trajectory.
        """
        h1, h2 = x[0], x[1]
        
        input_dh1 = np.array([[self.last_valve_percent, h1, h2]])
        input_dh2 = np.array([[self.last_valve_percent, h1, h2]])

        dh1_dt = self.model_tank1.predict(input_dh1, return_std=False)
        dh2_dt = self.model_tank2.predict(input_dh2, return_std=False)

        return [dh1_dt[0], dh2_dt[0]]
    
class PIDController:
    def __init__(self, Kp, Ki, Kd, setpoint):
        """
        Initialize the PID controller.
        
        Args:
            Kp (float): Proportional gain
            Ki (float): Integral gain
            Kd (float): Derivative gain
            setpoint (float): Desired value of the controlled variable
        """
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.setpoint = setpoint
        self.integral = 0  # Accumulated integral error
        self.previous_error = 0  # Error from the previous update
    
    def update(self, measured_value, dt):
        """
        Update the PID controller and calculate the control output.
        
        Args:
            measured_value (float): Current value of the controlled variable
            dt (float): Time step since the last update
        
        Returns:
            float: The control output
        """
        # Calculate error (difference between setpoint and measured value)
        error = self.setpoint - measured_value
        
        # Proportional term: proportional to the current error
        P = self.Kp * error
        
        # Integral term: sum of all past errors
        self.integral += error * dt
        I = self.Ki * self.integral
        
        # Derivative term: rate of change of error
        derivative = (error - self.previous_error) / dt
        D = self.Kd * derivative
        
        # Compute the control output by summing P, I, and D terms
        output = P + I + D
        
        # Store the current error for the next iteration
        self.previous_error = error
        
        return output
    
    def update_setpoint(self, new_setpoint):
        """
        Update setpoint of the controller.  Needed to prevent the 
        accumulated error from resetting if a new object is called.
        """

        self.setpoint = new_setpoint


def time_series_data_processing(df):
    # Calculate the time difference between consecutive rows in seconds
    df['time_diff_seconds'] = df['Timestamp'].diff()

    # Limit the Valve % column to a range of 0 to 100
    df['Valve Percentage Trimmed'] = np.clip(df['Valve Percentage'], 0, 100)

    # Calculate the finite difference (rate of change) for both tanks
    df['dHeight_Tank1_dt'] = df['Height Tank 1'].diff() / df['time_diff_seconds']
    df['dHeight_Tank2_dt'] = df['Height Tank 2'].diff() / df['time_diff_seconds']

    # Shift the derivative columns up by one row to align with the states that would have caused that shift
    # Note that with the time delay and the imperfect integration, there are inherent errors in this method
    df['dHeight_Tank1_dt'] = df['dHeight_Tank1_dt'].shift(-1)
    df['dHeight_Tank2_dt'] = df['dHeight_Tank2_dt'].shift(-1)
    df['time_diff_seconds'] = df['time_diff_seconds'].shift(-1)

    # Drop last data point since no derivative and reset indexes
    df = df.drop(df.index[-1])
    df = df.reset_index(drop=True)

    return df

def retrain_gp_models(current_session_data, historical_data_path, gp_dh1_old, gp_dh2_old, num_inducing_points, norm_params=None):
    """
    Retrains the Gaussian Process models by combining historical data with all
    data collected during the current simulation session.
    
    Args:
        current_session_data (pd.DataFrame): DataFrame containing ALL data
                                             collected up to this point in the
                                             current simulation.
        historical_data_path (str): The file path to the long-term data log.
        gp_dh1_old (object): The existing GP model for delta_H1.
        gp_dh2_old (object): The existing GP model for delta_H2.
        num_inducing_points (int): Number of inducing points for sparse GP.
        norm_params (dict): Normalization parameters for features.

    Returns:
        tuple: Newly trained gp_dh1 and gp_dh2 models.
    """
    print("🔄 Preparing data for model retraining...")
    
    # 1. Load historical data from the file
    try:
        df_historical = pd.read_csv(historical_data_path)
        print(f"Loaded {len(df_historical)} rows of historical data.")
        # Process Data
        df_historical = time_series_data_processing(df_historical)
        
        print('Historical Data Points:', len(df_historical))

    except FileNotFoundError:
        print(f"Warning: Historical data file '{historical_data_path}' not found. Retraining will use only new data from this session.")
        df_historical = pd.DataFrame()

    # 2. Clean Current Session Data
    current_session_data = current_session_data.copy()
    current_session_data = time_series_data_processing(current_session_data)
    print('Current Session Data Points:', len(current_session_data))

    # 3. Combine historical and current session data
    combined_data = pd.concat([df_historical, current_session_data], ignore_index=True)
    print(f"Total combined data points for retraining: {len(combined_data)}")

    if len(combined_data) < 2:
        print("Not enough valid data points for retraining after preprocessing. Skipping.")
        return gp_dh1_old, gp_dh2_old

    # 4. Define inputs and outputs for models
    X_train_dh1 = combined_data[['Valve Percentage Trimmed', 'Height Tank 1', 'Height Tank 2']].values
    y_train_dh1 = combined_data['dHeight_Tank1_dt'].values

    X_train_dh2 = combined_data[['Valve Percentage Trimmed', 'Height Tank 1', 'Height Tank 2']].values
    y_train_dh2 = combined_data['dHeight_Tank2_dt'].values
    
    # 5. Fit the models with normalization parameters
    print(f"Starting GP model retraining with {len(X_train_dh1)} data samples...")
    gp_dh1_old = train_sparse_gp_kmeans(X_train_dh1, y_train_dh1, num_inducing_points=num_inducing_points, norm_params=norm_params)
    gp_dh2_old = train_sparse_gp_kmeans(X_train_dh2, y_train_dh2, num_inducing_points=num_inducing_points, norm_params=norm_params)
    print("✅ Models successfully retrained!")
    return gp_dh1_old, gp_dh2_old

class SparseGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, inducing_points):
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        super(SparseGPModel, self).__init__(train_x, train_y, likelihood)
        
        self.mean_module = gpytorch.means.ConstantMean()
        
        # Use Matern 1/2 kernel (equivalent to your nu=0.5)
        base_kernel = gpytorch.kernels.MaternKernel(nu=0.5, ard_num_dims=train_x.shape[-1])
        
        # Create inducing point kernel
        self.covar_module = gpytorch.kernels.InducingPointKernel(
            base_kernel, 
            inducing_points=inducing_points, 
            likelihood=likelihood
        )
    
    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

class GPyTorchWrapper:
    """Wrapper class to make GPyTorch model compatible with sklearn-style predict method"""
    
    def __init__(self, model, likelihood, normalization_params=None):
        self.model = model
        self.likelihood = likelihood
        self.normalization_params = normalization_params
        
        # Set to evaluation mode
        self.model.eval()
        self.likelihood.eval()
    
    def normalize_input(self, X):
        """Normalize input using stored normalization parameters"""
        if self.normalization_params is None:
            return X
        
        X_normalized = X.copy()
        feature_names = ['Valve Percentage Trimmed', 'Height Tank 1', 'Height Tank 2']
        
        for i, feature in enumerate(feature_names):
            min_val = self.normalization_params[feature]['min']
            max_val = self.normalization_params[feature]['max']
            X_normalized[:, i] = (X[:, i] - min_val) / (max_val - min_val)
        
        return X_normalized
    
    def predict(self, X, return_std=False):
        """
        Predict method compatible with your existing code
        
        Args:
            X: Input array of shape (n_samples, n_features)
            return_std: Whether to return standard deviation (for compatibility)
        
        Returns:
            predictions: Array of predictions
            std (optional): Array of standard deviations
        """
        # Handle single sample input (reshape if needed)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        # Normalize input if parameters are available
        X_normalized = self.normalize_input(X)
        
        # Convert to tensor
        X_tensor = torch.FloatTensor(X_normalized)
        
        # Make prediction
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            prediction = self.likelihood(self.model(X_tensor))
            mean = prediction.mean.numpy()
            std = prediction.stddev.numpy()
        
        if return_std:
            return mean, std
        else:
            return mean

def train_sparse_gp_kmeans(X_train, y_train, num_inducing_points=200, training_iter=200, norm_params=None):
    """
    Train a sparse GP with specified number of inducing points, using K-means for robust selection.
    Inputs are normalized to [0, 1] if norm_params are provided.
    
    Args:
        X_train: Training inputs (numpy array or pandas series)
        y_train: Training targets (numpy array or pandas series)
        num_inducing_points: Number of inducing points to use
        training_iter: Number of training iterations
        norm_params: Dictionary with normalization parameters for each feature
    
    Returns:
        wrapped_model: GPyTorchWrapper object with sklearn-compatible predict method
    """
    
    # Convert to numpy if pandas
    if hasattr(X_train, 'values'):
        X_train = X_train.values
    if hasattr(y_train, 'values'):
        y_train = y_train.values

    # 1. CHANGE TO FLOAT64 (Double Precision)
    X_train = X_train.astype(np.float64)
    y_train = y_train.astype(np.float64)

    if y_train.ndim > 1:
        y_train = y_train.flatten()
    
    # Normalize inputs using provided normalization parameters
    X_train_normalized = X_train.copy()
    feature_names = ['Valve Percentage Trimmed', 'Height Tank 1', 'Height Tank 2']
    
    if norm_params is not None:
        for i, feature in enumerate(feature_names):
            min_val = norm_params[feature]['min']
            max_val = norm_params[feature]['max']
            X_train_normalized[:, i] = (X_train[:, i] - min_val) / (max_val - min_val)
        train_x = torch.from_numpy(X_train_normalized).double()
    else:
        train_x = torch.from_numpy(X_train).double()
    
    train_y = torch.from_numpy(y_train).double()
    
    # ... (KMeans fitting) ...
    print(f"Selecting {num_inducing_points} inducing points using K-means...")
    kmeans = MiniBatchKMeans(n_clusters=num_inducing_points, random_state=42, n_init='auto')
    kmeans.fit(X_train_normalized if norm_params is not None else X_train)
    
    # 2. ADD JITTER TO INDUCING POINTS
    # Sometimes KMeans picks identical centers. We add tiny noise to ensure they are distinct.
    centroids = kmeans.cluster_centers_
    centroids += np.random.normal(0, 1e-6, size=centroids.shape) 
    
    inducing_points = torch.from_numpy(centroids).double()
    
    model = SparseGPModel(train_x, train_y, inducing_points)
    
    # 3. CONVERT MODEL TO DOUBLE
    model = model.double() 
    likelihood = model.likelihood.double()
    
    model.train()
    likelihood.train()
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    
    print(f"Training sparse GP with {num_inducing_points} inducing points...")
    
    for i in range(training_iter):
        optimizer.zero_grad()
        try:
            # 4. WRAP IN JITTER CONTEXT
            # This allows GPyTorch to add a bit more diagonal noise if the matrix is unstable
            with gpytorch.settings.cholesky_jitter(float(1e-3)): 
                output = model(train_x)
                loss = -mll(output, train_y)
                loss.backward()
                optimizer.step()
            
            if i % max(1, training_iter // 10) == 0:
                print(f'Iter {i+1}/{training_iter} - Loss: {loss.item():.4f}')
                
        except Exception as e:
            print(f"Warning: Training step {i} encountered an error: {e}")
            break
            
    print("Training completed!")
    return GPyTorchWrapper(model, likelihood, norm_params)

def save_model(wrapper_model, path):
    """
    Saves a GPyTorchWrapper model to a file, including normalization parameters.
    Args:
        wrapper_model: The GPyTorchWrapper object to save.
        path: The file path to save the model to.
    """
    # Create a dictionary to hold all necessary components
    model_state = {
        'model_state_dict': wrapper_model.model.state_dict(),
        'likelihood_state_dict': wrapper_model.likelihood.state_dict(),
        'normalization_params': wrapper_model.normalization_params
    }
    torch.save(model_state, path)
    print(f"Model and normalization params saved to {path}")

def load_model(path):
    """
    Loads a saved GPyTorch model along with normalization parameters.
    Args:
        path: The file path of the saved model.
    Returns:
        A GPyTorchWrapper object with the loaded model and normalization params.
    """
    # Load the full dictionary
    checkpoint = torch.load(path, weights_only=False)

    # 1. Retrieve normalization parameters
    normalization_params = checkpoint.get('normalization_params', None)

    # 2. Retrieve inducing points shape to initialize the model
    # (We need a placeholder for the inducing points to initialize the class, 
    # but the actual values will be overwritten by load_state_dict)
    inducing_points_key = 'covar_module.inducing_points'
    saved_inducing_points = checkpoint['model_state_dict'][inducing_points_key]
    temp_inducing_points = torch.zeros_like(saved_inducing_points).double()
    
    # Create dummy train_x and train_y for model initialization
    dummy_train_x = torch.zeros(1, 3).double()
    dummy_train_y = torch.zeros(1).double()

    # 3. Rebuild the model with dummy training data
    model = SparseGPModel(dummy_train_x, dummy_train_y, temp_inducing_points)
    likelihood = model.likelihood
    
    # Convert model to double precision
    model = model.double()
    likelihood = likelihood.double()

    # 4. Load parameters
    model.load_state_dict(checkpoint['model_state_dict'])
    likelihood.load_state_dict(checkpoint['likelihood_state_dict'])

    # 5. Wrap and return with normalization parameters
    wrapped = GPyTorchWrapper(model, likelihood, normalization_params)
    print(f"Model loaded from {path}")
    if normalization_params is not None:
        print("Normalization parameters loaded:")
        for feature, params in normalization_params.items():
            print(f"  {feature}: min={params['min']:.4f}, max={params['max']:.4f}")
    return wrapped