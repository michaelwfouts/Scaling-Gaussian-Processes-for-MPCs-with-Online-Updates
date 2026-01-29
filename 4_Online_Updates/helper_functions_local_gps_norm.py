import time
import pandas as pd
import numpy as np
from datetime import datetime
from scipy.optimize import minimize
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.cluster import KMeans
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

import time # For time-related functions like sleep
import numpy as np # For numerical operations, especially with arrays
from collections import deque # For efficiently storing a history of readings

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

# Function to normalize a point based on saved normalization parameters
def normalize_point(point, norm_params):
    """Normalize a point [valve, h1, h2] using the stored normalization parameters."""
    normalized = []
    feature_names = ['Valve Percentage Trimmed', 'Height Tank 1', 'Height Tank 2']
    for i, feature in enumerate(feature_names):
        min_val = norm_params[feature]['min']
        max_val = norm_params[feature]['max']
        normalized.append((point[i] - min_val) / (max_val - min_val))
    return np.array(normalized)

# Function to calculate weights based on distance to centroids
def calculate_weights(point, centroids):
    distances = np.linalg.norm(centroids - point, axis=1)**2 # Power of 2 is hyperparameter chosen based on how quickly you want to move from one GP to the next
    weights = 1 / (distances + 1e-8)  # Add small epsilon to avoid division by zero
    return weights / np.sum(weights)

# Function to make a weighted prediction
# def weighted_predict(point, gp_models, centroids):
#     weights = calculate_weights(point, centroids)
#     predictions = np.array([gp.predict(point, return_std=True)[0] for gp in gp_models])
#     weighted_pred = np.sum(weights * predictions)
#     return weighted_pred

# Function to make a weighted prediction
def weighted_predict(point, gp_models, centroids):
    """
    Returns weighted mean prediction and weighted uncertainty.
    
    Args:
        point: Input point (shape: 1, 3)
        gp_models: List of trained GP models
        centroids: Cluster centroids
        
    Returns:
        tuple: (weighted_mean, weighted_std)
    """
    weights = calculate_weights(point, centroids)
    
    # Get predictions and uncertainties from all models
    predictions = []
    uncertainties = []
    
    for gp in gp_models:
        pred, std = gp.predict(point, return_std=True)
        predictions.append(pred[0])  # Extract scalar from (1,) array
        uncertainties.append(std[0])  # Extract scalar from (1,) array
    
    predictions = np.array(predictions)
    uncertainties = np.array(uncertainties)
    
    # Compute weighted mean
    weighted_pred = np.sum(weights * predictions)
    
    # Compute weighted uncertainty (law of total variance)
    # Var(X) = E[Var(X|Z)] + Var(E[X|Z])
    weighted_var_component1 = np.sum(weights * (uncertainties ** 2))
    weighted_var_component2 = np.sum(weights * ((predictions - weighted_pred) ** 2))
    weighted_std = np.sqrt(weighted_var_component1 + weighted_var_component2)
    
    return weighted_pred, weighted_std

# Function to find the closest centroid
def closest_centroid(point, centroids):
    distances = np.linalg.norm(centroids - point, axis=1)
    closest_index = np.argmin(distances)
    return closest_index

# Function to make a prediction using the closest GP model
def closest_predict(point, gp_models, centroids):
    closest_index = closest_centroid(point, centroids)
    closest_gp = gp_models[closest_index]
    prediction, std = closest_gp.predict(point, return_std=True)
    return prediction, std

class MPCController:
    """
    A Model Predictive Control (MPC) implementation for a simulated cascaded tank system.
    """
    def __init__(self, model_tank1, model_tank2, centroids, setpoint, Np, Nc, Q2, R, time_step, normalization_params=None):
        """
        Initializes the MPC controller.
        
        Args:
            model_tank1 (callable): Trained model for Tank 1.
            model_tank2 (callable): Trained model for Tank 2.
            centroids (np.ndarray): Cluster centroids for localized GPs.
            setpoint (float): The target height for Tank 2 in inches.
            Np (int): Prediction horizon.
            Nc (int): Control horizon.
            Q2 (float): Penalty weight for Tank 2 height error.
            R (float): Penalty weight for control effort.
            time_step (float): The simulation time step in seconds.
            normalization_params (dict): Parameters for input normalization.
        """
        self.model_tank1 = model_tank1
        self.model_tank2 = model_tank2
        self.centroids = centroids
        self.normalization_params = normalization_params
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
            
            # Normalize the point if normalization parameters are provided
            if self.normalization_params is not None:
                normalized_point = normalize_point([u_scalar, h1, h2], self.normalization_params)
                input_dh1 = np.array([normalized_point])
                input_dh2 = np.array([normalized_point])
            else:
                input_dh1 = np.array([[u_scalar, h1, h2]])
                input_dh2 = np.array([[u_scalar, h1, h2]])
            
            # Use return_std=True to get the standard deviation of the prediction
            dh1_dt, dh1_std = closest_predict(input_dh1, self.model_tank1, self.centroids)
            dh2_dt, dh2_std = closest_predict(input_dh2, self.model_tank2, self.centroids)
            
            h1_next = h1 + self.time_step * dh1_dt[0]
            h2_next = h2 + self.time_step * dh2_dt[0]

            # h1_next = h1 + self.time_step * dh1_dt
            # h2_next = h2 + self.time_step * dh2_dt

            state_trajectory[i + 1] = [h1_next, h2_next]
            uncertainty_trajectory[i + 1] = [dh1_std[0], dh2_std[0]]
            # uncertainty_trajectory[i + 1] = [dh1_std, dh2_std]
            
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

def normalize_data_for_clustering(df, normalization_params=None):
    """
    Normalize input features to [0, 1] range for clustering and GP training.
    
    Args:
        df (pd.DataFrame): DataFrame containing raw features.
        normalization_params (dict, optional): Pre-computed normalization parameters.
                                               If None, parameters are calculated from df.
    
    Returns:
        tuple: (normalized_df, normalization_params)
    """
    df = df.copy()
    features_to_normalize = ['Valve Percentage Trimmed', 'Height Tank 1', 'Height Tank 2']
    
    if normalization_params is None:
        normalization_params = {}
        for feature in features_to_normalize:
            min_val = df[feature].min()
            max_val = df[feature].max()
            normalization_params[feature] = {'min': min_val, 'max': max_val}
    
    # Apply normalization
    for feature in features_to_normalize:
        min_val = normalization_params[feature]['min']
        max_val = normalization_params[feature]['max']
        df[feature + '_normalized'] = (df[feature] - min_val) / (max_val - min_val)
    
    return df, normalization_params

# --- Retraining Function ---
def retrain_gp_models(current_session_data, historical_data_path, gp_dh1_old, gp_dh2_old, centroids, normalization_params):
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
        centroids (np.ndarray): Current cluster centroids.
        normalization_params (dict): Normalization parameters for features.

    Returns:
        tuple: Newly trained gp_dh1, gp_dh2 models, and updated centroids.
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
        return gp_dh1_old, gp_dh2_old, centroids
    
    # 4. Normalize data using saved normalization parameters
    combined_data, _ = normalize_data_for_clustering(combined_data, normalization_params)
    
    # 5. Additional filtering for localized GP models
    df_training = combined_data.copy()

    # Set number of clusters
    num_of_clusters = len(centroids)

    # Apply k-means clustering using normalized features
    X = df_training[['Valve Percentage Trimmed_normalized', 'Height Tank 1_normalized', 'Height Tank 2_normalized']]

    kmeans = KMeans(n_clusters=num_of_clusters, random_state=42)
    df_training['cluster'] = kmeans.fit_predict(X)

    # Get cluster centroids (these will be in normalized space)
    centroids = kmeans.cluster_centers_

    # Separate data into clustered dataframes
    clusters = [df_training[df_training['cluster'] == i] for i in range(num_of_clusters)]
    
    # 6. Fit the models
    try:
        # Function to create and train a Gaussian Process model
        def train_gp(X, y):
            kernel = Matern(nu=0.5)
            gp = GaussianProcessRegressor(kernel=kernel, 
                                        n_restarts_optimizer=10, 
                                        random_state=42)
            gp.fit(X.values, y.values)
            return gp

        # Setup to Train Gaussian Process models for each cluster
        gp_models_dh1 = []

        # Train the GP clusters for dh1 using normalized features
        for i, cluster in enumerate(clusters):
            print(f"\nTraining Gaussian Process for Cluster {i+1}")
            
            X = cluster[['Valve Percentage Trimmed_normalized', 'Height Tank 1_normalized', 'Height Tank 2_normalized']]
            y = cluster['dHeight_Tank1_dt']

            gp = train_gp(X, y)
            gp_models_dh1.append(gp)

        # Setup to Train Gaussian Process models for each cluster
        gp_models_dh2 = []

        # Train the GP clusters for dh2 using normalized features
        for i, cluster in enumerate(clusters):
            print(f"\nTraining Gaussian Process for Cluster {i+1}")

            X = cluster[['Valve Percentage Trimmed_normalized', 'Height Tank 1_normalized', 'Height Tank 2_normalized']]
            y = cluster['dHeight_Tank2_dt']

            gp = train_gp(X, y)
            gp_models_dh2.append(gp)
        print("✅ Models successfully retrained!")
        return gp_models_dh1, gp_models_dh2, centroids
    
    except Exception as e:
        print(f"❌ Error during GP model fitting: {e}. Returning old models.")
        return gp_dh1_old, gp_dh2_old, centroids

