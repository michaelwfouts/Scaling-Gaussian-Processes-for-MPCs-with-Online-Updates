import pandas as pd
# from datetime import datetime
from scipy.optimize import minimize
# from sklearn.metrics.pairwise import pairwise_kernels
# from sklearn.cluster import KMeans

import time # For time-related functions like sleep
import numpy as np # For numerical operations, especially with arrays
# from collections import deque # For efficiently storing a history of readings

from src import FoKLRoutines

def read_from_serial(ser):
    """
    Reads data from the serial port and parses it into PWM and analog values.
    
    Args:
    ser (serial.Serial): An open serial port object.
    
    Returns:
    tuple: A tuple containing (pwm_value, analog_value), or (None, None) if no valid data is available.
    
    This function does the following:
    1. Checks if there's data available to read from the serial port.
    2. If data is available, it reads a line, decodes it from bytes to a UTF-8 string, and removes any whitespace.
    3. Splits the line into two parts using a comma as the separator.
    4. If there are exactly two parts, it attempts to convert them to integers.
    5. If successful, it returns the two values as a tuple.
    6. If any step fails (no data, wrong format, can't convert to int), it returns (None, None).
    """
    # Flush the input buffer to discard old data
    ser.reset_input_buffer()

    while ser.in_waiting <= 0:
        time.sleep(0.1)
    if ser.in_waiting > 0:
        analog_value_1 = None
        analog_value_2 = None
        while analog_value_1 == None and analog_value_2 == None:
            line = ser.readline().decode('utf-8').strip()  # Read and decode the line
            parts = line.split(',')  # Split the line into PWM and analog values
            if len(parts) == 2:
                try:
                    analog_value_1 = int(parts[0])
                    analog_value_2 = int(parts[1])
                except ValueError:
                    pass
        return analog_value_1, analog_value_2
    return None, None

def send_pwm_value(ser, value, sleep_time = 0):
    """
    Sends a PWM value to the Arduino through the serial port.
    
    Args:
    ser (serial.Serial): An open serial port object.
    value (int): The PWM value to send. Should be between 0 and 255, inclusive.
    
    This function does the following:
    1. Checks if the provided value is within the valid PWM range (0-255).
    2. If valid, it converts the value to a string, adds a newline character, 
       encodes it to bytes, and sends it over the serial connection.
    3. Waits for a short period (0.1 seconds) to ensure the Arduino has time to process the sent value.
    
    Note: This function does not return anything or provide feedback if the value is out of range.
    It silently fails if the value is invalid.
    """
    # Clip the value between 1 and 255
    value = max(1, min(value, 255))
    ser.flushInput() # This is the critical function to ensure the most up to date data is recieved and input
    ser.write(f"{value}\n".encode()) # Send the PWM value followed by a newline character
    ser.flush()
    time.sleep(sleep_time)  # Small delay to ensure Arduino has time to process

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
        
        state_trajectory[0] = [h1, h2]
        
        for i in range(self.Np):
            u_val = u_sequence[i] if i < self.Nc else u_sequence[-1]
            u_scalar = u_val.item()
            
            # h1 = np.clip(h1, self.model_tank1.minmax[1][0], self.model_tank1.minmax[1][1])
            # h2 = np.clip(h2, self.model_tank2.minmax[2][0], self.model_tank2.minmax[2][1])

            input_dh1 = np.array([[u_scalar, (h1 - 229), (h2 - 203)]])
            input_dh2 = np.array([[u_scalar, (h1 - 229), (h2 - 203)]])
            
            # Use return_std=True to get the standard deviation of the prediction
            dh1_dt = self.model_tank1.evaluate(inputs=input_dh1, clean = True, ReturnBounds=False, SingleInstance=True)
            dh2_dt = self.model_tank2.evaluate(inputs=input_dh2, clean = True, ReturnBounds=False, SingleInstance=True)

            h1_next = h1 + self.time_step * (dh1_dt.item() + (self.valve_constant * (u_scalar-79)**self.valve_exp - self.h1_constant * (h1 - 229)**0.5))
            h2_next = h2 + self.time_step * (dh2_dt.item() + (self.h1_constant * (h1 - 229)**0.5 - self.h2_constant * (h2 - 203)**0.5))
            
            # Prevent out of bounds numbers from optimization problem
            h1_next = max(h1_next, 230)
            h2_next = max(h2_next, 204)

            h1_next = min(h1_next, 600)
            h2_next = min(h2_next, 800)

            state_trajectory[i + 1] = [h1_next, h2_next]
            
            h1, h2 = h1_next, h2_next
        
        return state_trajectory

    def cost_function(self, u_sequence, x):
        """
        The cost function to minimize.
        """
        u_sequence = u_sequence.reshape(self.Nc, 1)
        
        # Predict the state trajectory and ignore uncertainty for cost calculation
        state_trajectory = self.predict_state(x, u_sequence)
        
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
        candidate_percentages = np.linspace(80, 255, 11)
        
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

        bounds = [(80, 255)] * self.Nc
        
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
            self.predicted_trajectory = self.predict_state(current_state, result.x)
            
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


def correct_truncated_sensor_value(current_value, previous_value):
    """
    Corrects truncated sensor values from Arduino.
    
    When the Arduino transmits a three-digit sensor reading but transmission is 
    interrupted, the value may be truncated to 1 or 2 digits. This function 
    reconstructs the most likely original value by replacing the missing digits 
    of the previous reading and comparing nearby candidates.
    
    Args:
        current_value (int): The (possibly truncated) value received from Arduino
        previous_value (int): The last valid sensor reading
        
    Returns:
        int: The corrected 3-digit value
        
    Examples:
        >>> correct_truncated_sensor_value(57, 450)
        457
        >>> correct_truncated_sensor_value(9, 345)
        349
        >>> correct_truncated_sensor_value(250, 200)
        250
    """
    # If value already has 3 or more digits, return as is
    if current_value >= 100 or previous_value == None:
        return current_value
    
    if current_value < 10:  # 1 digit
        # Replace the last digit of previous_value with current_value
        base = (previous_value // 10) * 10 + current_value
        candidates = [base - 10, base, base + 10]
    else:  # 2 digits (10-99)
        # Replace the last 2 digits of previous_value with current_value
        base = (previous_value // 100) * 100 + current_value
        candidates = [base - 100, base, base + 100]
    
    # Filter out negative values and find the closest to previous_value
    candidates = [c for c in candidates if c >= 0]
    corrected_value = min(candidates, key=lambda x: abs(x - previous_value))
    
    return corrected_value


def linearize_pwm_to_cv(pid_output):
    """
    Linearizes and saturates PID output to valid Control Valve (CV) PWM range.
    
    Maps the PID controller output to the operating range of the control valve:
    - Fully closed valve: PWM = 80
    - Fully open valve: PWM = 255
    
    Args:
        pid_output (float): Raw output from the PID controller
        
    Returns:
        int: PWM value saturated to [80, 255] range
        
    Examples:
        >>> linearize_pwm_to_cv(50)
        80
        >>> linearize_pwm_to_cv(150)
        150
        >>> linearize_pwm_to_cv(300)
        255
    """
    # Saturate the output to the valid CV range [80, 255]
    pwm_value = max(80, min(pid_output, 255))
    
    return int(round(pwm_value))


def convert_arduino_to_inches_tank1(signal):
    """
    Converts Arduino analog signal to water height in inches for Tank 1.
    
    This function performs a linear calibration of the sensor signal to physical height
    using two calibration points to calculate the slope and intercept.
    
    Args:
        signal (int or float): Raw analog signal from Arduino for Tank 1
        
    Returns:
        float: Water height in inches
        
    Example:
        >>> convert_arduino_to_inches_tank1(407, signal_at_0in=100, signal_at_known_height=500, known_height=20)
        10.0
    """
    # Collected Data
    signal_at_0in = 229
    signal_at_top_height = 625
    top_height = 11

    # Calculate slope from the two calibration points
    m = top_height / (signal_at_top_height - signal_at_0in)
    
    # Calculate intercept
    b = -m * signal_at_0in
    
    height_inches = m * signal + b
    
    return height_inches


def convert_arduino_to_inches_tank2(signal):
    """
    Converts Arduino analog signal to water height in inches for Tank 2.
    
    This function performs a linear calibration of the sensor signal to physical height
    using two calibration points to calculate the slope and intercept.
    
    Args:
        signal (int or float): Raw analog signal from Arduino for Tank 2
        
    Returns:
        float: Water height in inches
        
    Example:
        >>> convert_arduino_to_inches_tank2(606, signal_at_0in=100, signal_at_known_height=500, known_height=20)
        20.0
    """
    # Collected Data
    signal_at_0in = 203
    signal_at_top_height = 1023
    top_height = 41

    # Calculate slope from the two calibration points
    m = top_height / (signal_at_top_height - signal_at_0in)
    
    # Calculate intercept
    b = -m * signal_at_0in
    
    height_inches = m * signal + b
    
    return height_inches

def time_series_data_processing(df):
    # Calculate the time difference between consecutive rows in seconds
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    df['time_diff_seconds'] = df['Timestamp'].diff().dt.total_seconds().astype('Int64')

    # Limit the Valve % column to a range of 0 to 100
    # df['Valve Percentage Trimmed'] = np.clip(df['Valve Percentage'], 0, 100)

    # Normalize lowest point to 0
    df['Height Tank 1'] = df['Height Tank 1'] - 229
    df['Height Tank 2'] = df['Height Tank 2'] - 203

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

# --- Retraining Function ---
def retrain_gp_models(current_session_data, historical_data_path, gp_dh1_old, gp_dh2_old):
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
    current_session_data['Timestamp'] = pd.to_datetime(current_session_data['Timestamp'])
    current_session_data = time_series_data_processing(current_session_data)
    print('Current Session Data Points:', len(current_session_data))

    # 3. Combine historical and current session data
    combined_data = pd.concat([df_historical, current_session_data], ignore_index=True)
    print(f"Total combined data points for retraining: {len(combined_data)}")

    if len(combined_data) < 2:
        print("Not enough valid data points for retraining after preprocessing. Skipping.")
        return gp_dh1_old, gp_dh2_old
    
    # New 4. Fit the parameters
    # Define objective function to minimize
    def objective_function(params):
        valve_constant, valve_exp, h1_constant, h2_constant = params
        
        # Integration using forward Euler
        combined_data['phys_dHeight_Tank1_dt'] = valve_constant * (combined_data['PWM Value']-79)**valve_exp - h1_constant * combined_data["Height Tank 1"]**0.5
        combined_data['phys_dHeight_Tank2_dt'] = h1_constant * combined_data["Height Tank 1"]**0.5 - h2_constant * combined_data["Height Tank 2"]**0.5

        # Calculate Mean Squared Error
        mse = np.mean(((combined_data['phys_dHeight_Tank1_dt'] - combined_data['dHeight_Tank1_dt']) ** 2) + ((combined_data['phys_dHeight_Tank2_dt'] - combined_data['dHeight_Tank2_dt']) ** 2))
        return mse

    initial_params = [0.7, 0.5, 0.8, 0.5]
    result = minimize(objective_function, initial_params, method='Nelder-Mead')

    # Extract optimized parameters
    valve_constant_opt, valve_exp_opt, h1_constant_opt, h2_constant_opt = result.x

    # 4. Define inputs and outputs for models
    X_train_dh1 = combined_data[['PWM Value', 'Height Tank 1', 'Height Tank 2']].values
    combined_data['disc_dHeight_Tank1_dt'] = combined_data['dHeight_Tank1_dt'] - (valve_constant_opt * (combined_data['PWM Value']-79)**valve_exp_opt - h1_constant_opt * combined_data['Height Tank 1']**0.5)
    y_train_dh1 = combined_data['disc_dHeight_Tank1_dt'].values

    X_train_dh2 = combined_data[['PWM Value', 'Height Tank 1', 'Height Tank 2']].values
    combined_data['disc_dHeight_Tank2_dt'] = combined_data['dHeight_Tank2_dt'] - (h1_constant_opt * combined_data['Height Tank 1']**0.5 - h2_constant_opt * combined_data['Height Tank 2']**0.5)
    y_train_dh2 = combined_data['disc_dHeight_Tank2_dt'].values
    
    # 5. Fit the models
    try:
        print(f"Starting GP model retraining with {len(X_train_dh1)} data samples...")
        gp_dh1_old = FoKLRoutines.FoKL(UserWarnings=False, draws = 500, tolerance = 3)
        gp_dh1_old.update = True # To use update methodology, must be called PRIOR to first fitting
        gp_dh1_old.built = False # Defines whether fresh model is created or prior model used
        _ = gp_dh1_old.fit(inputs = X_train_dh1, 
                data = y_train_dh1, 
                clean = True,
                minmax = [[80,255],[0,370],[0,600]]) 

        gp_dh2_old = FoKLRoutines.FoKL(UserWarnings=False, draws = 500, tolerance = 3)
        gp_dh2_old.update = True # To use update methodology, must be called PRIOR to first fitting
        gp_dh2_old.built = False # Defines whether fresh model is created or prior model used
        _ = gp_dh2_old.fit(inputs = X_train_dh2, 
                data = y_train_dh2, 
                clean = True,
                minmax = [[80,255],[0,370],[0,600]]) 
        print("✅ Models successfully retrained!")
        return gp_dh1_old, gp_dh2_old, valve_constant_opt, valve_exp_opt, h1_constant_opt, h2_constant_opt
    except Exception as e:
        print(f"❌ Error during GP model fitting: {e}. Returning old models.")
        return gp_dh1_old, gp_dh2_old, valve_constant_opt, valve_exp_opt, h1_constant_opt, h2_constant_opt