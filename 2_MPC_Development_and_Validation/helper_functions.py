import time
import pandas as pd
import numpy as np
from datetime import datetime
from scipy.optimize import minimize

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