import pandas as pd
import helper_functions_disc as hf
import os
import serial # pyserial
import time
from datetime import datetime
from collections import deque
import joblib
from src import FoKLRoutines
import numpy as np
from scipy.optimize import minimize

os.chdir('Z_Arduino_Code')

# --- Configuration Parameters ---
SERIAL_PORT = 'COM3'  # Adjust the port as needed
BAUD_RATE = 9600
INITIAL_PWM = 255     # Initial Charging Signal to Arduino
TIME_STEP = 5         # Seconds between readings/updates
SETPOINT_DURATION_SECONDS = 600  # Duration for each setpoint phase in seconds

# --- Configu5ration ---
TIME_STEP = 5  # The simulated sampling time in seconds
SETPOINT_1 = 407 # 10 inches
SETPOINT_2 = 606 # 20 inches
SETPOINT_3 = 705 # 25 inches
SETPOINT_4 = 506 # 15 inches
SETPOINT_5 = 307 # 5 inches

# MPC Controller parameters
Np_VALUE = 15  # Prediction horizon
Nc_VALUE = 3   # Control horizon
Q2_VALUE = 1   # Penalty on Tank 2 height error
R_VALUE = 1e-5  # Penalty on control effort

# New: Initial height readings for the simulator (in inches)
INITIAL_H1_INCHES = 0
INITIAL_H2_INCHES = 0
READING_DELAY_STEPS = 0

# Load in models
gp_model_dh1 = FoKLRoutines.load('1_PID_Controls_Lab/GP_Models/discrepancy_h1_model.fokl', directory=None)
gp_model_dh2 = FoKLRoutines.load('1_PID_Controls_Lab/GP_Models/discrepancy_h2_model.fokl', directory=None)
MPC_DATA_PATH = '1_PID_Controls_Lab/data/FoKL_disc.csv'

# Retraining Variables
# Threshold on the windowed average error (if average of last WINDOW_SIZE errors
# exceeds this value, retraining is triggered)
COST_THRESHOLD = 4000      
ABS_ERROR_TIME_DELAY = 60
WINDOW_SIZE = 10  # number of recent errors to average for retrigger decision
HISTORICAL_DATA_PATH = '1_PID_Controls_Lab/data/pid_data_20251216_135551.csv' # Path to your long-term data log

# --- Serial Connection Setup ---
try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE)
except serial.SerialException as e:
    print(f"Error opening serial port {SERIAL_PORT}: {e}")
    print("Please check if the Arduino is connected and the port is correct.")
    exit()

# --- Data Initialization ---
data = pd.DataFrame(columns=['Timestamp', 'Current Setpoint', 'PWM Value', 'Height Tank 1', 'Height Tank 2', 'Window Avg Error', 'Retraining Triggered', 'Training Time'])
high_uncertainty_counter = 0
# Maintain a rolling window of the most recent absolute errors
error_window = deque(maxlen=WINDOW_SIZE)

# Track the most recent computed window average (for logging / output)
avg_window_error = 0

overall_time = 0
current_state = [INITIAL_H1_INCHES, INITIAL_H2_INCHES]
last_significant_event_time = 0
retrain_flag = 0
height_tank_1 = None
height_tank_2 = None
height_tank_2_prev = None


print("\nStarting MPC Data Collection Routine (Arduino)... 📈")

setpoint_phases = [
    (SETPOINT_1, "Setpoint 1"),
    (SETPOINT_2, "Setpoint 2"),
    (SETPOINT_3, "Setpoint 3"),
    (SETPOINT_4, "Setpoint 4"),
    (SETPOINT_5, "Setpoint 5"),
]

# Initialize the MPC controller for each setpoint phase
mpc_controller = hf.MPCController(
    model_tank1=gp_model_dh1,
    model_tank2=gp_model_dh2,
    setpoint=SETPOINT_1,
    Np=Np_VALUE,
    Nc=Nc_VALUE,
    Q2=Q2_VALUE,
    R=R_VALUE,
    time_step=TIME_STEP
)

# Assign Physics Model Constants
mpc_controller.valve_constant = 0.627375
mpc_controller.valve_exp = 0.547596
mpc_controller.h1_constant = 0.508781
mpc_controller.h2_constant = 0.385073

# Record the absolute start time of the experiment
experiment_start_time = time.time()

try:
    # --- Main Control Loop: Iterate through each setpoint phase ---
    for target_setpoint, setpoint_name in setpoint_phases:

        # Update the MPC controller with the current target setpoint
        mpc_controller.update_setpoint(target_setpoint)
        
        # Reset timing variables on setpoint change for retraining triggers
        last_significant_event_time = overall_time
        last_setpoint_change = overall_time
        
        print(f"\n--- 🎯 Activating {setpoint_name} ({target_setpoint} inches) for {SETPOINT_DURATION_SECONDS} seconds ---")
        
        # Calculate number of control iterations for this phase based on TIME_STEP
        total_iterations = int(SETPOINT_DURATION_SECONDS / TIME_STEP)
        phase_start_time = time.time()
        
        # --- Control Iteration Loop: Execute MPC updates at each time step ---
        for i in range(total_iterations):
            # Check if the actual elapsed time has exceeded the phase duration
            elapsed_in_phase = time.time() - phase_start_time
            if elapsed_in_phase > SETPOINT_DURATION_SECONDS:
                print(f"Setpoint phase duration reached. Moving to next setpoint...")
                break
            
            # Record iteration start time for accurate TIME_STEP pacing
            iteration_start_time = time.time()
            
            # --- Step 1: Read sensor data from Arduino ---
            height_tank_2, height_tank_1 = hf.read_from_serial(ser)
            # Correct for sensor reading truncation errors based on previous reading
            height_tank_2 = hf.correct_truncated_sensor_value(height_tank_2, height_tank_2_prev)
            
            # Proceed only if a valid sensor reading was obtained
            if height_tank_2 is not None:
                timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                
                # --- Step 2: Compute MPC control action ---
                current_state = [height_tank_1, height_tank_2]
                current_valve_percent = round(mpc_controller.update(current_state))
                
                # --- Step 3: Send control command to Arduino ---
                hf.send_pwm_value(ser, current_valve_percent)
                
                # --- Step 4: Track error metrics for retraining trigger ---
                abs_error_h2 = abs(height_tank_2 - target_setpoint)
                time_since_event = overall_time - last_significant_event_time
                time_since_setpoint_change = overall_time - last_setpoint_change
                
                # Only start tracking errors after the initial delay period (ABS_ERROR_TIME_DELAY)
                if time_since_setpoint_change >= ABS_ERROR_TIME_DELAY:
                    # Accumulate weighted error into the rolling window
                    absolute_error = abs_error_h2 * time_since_event
                    error_window.append(absolute_error)
                
                # Compute rolling window average error
                avg_window_error = (sum(error_window) / len(error_window)) if len(error_window) > 0 else 0
                
                # --- Step 5: Check retraining condition ---
                # Trigger retraining when window is full AND average error exceeds threshold
                if len(error_window) == WINDOW_SIZE and avg_window_error >= COST_THRESHOLD:
                    print(f"🧠 Retraining triggered. Using all {len(data)} points collected this session. Window avg error: {avg_window_error:.3f}")
                    
                    # Retrain GP models using current session data + historical data
                    start_time = time.perf_counter()
                    gp_model_dh1, gp_model_dh2, valve_constant_opt, valve_exp_opt, h1_constant_opt, h2_constant_opt = hf.retrain_gp_models(data.copy(), HISTORICAL_DATA_PATH, gp_model_dh1, gp_model_dh2)

                    # Set Physics Model values
                    mpc_controller.model_tank1 = gp_model_dh1
                    mpc_controller.model_tank2 = gp_model_dh2
                    mpc_controller.valve_constant = valve_constant_opt
                    mpc_controller.valve_exp = valve_exp_opt
                    mpc_controller.h1_constant = h1_constant_opt
                    mpc_controller.h2_constant = h2_constant_opt

                    end_time = time.perf_counter()
                    elapsed_time = end_time - start_time
                    
                    # Reset error window and timing after successful retraining
                    error_window.clear()
                    last_significant_event_time = overall_time
                    retrain_flag = 1
                else:
                    elapsed_time = 0
                
                # --- Step 6: Log data to DataFrame ---
                new_data_row = pd.DataFrame([{
                    'Timestamp': timestamp,
                    'Current Setpoint': target_setpoint,
                    'PWM Value': current_valve_percent,
                    'Height Tank 1': height_tank_1,
                    'Height Tank 2': height_tank_2,
                    'Window Avg Error': avg_window_error,
                    'Retraining Triggered': retrain_flag == 1,
                    'Training Time': elapsed_time if retrain_flag == 1 else 0
                }])
                data = pd.concat([data, new_data_row], ignore_index=True)
                
                # Print current status
                print(f"Time: {timestamp} | Setpoint: {target_setpoint:.2f} | PWM: {current_valve_percent:.2f}% | H1: {height_tank_1:.2f} | H2: {height_tank_2:.2f}")
                
                # --- Step 7: Update timing and prepare for next iteration ---
                retrain_flag = 0
                overall_time = time.time() - experiment_start_time
                height_tank_2_prev = height_tank_2
                
                # Maintain consistent TIME_STEP by sleeping for remaining time
                elapsed_iteration_time = time.time() - iteration_start_time
                remaining_sleep_time = TIME_STEP - elapsed_iteration_time
                if remaining_sleep_time > 0:
                    time.sleep(remaining_sleep_time)
                
                # Reset for next iteration's read
                height_tank_2 = None
            else:
                # Handle case where Arduino read failed
                print("Failed to read valid data from Arduino. Retrying...")
                time.sleep(1)
except KeyboardInterrupt:
    print("\n🛑 Program interrupted by user (Ctrl+C). Initiating data saving process...")

except Exception as e:
    print(f"\n❌ An unexpected error occurred during execution: {e}.")
    raise e

finally:
    hf.send_pwm_value(ser, 0)  # Ensure the control valve is fully closed
    ser.close()  # Close the serial port
    print("🔌 Experiment finished.")
    if not data.empty:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        data.to_csv(f'disc_mpc_training_data_log_{timestamp}.csv', index=False)
        print(f"📊 All collected MPC training data successfully saved to 'mpc_training_data_log_{timestamp}.csv'.")
        print(f"Total {len(data)} records saved.")
    else:
        print("🤷 No data was collected during the routine, so no CSV file was created.")