import pandas as pd
import helper_functions_local_gps_norm as hf
import os
import joblib
import time
from collections import deque
import pickle

os.chdir('4_Online_Updates')

# --- Configuration ---
TIME_STEP = 3  # The simulated sampling time in seconds
SETPOINT_1 = 10
SETPOINT_2 = 20
SETPOINT_3 = 25
SETPOINT_4 = 15
SETPOINT_5 = 5
SETPOINT_DURATION_SECONDS = 600  # Total duration of each setpoint phase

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
model_name = 'GP_Models/localized_gps_models_norm_6'
# ----------------- Loading the models -----------------
print("Loading model architecture from 'localized_gps_models.pkl'...")
try:
    with open(model_name + '.pkl', 'rb') as f:
        loaded_architecture = pickle.load(f)
    print("Models successfully loaded!")
except FileNotFoundError:
    print("Error: The file 'localized_gps_models.pkl' was not found.")
    exit()

# Access the saved components from the loaded dictionary
gp_model_dh1 = loaded_architecture['gp_models_dh1']
gp_model_dh2 = loaded_architecture['gp_models_dh2']
centroids = loaded_architecture['centroids']
normalization_params = loaded_architecture.get('normalization_params', None)

if normalization_params is None:
    print("⚠️ Warning: Normalization parameters not found in model. Models may have been trained without normalization.")

MPC_DATA_PATH = 'data/Local_GP_6_centroids_norm_v2.csv'

# Retraining Variables
# Threshold on the windowed average error (if average of last WINDOW_SIZE errors
# exceeds this value, retraining is triggered)
COST_THRESHOLD = 60
ABS_ERROR_TIME_DELAY = 60
WINDOW_SIZE = 10  # number of recent errors to average for retrigger decision
HISTORICAL_DATA_PATH = 'data/pid_training_v1_2SP_with_noise.csv' # Path to your long-term data log

# --- Simulator Setup ---
try:
    simulator = hf.TankSimulator(
        time_step=TIME_STEP,
        initial_height_1_inches=INITIAL_H1_INCHES,
        initial_height_2_inches=INITIAL_H2_INCHES,
        reading_delay_steps=READING_DELAY_STEPS,
        noise_mean=0, noise_std=30*0.001/3
    )
    # The models are no longer loaded here; the MPC class should handle them internally or be initialized with them.
    print("✅ Successfully initialized tank simulator.")
except Exception as e:
    print(f"❌ Error during simulator setup: {e}")
    exit()

# --- Data Initialization ---
data = pd.DataFrame(columns=['Timestamp', 'Current Setpoint', 'Valve Percentage', 'Height Tank 1', 'Height Tank 2', 'H1 Uncertainty', 'H2 Uncertainty','Retraining Triggered','Training Time'])
high_uncertainty_counter = 0
# Maintain a rolling window of the most recent absolute errors
error_window = deque(maxlen=WINDOW_SIZE)

# Track the most recent computed window average (for logging / output)
avg_window_error = 0

overall_simulated_time = 0
current_state = [INITIAL_H1_INCHES, INITIAL_H2_INCHES]
overall_simulated_time = 0
last_significant_event_time = 0  # Tracks last setpoint change or model update
retrain_flag = 0

height_tank_1 = INITIAL_H1_INCHES
height_tank_2 = INITIAL_H2_INCHES

# --- MPC Control Routine ---
print("\nStarting MPC Data Collection Routine... 📈")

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
    centroids = centroids,
    normalization_params=normalization_params,
    setpoint=SETPOINT_1,
    Np=Np_VALUE,
    Nc=Nc_VALUE,
    Q2=Q2_VALUE,
    R=R_VALUE,
    time_step=TIME_STEP
)

try:
    for target_setpoint, setpoint_name in setpoint_phases:

        # Set setpoint
        mpc_controller.update_setpoint(target_setpoint)

        # Reset timer on setpoint change
        last_significant_event_time = overall_simulated_time 
        last_setpoint_change = overall_simulated_time

        print(f"\n--- 🎯 Activating {setpoint_name} ({target_setpoint} inches) for {SETPOINT_DURATION_SECONDS} simulated seconds ---")

        # Calculate the total number of control iterations for this phase
        total_iterations = int(SETPOINT_DURATION_SECONDS / TIME_STEP)
        
        for i in range(total_iterations):
            current_valve_percent = mpc_controller.update(current_state)
            simulator.set_valve_percent(current_valve_percent)

            # Retrieve the uncertainties from the controller after the update
            uncertainties = mpc_controller.get_uncertainties()
            
            # Extract the uncertainty for the current prediction step
            h1_uncertainty = uncertainties[1, 0]
            h2_uncertainty = uncertainties[1, 1]

            # Deviation from setpoint error
            abs_error_h2 = abs(height_tank_2 - target_setpoint)

            # After the initial delay, append the absolute error to the rolling window
            time_since_event = overall_simulated_time - last_significant_event_time
            time_since_setpoint_change = overall_simulated_time - last_setpoint_change
            if time_since_setpoint_change >= ABS_ERROR_TIME_DELAY:
                absolute_error = abs_error_h2 * time_since_event
                error_window.append(absolute_error)

            # Compute the average of the window (0 if window empty)
            avg_window_error = (sum(error_window) / len(error_window)) if len(error_window) > 0 else 0

            # Trigger retraining when the window is full and the average exceeds the threshold
            if len(error_window) == WINDOW_SIZE and avg_window_error >= COST_THRESHOLD:
                print(f"🧠 Retraining triggered. Using all {len(data)} points collected this session. Window avg error: {avg_window_error:.3f}")
                start_time = time.perf_counter()
                gp_model_dh1, gp_model_dh2, centroids = hf.retrain_gp_models(data.copy(), HISTORICAL_DATA_PATH, gp_model_dh1, gp_model_dh2, centroids, normalization_params)
                mpc_controller.model_tank1 = gp_model_dh1
                mpc_controller.model_tank2 = gp_model_dh2
                mpc_controller.centroids = centroids
                end_time = time.perf_counter()
                elapsed_time = end_time - start_time
                # Clear window and reset timer on model update
                error_window.clear()
                last_significant_event_time = overall_simulated_time
                retrain_flag = 1

            new_data_row = pd.DataFrame([{
                'Timestamp': overall_simulated_time,
                'Current Setpoint': target_setpoint,
                'Valve Percentage': current_valve_percent,
                'Height Tank 1': height_tank_1,
                'Height Tank 2': height_tank_2,
                'H1 Uncertainty': h1_uncertainty,
                'H2 Uncertainty': h2_uncertainty,
                'Window Avg Error': avg_window_error,
                'Retraining Triggered': retrain_flag == 1,
                'Training Time': elapsed_time if retrain_flag == 1 else 0
            }])
            data = pd.concat([data, new_data_row], ignore_index=True)
            
            print(f"Simulated Time: {overall_simulated_time:.1f}s | "
                  f"Setpoint: {target_setpoint:.2f}in | Valve: {current_valve_percent:.2f}% | "
                  f"H1: {height_tank_1:.2f}in (σ={h1_uncertainty:.2f}) | H2: {height_tank_2:.2f}in (σ={h2_uncertainty:.2f})")
            
            height_tank_1, height_tank_2 = simulator.read_heights() # Advances simulation
            current_state = [height_tank_1, height_tank_2]
            
            retrain_flag = 0
            overall_simulated_time += TIME_STEP
            
except KeyboardInterrupt:
    print("\n🛑 Program interrupted by user (Ctrl+C). Initiating data saving process...")

except Exception as e:
    print(f"\n❌ An unexpected error occurred during execution: {e}.")
    raise e

finally:
    print("🔌 Simulation finished.")

    if not data.empty:
        # Create a final CSV file
        # data.to_csv("2_Development_of_MPC/data/mpc_training_data_log.csv", index=False)
        data.to_csv(MPC_DATA_PATH, index=False)
        print(f"📊 All collected MPC training data successfully saved to 'mpc_training_data_log.csv'.")
        print(f"Total {len(data)} records saved.")
    else:
        print("🤷 No data was collected during the routine, so no CSV file was created.")