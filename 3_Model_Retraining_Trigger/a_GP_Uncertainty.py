import pandas as pd
import helper_functions as hf
import os
import joblib
import time
from collections import deque

os.chdir('3_Model_Retraining_Trigger_window')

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
gp_model_dh1 = joblib.load('GP_Models/gp_model_dh1_2SP_with_noise.pkl')
gp_model_dh2 = joblib.load('GP_Models/gp_model_dh2_2SP_with_noise.pkl')
MPC_DATA_PATH = 'data/GP_Uncertainty_Results.csv'

# Retraining Variables
UNCERTAINTY_THRESHOLD_H1 = 0.05  # Tune this value (applies to H1 window average)
UNCERTAINTY_THRESHOLD_H2 = 0.05  # Tune this value (applies to H2 window average)
# Window-based retraining: keep separate windows for H1 and H2 and trigger
# retraining when either window's average exceeds its corresponding threshold.
WINDOW_SIZE = 10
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
data = pd.DataFrame(columns=['Timestamp', 'Current Setpoint', 'Valve Percentage', 'Height Tank 1', 'Height Tank 2', 'H1 Uncertainty', 'H2 Uncertainty','Window Avg Uncertainty H1','Window Avg Uncertainty H2','Retraining Triggered','Training Time'])
# Rolling windows of recent uncertainties (separate for H1 and H2)
uncertainty_window_h1 = deque(maxlen=WINDOW_SIZE)
uncertainty_window_h2 = deque(maxlen=WINDOW_SIZE)

# Track most recent averages of the windows for logging
avg_window_uncertainty_h1 = 0
avg_window_uncertainty_h2 = 0

# retrain flag and elapsed_time placeholder
retrain_flag = 0
elapsed_time = 0

# --- MPC Control Routine ---
print("\nStarting MPC Data Collection Routine... 📈")

setpoint_phases = [
    (SETPOINT_1, "Setpoint 1"),
    (SETPOINT_2, "Setpoint 2"),
    (SETPOINT_3, "Setpoint 3"),
    (SETPOINT_4, "Setpoint 4"),
    (SETPOINT_5, "Setpoint 5"),
]

# Initialize a single variable to track overall simulated time
overall_simulated_time = 0
current_state = [INITIAL_H1_INCHES, INITIAL_H2_INCHES]

height_tank_1 = INITIAL_H1_INCHES
height_tank_2 = INITIAL_H2_INCHES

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

try:
    for target_setpoint, setpoint_name in setpoint_phases:

        # Set setpoint
        mpc_controller.update_setpoint(target_setpoint)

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

            # --- Windowed Uncertainty Check (separate for H1 and H2) ---
            uncertainty_window_h1.append(h1_uncertainty)
            uncertainty_window_h2.append(h2_uncertainty)

            # Compute averages over the windows (if non-empty)
            avg_window_uncertainty_h1 = (sum(uncertainty_window_h1) / len(uncertainty_window_h1)) if len(uncertainty_window_h1) > 0 else 0
            avg_window_uncertainty_h2 = (sum(uncertainty_window_h2) / len(uncertainty_window_h2)) if len(uncertainty_window_h2) > 0 else 0

            # Trigger retraining when either window is full and its average exceeds its threshold
            trigger_h1 = (len(uncertainty_window_h1) == WINDOW_SIZE and avg_window_uncertainty_h1 >= UNCERTAINTY_THRESHOLD_H1)
            trigger_h2 = (len(uncertainty_window_h2) == WINDOW_SIZE and avg_window_uncertainty_h2 >= UNCERTAINTY_THRESHOLD_H2)
            if trigger_h1 or trigger_h2:
                print(f"🧠 Retraining triggered. Using all {len(data)} points collected this session. Window avg H1: {avg_window_uncertainty_h1:.3f}, H2: {avg_window_uncertainty_h2:.3f}")
                start_time = time.perf_counter()
                gp_model_dh1, gp_model_dh2 = hf.retrain_gp_models(data.copy(), HISTORICAL_DATA_PATH, gp_model_dh1, gp_model_dh2)
                end_time = time.perf_counter()
                elapsed_time = end_time - start_time
                # Reset both windows after retraining
                uncertainty_window_h1.clear()
                uncertainty_window_h2.clear()
                retrain_flag = 1

            new_data_row = pd.DataFrame([{
                'Timestamp': overall_simulated_time,
                'Current Setpoint': target_setpoint,
                'Valve Percentage': current_valve_percent,
                'Height Tank 1': height_tank_1,
                'Height Tank 2': height_tank_2,
                'H1 Uncertainty': h1_uncertainty,
                'H2 Uncertainty': h2_uncertainty,
                'Window Avg Uncertainty H1': avg_window_uncertainty_h1,
                'Window Avg Uncertainty H2': avg_window_uncertainty_h2,
                'Retraining Triggered': retrain_flag == 1,
                'Training Time': elapsed_time if retrain_flag == 1 else 0
            }])
            data = pd.concat([data, new_data_row], ignore_index=True)
            
            retrain_flag = 0

            print(f"Simulated Time: {overall_simulated_time:.1f}s | "
                  f"Setpoint: {target_setpoint:.2f}in | Valve: {current_valve_percent:.2f}% | "
                  f"H1: {height_tank_1:.2f}in (σ={h1_uncertainty:.2f}) | H2: {height_tank_2:.2f}in (σ={h2_uncertainty:.2f})")
            
            height_tank_1, height_tank_2 = simulator.read_heights() # Advances simulation
            current_state = [height_tank_1, height_tank_2]
            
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