import pandas as pd
import helper_functions as hf
import os
import joblib
import time
import numpy as np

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
MPC_DATA_PATH = 'data/Covariance_Shift_Results.csv'

# Retraining Variables
MMD_THRESHOLD = 0.8**2  # Tune this based on your system
MMD_SAMPLE_WINDOW = 20  # Minimum samples before computing MMD
MIN_DATA_FOR_RETRAIN = 10  # Minimum count to trigger retrain
MMD_TIME_DELAY = 100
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
mpc_historical_data = []  # Buffer for recent observations
last_retrain_index = 0  # Track where we last retrained
historical_data = pd.read_csv(HISTORICAL_DATA_PATH)  # Will store the baseline distribution
historical_data['Valve Percentage Trimmed'] = np.clip(historical_data['Valve Percentage'], 0, 100)
baseline_data = historical_data[['Height Tank 1', 'Height Tank 2', 'Valve Percentage Trimmed']].values
mmd_score = 0.0
high_mmd_counter = 0
elapsed_time = 0
overall_simulated_time = 0
current_state = [INITIAL_H1_INCHES, INITIAL_H2_INCHES]
last_setpoint_change = 0  # Tracks last setpoint change or model update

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

            # Use state + control input as features for MMD
            observation = np.array([height_tank_1, height_tank_2, current_valve_percent])
            mpc_historical_data.append(observation)

            # --- MMD-based Distribution Shift Detection ---
            time_since_event = overall_simulated_time - last_setpoint_change
            if time_since_event < MMD_TIME_DELAY:
                mmd_score = 0

            if time_since_event >= MMD_TIME_DELAY and (len(mpc_historical_data) - last_retrain_index) >= MMD_SAMPLE_WINDOW:
                # Compare recent window against baseline
                X_source = baseline_data  # Historical baseline
                X_target = np.array(mpc_historical_data[-MMD_SAMPLE_WINDOW:])  # Recent observations
                
                mmd_score = hf.mmd_linear(X_source, X_target, kernel='rbf', gamma=None)
                
                if mmd_score > MMD_THRESHOLD:
                    print(f"⚠️ Distribution shift detected! MMD={mmd_score:.4f}")

                    start_time = time.perf_counter()
                    gp_model_dh1, gp_model_dh2 = hf.retrain_gp_models(data.copy(), HISTORICAL_DATA_PATH, gp_model_dh1, gp_model_dh2)
                    end_time = time.perf_counter()
                    elapsed_time = end_time - start_time
                    
                    # Reset counters and update baseline
                    new_data_since_retrain = np.array(mpc_historical_data[last_retrain_index:])
                    baseline_data = np.vstack([baseline_data, new_data_since_retrain])
                    print(f"✓ Baseline updated with {len(new_data_since_retrain)} new samples")
                    print(f"  Total baseline size: {len(baseline_data)} samples")
                    last_retrain_index = len(mpc_historical_data)

            new_data_row = pd.DataFrame([{
                'Timestamp': overall_simulated_time,
                'Current Setpoint': target_setpoint,
                'Valve Percentage': current_valve_percent,
                'Height Tank 1': height_tank_1,
                'Height Tank 2': height_tank_2,
                'H1 Uncertainty': h1_uncertainty,
                'H2 Uncertainty': h2_uncertainty,
                'MMD Score': mmd_score,
                'Retraining Triggered': mmd_score > MMD_THRESHOLD,
                'Training Time': elapsed_time if mmd_score > MMD_THRESHOLD else 0
            }])
            data = pd.concat([data, new_data_row], ignore_index=True)

            if mmd_score > MMD_THRESHOLD:
                mmd_score = 0
            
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