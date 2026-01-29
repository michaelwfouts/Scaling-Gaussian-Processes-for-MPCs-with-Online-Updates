import time
import pandas as pd
import numpy as np
from datetime import datetime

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
    signal_at_0in = 231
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
    signal_at_0in = 208
    signal_at_top_height = 1023
    top_height = 41

    # Calculate slope from the two calibration points
    m = top_height / (signal_at_top_height - signal_at_0in)
    
    # Calculate intercept
    b = -m * signal_at_0in
    
    height_inches = m * signal + b
    
    return height_inches


