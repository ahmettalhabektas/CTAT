
import numpy as np
from datetime import datetime, timezone, timedelta
from scipy.interpolate import RegularGridInterpolator
#import imageio
#import os
#import matplotlib.pyplot as plt
#import plotly.graph_objects as go

# --- Constants
G = 6.6742867e-11
earth_mass = 5.9721426e24
mu = G * earth_mass
stefan_boltzmann_c = 5.670374419e-8
earth_radius = 6.3781366e6
J_2 = 1.0826359e-3
T_space = 4 # kelvin

def get_heat_fluxes(r_eci_m, v_eci_mps, s_eci_unit, date, beta_angel_deg, absorptivity_mat, emisivity_mat):
    """
    Calculates the rate of heat per area per time.
    """
    [is_albedo, is_solar] = albedo_solar_verify(r_eci_m, s_eci_unit)

    C_solar_Wpm2 = get_solar_constant(date)
    
    # Get orbital frame unit vectors
    orbital_frame_vectors = get_orbital_frame(r_eci_m, v_eci_mps) # Returns a 3x3 matrix
    
    # Define the 6 face normal vectors based on the orbital frame
    # Order: [+x, -x, +y, -y, +z, -z]
    face_normals = np.array([
       orbital_frame_vectors[0], -orbital_frame_vectors[0], # Velocity direction
       orbital_frame_vectors[1], -orbital_frame_vectors[1], # Orbit normal
       orbital_frame_vectors[2], -orbital_frame_vectors[2]  # Nadir/Zenith
    ])

    # Calculate angle between each face and the sun vector
    cos_theta_mat = np.dot(face_normals, s_eci_unit)
    # Ensure no negative flux on faces pointing away from the sun
    cos_theta_mat[cos_theta_mat < 0] = 0

    subsolar_position_rad = np.arccos(np.dot(s_eci_unit, r_eci_m) / np.linalg.norm(r_eci_m))
    # nodeların merkezinden hesaplanmalı !!!!



    [semi_major_m, _, inc_rad, _, _, _] = orbitalElementsCalculator(r_eci_m, v_eci_mps)

    
    AF, C_IR = get_interpolated_earth_data(
       inclination_deg=np.rad2deg(inc_rad),
       orbital_period_seconds=(2 * np.pi * np.sqrt(semi_major_m**3 / mu)),
       date=date,
       sigma="3.3",
       subsolar_position_deg=np.rad2deg(subsolar_position_rad),
       beta_angle_deg=beta_angel_deg
    )

    F_earth_mat = get_earth_viewfactor(r_eci_m)

    # --- HEAT FLUXES (W/m^2) ---
    q_solar_mat = C_solar_Wpm2 * absorptivity_mat * cos_theta_mat
    q_albedo_mat = C_solar_Wpm2 * AF * absorptivity_mat * F_earth_mat * np.cos(subsolar_position_rad)
    #q_albedo_mat = C_solar * absorptivity_mat * AF * cos_theta_mat
    q_IR_mat = C_IR * F_earth_mat * emisivity_mat
    #  q_radiation_mat = emisivity_mat * stefan_boltzmann_c * ((T_mat + 273.15)**4 - T_space**4) # Use 273.15 for Kelvin

    if is_solar == 0:
       q_solar_mat = np.zeros(6)  # In eclipse, no direct solar
    if is_albedo == 0:
       q_albedo_mat = np.zeros(6)    # In dark region, no albedo

    return [q_solar_mat, q_albedo_mat, q_IR_mat] 





def _get_tempreature_dstate(r_eci_m, v_eci_mps, s_eci_unit, T_mat, date, beta_angel_deg, absorptivity_mat, emisivity_mat, mass_kg, Cp, area_mat_m2):
    """
    Calculates the rate of change of temperature for each face.
    """
    [is_albedo, is_solar] = albedo_solar_verify(r_eci_m, s_eci_unit)

    C_solar_Wpm2 = get_solar_constant(date)
    
    # Get orbital frame unit vectors
    orbital_frame_vectors = get_orbital_frame(r_eci_m, v_eci_mps) # Returns a 3x3 matrix
    
    # Define the 6 face normal vectors based on the orbital frame
    # Order: [+x, -x, +y, -y, +z, -z]
    face_normals = np.array([
       orbital_frame_vectors[0], -orbital_frame_vectors[0], # Velocity direction
       orbital_frame_vectors[1], -orbital_frame_vectors[1], # Orbit normal
       orbital_frame_vectors[2], -orbital_frame_vectors[2]  # Nadir/Zenith
    ])

    # Calculate angle between each face and the sun vector
    cos_theta_mat = np.dot(face_normals, s_eci_unit)
    # Ensure no negative flux on faces pointing away from the sun
    cos_theta_mat[cos_theta_mat < 0] = 0

    subsolar_position_rad = np.arccos(np.dot(s_eci_unit, r_eci_m) / np.linalg.norm(r_eci_m))
    # nodeların merkezinden hesaplanmalı !!!!



    [semi_major_m, _, inc_rad, _, _, _] = orbitalElementsCalculator(r_eci_m, v_eci_mps)

    
    AF, C_IR = get_interpolated_earth_data(
       inclination_deg=np.rad2deg(inc_rad),
       orbital_period_seconds=(2 * np.pi * np.sqrt(semi_major_m**3 / mu)),
       date=date,
       sigma="3.3",
       subsolar_position_deg=np.rad2deg(subsolar_position_rad),
       beta_angle_deg=beta_angel_deg
    )

    F_earth_mat = get_earth_viewfactor(r_eci_m)

    # --- HEAT FLUXES (W/m^2) ---
    q_solar_mat = C_solar_Wpm2 * absorptivity_mat * cos_theta_mat
    q_albedo_mat = C_solar_Wpm2 * AF * absorptivity_mat * F_earth_mat * np.cos(subsolar_position_rad)
    #q_albedo_mat = C_solar * absorptivity_mat * AF * cos_theta_mat
    q_IR_mat = C_IR * F_earth_mat * emisivity_mat
    
    q_radiation_mat = emisivity_mat * stefan_boltzmann_c * ((T_mat + 273.15)**4 - T_space**4) # Use 273.15 for Kelvin

    if is_solar == 0:
       q_solar_mat = np.zeros(6)  # In eclipse, no direct solar
    if is_albedo == 0:
       q_albedo_mat = np.zeros(6)    # In dark region, no albedo


    # --- TOTAL POWER (W) ---
    Q_in = (q_solar_mat + q_albedo_mat + q_IR_mat) * area_mat_m2
    Q_out = q_radiation_mat * area_mat_m2
    Q_total = Q_in - Q_out

    # --- RATE OF TEMPERATURE CHANGE (K/s or C/s) ---
    # dT/dt = Power (W) / (mass (kg) * Specific Heat (J/kgK)) -> K/s
    dT_dt = Q_total / (mass_kg * Cp)
    
    # This check prevents division by zero if a mass is zero
    dT_dt[mass_kg == 0] = 0

    return dT_dt

def get_dstate(state, s_eci_unit, beta_angel_deg, absorptivity_mat, emisivity_mat, mass_kg, Cp, area_mat_m2):

    r_eci_m = np.array(state[0:3], dtype=np.float64)
    v_eci_mps = np.array(state[3:6], dtype=np.float64)
    T_mat_C = np.array(state[6:12], dtype=np.float64)
    date = state[12]

    # --- Orbital Dynamics ---
    r_norm_m = np.linalg.norm(r_eci_m)
    acc_kepler = -r_eci_m * mu / (r_norm_m**3)

    # J2 Perturbation (simplified from original code for clarity)
    #WHATTTTTTT????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????

    J2_factor = -1.5 * J_2 * mu * (earth_radius**2) / (r_norm_m**5)
    z2 = r_eci_m[2]**2
    acc_J2_x = J2_factor * r_eci_m[0] * (1 - 5 * z2 / r_norm_m**2)
    acc_J2_y = J2_factor * r_eci_m[1] * (1 - 5 * z2 / r_norm_m**2)
    acc_J2_z = J2_factor * r_eci_m[2] * (3 - 5 * z2 / r_norm_m**2)
    acc_J2 = np.array([acc_J2_x, acc_J2_y, acc_J2_z])

    acc_total = acc_kepler #+ acc_J2

    # --- Thermal Dynamics ---
    dT_dt = _get_tempreature_dstate(r_eci_m, v_eci_mps, s_eci_unit, T_mat_C, date, beta_angel_deg, absorptivity_mat, emisivity_mat, mass_kg, Cp, area_mat_m2)

    # --- Combine derivatives into a single state derivative array
    dstate = [*v_eci_mps, *acc_total, *dT_dt, timedelta(seconds=1)]
    return np.array(dstate, dtype=object)

def orbitIntegrator(state, dt_s, s_eci_unit, beta_angel_deg, absorptivity_mat, emisivity_mat, mass_kg, Cp, area_mat_m2):
    """4th Order Runge-Kutta Integrator"""
    f_args = (s_eci_unit, beta_angel_deg, absorptivity_mat, emisivity_mat, mass_kg, Cp, area_mat_m2)
    
    k1 = get_dstate(state, *f_args)
    k2 = get_dstate(state + dt_s /2 * k1, *f_args)
    k3 = get_dstate(state + dt_s /2 * k2, *f_args)
    k4 = get_dstate(state + dt_s * k3, *f_args)

    new_state = state + dt_s * (k1 + 2*k2 + 2*k3 + k4) / 6
    
    return new_state


def get_orbital_frame(r_eci_m, v_eci_mps):
    """
    Defines the satellite's orbital frame.
    Returns a 3x3 matrix where rows are the basis vectors.
    [ v_dir ] -> Row 0 is the velocity direction (+Y in body frame)
    [ n_dir ] -> Row 1 is the orbit normal direction (+X in body frame)
    [ r_dir ] -> Row 2 is the nadir direction (+Z in body frame)
    """
    r_eci_unit = r_eci_m / np.linalg.norm(r_eci_m)
    
    h_vec = np.cross(r_eci_m, v_eci_mps)
    h_hat = h_vec / np.linalg.norm(h_vec)
    
    # Let's align our frame with common conventions:
    z_orb = -r_eci_unit     # Nadir direction
    y_orb = -h_hat     # Negative orbit normal
    x_orb = np.cross(y_orb, z_orb) # Completes the right-hand system (Velocity direction)
    
    # Return the vectors that define the frame
    return np.array([x_orb, y_orb, z_orb])

def get_earth_viewfactor(r_eci_m):
    H = np.linalg.norm(r_eci_m) / earth_radius
    # Handle case where H is very close to 1 to avoid math errors
    if H <= 1.0: return np.zeros(6)
    
    F_ver = H**(-2) # View factor for nadir-pointing face (+z)
    
    x = np.sqrt(H**2 - 1)
    F_hor = (1 / np.pi) * (np.arctan(1 / x) - x / (H**2))

    # Order corresponds to [+X(Velocity dir), -X, +Y, -Y, +Z(nadir), -Z(zenith)]
    return np.array([F_hor, F_hor, F_hor, F_hor, F_ver, 0])




def theta_calculator(v1, v2):
    """Calculates the angle between two vectors in radians."""
    norm_prod = np.linalg.norm(v1) * np.linalg.norm(v2)
    # if norm_prod == 0: return 0
    cos_theta = np.dot(v1, v2) / norm_prod
    return np.arccos(cos_theta)



def albedo_solar_verify(r_eci_m, s_eci_unit):
    
    
    
       
    # Normalize vectors
    r_norm = np.linalg.norm(r_eci_m)

    # Albedo calculation: Check if satellite is on the sunlit side of Earth
    subsolar_angle = theta_calculator(s_eci_unit, r_eci_m / r_norm)
    is_albedo = 1 if abs(subsolar_angle) <= (np.pi / 2) else 0

    # Eclipse calculation
    # Project r_eci onto the Sun-Earth line (s_eci_unit)
    projection = np.dot(r_eci_m, s_eci_unit) * s_eci_unit
    # Perpendicular vector from satellite to Sun-Earth line
    r_perp = r_eci_m - projection
    # Distance from satellite to Sun-Earth line
    r_perp_norm = np.linalg.norm(r_perp)

    # Check if satellite is behind Earth (in the shadow direction)
    # Dot product < 0 means satellite is behind Earth relative to Sun
    is_behind_earth = 1 - is_albedo

    # Satellite is in eclipse if it's behind Earth and within the shadow cylinder
    is_eclipse = 1 if (is_behind_earth and r_perp_norm < earth_radius) else 0
    is_solar = 1 - is_eclipse  # In sunlight if not in eclipse
    


    #r_norm = np.linalg.norm(r_eci)
    
    # Angle between sun vector and satellite position vector
    #subsolar_angle = theta_calculator(s_eci, r_eci)
    
    #is_albedo = 1 if abs(subsolar_angle) <= (np.pi / 2) else 0

    # Angle between satellite position and sun-earth line
    #beta = theta_calculator(-s_eci, r_eci)
    # Angle from earth center to eclipse boundary
    #beta_critic = np.arcsin(earth_radius / r_norm)
    
    # In sunlight if angle to sun-earth line is greater than eclipse angle
    #is_solar = 1 if beta > beta_critic else 0
    



    return [is_albedo, is_solar]





def _get_albedo_correction(subsolar_position_deg: float) -> float:
    """
    Calculates the short-term albedo correction using 1D interpolation.
    This correction is the same for all cases.
    """
    # Correction data table
    positions = np.array([0, 20, 40, 50, 60, 70, 80, 90])
    corrections = np.array([0, 0.02, 0.04, 0.05, 0.08, 0.13, 0.20, 0.31])

    # Use numpy's 1D interpolation
    # np.interp handles inputs outside the range by clamping to the min/max correction
    return np.interp(subsolar_position_deg, positions, corrections)

def _interpolate_case(
    inclination_deg: float,
    orbital_period_seconds: float,
    case: str,
    sigma: str,
    subsolar_position_deg: float,
    beta_angle_deg: float) -> tuple[float, float]:
    """
    Internal helper to interpolate Albedo and IR for a specific case, applying corrections.
    """
    # Data from the provided tables
    data = {
        'cold': {
           '3.3': {
              'inclinations': np.array([15, 45, 75]),
              'times_seconds': np.array([16, 128, 896, 1800, 5400, 21600, 86400]),
              'albedo': np.array([[0.13,0.15,0.16],[0.13,0.15,0.16],[0.14,0.17,0.17],[0.14,0.18,0.18],[0.14,0.19,0.19],[0.16,0.19,0.20],[0.16,0.20,0.20]]),
              'ir': np.array([[225,213,212],[226,213,212],[227,217,218],[228,217,218],[228,218,218],[232,221,224],[235,223,224]])
           },
           '2.0': {
              'inclinations': np.array([15, 45, 75]),
              'times_seconds': np.array([16, 128, 896, 1800, 5400, 21600, 86400]),
              'albedo': np.array([[0.15,0.19,0.20],[0.16,0.19,0.20],[0.16,0.20,0.20],[0.16,0.20,0.20],[0.16,0.20,0.21],[0.17,0.20,0.21],[0.17,0.20,0.20]]),
              'ir': np.array([[236,227,225],[237,227,225],[237,226,227],[237,225,226],[237,225,224],[237,226,226],[236,226,225]])
           }
        },
        'hot': {
           '3.3': {
              'inclinations': np.array([15, 45, 75]),
              'times_seconds': np.array([16, 128, 896, 1800, 5400, 21600, 86400]),
              'albedo': np.array([[0.30,0.31,0.32],[0.29,0.30,0.31],[0.28,0.28,0.28],[0.26,0.28,0.27],[0.24,0.26,0.26],[0.21,0.24,0.24],[0.20,0.24,0.23]]),
              'ir': np.array([[298,267,263],[295,265,262],[291,258,259],[284,261,260],[275,257,244],[264,248,233],[260,247,232]])
           },
           '2.0': {
              'inclinations': np.array([15, 45, 75]),
              'times_seconds': np.array([16, 128, 896, 1800, 5400, 21600, 86400]),
              'albedo': np.array([[0.21,0.23,0.24],[0.21,0.23,0.24],[0.21,0.23,0.23],[0.21,0.23,0.23],[0.20,0.23,0.23],[0.19,0.23,0.22],[0.19,0.23,0.23]]),
              'ir': np.array([[260,240,237],[260,240,238],[261,241,240],[258,240,242],[258,241,232],[255,242,230],[257,241,230]])
           }
        }
    }

    selected_data = data[case.lower()][sigma]
    x, y = selected_data['inclinations'], selected_data['times_seconds']
    albedo_values, ir_values = selected_data['albedo'], selected_data['ir']

    # RegularGridInterpolator expects (x, y) as the grid
    interp_albedo_func = RegularGridInterpolator((x, y), albedo_values.T, method='linear', bounds_error=False, fill_value=None)
    interp_ir_func = RegularGridInterpolator((x, y), ir_values.T, method='linear', bounds_error=False, fill_value=None)
 
    # Note: input to interpolator must be in [[x, y]] format (as 2D array of points)
    point = [[inclination_deg, orbital_period_seconds]]
 
    interpolated_albedo = float(interp_albedo_func(point)[0])
    interpolated_ir = float(interp_ir_func(point)[0])

    # --- APPLY CORRECTIONS ---

    # 1. Albedo Correction (applies to all cases)
    albedo_correction = _get_albedo_correction(subsolar_position_deg)
    corrected_albedo = interpolated_albedo + albedo_correction

    # 2. IR Correction (applies only to hot cases with high beta angle)
    corrected_ir = interpolated_ir
    if case.lower() == 'hot' and beta_angle_deg > 80:
        corrected_ir = corrected_ir + 15.0

    return corrected_albedo, corrected_ir

def get_interpolated_earth_data(
    inclination_deg: float,
    orbital_period_seconds: float,
    date: datetime,
    sigma: str,
    subsolar_position_deg: float,
    beta_angle_deg: float
) -> tuple[float, float]:
    """
    Calculates Earth IR and Albedo by interpolating based on date, inclination,
    orbital period, and applying specified corrections.

    Args:
        inclination (float): The inclination in degrees.
        orbital_period_seconds (float): The orbital period in seconds.
        date (datetime): The date for the calculation.
        sigma (str): The sigma value, either '3.3' or '2.0'.
        subsolar_position_deg (float): Position from subsolar point in
        degrees for albedo correction.
        beta_angle_deg (float): Beta angle in degrees for potential IR
        correction.

    Returns:
        tuple[float, float]: A tuple containing the final interpolated
        albedo and IR value.
    """
    if inclination_deg > 90:
        inclination_deg = 180 - inclination_deg


    year = date.year
    summer_solstice = datetime(year, 6, 21,tzinfo=timezone.utc)
    winter_solstice = datetime(year, 12, 21,tzinfo=timezone.utc)

    if summer_solstice <= date <= winter_solstice:
        start_date, end_date = summer_solstice, winter_solstice
        hot_case_weight = (date - start_date).days / (end_date - start_date).days
    else:
        prev_winter_solstice = datetime(year - 1, 12, 21,tzinfo=timezone.utc) if date < summer_solstice else winter_solstice
        next_summer_solstice = summer_solstice if date < summer_solstice else datetime(year + 1, 6, 21,tzinfo=timezone.utc)
        start_date, end_date = prev_winter_solstice, next_summer_solstice
        hot_case_weight = 1.0 - ((date - start_date).days / (end_date - start_date).days)

    args = {
        "inclination_deg": inclination_deg,
        "orbital_period_seconds": orbital_period_seconds,
        "sigma": sigma,
        "subsolar_position_deg": subsolar_position_deg,
        "beta_angle_deg": beta_angle_deg
    }

    albedo_cold, ir_cold = _interpolate_case(case='cold', **args)
    albedo_hot, ir_hot = _interpolate_case(case='hot', **args)

    final_albedo = albedo_cold * (1 - hot_case_weight) + albedo_hot * hot_case_weight
    final_ir = ir_cold * (1 - hot_case_weight) + ir_hot * hot_case_weight

    return final_albedo, final_ir





def get_solar_constant(date):

    if date.tzinfo is None:
       date = date.replace(tzinfo=timezone.utc)

    G_summer = 1322 # W/m^2
    G_winter = 1414 # W/m^2

    year_start = datetime(date.year, 1, 1, tzinfo=timezone.utc)
    day_of_year = (date - year_start).days + 1
    total_days = 366 if is_leap_year(date.year) else 365

    theta = 2 * np.pi * (day_of_year - 1) / total_days
    G = (G_summer + G_winter) / 2 + (G_winter - G_summer) / 2 * np.cos(theta)
    return G

def is_leap_year(year):
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)




def get_beta_angel(r_eci_m, v_eci_mps, s_eci_unit):
        
    h = np.cross(r_eci_m, v_eci_mps)
    h_norm = np.linalg.norm(h)
    
    beta = np.rad2deg(np.arcsin(np.dot(s_eci_unit, h) / h_norm))

    return beta


"""def get_sun_position(date):
    ## Definition
    #
    ## Inputs
    #
    #
    ##Outputs
    #
    #

    julian_date = 367 * date.year - int((7 * (date.year + int((date.month + 9) / 12))) / 4) + int(275 * date.month / 9) + date.day + 1721013.5 + ((((date.second / 60) + date.minute) / 60) + date.hour) / 24

    julian_centuries = (julian_date - 2451545) / 36525

    mean_longitude_sun = 280.460 + 36000.771 * julian_centuries

    mean_anomaly_sun = 357.5291092 + 35999.05034 * julian_centuries

    eciliptic_latitude_sun = mean_longitude_sun + 1.914666471 * np.sin(np.deg2rad(mean_anomaly_sun)) + 0.019994643 * np.sin(np.deg2rad(2 * mean_anomaly_sun))

    obliquity_eciliptic = 23.439291 - 0.0130042 * julian_centuries

    s_eci_x = np.cos(np.deg2rad(eciliptic_latitude_sun))
    s_eci_y = np.cos(np.deg2rad(obliquity_eciliptic)) * np.sin(np.deg2rad(eciliptic_latitude_sun))
    s_eci_z = np.sin(np.deg2rad(obliquity_eciliptic)) * np.sin(np.deg2rad(eciliptic_latitude_sun))
    s_eci_unit = np.array([s_eci_x, s_eci_y, s_eci_z])

    #s_pos_AU = 1.00014-.01671 * np.cos(np.deg2rad(mean_anomaly_sun))-.00014*np.cos(np.deg2rad(2 * mean_anomaly_sun))
    #s_eci = 149597870700 * s_pos_AU * s_eci_unit
    return s_eci_unit
"""



def orbitalElementsCalculator(r_eci_m, v_eci_mps):

    r_norm = np.linalg.norm(r_eci_m)
    v_norm = np.linalg.norm(v_eci_mps)

    v_radial = np.dot(r_eci_m, v_eci_mps) / r_norm

    h_vec = np.cross(r_eci_m, v_eci_mps)
    h_mag = np.linalg.norm(h_vec)

    inc = np.arccos(np.clip(h_vec[2] / h_mag, -1.0, 1.0)) if h_mag > 1e-8 else 0.0

    K = np.array([0, 0, 1])
    N_vec = np.cross(K, h_vec)
    N_mag = np.linalg.norm(N_vec)

    # RAAN
    if N_mag > 1e-8:
        RAAN = np.arccos(np.clip(N_vec[0] / N_mag, -1.0, 1.0))
        if N_vec[1] < 0:
            RAAN = 2 * np.pi - RAAN
    else:
        RAAN = 0.0

    # Eccentricity vector
    e_vec = (1 / mu) * ((v_norm**2 - mu / r_norm) * r_eci_m - r_norm * v_radial * v_eci_mps)
    e_mag = np.linalg.norm(e_vec)

    # Argument of perigee
    if e_mag > 1e-8 and N_mag > 1e-8:
        w = np.arccos(np.clip(np.dot(N_vec, e_vec) / (N_mag * e_mag), -1.0, 1.0))
        if e_vec[2] < 0:
            w = 2 * np.pi - w
    else:
        w = 0.0  # undefined for circular/equatorial

    # True anomaly
    if e_mag > 1e-8:
        nu = np.arccos(np.clip(np.dot(e_vec, r_eci_m) / (e_mag * r_norm), -1.0, 1.0))
        if v_radial < 0:
            nu = 2 * np.pi - nu
    else:
        if inc > 1e-8:
            # Circular but inclined: use argument of latitude
            u = np.arccos(np.clip(np.dot(N_vec, r_eci_m) / (N_mag * r_norm), -1.0, 1.0))
            if r_eci_m[2] < 0:
                u = 2 * np.pi - u
            nu = u
        else:
            # Circular and equatorial: use true longitude
            x, y = r_eci_m[0], r_eci_m[1]
            l = np.arccos(np.clip(x / r_norm, -1.0, 1.0))
            if y < 0:
                l = 2 * np.pi - l
            nu = l

    # Semi-major axis
    a = h_mag**2 / (mu * (1 - e_mag**2))

    return [a, e_mag, w, RAAN, inc, nu]




def stateCalculator(semi_major_m, ecc, inc_rad, RAAN_rad, omega_rad, nu_rad):
    # 1. Yarı latus rectum
    p = semi_major_m * (1 - ecc**2)

    # 2. Konum büyüklüğü
    r_norm_m = p / (1 + ecc * np.cos(nu_rad))

    # 3. Konum vektörü PQW
    r_PQW = np.array([
        r_norm_m * np.cos(nu_rad),
        r_norm_m * np.sin(nu_rad),
        0
    ])

    # 4. Hız bileşenleri PQW
    v_r = np.sqrt(mu / p) * ecc * np.sin(nu_rad)
    v_theta = np.sqrt(mu / p) * (1 + ecc * np.cos(nu_rad))

    v_PQW = np.array([
        v_r * np.cos(nu_rad) - v_theta * np.sin(nu_rad),
        v_r * np.sin(nu_rad) + v_theta * np.cos(nu_rad),
        0
    ])

    # 5. Dönüşüm matrisleri
    cos_O = np.cos(RAAN_rad)
    sin_O = np.sin(RAAN_rad)
    cos_i = np.cos(inc_rad)
    sin_i = np.sin(inc_rad)
    cos_w = np.cos(omega_rad)
    sin_w = np.sin(omega_rad)

    R3_O = np.array([
        [ cos_O,  sin_O, 0],
        [-sin_O,  cos_O, 0],
        [    0,     0, 1]
    ])
    R1_i = np.array([
        [1,     0,      0],
        [0,  cos_i,  sin_i],
        [0, -sin_i,  cos_i]
    ])
    R3_w = np.array([
        [ cos_w,  sin_w, 0],
        [-sin_w,  cos_w, 0],
        [    0,     0, 1]
    ])

    # Toplam dönüşüm matrisi Qx
    Qx = R3_O @ R1_i @ R3_w

    # 6. ECI konum ve hız
    r_eci_m = Qx @ r_PQW
    v_eci_mps = Qx @ v_PQW

    return r_eci_m, v_eci_mps