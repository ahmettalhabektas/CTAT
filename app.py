import streamlit as st
import numpy as np
import math
import matplotlib.pyplot as plt
from skyfield.api import load
from datetime import datetime, timezone
from OrbitLibrary import stateCalculator, orbitIntegrator, get_beta_angel, orbitalElementsCalculator, get_heat_fluxes
import plotly.graph_objects as go

# Load ephemeris data
ephemeris = load('de432s.bsp')  
sun = ephemeris['sun']
earth = ephemeris['earth']

# Convert datetime to Skyfield time
ts = load.timescale()

# --- Initialize Session State ---
# This will store the simulation results so they persist between reruns
if 'simulation_results' not in st.session_state:
    st.session_state.simulation_results = None

# --- Constants ---
earth_radius = 6.3781366e6  # Radius of Earth at equator in meters
G = 6.6742867e-11           # Universal Gravitational Constant in N.m^2/kg^2
earth_mass = 5.9721426e24   # Mass of Earth in kg
mu = G * earth_mass


# Data extracted from the provided text
material_data = {
    "Aluminum": {
        "2014-0": {"p (kg/cm 3)": 0.00277, "k (W/cm°C)": 1.887, "Cp (W-hr/kg°C)": 0.256},
        "2017-0": {"p (kg/cm 3)": 0.00277, "k (W/cm°C)": 1.921, "Cp (W-hr/kg°C)": 0.256},
        "2024-0": {"p (kg/cm 3)": 0.00277, "k (W/cm°C)": 1.887, "Cp (W-hr/kg°C)": 0.256},
        "3003-0": {"p (kg/cm 3)": 0.00277, "k (W/cm°C)": 1.766, "Cp (W-hr/kg°C)": 0.256},
        "3004-0": {"p (kg/cm 3)": 0.00277, "k (W/cm°C)": 1.627, "Cp (W-hr/kg°C)": 0.256},
        "5005-0": {"p (kg/cm 3)": 0.00277, "k (W/cm°C)": 2.060, "Cp (W-hr/kg°C)": 0.267},
        "5050-0": {"p (kg/cm 3)": 0.00277, "k (W/cm°C)": 1.921, "Cp (W-hr/kg°C)": 0.256},
        "5052-0": {"p (kg/cm 3)": 0.00277, "k (W/cm°C)": 1.385, "Cp (W-hr/kg°C)": 0.256},
        "5056-0": {"p (kg/cm 3)": 0.00277, "k (W/cm°C)": 1.160, "Cp (W-hr/kg°C)": 0.256},
        "5083-0": {"p (kg/cm 3)": 0.00277, "k (W/cm°C)": 1.177, "Cp (W-hr/kg°C)": 0.267},
        "5086-0": {"p (kg/cm 3)": 0.00277, "k (W/cm°C)": 1.264, "Cp (W-hr/kg°C)": 0.267},
        "5154-0": {"p (kg/cm 3)": 0.00277, "k (W/cm°C)": 1.264, "Cp (W-hr/kg°C)": 0.267},
        "5456-0": {"p (kg/cm 3)": 0.00277, "k (W/cm°C)": 1.177, "Cp (W-hr/kg°C)": 0.267},
        "6061-T4": {"p (kg/cm 3)": 0.00277, "k (W/cm°C)": 1.558, "Cp (W-hr/kg°C)": 0.267},
        "6061-T6": {"p (kg/cm 3)": 0.00277, "k (W/cm°C)": 1.679, "Cp (W-hr/kg°C)": 0.267},
        "7075-T6-T7": {"p (kg/cm 3)": 0.00277, "k (W/cm°C)": 1.212, "Cp (W-hr/kg°C)": 0.267},
    },
    "Beryllium": {
        "Beryllium": {"p (kg/cm 3)": 0.00185, "k (W/cm°C)": 1.506, "Cp (W-hr/kg°C)": 0.523},
        "Be-96A": {"p (kg/cm 3)": 0.00183, "k (W/cm°C)": 1.419, "Cp (W-hr/kg°C)": 0.500},
        "Beryllium oxide": {"p (kg/cm 3)": 0.00230, "k (W/cm°C)": 1.385, "Cp (W-hr/kg°C)": 0.291},
        "Beryllia": {"p (kg/cm 3)": 0.00304, "k (W/cm°C)": 2.718, "Cp (W-hr/kg°C)": 0.291},
    },
    "Copper": {
        "C10200": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 3.912, "Cp (W-hr/kg°C)": 0.107},
        "C10400,CX": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 3.877, "Cp (W-hr/kg°C)": 0.107},
        "Cll000": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 3.912, "Cp (W-hr/kg°C)": 0.107},
        "Cll300,CXX": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 3.877, "Cp (W-hr/kg°C)": 0.107},
        "C12200": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 3.393, "Cp (W-hr/kg°C)": 0.107},
        "C14500": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 3.549, "Cp (W-hr/kg°C)": 0.107},
        "C14700": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 3.739, "Cp (W-hr/kg°C)": 0.107},
        "C15000": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 3.670, "Cp (W-hr/kg°C)": 0.107},
        "C15500": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 3.462, "Cp (W-hr/kg°C)": 0.107},
        "C18200": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 3.237, "Cp (W-hr/kg°C)": 0.107},
        "C19400": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 2.597, "Cp (W-hr/kg°C)": 0.107},
        "C26000": {"p (kg/cm 3)": 0.00858, "k (W/cm°C)": 1.212, "Cp (W-hr/kg°C)": 0.105},
        "C26800, C27000": {"p (kg/cm 3)": 0.00858, "k (W/cm°C)": 1.160, "Cp (W-hr/kg°C)": 0.105},
        "C28000": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 1.229, "Cp (W-hr/kg°C)": 0.105},
        "C31400": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 1.800, "Cp (W-hr/kg°C)": 0.105},
        "C33000, CX": {"p (kg/cm 3)": 0.00858, "k (W/cm°C)": 0.012, "Cp (W-hr/kg°C)": 0.105},
        "C34000": {"p (kg/cm 3)": 0.00858, "k (W/cm°C)": 1.160, "Cp (W-hr/kg°C)": 0.105},
        "C34200, CX": {"p (kg/cm 3)": 0.00858, "k (W/cm°C)": 1.160, "Cp (W-hr/kg°C)": 0.105},
        "C36000": {"p (kg/cm 3)": 0.00858, "k (W/cm°C)": 1.160, "Cp (W-hr/kg°C)": 0.105},
        "C36500, CX": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 1.229, "Cp (W-hr/kg°C)": 0.105},
        "C37000": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 1.194, "Cp (W-hr/kg°C)": 0.105},
        "C37700": {"p (kg/cm 3)": 0.00858, "k (W/cm°C)": 1.229, "Cp (W-hr/kg°C)": 0.105},
        "C38500": {"p (kg/cm 3)": 0.00858, "k (W/cm°C)": 1.229, "Cp (W-hr/kg°C)": 0.105},
        "C44300, CX": {"p (kg/cm 3)": 0.00858, "k (W/cm°C)": 1.108, "Cp (W-hr/kg°C)": 0.105},
        "C46400, CX": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 1.160, "Cp (W-hr/kg°C)": 0.105},
        "C48500": {"p (kg/cm 3)": 0.00858, "k (W/cm°C)": 1.160, "Cp (W-hr/kg°C)": 0.105},
        "C50500": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 2.077, "Cp (W-hr/kg°C)": 0.105},
        "C51000": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 0.692, "Cp (W-hr/kg°C)": 0.105},
        "C52100": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 0.623, "Cp (W-hr/kg°C)": 0.105},
        "C52400": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 0.502, "Cp (W-hr/kg°C)": 0.105},
        "C54400": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 0.866, "Cp (W-hr/kg°C)": 0.105},
        "C61400": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.675, "Cp (W-hr/kg°C)": 0.105},
        "C63800": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 0.398, "Cp (W-hr/kg°C)": 0.105},
        "C64700": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 1.766, "Cp (W-hr/kg°C)": 0.105},
        "C65100": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 0.571, "Cp (W-hr/kg°C)": 0.105},
        "C65500": {"p (kg/cm 3)": 0.00858, "k (W/cm°C)": 0.364, "Cp (W-hr/kg°C)": 0.105},
        "C66700": {"p (kg/cm 3)": 0.00858, "k (W/cm°C)": 0.969, "Cp (W-hr/kg°C)": 0.105},
        "C67500": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 1.056, "Cp (W-hr/kg°C)": 0.105},
        "C68700": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 1.004, "Cp (W-hr/kg°C)": 0.105},
        "C68800": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 0.398, "Cp (W-hr/kg°C)": 0.105},
        "C82000": {"p (kg/cm 3)": 0.00858, "k (W/cm°C)": 2.597, "Cp (W-hr/kg°C)": 0.116},
        "C82200": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 1.835, "Cp (W-hr/kg°C)": 0.116},
        "C82400": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 1.333, "Cp (W-hr/kg°C)": 0.116},
        "C82500": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 1.298, "Cp (W-hr/kg°C)": 0.116},
        "C82600": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 1.264, "Cp (W-hr/kg°C)": 0.116},
        "C82800": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 1.229, "Cp (W-hr/kg°C)": 0.116},
        "C83600": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 0.727, "Cp (W-hr/kg°C)": 0.105},
        "C86200, CX": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.364, "Cp (W-hr/kg°C)": 0.105},
        "C87400": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 0.277, "Cp (W-hr/kg°C)": 0.105},
        "C90300, Cx": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 0.727, "Cp (W-hr/kg°C)": 0.105},
        "C92200, Cx": {"p (kg/cm 3)": 0.00858, "k (W/cm°C)": 0.727, "Cp (W-hr/kg°C)": 0.105},
        "C93200": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 0.589, "Cp (W-hr/kg°C)": 0.105},
        "C93700": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 0.467, "Cp (W-hr/kg°C)": 0.105},
        "C94700": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 0.537, "Cp (W-hr/kg°C)": 0.105},
        "C94800": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 0.381, "Cp (W-hr/kg°C)": 0.105},
        "C99300": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.433, "Cp (W-hr/kg°C)": 0.116},
    },
    "Delrin": {
        "Delrin": {"p (kg/cm 3)": 0.00130, "k (W/cm°C)": 0.004, "Cp (W-hr/kg°C)": 0.407}
    },
    "Gallium arsenide": {
        "Gallium arsenide": {"p (kg/cm 3)": 0.00526, "k (W/cm°C)": 0.329, "Cp (W-hr/kg°C)": 0.093}
    },
    "Germanium": {
        "Germanium": {"p (kg/cm 3)": 0.00526, "k (W/cm°C)": 0.606, "Cp (W-hr/kg°C)": 0.090}
    },
    "Glass": {
        "Fused quartz": {"p (kg/cm 3)": 0.00221, "k (W/cm°C)": 0.015, "Cp (W-hr/kg°C)": 0.198}
    },
    "Hydrazine": {
        "Liquid": {"p (kg/cm 3)": 0.00100, "k (W/cm°C)": 0.005, "Cp (W-hr/kg°C)": 0.861},
        "Solid": {"p (kg/cm 3)": 0.00116, "k (W/cm°C)": 0.017, "Cp (W-hr/kg°C)": 0.558}
    },
    "Invar": {
        "Invar": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.133, "Cp (W-hr/kg°C)": 0.140}
    },
    "Kapton": {
        "Standard": {"p (kg/cm 3)": 0.00141, "k (W/cm°C)": 0.002, "Cp (W-hr/kg°C)": 0.279},
        "(Black)": {"p (kg/cm 3)": 0.00130, "k (W/cm°C)": 0.002, "Cp (W-hr/kg°C)": 0.302}
    },
    "Magnesium": {
        "AZ31B-F, A": {"p (kg/cm 3)": 0.00180, "k (W/cm°C)": 0.762, "Cp (W-hr/kg°C)": 0.291},
        "AZ61A-F": {"p (kg/cm 3)": 0.00180, "k (W/cm°C)": 0.589, "Cp (W-hr/kg°C)": 0.291},
        "AZ80A-T5": {"p (kg/cm 3)": 0.00180, "k (W/cm°C)": 0.502, "Cp (W-hr/kg°C)": 0.291},
        "ZK60A-T5": {"p (kg/cm 3)": 0.00180, "k (W/cm°C)": 1.194, "Cp (W-hr/kg°C)": 0.291},
        "HK31 A-H24": {"p (kg/cm 3)": 0.00180, "k (W/cm°C)": 1.142, "Cp (W-hr/kg°C)": 0.291},
        "HM21 A-T8": {"p (kg/cm 3)": 0.00180, "k (W/cm°C)": 1.367, "Cp (W-hr/kg°C)": 0.291},
        "HM31 A-T5": {"p (kg/cm 3)": 0.00180, "k (W/cm°C)": 1.039, "Cp (W-hr/kg°C)": 0.291},
        "AZ81A": {"p (kg/cm 3)": 0.00180, "k (W/cm°C)": 0.502, "Cp (W-hr/kg°C)": 0.291},
        "AZ91A, a": {"p (kg/cm 3)": 0.00180, "k (W/cm°C)": 0.537, "Cp (W-hr/kg°C)": 0.291},
        "EZ33A-T5": {"p (kg/cm 3)": 0.00180, "k (W/cm°C)": 1.004, "Cp (W-hr/kg°C)": 0.291},
        "HK31 A-T6": {"p (kg/cm 3)": 0.00180, "k (W/cm°C)": 0.900, "Cp (W-hr/kg°C)": 0.291},
    },
    "Molybdenum": {
        "Molybdenum": {"p (kg/cm 3)": 0.01024, "k (W/cm°C)": 1.471, "Cp (W-hr/kg°C)": 0.076},
        "TZM": {"p (kg/cm 3)": 0.01024, "k (W/cm°C)": 1.471, "Cp (W-hr/kg°C)": 0.076},
    },
    "Nickel": {
        "INCO Alloy": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.123, "Cp (W-hr/kg°C)": 0.128},
        "Incol": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.114, "Cp (W-hr/kg°C)": 0.128},
        "Incone1825": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 0.111, "Cp (W-hr/kg°C)": 0.128},
        "Incone1600": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.113, "Cp (W-hr/kg°C)": 0.128},
        "Incone1601": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.113, "Cp (W-hr/kg°C)": 0.128},
        "Incone1625": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.118, "Cp (W-hr/kg°C)": 0.128},
        "Mone1400": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.218, "Cp (W-hr/kg°C)": 0.116},
        "Mone1404": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 0.211, "Cp (W-hr/kg°C)": 0.116},
        "Monel R-405": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 0.218, "Cp (W-hr/kg°C)": 0.116},
        "Monel K-500": {"p (kg/cm 3)": 0.00858, "k (W/cm°C)": 0.175, "Cp (W-hr/kg°C)": 0.116},
        "Mone1502": {"p (kg/cm 3)": 0.00858, "k (W/cm°C)": 0.175, "Cp (W-hr/kg°C)": 0.116},
        "80 Ni": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 0.004, "Cp (W-hr/kg°C)": 0.128},
        "75 Ni": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 0.004, "Cp (W-hr/kg°C)": 0.128},
        "70 Ni": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 0.004, "Cp (W-hr/kg°C)": 0.128},
        "60 Ni": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 0.004, "Cp (W-hr/kg°C)": 0.128},
        "Hast": {"p (kg/cm 3)": 0.00913, "k (W/cm°C)": 0.134, "Cp (W-hr/kg°C)": 0.105},
        "Haste": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 0.113, "Cp (W-hr/kg°C)": 0.105},
        "Alloy C-276": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 0.130, "Cp (W-hr/kg°C)": 0.116},
        "Alloy G": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 1.541, "Cp (W-hr/kg°C)": 0.105},
        "Incone1700": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.125, "Cp (W-hr/kg°C)": 0.128},
        "TDNI": {"p (kg/cm 3)": 0.00886, "k (W/cm°C)": 0.467, "Cp (W-hr/kg°C)": 0.128},
        "Udimet500": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.244, "Cp (W-hr/kg°C)": 0.116},
        "Has X": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 0.158, "Cp (W-hr/kg°C)": 0.128},
        "Udimet HX": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 0.158, "Cp (W-hr/kg°C)": 0.128},
        "Unite HX": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 0.158, "Cp (W-hr/kg°C)": 0.128},
        "INCOHX": {"p (kg/cm 3)": 0.00830, "k (W/cm°C)": 0.158, "Cp (W-hr/kg°C)": 0.128},
    },
    "Silicon": {
        "Silicon": {"p (kg/cm 3)": 0.00233, "k (W/cm°C)": 1.489, "Cp (W-hr/kg°C)": 0.198}
    },
    "Stainless steel": {
        "201,202": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.163, "Cp (W-hr/kg°C)": 0.140},
        "203EX": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.163, "Cp (W-hr/kg°C)": 0.140},
        "301": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.163, "Cp (W-hr/kg°C)": 0.140},
        "302": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.163, "Cp (W-hr/kg°C)": 0.140},
        "302B": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.159, "Cp (W-hr/kg°C)": 0.140},
        "302HQ": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.113, "Cp (W-hr/kg°C)": 0.140},
        "303, 303 Se": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.163, "Cp (W-hr/kg°C)": 0.140},
        "303 PLUS-X": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.163, "Cp (W-hr/kg°C)": 0.140},
        "304": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.163, "Cp (W-hr/kg°C)": 0.140},
        "304L, 304LN": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.163, "Cp (W-hr/kg°C)": 0.140},
        "305": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.163, "Cp (W-hr/kg°C)": 0.140},
        "308": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.152, "Cp (W-hr/kg°C)": 0.140},
        "309,309S": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.156, "Cp (W-hr/kg°C)": 0.140},
        "310,310S": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.142, "Cp (W-hr/kg°C)": 0.140},
        "316": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.163, "Cp (W-hr/kg°C)": 0.140},
        "316L": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.163, "Cp (W-hr/kg°C)": 0.140},
        "317": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.163, "Cp (W-hr/kg°C)": 0.140},
        "321": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.161, "Cp (W-hr/kg°C)": 0.140},
        "347-348": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.161, "Cp (W-hr/kg°C)": 0.140},
        "384-385": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.164, "Cp (W-hr/kg°C)": 0.140},
        "403": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.249, "Cp (W-hr/kg°C)": 0.128},
        "405": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.270, "Cp (W-hr/kg°C)": 0.128},
        "410,410CB": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.249, "Cp (W-hr/kg°C)": 0.128},
        "414": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.249, "Cp (W-hr/kg°C)": 0.128},
        "416,416SE": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.249, "Cp (W-hr/kg°C)": 0.128},
        "420": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.249, "Cp (W-hr/kg°C)": 0.128},
        "420F": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.249, "Cp (W-hr/kg°C)": 0.128},
        "429": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.256, "Cp (W-hr/kg°C)": 0.128},
        "430": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.261, "Cp (W-hr/kg°C)": 0.128},
        "430F-430FSE": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.261, "Cp (W-hr/kg°C)": 0.128},
        "431": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.203, "Cp (W-hr/kg°C)": 0.128},
        "434": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.263, "Cp (W-hr/kg°C)": 0.128},
        "436": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.239, "Cp (W-hr/kg°C)": 0.128},
        "440A, B, C": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.242, "Cp (W-hr/kg°C)": 0.128},
        "446": {"p (kg/cm 3)": 0.00747, "k (W/cm°C)": 0.209, "Cp (W-hr/kg°C)": 0.140},
        "501": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.367, "Cp (W-hr/kg°C)": 0.128},
        "502": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.367, "Cp (W-hr/kg°C)": 0.128},
        "JS700": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.147, "Cp (W-hr/kg°C)": 0.140},
        "Uniloy 326": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.196, "Cp (W-hr/kg°C)": 0.116},
        "CA-6NM": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.251, "Cp (W-hr/kg°C)": 0.128},
        "CA-15": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.251, "Cp (W-hr/kg°C)": 0.128},
        "CB-30": {"p (kg/cm 3)": 0.00747, "k (W/cm°C)": 0.222, "Cp (W-hr/kg°C)": 0.128},
        "CC-50": {"p (kg/cm 3)": 0.00747, "k (W/cm°C)": 0.218, "Cp (W-hr/kg°C)": 0.140},
        "CF-3M": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.163, "Cp (W-hr/kg°C)": 0.140},
        "CD-4M Cu": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.152, "Cp (W-hr/kg°C)": 0.128},
        "CE-30": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.147, "Cp (W-hr/kg°C)": 0.163},
        "CF-3": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.159, "Cp (W-hr/kg°C)": 0.140},
        "CF-8": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.159, "Cp (W-hr/kg°C)": 0.140},
        "CF-20": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.159, "Cp (W-hr/kg°C)": 0.140},
        "CF-8M, CF-12M": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.163, "Cp (W-hr/kg°C)": 0.140},
        "CF-8C": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.161, "Cp (W-hr/kg°C)": 0.140},
        "CF- 16F": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.163, "Cp (W-hr/kg°C)": 0.140},
        "CG-8M": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.163, "Cp (W-hr/kg°C)": 0.140},
        "CH-20": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.142, "Cp (W-hr/kg°C)": 0.140},
        "CK-20": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.137, "Cp (W-hr/kg°C)": 0.140},
        "CN-7M": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.209, "Cp (W-hr/kg°C)": 0.128},
        "HA": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.260, "Cp (W-hr/kg°C)": 0.128},
        "HC": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.218, "Cp (W-hr/kg°C)": 0.140},
        "HD": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.218, "Cp (W-hr/kg°C)": 0.140},
        "HE": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.147, "Cp (W-hr/kg°C)": 0.163},
        "HF": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.144, "Cp (W-hr/kg°C)": 0.140},
        "HH": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.142, "Cp (W-hr/kg°C)": 0.140},
        "HI": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.142, "Cp (W-hr/kg°C)": 0.140},
        "HK": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.137, "Cp (W-hr/kg°C)": 0.140},
        "HL": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.142, "Cp (W-hr/kg°C)": 0.140},
        "HN": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.130, "Cp (W-hr/kg°C)": 0.128},
        "HP": {"p (kg/cm 3)": 0.00775, "k (W/cm°C)": 0.130, "Cp (W-hr/kg°C)": 0.128},
        "HT": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.121, "Cp (W-hr/kg°C)": 0.128},
        "HU": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.121, "Cp (W-hr/kg°C)": 0.128},
        "HW": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.125, "Cp (W-hr/kg°C)": 0.128},
        "HX": {"p (kg/cm 3)": 0.00803, "k (W/cm°C)": 0.125, "Cp (W-hr/kg°C)": 0.128},
    },
    "Tantalum": {
        "Tantalum": {"p (kg/cm 3)": 0.01661, "k (W/cm°C)": 0.545, "Cp (W-hr/kg°C)": 0.042}
    },
    "Teflon": {
        "FEP": {"p (kg/cm 3)": 0.00221, "k (W/cm°C)": 0.002, "Cp (W-hr/kg°C)": 0.279},
        "TFE": {"p (kg/cm 3)": 0.00221, "k (W/cm°C)": 0.002, "Cp (W-hr/kg°C)": 0.267}
    },
    "Titanium": {
        "Ti-5A1-2.5 Sn": {"p (kg/cm 3)": 0.00443, "k (W/cm°C)": 0.078, "Cp (W-hr/kg°C)": 0.145},
        "Ti-5AL-6Sn-2Zr-1Mo": {"p (kg/cm 3)": 0.00443, "k (W/cm°C)": 0.066, "Cp (W-hr/kg°C)": 0.145},
        "Ti-8AL- 1Mo- 1V": {"p (kg/cm 3)": 0.00443, "k (W/cm°C)": 0.073, "Cp (W-hr/kg°C)": 0.145},
        "Ti-6A1-4V cast": {"p (kg/cm 3)": 0.00443, "k (W/cm°C)": 0.073, "Cp (W-hr/kg°C)": 0.159},
        "Ti-6A1-2Sn-4Zr-6Mo": {"p (kg/cm 3)": 0.00471, "k (W/cm°C)": 0.071, "Cp (W-hr/kg°C)": 0.137},
        "Ti-6A1-6V-2Sn": {"p (kg/cm 3)": 0.00443, "k (W/cm°C)": 0.073, "Cp (W-hr/kg°C)": 0.180},
        "Ti-6A1-2Sn-4Zr-2Mo": {"p (kg/cm 3)": 0.00443, "k (W/cm°C)": 0.061, "Cp (W-hr/kg°C)": 0.116},
    },
    "Tungsten": {
        "Tungsten": {"p (kg/cm 3)": 0.01938, "k (W/cm°C)": 1.679, "Cp (W-hr/kg°C)": 0.040}
    },
}

# Optical properties data
optical_data = {
    "Optical Solar Reflectors (OSR)": {
        "Optical solar reflector (OSR), silvered fused silica (quartz)*": {"Solar": 0.07, "IR": 0.80},
        "Optical solar reflector (OSR), diffuse*": {"Solar": 0.10, "IR": 0.80},
        "Optical solar reflector, indium-tin-oxide (ITO) coated*": {"Solar": 0.07, "IR": 0.76},
        "Optical solar reflector, silvered quartz, Helios program": {"Solar": 0.07, "IR": 0.79},
        "Teflon, aluminized, 0.5 mil*": {"Solar": 0.14, "IR": 0.40},
        "Teflon, aluminized, 1 mil*": {"Solar": 0.14, "IR": 0.48},
        "Teflon, aluminized, 2 mil, sample 1": {"Solar": 0.14, "IR": 0.60},
        "Teflon, aluminized, 2 mil, sample 2*": {"Solar": 0.08, "IR": 0.66},
        "Teflon, aluminized, tape, 2 mil*": {"Solar": 0.17, "IR": 0.76},
        "Teflon, aluminized, sheet, 2 mil*": {"Solar": 0.16, "IR": 0.65},
        "Teflon, aluminized, 5 mil, sample 1": {"Solar": 0.22, "IR": 0.81},
        "Teflon, aluminized, 5 mil, sample 2*": {"Solar": 0.13, "IR": 0.81},
        "Teflon, aluminized, 5 mil, sample 3*": {"Solar": 0.17, "IR": 0.77},
        "Teflon, aluminized, 5 mil, sample 4": {"Solar": 0.14, "IR": 0.75},
        "Teflon, aluminized, 7.5 mil*": {"Solar": 0.15, "IR": 0.80},
        "Teflon, aluminized, 10 mil, sample 1": {"Solar": 0.13, "IR": 0.87},
        "Teflon, aluminized, 10 mil, sample 2*": {"Solar": 0.17, "IR": 0.83},
        "Teflon, aluminized, 10 mil, sample 3*": {"Solar": 0.15, "IR": 0.85},
        "Teflon, silvered, 2 mil*": {"Solar": 0.08, "IR": 0.68},
        "Teflon, silvered, 5 mil": {"Solar": 0.08, "IR": 0.81},
        "Teflon, silvered, 10 mil*": {"Solar": 0.09, "IR": 0.88}
    },
    "Black Coatings": {
        "Black Z306 polyurethane paint, 3 mils thick, BOL*": {"Solar": 0.95, "IR": 0.87},
        "Black Z306 polyurethane paint, 3 mils thick, 3 years GEO*": {"Solar": 0.93, "IR": 0.87},
        "Black Z306 polyurethane paint, 3 mils thick, 5 years GEO*": {"Solar": 0.92, "IR": 0.87},
        "Carbon black paint NS-7": {"Solar": 0.96, "IR": 0.88},
        "Catalac black paint": {"Solar": 0.96, "IR": 0.88},
        "Chemglaze Z306 black paint, BOL": {"Solar": 0.96, "IR": 0.91},
        "Chemglaze Z306 black paint, EOL*": {"Solar": 0.96, "IR": 0.84},
        "Delrin black plastic": {"Solar": 0.96, "IR": 0.87},
        "Ebanol C black": {"Solar": 0.97, "IR": 0.73},
        "Ebanol C black, 384 hours UV": {"Solar": 0.97, "IR": 0.75},
        "GSFC black paint 313-1": {"Solar": 0.96, "IR": 0.86},
        "GSFC black silicate MS-94": {"Solar": 0.96, "IR": 0.89},
        "Hughson black paint H322": {"Solar": 0.96, "IR": 0.86},
        "Hughson black paint L-300": {"Solar": 0.95, "IR": 0.84},
        "Martin black paint N-150-1": {"Solar": 0.94, "IR": 0.94},
        "Martin Black Velvet paint": {"Solar": 0.91, "IR": 0.94},
        "Paladin black lacquer": {"Solar": 0.95, "IR": 0.75},
        "Parsons black paint": {"Solar": 0.98, "IR": 0.91},
        "Pyramil black on beryllium-copper": {"Solar": 0.92, "IR": 0.72},
        "Rough black matte, black paint*": {"Solar": 0.90, "IR": 0.90},
        "3M Black Velvet Paint, BOL": {"Solar": 0.97, "IR": 0.91},
        "3M Black Velvet Paint, 2.5 years*": {"Solar": 0.97, "IR": 0.84},
        "3M Black Velvet Paint, EOL*": {"Solar": 0.97, "IR": 0.84},
        "Velvestat black plastic": {"Solar": 0.96, "IR": 0.85}
    },
    "Films and Tapes": {
        "Aclar film, aluminized, 1 mil": {"Solar": 0.12, "IR": 0.45},
        "Aclar film, aluminized, 2 mil": {"Solar": 0.11, "IR": 0.62},
        "Aclar film, aluminized, 5 mil": {"Solar": 0.11, "IR": 0.73},
        "Kapton, aluminized, aluminum side*": {"Solar": 0.12, "IR": 0.03},
        "Kapton, aluminized, 0.08 mil": {"Solar": 0.23, "IR": 0.24},
        "Kapton, aluminized, 0.15 mil": {"Solar": 0.25, "IR": 0.34},
        "Kapton, aluminized, 0.25 mil": {"Solar": 0.31, "IR": 0.45},
        "Kapton, aluminized, 0.50 mil": {"Solar": 0.34, "IR": 0.55},
        "Kapton, aluminized, 0.50 mil, Dacron cloth reinforced*": {"Solar": 0.35, "IR": 0.53},
        "Kapton, aluminized, 1 mil, sample 1": {"Solar": 0.38, "IR": 0.67},
        "Kapton, aluminized, 1 mil, sample 2, BOL*": {"Solar": 0.36, "IR": 0.61},
        "Kapton, aluminized, 1 mil, sample 2, 3 years GEO*": {"Solar": 0.54, "IR": 0.61},
        "Kapton, aluminized, 1 mil, sample 2, 5 years GEO*": {"Solar": 0.66, "IR": 0.61},
        "Kapton, aluminized, 1.5 mil": {"Solar": 0.40, "IR": 0.71},
        "Kapton, aluminized, 2 mil, sample 1, BOL*": {"Solar": 0.39, "IR": 0.73},
        "Kapton, aluminized, 2 mil, sample 1, 3 years*": {"Solar": 0.55, "IR": 0.73},
        "Kapton, aluminized, 2 mil, sample 1, 5 years*": {"Solar": 0.67, "IR": 0.73},
        "Kapton, aluminized, 2 mil, sample 2*": {"Solar": 0.41, "IR": 0.75},
        "Kapton, aluminized, 2 mil, with indium-tin-oxide coating, BOL*": {"Solar": 0.34, "IR": 0.75},
        "Kapton, aluminized, 2 mil, with indium-tin-oxide, 3 years*": {"Solar": 0.47, "IR": 0.75},
        "Kapton, aluminized, 3 mil": {"Solar": 0.45, "IR": 0.79},
        "Kapton, aluminized, 5 mil, sample 1, BOL*": {"Solar": 0.49, "IR": 0.82},
        "Kapton, aluminized, 5 mil, sample 1, 2.5 years*": {"Solar": 0.61, "IR": 0.83},
        "Kapton, aluminized, 5 mil, sample 1, EOL*": {"Solar": 0.70, "IR": 0.83},
        "Kapton, aluminized, 5 mil, sample 2": {"Solar": 0.46, "IR": 0.83},
        "Kapton, aluminized, silicon oxide coated, 0.5 mil, BOL": {"Solar": 0.12, "IR": 0.18},
        "Kapton, aluminized, silicon oxide coated, 0.5 mil, 4000 hours UV": {"Solar": 0.28, "IR": 0.24},
        "Kapton, aluminized, chromium/silicon oxide coated (green), 1 mil": {"Solar": 0.86, "IR": 0.78},
        "Kapton, aluminized, aluminum-oxide coated, 1 mil": {"Solar": 0.12, "IR": 0.20},
        "Kapton, aluminized, aluminum oxide coated, 1 mil, 1800 hours UV": {"Solar": 0.12, "IR": 0.20},
        "Kapton, aluminized, silicon oxide coated, 1 mil": {"Solar": 0.11, "IR": 0.33},
        "Kapton, aluminized, silicon oxide coated, 1 mil, 2400 hours UV": {"Solar": 0.22, "IR": 0.33},
        "Kapton, silvered, aluminum oxide coated, 1 mil": {"Solar": 0.08, "IR": 0.19},
        "Kapton, silvered, aluminum oxide coated, 1 mil, 2400 hours UV": {"Solar": 0.08, "IR": 0.21},
        "Kapton, black (carbon loaded), 1 mil, BOL": {"Solar": 0.92, "IR": 0.88},
        "Kapton, black (carbon loaded), 1 mil, 5 years GEO*": {"Solar": 0.92, "IR": 0.88},
        "Kapton, black (carbon loaded), 1 mil, 10 years GEO*": {"Solar": 0.89, "IR": 0.88},
        "Kimfoil polycarbonate film, aluminized, 0.8 mil": {"Solar": 0.19, "IR": 0.23},
        "Kimfoil polycarbonate film, aluminized, 0.20 mil": {"Solar": 0.20, "IR": 0.30},
        "Kimfoil polycarbonate film, aluminized, 0.24 mil": {"Solar": 0.17, "IR": 0.28},
        "Mylar, aluminized, 0.15 mil (internal use only)": {"Solar": 0.18, "IR": 0.28},
        "Mylar, aluminized, 0.25 mil (internal use only)": {"Solar": 0.15, "IR": 0.34},
        "Mylar, aluminized, 3 mil (internal use only)": {"Solar": 0.19, "IR": 0.76},
        "Silica cloth*": {"Solar": 0.30, "IR": 0.86},
        "Skylab sail, initial": {"Solar": 0.26, "IR": 0.35},
        "Skylab sail, 1900 hours UV": {"Solar": 0.29, "IR": 0.36},
        "Skylab parasol fabric (orange), initial": {"Solar": 0.26, "IR": 0.86},
        "Skylab parasol fabric (orange), 2400 hours UV": {"Solar": 0.24, "IR": 0.86},
        "Tedlar, goldized, 0.5 mil": {"Solar": 0.22, "IR": 0.49},
        "Tedlar, goldized, 1 mil": {"Solar": 0.22, "IR": 0.58},
        "Tefzel, goldized, 0.5 mil": {"Solar": 0.23, "IR": 0.47},
        "Tefzel, goldized, 1 mil": {"Solar": 0.29, "IR": 0.61},
        "Teflon, goldized, 0.5 mil": {"Solar": 0.24, "IR": 0.43},
        "Teflon, goldized, 1 mil": {"Solar": 0.51, "IR": 0.52},
        "Teflon, goldized, 5 mil": {"Solar": 0.65, "IR": 0.81},
        "Teflon, goldized, 10 mil": {"Solar": 0.23, "IR": 0.82},
        "Tape, 235-3M, black": {"Solar": 0.95, "IR": 0.90},
        "Tape, aluminum*": {"Solar": 0.10, "IR": 0.04},
        "Tape, 425-3M aluminum foil": {"Solar": 0.20, "IR": 0.03},
        "Tape, aluminum, 2 mil, BOL*": {"Solar": 0.15, "IR": 0.04},
        "Tape, 850-3M, aluminized Mylar": {"Solar": 0.15, "IR": 0.59},
        "Tape, 7361 Mystic aluminized Kapton*": {"Solar": 0.09, "IR": 0.03},
        "Tape, 7452 Mystic aluminum foil": {"Solar": 0.14, "IR": 0.03},
        "Tape, 7800 Mystic aluminum foil": {"Solar": 0.21, "IR": 0.03},
        "Tape, Y9360-3M, aluminized Mylar": {"Solar": 0.19, "IR": 0.03}
    },
    "White Coatings": {
        "Skyspar, Andrew Brown Co.*": {"Solar": 0.22, "IR": 0.91},
        "Barium sulphate with polyvinyl alcohol": {"Solar": 0.06, "IR": 0.88},
        "Biphenyl (white solid)": {"Solar": 0.23, "IR": 0.86},
        "Cat-a-lac white paint": {"Solar": 0.24, "IR": 0.90},
        "Chemglaze A276 white paint*": {"Solar": 0.23, "IR": 0.88},
        "Chemglaze A276, 15000 hrs UV in LEO, no atomic oxygen*": {"Solar": 0.60, "IR": 0.88},
        "Chemglaze A276, 15000 hrs UV in LEO, atomic oxygen exposure*": {"Solar": 0.35, "IR": 0.88},
        "DuPont Lucite acrylic lacquer": {"Solar": 0.35, "IR": 0.90},
        "Dow Corning DC-007 white paint": {"Solar": 0.19, "IR": 0.88},
        "Flamemaster Corp. STM K797 white paint, BOL*": {"Solar": 0.22, "IR": 0.85},
        "Flamemaster Corp. STM K797 white paint, 4 years GEO*": {"Solar": 0.60, "IR": 0.85},
        "NASA/GSFC NS43-C white paint": {"Solar": 0.20, "IR": 0.92},
        "NASA/GSFC NS44-B white paint": {"Solar": 0.34, "IR": 0.91},
        "NASA/GSFC NS74 white paint": {"Solar": 0.17, "IR": 0.92},
        "NASA/GSFC NS-37 white paint": {"Solar": 0.36, "IR": 0.91},
        "Hughson A-276 white paint": {"Solar": 0.26, "IR": 0.88},
        "Hughson A-276 white paint, 1036 hours UV": {"Solar": 0.44, "IR": 0.88},
        "Hughson V-200 white paint": {"Solar": 0.26, "IR": 0.89},
        "Hughson Z-202 white paint": {"Solar": 0.25, "IR": 0.87},
        "Hughson Z-202 white paint, 1000 hours UV": {"Solar": 0.40, "IR": 0.87},
        "Hughson Z-255 white paint": {"Solar": 0.25, "IR": 0.89},
        "Magnesium oxide white paint": {"Solar": 0.09, "IR": 0.90},
        "Magnesium oxide aluminum oxide paint": {"Solar": 0.09, "IR": 0.92},
        "Opal glass": {"Solar": 0.28, "IR": 0.87},
        "OSO-H 63W white paint": {"Solar": 0.27, "IR": 0.83},
        "P764-1A white paint": {"Solar": 0.23, "IR": 0.92},
        "Potassium fluorotitanate white paint": {"Solar": 0.15, "IR": 0.88},
        "Sperex white paint": {"Solar": 0.34, "IR": 0.85},
        "Dow Corning Thermatrol DC-92-007, BOL*": {"Solar": 0.19, "IR": 0.82},
        "Dow Corning Thermatrol DC-92-007, 4 years GEO*": {"Solar": 0.57, "IR": 0.82},
        "3M-401 white paint": {"Solar": 0.25, "IR": 0.91},
        "Titanium oxide white paint with methyl silicone": {"Solar": 0.20, "IR": 0.90},
        "Titanium oxide white paint with potassium silicate": {"Solar": 0.17, "IR": 0.92},
        "Vita-var PV-100 white paint*": {"Solar": 0.22, "IR": 0.82},
        "Z93 white paint*": {"Solar": 0.19, "IR": 0.89},
        "S 13 GLO white paint*": {"Solar": 0.19, "IR": 0.89},
        "S13G white paint, BOL*": {"Solar": 0.21, "IR": 0.88},
        "S 13G white paint, 4 years GEO*": {"Solar": 0.56, "IR": 0.88},
        "S-13G-LO white silicone paint, 10 mils thick, BOL*": {"Solar": 0.22, "IR": 0.88},
        "S-13G-LO white silicone paint, 3 years GEO*": {"Solar": 0.39, "IR": 0.88},
        "S-13G-LO white silicone paint, 10 mils thick, 5 years GEO*": {"Solar": 0.47, "IR": 0.88},
        "Polyurethane white paint*": {"Solar": 0.27, "IR": 0.84},
        "3M White Velvet 400 series white paint*": {"Solar": 0.30, "IR": 0.87},
        "ZOT (IITRI YB-71) white paint, BOL*": {"Solar": 0.20, "IR": 0.91},
        "ZOT (IITRI YB-71) white paint, 2.5 years*": {"Solar": 0.45, "IR": 0.91},
        "ZOT (IITRI YB-71) white paint, EOL*": {"Solar": 0.70, "IR": 0.91},
        "Zerlauts S-13G white paint, BOL": {"Solar": 0.20, "IR": 0.90},
        "Zerlauts S-13G white paint, 2.5 years": {"Solar": 0.52, "IR": 0.85},
        "Zerlauts S-13G white paint, EOL": {"Solar": 0.70, "IR": 0.85},
        "Zerlauts Z-93 white paint": {"Solar": 0.17, "IR": 0.92},
        "Z93 white paint, 10 years GEO*": {"Solar": 0.55, "IR": 0.92},
        "ZOT (zinc orthotitanate) with potassium silicate": {"Solar": 0.13, "IR": 0.92},
        "Zinc oxide with sodium silicate": {"Solar": 0.15, "IR": 0.92},
        "Zirconium oxide with 650 glass resin": {"Solar": 0.23, "IR": 0.88}
    },
    "Other Paints": {
        "Brilliant aluminum paint": {"Solar": 0.30, "IR": 0.31},
        "Chromacoat aluminum paint, BOL*": {"Solar": 0.28, "IR": 0.05},
        "Chromacoat aluminum paint, 3 years*": {"Solar": 0.33, "IR": 0.05},
        "Chromeric 586 silver paint": {"Solar": 0.30, "IR": 0.30},
        "DuPont 4817 silver paint": {"Solar": 0.43, "IR": 0.49},
        "Epoxy aluminum paint": {"Solar": 0.77, "IR": 0.81},
        "Finch 643-1-1 aluminum paint": {"Solar": 0.22, "IR": 0.23},
        "NASA/GSFC NS-43-G yellow paint": {"Solar": 0.38, "IR": 0.90},
        "NASA/GSFC NS-53-B green paint": {"Solar": 0.52, "IR": 0.87},
        "NASA/GSFC NS-43-E green paint": {"Solar": 0.57, "IR": 0.89},
        "NASA/GSFC NS-43-C white paint": {"Solar": 0.20, "IR": 0.92},
        "NASA/GSFC NS-55-F green paint": {"Solar": 0.57, "IR": 0.91},
        "NASA/GSFC NS-79 green paint": {"Solar": 0.57, "IR": 0.91},
        "Epon 828 leafing aluminum paint": {"Solar": 0.37, "IR": 0.36},
        "80-U leafing aluminum paint": {"Solar": 0.29, "IR": 0.32},
        "Naval Research Lab leafing aluminum paint": {"Solar": 0.24, "IR": 0.24},
        "Silicone aluminum paint": {"Solar": 0.29, "IR": 0.30}
    },
    "Metals": {
        "Aluminum, buffed*": {"Solar": 0.16, "IR": 0.03},
        "Aluminum, heavily oxidized*": {"Solar": 0.13, "IR": 0.30},
        "Aluminum, polished, BOL*": {"Solar": 0.15, "IR": 0.05},
        "Aluminum, polished, EOL*": {"Solar": 0.15, "IR": 0.05},
        "Aluminum, vapor deposited": {"Solar": 0.08, "IR": 0.02},
        "Aluminum, vapor deposited, on fiberglass": {"Solar": 0.15, "IR": 0.07},
        "Aluminum, vapor deposited, on stainless steel": {"Solar": 0.08, "IR": 0.02},
        "Beryllium copper": {"Solar": 0.31, "IR": 0.03},
        "Chromium, vapor deposited, on glass": {"Solar": 0.56, "IR": 0.17},
        "Chromium, vapor deposited, on 5 mil Kapton": {"Solar": 0.57, "IR": 0.24},
        "Constantan-metal strip": {"Solar": 0.37, "IR": 0.09},
        "Copper, buffed": {"Solar": 0.30, "IR": 0.03},
        "Copper foil tape, plain": {"Solar": 0.32, "IR": 0.02},
        "Copper foil tape, sanded": {"Solar": 0.26, "IR": 0.04},
        "Copper foil tape, tarnished": {"Solar": 0.55, "IR": 0.04},
        "Germanium, vapor deposited, on glass": {"Solar": 0.52, "IR": 0.09},
        "Gold, vapor deposited, on glass": {"Solar": 0.19, "IR": 0.02},
        "Gold, electroplated": {"Solar": 0.23, "IR": 0.03},
        "Gold, polished, BOL*": {"Solar": 0.30, "IR": 0.05},
        "Gold, polished, EOL*": {"Solar": 0.30, "IR": 0.05},
        "Gold, sandblasted*": {"Solar": 0.48, "IR": 0.14},
        "Inconel X foil, 1 mil": {"Solar": 0.52, "IR": 0.10},
        "Iron oxide, vapor deposited, on glass": {"Solar": 0.85, "IR": 0.56},
        "Molybdenum, vapor deposited, on glass": {"Solar": 0.56, "IR": 0.21},
        "Nickel, vapor deposited, on glass": {"Solar": 0.38, "IR": 0.04},
        "Nickel, electroless": {"Solar": 0.39, "IR": 0.07},
        "Nickel, Kannigen alloy": {"Solar": 0.45, "IR": 0.08},
        "Platinum foil": {"Solar": 0.33, "IR": 0.04},
        "Rhodium, vapor deposited, on glass": {"Solar": 0.18, "IR": 0.03},
        "Silver, vapor deposited, on glass, un-oxidized": {"Solar": 0.04, "IR": 0.02},
        "Silver, polished, un-oxidized*": {"Solar": 0.04, "IR": 0.02},
        "Silver, Denton vapor deposited, with protective overcoat*": {"Solar": 0.06, "IR": 0.03},
        "Silver beryllium copper": {"Solar": 0.19, "IR": 0.03},
        "Stainless steel, polished": {"Solar": 0.42, "IR": 0.11},
        "Stainless steel, sandblasted": {"Solar": 0.58, "IR": 0.38},
        "Stainless steel": {"Solar": 0.47, "IR": 0.14},
        "Stainless steel, machine rolled": {"Solar": 0.39, "IR": 0.11},
        "Stainless steel boom, polished": {"Solar": 0.44, "IR": 0.10},
        "Stainless steel 304, 1 mil foil": {"Solar": 0.40, "IR": 0.05},
        "Tantalum foil": {"Solar": 0.40, "IR": 0.05},
        "Titanium, vapor deposited on glass": {"Solar": 0.52, "IR": 0.12},
        "Titanium*": {"Solar": 0.40, "IR": 0.55},
        "Tungsten, polished": {"Solar": 0.44, "IR": 0.03},
        "Tungsten, vapor deposited, on glass": {"Solar": 0.60, "IR": 0.27}
    },
    "Anodized Aluminum": {
        "Black anodize, sample 1": {"Solar": 0.65, "IR": 0.82},
        "Black anodize, sample 2*": {"Solar": 0.86, "IR": 0.86},
        "Black anodize, sample 3": {"Solar": 0.76, "IR": 0.88},
        "Black anodize, sample 4": {"Solar": 0.88, "IR": 0.88},
        "Blue anodize sample 1": {"Solar": 0.67, "IR": 0.87},
        "Blue anodize sample 2": {"Solar": 0.53, "IR": 0.82},
        "Brown anodize": {"Solar": 0.73, "IR": 0.86},
        "Chromic anodize": {"Solar": 0.44, "IR": 0.56},
        "Clear anodize sample 1": {"Solar": 0.27, "IR": 0.76},
        "Clear anodize sample 2": {"Solar": 0.35, "IR": 0.84},
        "Gold anodize": {"Solar": 0.48, "IR": 0.82},
        "Green anodize": {"Solar": 0.66, "IR": 0.88},
        "Plain anodize": {"Solar": 0.26, "IR": 0.04},
        "Red anodize": {"Solar": 0.57, "IR": 0.88},
        "Sulphuric anodize": {"Solar": 0.42, "IR": 0.87},
        "Yellow anodize": {"Solar": 0.47, "IR": 0.87}
    },
    "Metal Conversion Coatings": {
        "Clad 7075 aluminum, BOL*": {"Solar": 0.25, "IR": 0.04},
        "Clad 7075 aluminum, 3 years GEO*": {"Solar": 0.26, "IR": 0.04},
        "Clad 7075 aluminum, 5 years GEO*": {"Solar": 0.27, "IR": 0.04},
        "Alzac A-2": {"Solar": 0.16, "IR": 0.73},
        "Black chrome": {"Solar": 0.96, "IR": 0.62},
        "Black copper": {"Solar": 0.98, "IR": 0.63},
        "Black iridite": {"Solar": 0.62, "IR": 0.17},
        "Black nickel": {"Solar": 0.91, "IR": 0.66},
        "Dow 23 on magnesium": {"Solar": 0.62, "IR": 0.67},
        "Ebanol C, black": {"Solar": 0.97, "IR": 0.77},
        "TiNOX on copper*": {"Solar": 0.95, "IR": 0.05},
        "Maxorb, nickel oxide or black chrome on nickel foil*": {"Solar": 0.90, "IR": 0.10},
        "Blue anodize titanium foil*": {"Solar": 0.70, "IR": 0.13},
        "Anodized titanium foil, 1 mil, BOL*": {"Solar": 0.70, "IR": 0.10},
        "Anodized titanium foil c.p., 1 mil, 5 years GEO*": {"Solar": 0.70, "IR": 0.10}
    },
    "Composite Coatings": {
        "Aluminum oxide, Al2O3, 12 L/4, on buffed aluminum": {"Solar": 0.13, "IR": 0.23},
        "Aluminum oxide, Al2O3, 12 L/4, on buffed aluminum, 2560 hours UV": {"Solar": 0.13, "IR": 0.23},
        "Aluminum oxide, Al2O3, 12 L/4, on fused silica glass": {"Solar": 0.12, "IR": 0.24},
        "NASA/GSFC dark mirror coating, SiO-Cr-Al": {"Solar": 0.86, "IR": 0.04},
        "NASA/GSFC composite, SiOx-Al2-Ag": {"Solar": 0.07, "IR": 0.68},
        "Inconel with Teflon overcoat, 1 mil": {"Solar": 0.55, "IR": 0.46},
        "Silver beryllium copper with Kapton overcoat": {"Solar": 0.31, "IR": 0.57},
        "Silver beryllium copper with Parylene C overcoat": {"Solar": 0.22, "IR": 0.34},
        "Silver beryllium copper with Teflon overcoat": {"Solar": 0.12, "IR": 0.38}
    },
    "Miscellaneous": {
        "Vespel polyimide SPI*": {"Solar": 0.89, "IR": 0.90},
        "Polyethylene, black*": {"Solar": 0.93, "IR": 0.92},
        "Tedlar, black*": {"Solar": 0.94, "IR": 0.90},
        "Tedlar, white*": {"Solar": 0.39, "IR": 0.87},
        "Fiberglass epoxy (BOL and EOL are the same)*": {"Solar": 0.72, "IR": 0.89},
        "Fiberglass polyimide, BOL*": {"Solar": 0.75, "IR": 0.89},
        "Fiberglass polyimide, 2.5 years*": {"Solar": 0.78, "IR": 0.89},
        "Fiberglass polyimide, EOL*": {"Solar": 0.80, "IR": 0.89},
        "Graphite epoxy (BOL and EOL are the same)*": {"Solar": 0.93, "IR": 0.85},
        "Astroquartz fabric*": {"Solar": 0.22, "IR": 0.80},
        "Beta cloth*": {"Solar": 0.40, "IR": 0.86},
        "Grafoil BOL*": {"Solar": 0.65, "IR": 0.34},
        "Grafoil EOL*": {"Solar": 0.61, "IR": 0.34}
    }
}

# --- Main Streamlit App ---

st.set_page_config(page_title="CubeSat Thermal Simulator 🛰️", layout="wide")

st.title("🛰️ CubeSat Thermal Analysis Tool")
st.markdown("Welcome to the CubeSat Thermal Analysis Tool (CTAT)! Configure your satellite and orbit, then launch the simulation to see how its temperature changes over time. Will your CubeSat survive the harsh environment of space? Let's find out! 🚀")

# --- Sidebar for User Inputs ---

st.sidebar.header("🌌 Simulation Setup")

# --- Date and Time Input
with st.sidebar.expander("📅 Simulation Start Time", expanded=True):
    time_choice = st.selectbox(
        "Select the simulation start time:",
        ('Current Time', 'Manual Entry', 'Cold Case (Summer Solstice)', 'Hot Case (Winter Solstice)')
    )
    user_date = None
    if time_choice == 'Current Time':
        user_date = datetime.now(timezone.utc)
        st.write(f"Time: {user_date.strftime('%Y-%m-%d %H:%M:%S')}")
    elif time_choice == 'Manual Entry':
        manual_date = st.date_input("Date", datetime(2025, 1, 1, tzinfo=timezone.utc))
        manual_time = st.time_input("Time", datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc).time())
        user_date = datetime.combine(manual_date, manual_time).replace(tzinfo=timezone.utc)
        st.write(f"Time: {user_date.strftime('%Y-%m-%d %H:%M:%S')}")
    elif time_choice == 'Cold Case (Summer Solstice)':
        year = st.number_input("Year", min_value=1900, max_value=2100, value=2025)
        user_date = datetime(year, 6, 21, tzinfo=timezone.utc)
        st.write(f"Time: {user_date.strftime('%Y-%m-%d %H:%M:%S')}")
    elif time_choice == 'Hot Case (Winter Solstice)':
        year = st.number_input("Year", min_value=1900, max_value=2100, value=2025)
        user_date = datetime(year, 12, 21, tzinfo=timezone.utc)
        st.write(f"Time: {user_date.strftime('%Y-%m-%d %H:%M:%S')}")

# --- Orbit Input
with st.sidebar.expander("🌍 Orbit Definition", expanded=True):
    orbit_choice = st.selectbox(
        "Select orbit definition method:",
        ('Use Sample SSO Orbit', 'Classical Orbital Elements', 'Position and Velocity Vectors')
    )
    r_eci, v_eci = None, None
    if orbit_choice == 'Position and Velocity Vectors':
        r_x = st.number_input("r_x (m)", value=7071e3, format="%.0f")
        r_y = st.number_input("r_y (m)", value=0.0, format="%.0f")
        r_z = st.number_input("r_z (m)", value=0.0, format="%.0f")
        v_x = st.number_input("v_x (m/s)", value=0.0, format="%.1f")
        v_y = st.number_input("v_y (m/s)", value=7546.0, format="%.1f")
        v_z = st.number_input("v_z (m/s)", value=0.0, format="%.1f")
        r_eci = np.array([r_x, r_y, r_z])
        v_eci = np.array([v_x, v_y, v_z])
    elif orbit_choice == 'Classical Orbital Elements':
        a = st.number_input("Semi-major axis (m)", value=earth_radius + 700e3, format="%.0f")
        e = st.number_input("Eccentricity", value=0.001, format="%.4f")
        i_deg = st.number_input("Inclination (deg)", value=98.1)
        RAAN_deg = st.number_input("RAAN (deg)", value=90.0)
        omega_deg = st.number_input("Argument of Perigee (deg)", value=0.0)
        nu_deg = st.number_input("True Anomaly (deg)", value=0.0)
        r_eci, v_eci = stateCalculator(a, e, np.deg2rad(i_deg), np.deg2rad(RAAN_deg), np.deg2rad(omega_deg), np.deg2rad(nu_deg))
    elif orbit_choice == 'Use Sample SSO Orbit':
        st.info("Using a sample Sun-Synchronous Orbit (SSO) at 700 km altitude.")
        a = earth_radius + 700e3
        e, i, RAAN, omega, nu = 0.001, np.deg2rad(98.1), np.deg2rad(90), np.deg2rad(0), np.deg2rad(0)
        r_eci, v_eci = stateCalculator(a, e, i, RAAN, omega, nu)

# --- Satellite Properties
with st.sidebar.expander("🛰️ CubeSat Properties", expanded=True):
    st.subheader("Structural Properties")
    material_cat = st.selectbox("Select Material Category", list(material_data.keys()))
    material_type = st.selectbox("Select Material Type", list(material_data[material_cat].keys()))
    properties = material_data[material_cat][material_type]
    rho = properties["p (kg/cm 3)"] * 100**3  # Convert to kg/m^3
    k = properties["k (W/cm°C)"] * 100       # Convert to W/m°C
    Cp = properties["Cp (W-hr/kg°C)"] * 3600  # Convert to J/kg°C
    st.write(f"Density (ρ): {rho:.0f} kg/m³")
    st.write(f"Specific Heat (Cp): {Cp:.0f} J/kg°C")

    st.subheader("Surface Optical Properties")
    optical_cat = st.selectbox("Select Surface Category", list(optical_data.keys()))
    optical_type = st.selectbox("Select Surface Type", list(optical_data[optical_cat].keys()))
    optical_props = optical_data[optical_cat][optical_type]
    absorptivity = optical_props["Solar"]
    emisivity = optical_props["IR"]
    st.write(f"Solar Absorptivity (α): {absorptivity}")
    st.write(f"IR Emissivity (ε): {emisivity}")

    st.subheader("Physical Dimensions")
    T_i = st.slider("Satellite's initial temperature (°C)", -50, 50, 20)
    u_num = st.slider("Satellite size in 'U'", 1, 12, 3)
    thickness = st.slider("Wall thickness (mm)", 0.5, 5.0, 1.5, 0.1) / 1000

# --- Simulation Parameters
with st.sidebar.expander("⚙️ Simulation Controls", expanded=True):
    dt = st.slider("Simulation time step (s)", min_value=1.0, max_value=30.0, value=5.0, step=0.5)
    num_period = st.slider("Number of orbits to simulate", min_value=0.25, max_value=10.00, value=2.00, step=0.25)

# --- Start Button ---
date = user_date

if st.button('🚀 Launch Simulation!', type="primary", use_container_width=True):
    with st.spinner('Simulating the cosmos... Please wait. This might take a moment...'):
        # --- Run Simulation Logic ---
        absorptivity_mat = np.array([absorptivity] * 6)
        emisivity_mat = np.array([emisivity] * 6)

        # Get orbital elements if not already defined
        if orbit_choice == 'Position and Velocity Vectors':
            a, e, omega, RAAN, i, nu = orbitalElementsCalculator(r_eci, v_eci)

        dims = np.array([0.1, 0.1, 0.1 * u_num])
        area_mat = np.array([dims[0]*dims[2], dims[0]*dims[2], dims[1]*dims[2], dims[1]*dims[2], dims[0]*dims[1], dims[0]*dims[1]])
        volume_mat = area_mat * thickness
        mass_mat = rho * volume_mat
        T_mat = np.array([T_i] * 6, dtype=np.float64)

        if a <= earth_radius:
            st.error("Error: The semi-major axis is inside the Earth! Please choose a higher orbit.")
        else:
            period = 2 * math.pi * math.sqrt(a**3 / mu)
            total_time = num_period * period
            num_steps = int(total_time / dt)
            state = [*r_eci, *v_eci, *T_mat, user_date]
            
            # Initialize history lists
            positions, temperatures = [], []
            solar_flux_history, albedo_flux_history, ir_flux_history = [], [], []

            progress_bar = st.progress(0, text="Initializing...")

            for i in range(num_steps):
                current_r = np.array(state[0:3])
                current_v = np.array(state[3:6])
                current_date = state[12]
                
                # Get sun position and beta angle for the current state
                t = ts.from_datetime(current_date)
                sun_position = earth.at(t).observe(sun).position.km
                s_eci_unit = sun_position / np.linalg.norm(sun_position)
                beta_angel = get_beta_angel(current_r, current_v, s_eci_unit)
                
                # --- Calculate and store heat fluxes for the current step ---
                q_solar, q_albedo, q_ir = get_heat_fluxes(
                    current_r, current_v, s_eci_unit, current_date, beta_angel,
                    absorptivity_mat, emisivity_mat
                )
                solar_flux_history.append(q_solar)
                albedo_flux_history.append(q_albedo)
                ir_flux_history.append(q_ir)

                # --- Integrate orbit and temperature for the next step ---
                new_state = orbitIntegrator(state, dt, s_eci_unit, beta_angel, absorptivity_mat, emisivity_mat, mass_mat, Cp, area_mat)
                
                # Unpack the new state
                r_eci, v_eci, T_mat, date = np.array(new_state[0:3]), np.array(new_state[3:6]), np.array(new_state[6:12]), new_state[12]
                
                # Store position and temperature for plotting
                positions.append(r_eci)
                temperatures.append(T_mat)
                
                # Update the state for the next iteration
                state = [*r_eci, *v_eci, *T_mat, date]

                # De-orbit check
                if np.linalg.norm(r_eci) - earth_radius < 100e3:
                     st.warning(f"Satellite de-orbited at step {i}. Altitude: {(np.linalg.norm(r_eci) - earth_radius)/1000:.2f} km. Stopping.")
                     break
                
                # Update progress bar
                progress = (i + 1) / num_steps
                orbit_num_text = f"Orbit {int(i*dt/period)+1}/{int(num_period)}"
                progress_bar.progress(progress, text=f"Simulating... {orbit_num_text}")

            progress_bar.progress(1.0, text="✅ Simulation Complete!")
            st.balloons()

            # --- Process and store results in session state ---
            positions = np.array(positions)
            temperatures_C = np.array(temperatures)
            time_hours = np.linspace(0, (len(temperatures_C)*dt) / 3600, len(temperatures_C))
            
            st.session_state.simulation_results = {
                "positions": positions,
                "temperatures": temperatures_C,
                "solar": np.array(solar_flux_history),
                "albedo": np.array(albedo_flux_history),
                "ir": np.array(ir_flux_history),
                "time": time_hours,
            }

# --- This section runs on every interaction, but only shows plots if results exist ---
if st.session_state.simulation_results:
    results = st.session_state.simulation_results
    
    # --- Plotly 3D Visualization ---
    st.subheader("Interactive 3D Orbit Plot")
    fig_3d = go.Figure()
    # Create Earth sphere
    u, v = np.mgrid[0:2*np.pi:180j, 0:np.pi:90j]
    x_earth = earth_radius * np.cos(u) * np.sin(v)
    y_earth = earth_radius * np.sin(u) * np.sin(v)
    z_earth = earth_radius * np.cos(v)
    fig_3d.add_trace(go.Surface(x=x_earth, y=y_earth, z=z_earth, colorscale='Blues', opacity=0.7, showscale=False, name='Earth'))
    # Plot orbit path
    fig_3d.add_trace(go.Scatter3d(x=results["positions"][:, 0], y=results["positions"][:, 1], z=results["positions"][:, 2],
                                 mode='lines', line=dict(color='red', width=2), name='Orbit Path'))
    # Plot start point
    fig_3d.add_trace(go.Scatter3d(x=[results["positions"][0, 0]], y=[results["positions"][0, 1]], z=[results["positions"][0, 2]],
                                 mode='markers', marker=dict(size=5, color='lime'), name='Start Point'))
    fig_3d.update_layout(
        title="Satellite Orbit Visualization",
        scene=dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)", aspectmode='data')
    )
    st.plotly_chart(fig_3d, use_container_width=True)

    # --- Temperature Plot ---
    st.subheader("Temperature Plot")
    fig_temp, ax_temp = plt.subplots(figsize=(12, 7))
    temperatures_C = results["temperatures"]
    time_hours = results["time"]
    ax_temp.plot(time_hours, temperatures_C[:, 0], label='+X Face (Velocity Dir)')
    ax_temp.plot(time_hours, temperatures_C[:, 1], label='-X Face')
    ax_temp.plot(time_hours, temperatures_C[:, 2], label='+Y Face (Orbit Normal)')
    ax_temp.plot(time_hours, temperatures_C[:, 3], label='-Y Face')
    ax_temp.plot(time_hours, temperatures_C[:, 4], label='+Z Face (Nadir)')
    ax_temp.plot(time_hours, temperatures_C[:, 5], label='-Z Face (Zenith)')
    ax_temp.set_title('CubeSat Thermal Analysis', fontsize=16)
    ax_temp.set_xlabel('Time (hours)', fontsize=12)
    ax_temp.set_ylabel('Temperature (°C)', fontsize=12)
    ax_temp.grid(True, linestyle='--', alpha=0.6)
    ax_temp.legend()
    ax_temp.autoscale(enable=True, axis='x', tight=True)
    st.pyplot(fig_temp)

    # --- NEW: Heat Flux Plotting Section ---
    st.subheader("🔎 Heat Flux Analysis")
    st.markdown("Select a satellite face and heat flux type to see how the incident energy changes over the orbit.")
    
    col1, col2 = st.columns(2)
    with col1:
        face_labels = ['+X Face (Velocity Dir)', '-X Face', '+Y Face (Orbit Normal)', '-Y Face', '+Z Face (Nadir)', '-Z Face (Zenith)']
        selected_face_label = st.selectbox("Select a Satellite Face:", face_labels, key="face_select")
        face_index = face_labels.index(selected_face_label)

    with col2:
        flux_types = ['Solar', 'Albedo', 'Earth IR']
        selected_flux_type = st.selectbox("Select a Heat Flux Type:", flux_types, key="flux_select")

    # Select the correct data based on user's choice
    if selected_flux_type == 'Solar':
        flux_data = results['solar'][:, face_index]
        ylabel = "Solar Heat Flux (W/m²)"
    elif selected_flux_type == 'Albedo':
        flux_data = results['albedo'][:, face_index]
        ylabel = "Albedo Heat Flux (W/m²)"
    else:  # IR
        flux_data = results['ir'][:, face_index]
        ylabel = "Earth IR Heat Flux (W/m²)"

    # Create the heat flux plot
    fig_flux, ax_flux = plt.subplots(figsize=(12, 7))
    ax_flux.plot(time_hours, flux_data, label=f"{selected_face_label} - {selected_flux_type}", color='orange')
    ax_flux.set_title(f'Incoming {selected_flux_type} Heat Flux on {selected_face_label}', fontsize=16)
    ax_flux.set_xlabel('Time (hours)', fontsize=12)
    ax_flux.set_ylabel(ylabel, fontsize=12)
    ax_flux.grid(True, linestyle='--', alpha=0.6)
    ax_flux.legend()
    ax_flux.autoscale(enable=True, axis='x', tight=True)
    ax_flux.set_ylim(bottom=0) # Fluxes should not be negative
    
    st.pyplot(fig_flux)