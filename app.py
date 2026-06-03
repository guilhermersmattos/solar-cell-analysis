# ====================================================
# Solar Cell Electrical Analysis - STREAMLIT
# ====================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.interpolate import make_interp_spline
import os
from datetime import date

st.set_page_config(layout="wide")

# ====================================================
# Data loading
# ====================================================

def load_data(file, voltage_unit, current_unit):

    lines = file.read().decode("utf-8").splitlines()
    data_points = []

    for line in lines:

        line = line.strip()

        if not line:
            continue

        try:
            values = [float(x.replace(",", ".")) for x in line.split()]

            if len(values) >= 2:
                data_points.append(values[:2])

        except:
            continue

    data = np.array(data_points, dtype=float)

    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError("Invalid file: could not identify two numeric columns")

    V = data[:, 0]
    I = data[:, 1]

    if voltage_unit == "mV":
        V = V / 1000.0

    if current_unit == "mA":
        I = I / 1000.0

    if np.mean(V) < 0:
        V = -V

    idx = np.argsort(V)

    return V[idx], I[idx]

# ====================================================
# Main layout
# ====================================================

col1, col2 = st.columns([1, 1])

with col1:

    st.title("🔬 Solar Cell Analysis")

    uploaded_file = st.file_uploader(
        "Upload I–V data (.txt)",
        type=["txt"]
    )

    voltage_unit = st.selectbox(
        "Voltage unit",
        ["V", "mV"]
    )

    current_unit = st.selectbox(
        "Current unit",
        ["A", "mA"]
    )

    measurement_date = st.date_input(
        "Measurement date",
        value=date.today()
    )

    measurement_date_str = measurement_date.strftime("%Y-%m-%d")

    cover_description = st.text_input(
        "Cell cover / coating description",
        value=""
    )

    area_text = st.text_input(
        "Cell area (cm2)",
        value="0.01"
    )

    try:
        area_cm2 = float(area_text.replace(",", "."))

    except:
        area_cm2 = 0.01
        st.warning("Invalid area value. Using 0.01 cm2")

    irradiance = st.number_input(
        "Irradiance (W/m2)",
        min_value=0.0,
        max_value=2000.0,
        value=1000.0,
        step=10.0
    )

    n_points = st.number_input(
        "Interpolation points",
        min_value=50,
        max_value=5000,
        value=1000,
        step=50
    )

    calculate = st.button("Calculate")

# ====================================================
# Processing
# ====================================================

if uploaded_file is not None and calculate:

    sample_name = os.path.splitext(uploaded_file.name)[0]

    area_m2 = area_cm2 * 1e-4
    Pin = irradiance * area_m2

    V, I = load_data(
        uploaded_file,
        voltage_unit,
        current_unit
    )

    spline_I = make_interp_spline(V, I, k=3)

    V_interp = np.linspace(V.min(), V.max(), int(n_points))
    I_interp = spline_I(V_interp)
    P_interp = V_interp * I_interp

    try:
        Isc = float(spline_I(0))

    except:
        Isc = float(I_interp[np.argmin(np.abs(V_interp))])

    idx0 = np.where(np.diff(np.sign(I_interp)))[0]

    if len(idx0) > 0:

        Voc = np.interp(
            0,
            I_interp[idx0[0]:idx0[0] + 2],
            V_interp[idx0[0]:idx0[0] + 2]
        )

    else:
        Voc = float(V_interp[np.argmin(np.abs(I_interp))])

    idx_pmax = np.argmax(P_interp)

    Vmax = float(V_interp[idx_pmax])
    Imax = float(I_interp[idx_pmax])
    Pmax = float(P_interp[idx_pmax])

    FF = (Vmax * Imax) / (Voc * Isc) * 100
    efficiency = (Pmax / Pin) * 100

    I_mA = I * 1000
    I_interp_mA = I_interp * 1000
    Isc_mA = Isc * 1000
    Imax_mA = Imax * 1000

    P_interp_mW = P_interp * 1000
    Pmax_mW = Pmax * 1000

    results = pd.DataFrame({
        "Parameter": [
            "Isc (mA)",
            "Voc (V)",
            "Imax (mA)",
            "Vmax (V)",
            "Pmax (mW)",
            "FF (%)",
            "Efficiency (%)"
        ],

        "Value": [
            Isc_mA,
            Voc,
            Imax_mA,
            Vmax,
            Pmax_mW,
            FF,
            efficiency
        ]
    })

    sample_info = pd.DataFrame({
        "Information": [
            "Sample",
            "Measurement date",
            "Cell cover / coating",
            "Cell area (cm2)",
            "Irradiance (W/m2)"
        ],

        "Value": [
            sample_name,
            measurement_date_str,
            cover_description,
            area_cm2,
            irradiance
        ]
    })

    with col2:

        st.subheader(f"Results: {sample_name}")

        st.write("### Sample information")

        st.dataframe(
            sample_info,
            use_container_width=True
        )

        st.write("### Electrical parameters")

        st.dataframe(
            results.style.format({"Value": "{:.6f}"}),
            use_container_width=True
        )

        fig, ax = plt.subplots(1, 2, figsize=(10, 4))

        # I–V curve
        ax[0].plot(
            V,
            I_mA,
            "o",
            alpha=0.5,
            label="Experimental"
        )

        ax[0].plot(
            V_interp,
            I_interp_mA,
            "-",
            label="Cubic spline"
        )

        ax[0].scatter(
            [0, Voc, Vmax],
            [Isc_mA, 0, Imax_mA],
            zorder=5
        )

        ax[0].annotate("Isc", (0, Isc_mA))
        ax[0].annotate("Voc", (Voc, 0))
        ax[0].annotate("Vmax / Imax", (Vmax, Imax_mA))

        ax[0].set_title("I–V Curve")
        ax[0].set_xlabel("Voltage (V)")
        ax[0].set_ylabel("Current (mA)")
        ax[0].grid(True)
        ax[0].legend()

        # P–V curve
        ax[1].plot(
            V_interp,
            P_interp_mW
        )

        ax[1].scatter(
            Vmax,
            Pmax_mW,
            zorder=5
        )

        ax[1].annotate(
            "Pmax",
            (Vmax, Pmax_mW)
        )

        ax[1].set_title("P–V Curve")
        ax[1].set_xlabel("Voltage (V)")
        ax[1].set_ylabel("Power (mW)")
        ax[1].grid(True)

        st.pyplot(fig)

        df_curves = pd.DataFrame({
            "V (V)": V_interp,
            "I (mA)": I_interp_mA,
            "P (mW)": P_interp_mW
        })

        csv_final = (
            "### SAMPLE INFORMATION\n" +
            sample_info.to_csv(index=False, sep=",", decimal=".") +
            "\n\n### RESULTS\n" +
            results.to_csv(index=False, sep=",", decimal=".") +
            "\n\n### CURVES\n" +
            df_curves.to_csv(index=False, sep=",", decimal=".")
        ).encode("utf-8-sig")

        st.download_button(
            "Download results",
            csv_final,
            file_name=f"{sample_name}_electrical_characterization.csv",
            mime="text/csv"
        )
