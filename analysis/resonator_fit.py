# analysis/resonator_fit_with_photons.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Callable, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# -----------------------------
# Fit dataclass
# -----------------------------
@dataclass
class FitOut:
    power_dbm: float
    f_r_hz: float
    Ql: float
    Qc: float
    Qi: float
    phi_rad: float
    tau_s: float
    a: float          # model uses (a*1e-4)
    alpha: float


# -----------------------------
# Model (matches your notebook scaling)
# -----------------------------
def S21_model(f_hz, a, alpha, phi, log_Ql, log_dQ, tau, f_r):
    Ql = np.exp(log_Ql)
    dQ = np.exp(log_dQ)
    Qc = Ql + dQ
    x = 2 * Ql * (f_hz / f_r - 1)
    term = 1 - (Ql / Qc) * np.exp(1j * phi) / (1 + 1j * x)
    return a * 1e-4 * np.exp(1j * alpha) * np.exp(-2j * np.pi * f_hz * tau) * term


def _model_vec(f_hz, a, alpha, phi, log_Ql, log_dQ, tau, f_r):
    S = S21_model(f_hz, a, alpha, phi, log_Ql, log_dQ, tau, f_r)
    return np.hstack([S.real, S.imag])


# -----------------------------
# Initial guess
# -----------------------------
def auto_initial_guess(sl: pd.DataFrame) -> List[float]:
    f_hz = sl["Frequency_GHz"].values * 1e9
    mag_db = sl["Magnitude_dB"].values
    mag_lin = 10 ** (mag_db / 20)

    imin = int(np.argmin(mag_lin))
    f_r0 = float(f_hz[imin])

    edge = max(5, len(mag_db)//20)
    off_db = float(np.median(np.r_[mag_db[:edge], mag_db[-edge:]]))
    min_db = float(np.min(mag_db))
    thr_db = (off_db + min_db) / 2.0

    idx = np.where(mag_db < thr_db)[0]
    if idx.size >= 2:
        linewidth = float(abs(f_hz[idx.max()] - f_hz[idx.min()]))
    else:
        linewidth = float((f_hz.max() - f_hz.min()) / 200)

    Ql0 = float(max(f_r0 / max(linewidth, 1.0), 1e3))
    Qc0 = float(2.0 * Ql0)

    # IMPORTANT: your model uses a*1e-4
    a0 = float(1e4 * np.median(10 ** (off_db / 20)))

    alpha0 = 0.0
    phi0 = 0.0
    tau0 = 0.0
    return [a0, alpha0, phi0, Ql0, Qc0, tau0, f_r0]


# -----------------------------
# Single-trace fit
# -----------------------------
def fit_one_power(
    sl: pd.DataFrame,
    power_dbm: float,
    *,
    guess: Optional[List[float]] = None,
    maxfev: int = 4_000_000,
) -> Tuple[FitOut, np.ndarray, np.ndarray]:
    if guess is None:
        guess = auto_initial_guess(sl)

    f_hz = sl["Frequency_GHz"].values * 1e9
    mag_db = sl["Magnitude_dB"].values
    phase = sl["Phase_rad"].values

    S_data = 10 ** (mag_db / 20) * np.exp(1j * phase)
    y_vec = np.hstack([S_data.real, S_data.imag])

    a0, alpha0, phi0, Ql0, Qc0, tau0, f_r0 = guess
    dQ0 = max(Qc0 - Ql0, 1.0)
    p0_log = [a0, alpha0, phi0, np.log(Ql0), np.log(dQ0), tau0, f_r0]

    popt, _ = curve_fit(_model_vec, f_hz, y_vec, p0=p0_log, maxfev=maxfev)

    a, alpha, phi, log_Ql, log_dQ, tau, f_r = popt
    Ql = float(np.exp(log_Ql))
    dQ = float(np.exp(log_dQ))
    Qc = float(Ql + dQ)
    Qi = float(1.0 / (1.0 / Ql - 1.0 / Qc))

    S_fit = S21_model(f_hz, *popt)

    fit = FitOut(
        power_dbm=float(power_dbm),
        f_r_hz=float(f_r),
        Ql=Ql,
        Qc=Qc,
        Qi=Qi,
        phi_rad=float(phi),
        tau_s=float(tau),
        a=float(a),
        alpha=float(alpha),
    )
    return fit, S_data, S_fit


def print_fit_params(fit: FitOut) -> None:
    print(
        f"p={fit.power_dbm:>6.1f} dBm  "
        f"fr={fit.f_r_hz/1e9:.6f} GHz  "
        f"Qi={fit.Qi:.0f}  Qc={fit.Qc:.0f}  Ql={fit.Ql:.0f}  "
        f"phi={fit.phi_rad:.3g}  tau={fit.tau_s*1e9:.3g} ns"
    )


# -----------------------------
# Photon number (with the factor 4)
# -----------------------------
HBAR = 1.054571817e-34  # J*s

def dbm_to_w(dbm: float) -> float:
    return 1e-3 * 10 ** (dbm / 10.0)

def photon_number_nbar(
    *,
    p_src_dbm: float,
    attn_db: float,
    f_r_hz: float,
    Ql: float,
    Qc: float,
) -> float:
    """
    nbar = 4 * P_in / (ħ ω^2) * (Ql^2 / Qc)
    where P_in is power at sample input (after attenuation).
    """
    p_in_dbm = p_src_dbm - attn_db
    P_in = dbm_to_w(p_in_dbm)
    omega = 2 * np.pi * f_r_hz
    return float(4.0 * P_in * (Ql**2 / Qc) / (HBAR * omega**2))


# -----------------------------
# Plotting (optional)
# -----------------------------
def plot_fit(
    sl: pd.DataFrame,
    fit: FitOut,
    S_data: np.ndarray,
    S_fit: np.ndarray,
    *,
    title: Optional[str] = None,
    show_phase: bool = True,
    show_complex: bool = True,
):
    f_ghz = sl["Frequency_GHz"].values
    t = title or f"p={fit.power_dbm:.1f} dBm, fr={fit.f_r_hz/1e9:.6f} GHz"

    plt.figure()
    plt.plot(f_ghz, 20*np.log10(np.abs(S_data)), ".", label="data")
    plt.plot(f_ghz, 20*np.log10(np.abs(S_fit)), "-", label="fit")
    plt.xlabel("Frequency (GHz)")
    plt.ylabel("|S21| (dB)")
    plt.title(t)
    plt.legend()
    plt.tight_layout()
    plt.show()

    if show_phase:
        plt.figure()
        plt.plot(f_ghz, np.unwrap(np.angle(S_data)), ".", label="data")
        plt.plot(f_ghz, np.unwrap(np.angle(S_fit)), "-", label="fit")
        plt.xlabel("Frequency (GHz)")
        plt.ylabel("Phase (rad)")
        plt.title(t)
        plt.legend()
        plt.tight_layout()
        plt.show()

    if show_complex:
        plt.figure()
        plt.plot(S_data.real, S_data.imag, ".", label="data")
        plt.plot(S_fit.real, S_fit.imag, "-", label="fit")
        plt.xlabel("Re(S21)")
        plt.ylabel("Im(S21)")
        plt.title(t + " (complex plane)")
        plt.axis("equal")
        plt.legend()
        plt.tight_layout()
        plt.show()


# -----------------------------
# Fit each power in QCoDeS dataset + add photon number column
# -----------------------------
def fit_per_power_with_photons(
    ds,
    *,
    attn_db: float,
    guess_fn: Optional[Callable[[pd.DataFrame, float], List[float]]] = None,
    guess_overrides: Optional[Dict[float, List[float]]] = None,
    print_each: bool = True,
    verbose_fail: bool = True,
) -> Tuple[pd.DataFrame, Dict[float, Dict[str, object]]]:
    """
    Returns:
      res_df: includes nbar column
      cache: power -> {sl, S_data, S_fit, fit}
    """
    df = ds.to_pandas_dataframe()
    mat_db = df["s21_db"].unstack(level="frequency")
    mat_ph = df["s21_phase"].unstack(level="frequency")

    powers = mat_db.index.values.astype(float)
    freq_hz = mat_db.columns.values.astype(float)
    freq_ghz = freq_hz / 1e9

    rows = []
    cache: Dict[float, Dict[str, object]] = {}

    for p in powers:
        sl = pd.DataFrame({
            "Frequency_GHz": freq_ghz,
            "Magnitude_dB": mat_db.loc[p].values.astype(float),
            "Phase_rad": mat_ph.loc[p].values.astype(float),
        })

        if guess_overrides is not None and float(p) in guess_overrides:
            guess = guess_overrides[float(p)]
        elif guess_fn is not None:
            guess = guess_fn(sl, float(p))
        else:
            guess = auto_initial_guess(sl)

        try:
            fit, S_data, S_fit = fit_one_power(sl, float(p), guess=guess)
            if print_each:
                print_fit_params(fit)

            nbar = photon_number_nbar(
                p_src_dbm=float(p),
                attn_db=float(attn_db),
                f_r_hz=fit.f_r_hz,
                Ql=fit.Ql,
                Qc=fit.Qc,
            )

            rows.append({
                "power_dbm": fit.power_dbm,
                "p_in_dbm": fit.power_dbm - float(attn_db),
                "f_r_GHz": fit.f_r_hz/1e9,
                "Qi": fit.Qi,
                "Qc": fit.Qc,
                "Ql": fit.Ql,
                "phi_rad": fit.phi_rad,
                "tau_ns": fit.tau_s*1e9,
                "a": fit.a,
                "alpha": fit.alpha,
                "nbar": nbar,
            })
            cache[float(p)] = {"sl": sl, "S_data": S_data, "S_fit": S_fit, "fit": fit}

        except Exception as e:
            if verbose_fail:
                print(f"FIT FAILED at p={p} dBm: {e}")

    res_df = pd.DataFrame(rows).sort_values("power_dbm").reset_index(drop=True)
    return res_df, cache


def plot_qi_vs_n(res_df, *, use_logx: bool = True, use_logy: bool = True, annotate_power: bool = False):
    """
    Plot Qi vs mean photon number nbar.

    res_df: DataFrame returned by fit_per_power_with_photons (must contain columns: 'nbar', 'Qi', 'power_dbm')
    use_logx/use_logy: log scale axes (recommended)
    annotate_power: if True, label each point with its power in dBm
    """

    if "nbar" not in res_df.columns or "Qi" not in res_df.columns:
        raise ValueError("res_df must contain columns 'nbar' and 'Qi'")

    dfp = res_df.copy()
    dfp = dfp.replace([np.inf, -np.inf], np.nan).dropna(subset=["nbar", "Qi"])
    dfp = dfp.sort_values("nbar")

    nbar = dfp["nbar"].to_numpy(dtype=float)
    Qi = dfp["Qi"].to_numpy(dtype=float)

    plt.figure()
    plt.plot(nbar, Qi, "o-")
    plt.xlabel("Mean photon number $\\bar{n}$")
    plt.ylabel("$Q_i$")
    plt.title("$Q_i$ vs $\\bar{n}$")

    if use_logx:
        plt.xscale("log")
    if use_logy:
        plt.yscale("log")

    if annotate_power and "power_dbm" in dfp.columns:
        for x, y, p in zip(nbar, Qi, dfp["power_dbm"].to_numpy(dtype=float)):
            plt.annotate(f"{p:.0f} dBm", (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)

    plt.tight_layout()
    plt.show()



def plot_qi_vs_n_multi(items, *, use_logx=True, use_logy=True, annotate_power=False, title="Qi vs n̄ (multi)"):
    """
    Plot multiple resonators on one figure, using the same style as plot_qi_vs_n.

    items: list of dicts, each like:
      {"df": res_df, "label": "5.242 GHz (24 µm gap)"}
    res_df must contain columns: 'nbar', 'Qi', and optionally 'power_dbm' for annotation.

    annotate_power: if True, annotate each point with power_dbm for each curve.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    plt.figure()

    for it in items:
        df = it["df"]
        label = it.get("label", "")

        d = df.copy().replace([np.inf, -np.inf], np.nan).dropna(subset=["nbar", "Qi"])
        d = d.sort_values("nbar")
        x = d["nbar"].to_numpy(float)
        y = d["Qi"].to_numpy(float)

        plt.plot(x, y, "o-", label=label)

        if annotate_power and "power_dbm" in d.columns:
            for xi, yi, pi in zip(x, y, d["power_dbm"].to_numpy(float)):
                plt.annotate(f"{pi:.0f} dBm", (xi, yi), textcoords="offset points", xytext=(5, 5), fontsize=8)

    plt.xlabel("Mean photon number $\\bar{n}$")
    plt.ylabel("$Q_i$")
    plt.title(title)

    if use_logx:
        plt.xscale("log")
    if use_logy:
        plt.yscale("log")

    plt.legend()
    plt.tight_layout()
    plt.show()