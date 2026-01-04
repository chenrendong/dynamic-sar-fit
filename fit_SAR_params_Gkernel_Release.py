#!/usr/bin/env python3
"""
Fit a compact dynamic SAR model from multi-sensor thermometry using a
precomputed Green-kernel (semi-analytical Pennes solver).

Variable projection is used:
  - Nonlinear parameters: (sigma_r, lambda_f, lambda_b, c1, c2) > 0
  - Linear amplitude: A* (closed-form least squares)

Input formats
-------------
Thermometry CSV (lab export):
  - Row 0, cols 1..: sensor labels (ignored)
  - Row 1, cols 1..: strings like "(r,z)" in millimetres
  - Row 3.., col 0 : time (s) [optional]
  - Row 3.., cols 1..: temperature (°C), one column per sensor

Kernel NPZ (produced by your precompute script), must contain:
  - G_tau_table: (M, K, Nr, Nz, Nu)
  - t_points: (K,)
  - r_meas, z_meas: (M,)
  - rho_nodes, rho_weights: (Nr,)
  - zeta_nodes, zeta_weights: (Nz,)
  - x_std: (Nu,)
  - t_on: scalar (s)
  - nu_time: Nu

Outputs
-------
Print fitted parameters; optionally save a JSON (or NPZ) via --out.

Dependencies: numpy, pandas, scipy
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass(frozen=True)
class KernelData:
    """Precomputed Green-kernel and quadrature grids."""
    G_tau_table: np.ndarray   # (M, K, Nr, Nz, Nu)
    t_points: np.ndarray      # (K,)
    r_meas: np.ndarray        # (M,)
    z_meas: np.ndarray        # (M,)
    rho_nodes: np.ndarray     # (Nr,)
    rho_weights: np.ndarray   # (Nr,)
    zeta_nodes: np.ndarray    # (Nz,)
    zeta_weights: np.ndarray  # (Nz,)
    x_std: np.ndarray         # (Nu,)
    t_on: float               # (s)
    nu_time: int              # Nu
    hat_tau_grid: np.ndarray  # (K, Nu)


def _read_csv_robust(csv_path: str) -> pd.DataFrame:
    """Read CSV with utf-8 fallback to gbk (common for Windows exports)."""
    try:
        return pd.read_csv(csv_path, header=None, encoding="utf-8")
    except Exception:
        return pd.read_csv(csv_path, header=None, encoding="gbk")


def _safe_time_column(col0: pd.Series) -> Optional[np.ndarray]:
    """Try parse time column; return None if unusable."""
    try:
        t = pd.to_numeric(col0, errors="coerce").to_numpy(dtype=float)
        if np.all(np.isnan(t)):
            return None
        return t
    except Exception:
        return None


def _interp_to_targets(Y: np.ndarray, t_src: np.ndarray, t_tgt: np.ndarray) -> np.ndarray:
    """
    Interpolate each sensor series from t_src to t_tgt.
    Y shape: (N_src, M). Return: (K, M).
    """
    Y = np.asarray(Y, dtype=float)
    t_src = np.asarray(t_src, dtype=float)
    t_tgt = np.asarray(t_tgt, dtype=float)

    if Y.ndim != 2 or t_src.ndim != 1 or t_tgt.ndim != 1:
        raise ValueError("Invalid shapes for interpolation.")
    if Y.shape[0] != t_src.size:
        raise ValueError(f"Y rows ({Y.shape[0]}) != len(t_src) ({t_src.size})")

    K = t_tgt.size
    M = Y.shape[1]
    out = np.empty((K, M), dtype=float)
    for m in range(M):
        out[:, m] = np.interp(t_tgt, t_src, Y[:, m])
    return out


def compute_hat_tau_grid(t_points: np.ndarray, x_std: np.ndarray, t_on: float) -> np.ndarray:
    """
    For each t_k and each Gauss node x_j in [-1,1]:
      u_j ∈ [0, sqrt(t_k)], τ_j = t_k - u_j^2, hat_τ = τ_j / t_on.
    Returns (K, Nu).
    """
    t_points = np.asarray(t_points, dtype=float)
    x_std = np.asarray(x_std, dtype=float)
    if t_on <= 0:
        raise ValueError(f"t_on must be positive, got {t_on}")

    K = t_points.size
    Nu = x_std.size
    hat_tau = np.zeros((K, Nu), dtype=float)

    for k, tk in enumerate(t_points):
        if tk <= 0.0:
            continue
        sqrt_t = np.sqrt(tk)
        u = 0.5 * (x_std + 1.0) * sqrt_t
        tau = tk - u * u
        hat_tau[k, :] = tau / t_on

    return hat_tau


def load_kernel_npz(npz_path: str) -> KernelData:
    """Load and validate precomputed kernel NPZ."""
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Precomputed NPZ not found: {npz_path}")

    dat = np.load(npz_path, allow_pickle=True)
    required = [
        "G_tau_table", "t_points", "r_meas", "z_meas",
        "rho_nodes", "rho_weights", "zeta_nodes", "zeta_weights",
        "x_std", "t_on", "nu_time",
    ]
    missing = [k for k in required if k not in dat]
    if missing:
        raise KeyError(f"NPZ missing keys: {missing}")

    G = dat["G_tau_table"]
    t_points = dat["t_points"].astype(float)
    r_meas = dat["r_meas"].astype(float)
    z_meas = dat["z_meas"].astype(float)
    rho_nodes = dat["rho_nodes"].astype(float)
    rho_weights = dat["rho_weights"].astype(float)
    zeta_nodes = dat["zeta_nodes"].astype(float)
    zeta_weights = dat["zeta_weights"].astype(float)
    x_std = dat["x_std"].astype(float)

    t_on = float(np.asarray(dat["t_on"]).ravel()[0])
    nu_time = int(np.asarray(dat["nu_time"]).ravel()[0])

    if G.ndim != 5:
        raise ValueError(f"G_tau_table must be 5D (M,K,Nr,Nz,Nu); got {G.shape}")
    M, K, Nr, Nz, Nu = G.shape

    if t_points.size != K:
        raise ValueError(f"t_points size ({t_points.size}) != K ({K})")
    if r_meas.size != M or z_meas.size != M:
        raise ValueError("r_meas/z_meas must match M (number of sensors)")
    if rho_nodes.size != Nr or rho_weights.size != Nr:
        raise ValueError("rho_nodes/rho_weights must match Nr")
    if zeta_nodes.size != Nz or zeta_weights.size != Nz:
        raise ValueError("zeta_nodes/zeta_weights must match Nz")
    if x_std.size != Nu or nu_time != Nu:
        raise ValueError(f"nu_time/x_std mismatch: nu_time={nu_time}, x_std={x_std.size}, Nu={Nu}")

    hat_tau_grid = compute_hat_tau_grid(t_points, x_std, t_on)

    return KernelData(
        G_tau_table=G.astype(np.float64, copy=False),
        t_points=t_points,
        r_meas=r_meas,
        z_meas=z_meas,
        rho_nodes=rho_nodes,
        rho_weights=rho_weights,
        zeta_nodes=zeta_nodes,
        zeta_weights=zeta_weights,
        x_std=x_std,
        t_on=t_on,
        nu_time=nu_time,
        hat_tau_grid=hat_tau_grid,
    )


def load_thermometry_csv(csv_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      r_i, z_i: (M,) in mm
      t_raw: (N,) raw time column (may be NaN/unusable)
      Y_full: (N, M) temperatures
    """
    df = _read_csv_robust(csv_path)
    if df.shape[0] < 5 or df.shape[1] < 2:
        raise ValueError(f"CSV appears too small: shape={df.shape}")

    coords_str = df.iloc[1, 1:].values
    try:
        coords = np.array([ast.literal_eval(s) for s in coords_str], dtype=float)
    except Exception as e:
        raise ValueError(
            "Failed to parse (r,z) coordinates from row 1. "
            "Expected strings like '(12.3, -4.5)'."
        ) from e

    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"Parsed coords must be (M,2), got {coords.shape}")

    r_i = coords[:, 0].astype(float)
    z_i = coords[:, 1].astype(float)
    M = r_i.size

    Y_full = df.iloc[3:, 1:].astype(float).values  # (N, M)
    if Y_full.shape[1] != M:
        raise ValueError(f"Temperature columns ({Y_full.shape[1]}) != sensors ({M})")

    t_raw = _safe_time_column(df.iloc[3:, 0])
    if t_raw is None:
        t_raw = np.full((Y_full.shape[0],), np.nan, dtype=float)

    return r_i, z_i, t_raw, Y_full


def align_temperatures_to_kernel(
    t_raw: np.ndarray,
    Y_full: np.ndarray,
    t_targets: np.ndarray,
) -> np.ndarray:
    """
    Align (or interpolate) measured temperatures onto t_targets (kernel grid).
    Returns Tobs shape (M, K). Always excludes t<=0 from fitting.
    """
    t_targets = np.asarray(t_targets, dtype=float)
    Y_full = np.asarray(Y_full, dtype=float)
    t_raw = np.asarray(t_raw, dtype=float)

    N = Y_full.shape[0]

    # Use CSV time if monotone and mostly finite; else fallback to uniform [0, t_targets[-1]]
    if np.all(np.isfinite(t_raw)) and np.all(np.diff(t_raw) >= -1e-9):
        t_full = t_raw
    else:
        t_full = np.linspace(0.0, float(t_targets[-1]), N)

    mask_pos = t_full > 0.0
    t_pos = t_full[mask_pos]
    Y_pos = Y_full[mask_pos, :]

    if t_pos.size == 0:
        raise ValueError("No positive time samples found after removing t<=0.")

    idx = np.searchsorted(t_pos, t_targets, side="left")
    idx = np.clip(idx, 0, t_pos.size - 1)
    mismatch = float(np.mean(np.abs(t_pos[idx] - t_targets)))

    if mismatch <= 0.51:
        Tobs_KM = Y_pos[idx, :]  # (K, M)
    else:
        Tobs_KM = _interp_to_targets(Y_pos, t_pos, t_targets)

    return Tobs_KM.T.astype(float, copy=False)  # (M, K)


def build_Phi_precomputed(
    kd: KernelData,
    sigma_r: float,
    lambda_f: float,
    lambda_b: float,
    c1: float,
    c2: float,
) -> np.ndarray:
    """Build Φ (M, K) from precomputed G_tau_table and current parameters."""
    G = kd.G_tau_table
    rho = kd.rho_nodes.reshape(-1, 1)   # (Nr,1)
    zeta = kd.zeta_nodes.reshape(1, -1) # (1,Nz)

    Nr = rho.shape[0]
    Nz = zeta.shape[1]
    M, K, _, _, Nu = G.shape

    # s0(ρ,ζ)
    S_r = np.exp(-(rho / sigma_r) ** 2)
    zeta_pos = np.clip(zeta, 0.0, None)
    zeta_neg = np.clip(-zeta, 0.0, None)
    S_z_f = np.exp(-(zeta_pos / lambda_f) ** 2)
    S_z_b = np.exp(-(zeta_neg / lambda_b) ** 3)
    S0 = S_r @ (S_z_f * S_z_b)  # (Nr,Nz)

    # d(ρ,ζ) as defined in your model
    d_r = (rho / sigma_r) ** 2
    d_z_f = (zeta_pos / lambda_f) ** 2
    d_z_b = (zeta_neg / lambda_b) ** 2
    d_spatial = d_r + d_z_f + d_z_b  # (Nr,Nz)

    # quadrature weights (include cylindrical factor ρ)
    WR = kd.rho_weights.reshape(Nr, 1)
    WZ = kd.zeta_weights.reshape(1, Nz)
    quad_weights = (rho * WR) @ WZ  # (Nr,Nz)

    S0_weight = S0 * quad_weights

    Phi = np.zeros((M, K), dtype=np.float64)
    for k in range(K):
        ht = kd.hat_tau_grid[k, :].reshape(1, 1, Nu)
        d3 = d_spatial.reshape(Nr, Nz, 1)

        term1 = 1.0 - np.exp(-c1 * ht / (1.0 + d3 * d3))
        term2 = 1.0 - (1.0 - np.exp(-c2 * ht ** 2)) * np.exp(-0.5 * d3 * d3)
        F_k = term1 * term2

        S_full = S0_weight.reshape(Nr, Nz, 1) * F_k
        G_k = G[:, k, :, :, :]
        Phi[:, k] = np.tensordot(G_k, S_full, axes=([1, 2, 3], [0, 1, 2]))

    return Phi


def compute_A_star(Phi: np.ndarray, Tobs: np.ndarray, T0: float, eps: float = 1e-16) -> float:
    """Closed-form least-squares amplitude A* for T_pred = T0 + A* Phi."""
    y = (Tobs - T0).ravel()
    phi = Phi.ravel()
    den = float(np.dot(phi, phi))
    if den < eps:
        return 0.0
    return float(np.dot(phi, y) / den)


def fit_dynamic_sar(
    kd: KernelData,
    Tobs: np.ndarray,   # (M,K)
    T0: float,
    theta0: np.ndarray,
    bounds: Tuple[Tuple[float, float], ...],
    maxiter: int = 200,
) -> Dict[str, Any]:
    """Run L-BFGS-B optimization and return fitted parameters + metrics."""

    def reduced_loss(theta: np.ndarray) -> float:
        sigma_r, lambda_f, lambda_b, c1, c2 = np.exp(theta)
        Phi = build_Phi_precomputed(kd, sigma_r, lambda_f, lambda_b, c1, c2)
        A_star = compute_A_star(Phi, Tobs, T0)
        T_pred = T0 + A_star * Phi
        return float(np.mean((T_pred - Tobs) ** 2))

    res = minimize(
        fun=reduced_loss,
        x0=np.asarray(theta0, dtype=float),
        method="L-BFGS-B",
        bounds=bounds,
        options=dict(maxiter=maxiter, ftol=1e-9, gtol=1e-6, maxcor=20),
    )

    sigma_r, lambda_f, lambda_b, c1, c2 = np.exp(res.x)
    Phi = build_Phi_precomputed(kd, sigma_r, lambda_f, lambda_b, c1, c2)
    A_star = compute_A_star(Phi, Tobs, T0)
    mse = float(np.mean((T0 + A_star * Phi - Tobs) ** 2))

    return dict(
        success=bool(res.success),
        message=str(res.message),
        nit=int(getattr(res, "nit", -1)),
        nfev=int(getattr(res, "nfev", -1)),
        sigma_r=float(sigma_r),
        lambda_f=float(lambda_f),
        lambda_b=float(lambda_b),
        c1=float(c1),
        c2=float(c2),
        A_star=float(A_star),
        mse=float(mse),
        t_on=float(kd.t_on),
    )


def _save_result(out_path: str, result: Dict[str, Any]) -> None:
    """Save results to JSON (recommended) or NPZ."""
    out_path = out_path.strip()
    if not out_path:
        return

    if out_path.lower().endswith(".npz"):
        np.savez(out_path, **{k: np.array([v]) for k, v in result.items() if isinstance(v, (int, float, bool))})
        return

    # default: JSON
    if not out_path.lower().endswith(".json"):
        out_path = out_path + ".json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit dynamic SAR parameters from thermometry + precomputed kernel.")
    ap.add_argument("--csv", required=True, help="Thermometry CSV path.")
    ap.add_argument("--npz", required=True, help="Precomputed kernel NPZ path.")
    ap.add_argument("--t0", type=float, default=25.0, help="Initial temperature T0 (°C).")
    ap.add_argument("--out", default="", help="Optional output path (JSON default; use .npz to save NPZ).")
    ap.add_argument("--maxiter", type=int, default=200, help="Max L-BFGS-B iterations.")
    args = ap.parse_args()

    kd = load_kernel_npz(args.npz)
    r_i, z_i, t_raw, Y_full = load_thermometry_csv(args.csv)

    # Sensor consistency check
    if r_i.size != kd.r_meas.size:
        raise ValueError(f"CSV sensors ({r_i.size}) != NPZ sensors ({kd.r_meas.size})")
    if not (np.allclose(r_i, kd.r_meas) and np.allclose(z_i, kd.z_meas)):
        d_r = float(np.max(np.abs(r_i - kd.r_meas)))
        d_z = float(np.max(np.abs(z_i - kd.z_meas)))
        raise ValueError(f"Sensor coordinate mismatch (max |Δr|={d_r:.3e}, |Δz|={d_z:.3e}).")

    Tobs = align_temperatures_to_kernel(t_raw, Y_full, kd.t_points)  # (M,K)

    # Initial guess (log-space) and bounds (log-space)
    theta0 = np.log(np.array([10.0, 10.0, 20.0, 50.0, 1.0], dtype=float))
    bounds = (
        (np.log(1.0),  np.log(30.0)),   # sigma_r (mm)
        (np.log(1.0),  np.log(30.0)),   # lambda_f (mm)
        (np.log(1.0),  np.log(60.0)),   # lambda_b (mm)
        (np.log(10.0), np.log(100.0)),  # c1
        (np.log(1e-3), np.log(5.0)),    # c2
    )

    result = fit_dynamic_sar(
        kd=kd,
        Tobs=Tobs,
        T0=float(args.t0),
        theta0=theta0,
        bounds=bounds,
        maxiter=int(args.maxiter),
    )

    print("\n--- Fit results ---")
    print(f"sigma_r  (mm) : {result['sigma_r']:.6g}")
    print(f"lambda_f (mm) : {result['lambda_f']:.6g}")
    print(f"lambda_b (mm) : {result['lambda_b']:.6g}")
    print(f"c1            : {result['c1']:.6g}")
    print(f"c2            : {result['c2']:.6g}")
    print(f"A_star        : {result['A_star']:.6g}")
    print(f"MSE (°C^2)    : {result['mse']:.6g}")
    print(f"nit / nfev    : {result['nit']} / {result['nfev']}")
    print(f"success       : {result['success']}")

    if args.out:
        _save_result(args.out, result)
        print(f"Saved: {args.out}")

if __name__ == "__main__":
    main()
