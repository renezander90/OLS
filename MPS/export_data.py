"""Export the numbers behind the 8x8 GOLS figure from the simulation output to one CSV.

    python export_data.py [--data ../data/L8] [--out data_gols_8x8.csv]

Reads run_<init>_<curve>_chi<chi>.h5, reference.h5 and excited.h5 (written by db_ite_2d.jl) and writes
a long-format table, one row per (init, curve, chi, K), with the metadata as '# key = value' header lines.
"""
import argparse
from pathlib import Path

import h5py
import numpy as np

INITS = ["singlet", "dmrg"]
CURVES = ["tau0.01", "tau0.03", "tau0.1", "tau0.3", "tau1.0", "gols"]
CHIS = [128, 256, 512, 1024]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path(__file__).parent.parent / "data" / "L8"))
    ap.add_argument("--out", default=str(Path(__file__).parent / "data_gols_8x8.csv"))
    args = ap.parse_args()
    d = Path(args.data)

    with h5py.File(d / "reference.h5", "r") as f:
        E0 = float(f["E_exact"][()])
        ref_chi = int(f["ref_maxdim"][()]) if "ref_maxdim" in f else 1024
    with h5py.File(d / "excited.h5", "r") as f:
        E1 = float(f["E_excited"][0])
        sigma1 = float(np.sqrt(abs(f["variance"][0])))
    inits = {}
    for init in INITS:
        with h5py.File(d / f"init_{init}.h5", "r") as f:
            inits[init] = (float(f["E_init"][()]), float(f["F_init"][()]))

    rows = []
    for init in INITS:
        for curve in CURVES:
            for chi in CHIS:
                with h5py.File(d / f"run_{init}_{curve}_chi{chi}.h5", "r") as f:
                    energy = np.asarray(f["energy"])
                    fidelity = np.asarray(f["fidelity"])
                    taus = np.concatenate([[np.nan], np.asarray(f["tau"])])  # tau of the step leading to K
                    assert np.isclose(f["E_exact"][()], E0), f"{init} {curve} {chi}: different E0"
                for K in range(len(energy)):
                    rows.append((init, curve, chi, K, taus[K], energy[K], energy[K] - E0, fidelity[K]))

    with open(args.out, "w") as out:
        out.write("# GOLS vs fixed-tau linear ITE, XXZ model (J=1, Delta=1/2) on an 8x8 open square lattice\n")
        out.write("# H = J/4 sum_<ij> (X_i X_j + Y_i Y_j + Delta Z_i Z_j); MPS along a row-by-row ordering, Sz = 0 sector\n")
        out.write(f"# E0 = {E0:.12f}   (DMRG, chi = {ref_chi}; QMC agrees to ~1e-3)\n")
        out.write(f"# E1 = {E1:.12f}   (excited-state DMRG, chi = 1024, not converged)\n")
        out.write(f"# E1_sigma = {sigma1:.6f}   (sqrt(<H^2>-<H>^2) of that state: an eigenvalue lies within E1 +- sigma)\n")
        for init, (E, F) in inits.items():
            out.write(f"# init_{init}: E = {E:.10f}, overlap with ground state = {F:.6f}\n")
        out.write("# columns: init (singlet | dmrg), curve (tau<value> | gols), chi (max bond dimension), K (step),\n")
        out.write("#          tau (step size used to reach K; nan at K=0), energy, dE = energy - E0, fidelity |<E0|psi_K>|\n")
        out.write("init,curve,chi,K,tau,energy,dE,fidelity\n")
        for r in rows:
            out.write(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]:.10g},{r[5]:.12f},{r[6]:.12e},{r[7]:.8f}\n")
    print(f"wrote {args.out}: {len(rows)} rows")


if __name__ == "__main__":
    main()
