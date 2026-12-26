"""
PHREEQC post-check of DPR_flowsheet_v7 sweep / Monte Carlo results.

The flowsheet limits concentrate CaCO3 scaling with a simplified LSI (carbonate equilibrium +
USGS SIR 2024-5035 eqs 1-2) and does not constrain the other scalants. This script re-computes the
last-stage membrane-wall chemistry of every converged row with PHREEQC (USGS; database phreeqc.dat)
and reports, per row:

  * PHREEQC pH and calcite SI, against the model pH / LSI (is the in-model limit conservative?)
  * saturation (% = 100 * 10^SI) of gypsum, barite, celestite and amorphous silica, against the
    antiscalant limits of Hydranautics "RO Water Chemistry": CaSO4 230 %, BaSO4 6000 %,
    SrSO4 800 %, SiO2 100 % (200-300 % with a silica dispersant).

Inputs are the sweep output columns written by DPR_sweep_v7.set_up_sensitivity:
"Wall <ion> (mg/L)", "RO CO2 (mg/L)", "Ion temperature (C)", "Concentrate pH (wall)",
"Concentrate LSI (wall)". The wall solution is equilibrated with the RO-feed CO2 partial pressure
(CO2 is not rejected), pCO2 from the dissolved CO2 by Henry's law (Plummer & Busenberg 1982).
Nitrite is added to nitrate (both as N; both conservative anions here).

Needs the ``phreeqc`` Python package (pip install phreeqc; wraps USGS IPhreeqc).

Usage::

    python DPR_ion_postcheck_v7.py <sweep_or_mc.csv> [out.csv]
"""
import math
import sys

import pandas as pd

LIMITS = {"Gypsum": 230.0, "Barite": 6000.0, "Celestite": 800.0, "SiO2(a)": 100.0}
SILICA_LIMIT_DISPERSANT = 200.0
LSI_LIMIT = 1.8

_PHREEQC_FORMAT = {
    "Na": "Na {}", "K": "K {}", "Ca": "Ca {}", "Mg": "Mg {}", "Ba": "Ba {}", "Sr": "Sr {}",
    "Cl": "Cl {}", "SO4": "S(6) {} as SO4", "Alk": "Alkalinity {} as CaCO3",
    "NO3N": "N(5) {} as N", "NH4N": "Amm {} as N", "SiO2": "Si {} as SiO2", "B": "B {}",
}
_PUNCH = """
SELECTED_OUTPUT
 -reset false
USER_PUNCH
 -headings pH SI_cal SI_gyp SI_bar SI_cel SI_sio2
 10 PUNCH -LA("H+"), SI("Calcite"), SI("Gypsum"), SI("Barite"), SI("Celestite"), SI("SiO2(a)")
END
"""


def _log_kh_co2(t_c):
    """log10 Henry constant of CO2 (mol/L/atm), Plummer & Busenberg (1982)."""
    tk = t_c + 273.15
    return 108.3865 + 0.01985076 * tk - 6919.53 / tk - 40.45154 * math.log10(tk) + 669365 / tk ** 2


def wall_saturation(wall, co2_mg_l, t_c, phreeqc=None):
    """PHREEQC pH / saturation indices of the wall solution. ``wall``: {ion: mg/L} in the
    ion-layer naming (Alk as CaCO3; NO3N/NO2N/NH4N as N)."""
    if phreeqc is None:
        from phreeqc import Phreeqc

        phreeqc = Phreeqc()
        phreeqc.LoadBuiltInDatabase("phreeqc.dat")
    c = dict(wall)
    c["NO3N"] = c.get("NO3N", 0.0) + c.pop("NO2N", 0.0)
    log_pco2 = math.log10(co2_mg_l / 44010) - _log_kh_co2(t_c)
    lines = [f"SOLUTION 1\n temp {t_c}\n units mg/L\n pH 7.0 CO2(g) {log_pco2}"]
    for ion, fmt in _PHREEQC_FORMAT.items():
        if c.get(ion, 0.0) > 0:
            lines.append(" " + fmt.format(c[ion]))
    if phreeqc.RunString("\n".join(lines) + _PUNCH):
        raise RuntimeError(phreeqc.GetErrorString())
    return {k: v[-1] for k, v in phreeqc.GetSelectedOutput().items()}


def postcheck_csv(csv_path, out_path=None, verbose=True):
    from phreeqc import Phreeqc

    df = pd.read_csv(csv_path)
    df.rename(columns={c: c.lstrip("# ").strip() for c in df.columns}, inplace=True)
    wall_cols = {c[5:-7]: c for c in df.columns if c.startswith("Wall ") and c.endswith(" (mg/L)")}
    if not wall_cols:
        raise KeyError("no 'Wall <ion> (mg/L)' columns: run the sweep with DPR_sweep_v7")

    p = Phreeqc()
    p.LoadBuiltInDatabase("phreeqc.dat")
    rows = []
    for i, r in df.iterrows():
        if pd.isna(r.get("LCOW")) or pd.isna(r[wall_cols["Ca"]]):
            rows.append({})
            continue
        wall = {ion: float(r[col]) for ion, col in wall_cols.items()}
        si = wall_saturation(wall, float(r["RO CO2 (mg/L)"]), float(r["Ion temperature (C)"]), p)
        rows.append({
            "PHREEQC pH (wall)": si["pH"],
            "PHREEQC calcite SI": si["SI_cal"],
            "pH model - PHREEQC": float(r["Concentrate pH (wall)"]) - si["pH"],
            "Gypsum (%)": 100 * 10 ** si["SI_gyp"],
            "Barite (%)": 100 * 10 ** si["SI_bar"],
            "Celestite (%)": 100 * 10 ** si["SI_cel"],
            "SiO2(a) (%)": 100 * 10 ** si["SI_sio2"],
        })
    res = pd.concat([df, pd.DataFrame(rows, index=df.index)], axis=1)
    if out_path is None:
        out_path = csv_path.replace(".csv", "_phreeqc.csv")
    res.to_csv(out_path, index=False)

    if verbose:
        ok = res["PHREEQC pH (wall)"].notna()
        d = res[ok]
        print(f"{csv_path}: {ok.sum()} converged rows checked -> {out_path}")
        print(f"  model LSI max {d['Concentrate LSI (wall)'].max():.2f}; "
              f"pH model - PHREEQC: min {d['pH model - PHREEQC'].min():+.3f}, max {d['pH model - PHREEQC'].max():+.3f}")
        for name, lim in LIMITS.items():
            col = f"{name} (%)"
            n_over = int((d[col] > lim).sum())
            print(f"  {name:9s}: max {d[col].max():7.0f} %  (limit {lim:.0f} %), rows over limit: {n_over}")
        n_si = int((d["SiO2(a) (%)"] > SILICA_LIMIT_DISPERSANT).sum())
        print(f"  SiO2(a) rows over the dispersant limit ({SILICA_LIMIT_DISPERSANT:.0f} %): {n_si}")
        if "RO acid dose (mmol/L)" in d:
            n_acid = int((d["RO acid dose (mmol/L)"] > 1e-4).sum())
            print(f"  rows with pre-RO acid: {n_acid}; max H2SO4 {d['RO acid dose (mmol/L)'].max() * 98.079:.1f} mg/L")
    return res


if __name__ == "__main__":
    postcheck_csv(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
