"""Convert the three real datasets to npz segments (run with an interpreter that has pyarrow, e.g. SOC_estimator\\.venv_e5).
Sign convention of the output: current > 0 = discharge (as the estimators). No estimation here, structure only.
  5S1P   -> D:\\VirtualBMS\\data\\real\\5s1p\\{RW|REF}_<step>_<test>.npz   t, I, V(5,T), T, meta
  ELERIX -> D:\\VirtualBMS\\data\\real\\elerix\\<name>.npz                 t, I, V(5,T), Vmod, step, meta (raw Arbin CSV, aux voltages)
  ESSL2  -> D:\\VirtualBMS\\data\\real\\essl2\\pack2.npz                    t, I, V(15,T), soc, cycle, soh (one file, cycles in order)
Field packs (Pack_field#*) are never opened.
"""
import io
import json
import os
import sys
import zipfile

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
SRC = r"E:\driving_profiles"
OUT = r"D:\VirtualBMS\data\real"


def conv_5s1p():
    import pyarrow.parquet as pq
    o = os.path.join(OUT, "5s1p"); os.makedirs(o, exist_ok=True)
    d = pq.read_table(os.path.join(SRC, "Zenodo_5S1P_RandomWalk_24106127", "5S1P_Battery_Ageing_Dataset.parquet")).to_pandas()
    d["Cell_ID"] = d["Cell_ID"].astype(str)
    cells = ["06", "07", "08", "09", "10"]
    index = []
    for (dt, tt, st), g in d.groupby(["Data_Type", "Test_Type", "RWE_Step"], observed=True, sort=False):
        parts = [g[g.Cell_ID == c] for c in cells]
        n = {len(p) for p in parts}
        assert len(n) == 1, (dt, tt, st, n)
        t = parts[0]["RelativeTime"].to_numpy(float)
        for p in parts[1:]:
            assert np.allclose(p["RelativeTime"].to_numpy(float), t), (dt, tt, st)
            assert np.allclose(p["current"].to_numpy(float), parts[0]["current"].to_numpy(float)), (dt, tt, st)
        V = np.stack([p["voltage"].to_numpy(float) for p in parts])
        I = parts[0]["current"].to_numpy(float)                       # positive = discharge (ReadMe)
        T = parts[2]["temperature"].to_numpy(float)                   # thermistor on ID_08
        lvl = parts[0]["LVL"].astype(str).to_numpy()
        name = f"{dt}_{st}_{tt}"
        np.savez_compressed(os.path.join(o, name + ".npz"), t=t, I=I, V=V, T=T, lvl=lvl,
                            meta=json.dumps(dict(data_type=dt, test=tt, step=st, cells=cells)))
        index.append(dict(name=name, n=len(t), t_end=float(t[-1]), imin=float(I.min()), imax=float(I.max()),
                          vmin=float(np.nanmin(V)), vmax=float(np.nanmax(V))))
        print(index[-1], flush=True)
    json.dump(index, open(os.path.join(o, "index.json"), "w"), indent=1)


def read_arbin(z, name):
    import pandas as pd
    with z.open(name) as f:
        df = pd.read_csv(io.TextIOWrapper(f, encoding="utf-8-sig"), low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    return df


def conv_elerix():
    o = os.path.join(OUT, "elerix"); os.makedirs(o, exist_ok=True)
    z = zipfile.ZipFile(os.path.join(SRC, "GustaveEiffel_ELERIX50_LFP_UXFSVJ", "0_raw_data.zip"))
    files = [i.filename for i in z.infolist() if i.filename.startswith("0_raw_data/module_tests/") and i.filename.endswith("_Wb_1.CSV")]
    index = []
    for fn in sorted(files):
        folder = fn.split("/")[2]
        df = read_arbin(z, fn)
        t = df["Test Time (s)"].to_numpy(float)
        I = -df["Current (A)"].to_numpy(float)                        # Arbin: charge positive -> flip
        Vmod = df["Voltage (V)"].to_numpy(float)
        aux = [c for c in df.columns if c.startswith("Aux_Voltage_")]
        V = np.stack([df[c].to_numpy(float) for c in aux]) if aux else np.zeros((0, len(t)))
        step = df["Step Index"].to_numpy(int)
        np.savez_compressed(os.path.join(o, folder + ".npz"), t=t, I=I, V=V, Vmod=Vmod, step=step,
                            meta=json.dumps(dict(folder=folder, aux=aux)))
        index.append(dict(name=folder, n=len(t), t_end=float(t[-1]), naux=len(aux), imin=float(I.min()), imax=float(I.max()),
                          vmin=float(np.nanmin(V)) if aux else None, vmax=float(np.nanmax(V)) if aux else None,
                          ah_dis=float(df["Discharge Capacity (Ah)"].max()), ah_cha=float(df["Charge Capacity (Ah)"].max())))
        print(index[-1], flush=True)
    json.dump(index, open(os.path.join(o, "index.json"), "w"), indent=1)


def conv_essl2():
    import pyarrow.parquet as pq
    o = os.path.join(OUT, "essl2"); os.makedirs(o, exist_ok=True)
    d = pq.read_table(os.path.join(SRC, "Field_CellToPack_LFP_ESS", "_parquet", "ESSL2", "pack", "Pack#2.parquet")).to_pandas()
    d = d.sort_values(["meta_cycle", "seq", "time_s"], kind="stable")
    V = d[[f"V{i}" for i in range(1, 16)]].to_numpy(float).T
    np.savez_compressed(os.path.join(o, "pack2.npz"), t=d["time_s"].to_numpy(float), I=-d["current_A"].to_numpy(float),
                        V=V, Vpack=d["Vpack"].to_numpy(float), soc=d["SOC"].to_numpy(float),
                        ah=d["charge_capacity_Ah"].to_numpy(float), cycle=d["meta_cycle"].to_numpy(int),
                        soh=d["meta_SOH"].to_numpy(float), seq=d["seq"].to_numpy(int))
    c = d.groupby("meta_cycle").agg(n=("time_s", "size"), tmax=("time_s", "max"), nanV=("V1", lambda x: int(x.isna().sum())))
    print(c.describe())
    print("seq values", sorted(d["seq"].unique().tolist())[:10])


if __name__ == "__main__":
    which = sys.argv[1:] or ["5s1p", "elerix", "essl2"]
    for w in which:
        dict(**{"5s1p": conv_5s1p, "elerix": conv_elerix, "essl2": conv_essl2})[w]()
