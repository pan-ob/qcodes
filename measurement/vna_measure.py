# measurement/vna_measure.py
import json
import time
from pathlib import Path
from typing import Callable, Sequence, Optional, Dict, Tuple

import numpy as np

from qcodes import config
from qcodes.dataset import initialise_database, load_or_create_experiment
from qcodes.dataset.measurements import Measurement
from qcodes.parameters import ManualParameter


def make_linear(start: float, stop: float, step: float) -> np.ndarray:
    return np.arange(start, stop + 0.1 * step, step, dtype=float)


def navg_exponential(values: np.ndarray, navg_start: int, navg_stop: int) -> np.ndarray:
    """
    Exponential schedule from navg_start to navg_stop along values.
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return np.array([], dtype=int)

    v0, v1 = float(values[0]), float(values[-1])
    if v1 == v0:
        navg = np.array([navg_start] * values.size, dtype=int)
    else:
        frac = (values - v0) / (v1 - v0)
        navg = np.rint(navg_start * (navg_stop / navg_start) ** frac).astype(int)

    navg[0] = int(navg_start)
    navg[-1] = int(navg_stop)
    return np.clip(navg, 1, None)


def _meta_value(v):
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    try:
        return json.dumps(v)
    except Exception:
        return str(v)


def acquire_freq_trace_bform(
    vna,
    *,
    navg: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Acquire one averaged frequency trace from the VNA.
    Returns (freq_Hz, s21_db, s21_phase).
    Assumes sweep config and trigger source already set.
    """
    freq = vna.get_freq()
    Nf = int(freq.size)

    vna.set_avg(True, int(navg))
    vna.clear_avg()

    for _ in range(int(navg)):
        vna.single_sweep_wait()

    s21 = vna.get_sdat()[:Nf]
    s21_db = 20 * np.log10(np.abs(s21))
    s21_phase = np.unwrap(np.angle(s21))
    return freq, s21_db, s21_phase


# measurement/vna_measure.py 里：把 run_stack_sweep_to_db 的函数头和 db_path 生成部分改成这样

def run_stack_sweep_to_db(
    vna,
    *,
    # frequency sweep config
    sparam: str,
    center_hz: float,
    span_hz: float,
    npts: int,
    ifbw_hz: float,

    # outer sweep
    outer_name: str,
    outer_unit: str,
    outer_values,
    outer_setter,
    navg_list,

    # DB options
    db_dir: str = ".",
    db_name: str = "vna.db",   # ✅ 默认固定文件名
    experiment_name: str = "VNA",
    sample_name: str = "default",
    extra_metadata: Optional[Dict[str, object]] = None,
    verbose: bool = True,
) -> Tuple[int, str]:

    # ✅ 固定 db 路径，不再用时间戳新建
    db_path = str(Path(db_dir) / db_name)

    config.core.db_location = db_path
    initialise_database()
    exp = load_or_create_experiment(experiment_name=experiment_name, sample_name=sample_name)

    # ... 后面函数内容保持不变 ...

    # Configure VNA sweep
    vna.select_sparam(sparam)
    vna.set_sweep(center_hz=center_hz, span_hz=span_hz, npts=npts, ifbw_hz=ifbw_hz)
    vna.set_trigger_bus()

    # Dataset parameters
    o_set = ManualParameter(outer_name, unit=outer_unit)
    f_set = ManualParameter("frequency", unit="Hz")

    meas = Measurement(exp=exp)
    meas.register_parameter(o_set)
    meas.register_parameter(f_set)
    meas.register_custom_parameter("s21_db", unit="dB", setpoints=(o_set, f_set))
    meas.register_custom_parameter("s21_phase", unit="rad", setpoints=(o_set, f_set))

    with meas.run() as datasaver:
        ds = datasaver.dataset

        meta = {
            "instrument_idn": vna.ask("*IDN?").strip(),
            "sparam": sparam,
            "center_hz": float(center_hz),
            "span_hz": float(span_hz),
            "ifbw_hz": float(ifbw_hz),
            "npts_requested": int(npts),
            "outer_name": outer_name,
            "outer_unit": outer_unit,
            "outer_values": [float(x) for x in outer_values],
            "navg_list": [int(x) for x in navg_list],
        }
        if extra_metadata:
            meta.update({f"user_{k}": v for k, v in extra_metadata.items()})

        # store metadata as JSON-safe values
        for k, v in meta.items():
            ds.add_metadata(str(k), _meta_value(v))

        # loop
        for i, (val, navg) in enumerate(zip(outer_values, navg_list)):
            outer_setter(float(val))

            freq, s21_db, s21_phase = acquire_freq_trace_bform(vna, navg=int(navg))
            Nf = int(freq.size)

            for j in range(Nf):
                datasaver.add_result(
                    (o_set, float(val)),
                    (f_set, float(freq[j])),
                    ("s21_db", float(s21_db[j])),
                    ("s21_phase", float(s21_phase[j])),
                )

            if verbose:
                print(f"[{i+1:02d}/{len(outer_values)}] {outer_name}={val:g} {outer_unit} navg={int(navg)} saved")

        return int(ds.run_id), db_path