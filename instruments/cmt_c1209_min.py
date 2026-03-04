import numpy as np
from qcodes.instrument import VisaInstrument


class CMT_C1209(VisaInstrument):
    """
    Copper Mountain C1209 minimal QCoDeS driver (SCPI over VISA SOCKET).
    Address example:
        "TCPIP0::127.0.0.1::5025::SOCKET"
    """

    def __init__(self, name: str, address: str, timeout_s: float = 300.0, terminator: str = "\n", **kwargs):
        super().__init__(name=name, address=address, timeout=timeout_s, terminator=terminator, **kwargs)
        self.connect_message()

    # ---- basic SCPI helpers ----
    def _set_ascii(self) -> None:
        self.write("FORM ASC")

    def select_sparam(self, sparam: str = "S21") -> None:
        self.write(f"CALC1:PAR:DEF 'Tr1',{sparam}")
        self.write("CALC1:PAR:SEL 'Tr1'")

    def set_sweep(self, center_hz: float, span_hz: float, npts: int, ifbw_hz: float) -> None:
        self.write(f"SENS1:FREQ:CENT {center_hz}")
        self.write(f"SENS1:FREQ:SPAN {span_hz}")
        self.write(f"SENS1:SWE:POIN {int(npts)}")
        self.write(f"SENS1:BWID {ifbw_hz}")

    def set_power(self, power_dbm: float) -> None:
        self.write(f"SOUR1:POW {power_dbm}")

    def set_avg(self, on: bool, count: int) -> None:
        self.write(f"SENS1:AVER:STAT {1 if on else 0}")
        self.write(f"SENS1:AVER:COUN {int(count)}")

    def clear_avg(self) -> None:
        self.write("SENS1:AVER:CLE")

    def set_trigger_bus(self) -> None:
        self.write("TRIG:SEQ:SOUR BUS")

    def single_sweep_wait(self) -> None:
        self.write("TRIG:SEQ:SING")
        _ = self.ask("*OPC?")

    # ---- readouts ----
    def get_freq(self) -> np.ndarray:
        self._set_ascii()
        raw = self.ask("SENS1:FREQ:DATA?")
        return np.fromstring(raw, sep=",")

    def get_sdat(self) -> np.ndarray:
        """
        Returns complex SDAT array (length = npts currently set on instrument).
        """
        self._set_ascii()
        raw = self.ask("CALC1:DATA:SDAT?")
        arr = np.fromstring(raw, sep=",")
        return arr[0::2] + 1j * arr[1::2]