# ======================== file: sim_worker.py ========================
import threading
from datetime import datetime
import numpy as np
import h5py
from PyQt5.QtCore import QThread, pyqtSignal
from scipy.interpolate import interp1d

from utils_h5 import ensure_group, read_xy


class SimulationWorker(QThread):
    progress = pyqtSignal(int)
    error = pyqtSignal(str)
    message = pyqtSignal(str)
    finished_ok = pyqtSignal(str)

    def __init__(self, h5_path: str):
        super().__init__()
        self.h5_path = h5_path
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._stop_flag = False
        self.run_name = None

    def stop(self):
        self._stop_flag = True
        self._pause_event.set()

    def pause(self):
        self._pause_event.clear()
        self.message.emit("Paused")

    def resume(self):
        self._pause_event.set()
        self.message.emit("Resumed")

    # Replace this with your physics
    def compute_step(self, I, E_prev, T_prev, dt):
        R = self.R_function(T_prev)
        P = I ** 2 * R
        E_new = E_prev + P * dt
        T_new = T_prev + P * dt / self.C_function(T_prev)
        return R, P, E_new, T_new

    def run(self):
        try:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.run_name = f"run_{ts}"
            with h5py.File(self.h5_path, "a") as h5:
                params = dict(h5['/inputs'].attrs)
                self.cross_section = float(params['Width']) * float(params['Thickness'])
                self.volume = float(params['Length']) * self.cross_section
                self.mass = float(params['Density']) * self.volume
                self.aos = self.mass / float(params['Mass Molar'])
                self.length = float(params['Length'])
                h5['/inputs'].attrs.update({
                    'CrossSection': self.cross_section,
                    'Volume': self.volume,
                    'Mass': self.mass,
                    'AOS': self.aos
                })
                g = ensure_group(h5, f"/runs/{self.run_name}")
                g.attrs["status"] = "running"
                g.attrs["started_at"] = ts

                if "/inputs/I" not in h5:
                    raise RuntimeError("Missing inputs: /inputs/I")
                t, I = read_xy(h5["/inputs/I"])  # t, I(t)
                I*=1e3
                T_sigma, Sigma_ = read_xy(h5["/inputs/sigma"])
                T_C, C_ = read_xy(h5["/inputs/C"])
                R_=self.length*1e2/self.cross_section/Sigma_
                Capacity_=self.aos*C_
                self.R_function = interp1d(T_sigma, R_,bounds_error=False, fill_value='extrapolate')
                self.C_function = interp1d(T_C, Capacity_, bounds_error=False, fill_value='extrapolate')
                if t.size < 2:
                    raise RuntimeError("I(t) must have at least 2 points")
                dt = np.diff(t)*1e-6
                dt = np.append(dt, dt[-1])

                T0 = float(params['T0']) if "/inputs/T0" in h5 else 300.0

                for name in ("t", "E", "T"):
                    if name in g:
                        del g[name]
                g.create_dataset("t", data=t, maxshape=(t.size,), compression="gzip", compression_opts=4)
                dE = g.create_dataset("E", shape=(t.size,), maxshape=(t.size,), dtype=float, compression="gzip",
                                      compression_opts=4)
                dT = g.create_dataset("T", shape=(t.size,), maxshape=(t.size,), dtype=float, compression="gzip",
                                      compression_opts=4)
                dP = g.create_dataset("P", shape=(t.size,), maxshape=(t.size,), dtype=float, compression="gzip",)

                E_prev = 0.0
                T_prev = T0

                for i in range(t.size):
                    self._pause_event.wait()
                    if self._stop_flag:
                        g.attrs["status"] = "stopped"
                        h5.flush()
                        self.message.emit("Stopped by user")
                        return

                    R_prev, P_prev, E_prev, T_prev = self.compute_step(I[i], E_prev, T_prev, dt[i])
                    dE[i] = E_prev
                    dT[i] = T_prev
                    dP[i] = P_prev

                    if i % 16 == 0:
                        h5.flush()

                    self.progress.emit(int(100 * (i + 1) / t.size))

                g.attrs["status"] = "finished"
                g.attrs["finished_at"] = datetime.now().strftime("%Y%m%d_%H%M%S")
                h5.flush()

            self.finished_ok.emit(self.run_name)
        except Exception as e:
            import traceback
            self.error.emit(traceback.format_exc())
