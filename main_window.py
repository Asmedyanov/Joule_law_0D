import os
import traceback
from datetime import datetime

import numpy as np
import h5py
import pandas as pd

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QMainWindow, QDockWidget, QAction, QFileDialog, QMenu,
    QTableView, QToolBar, QStatusBar, QProgressBar, QPlainTextEdit,
    QMessageBox
)

from plots import PlotWidget
from h5tree import H5Tree
from attr_model import AttrTableModel
from dialogs import SmoothClipDialog
from sim_worker import SimulationWorker
from utils_h5 import (
    human_path, ensure_group, create_scalar_ds, save_xy, read_xy, qsettings
)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("HDF5 Simulation Project (Modular)")
        self.resize(1200, 800)

        self.h5_path = None
        self.settings = qsettings()

        # central plot
        self.canvas = PlotWidget(self)
        self.setCentralWidget(self.canvas)

        # docks: tree, attrs, log
        self.tree = H5Tree()
        self.tree.pathSelected.connect(self.on_path_selected)
        self._dock(self.tree, "Project")

        self.attr_model = AttrTableModel("", "")
        self.attr_view = QTableView(); self.attr_view.setModel(self.attr_model)
        self._dock(self.attr_view, "Attributes")

        self.log = QPlainTextEdit(); self.log.setReadOnly(True)
        self._dock(self.log, "Log")

        # toolbar + menus
        self._make_actions()
        self._make_menus()
        self._make_toolbar()

        # status bar
        self.progress = QProgressBar(); self.progress.setRange(0, 100)
        self.status = QStatusBar(); self.setStatusBar(self.status)
        self.status.addPermanentWidget(self.progress, stretch=0)

        # simulation worker handle
        self.worker = None

        # restore last project
        last = self.settings.value("last_project", type=str)
        if last and os.path.exists(last):
            self.open_project(last)
        else:
            self.canvas.message("File ▶ New to start a project")

    # ----- UI helpers -----
    def _dock(self, widget, title):
        d = QDockWidget(title, self)
        d.setWidget(widget)
        d.setObjectName(title)
        self.addDockWidget(Qt.LeftDockWidgetArea if title == "Project" else Qt.RightDockWidgetArea, d)

    def _make_actions(self):
        self.act_new = QAction("New…", self, triggered=self.new_project)
        self.act_open = QAction("Open…", self, triggered=self.open_dialog)
        self.recent_menu = QMenu("Open Recent", self)
        self.act_save_as = QAction("Save As…", self, triggered=self.save_as)

        self.act_import_I = QAction("Import I(t)…", self, triggered=lambda: self.import_xy("/inputs/I", "t,I"))
        self.act_import_sigma = QAction("Import sigma(T)…", self, triggered=lambda: self.import_xy("/inputs/sigma", "T,sigma"))
        self.act_import_C = QAction("Import C(T)…", self, triggered=lambda: self.import_polynomial("/inputs/C", "T,C"))
        self.act_set_mass = QAction("Set mass…", self, triggered=self.set_mass)
        self.act_set_T0 = QAction("Set T0…", self, triggered=self.set_T0)

        self.act_smooth_clip = QAction("Smooth & Clip…", self, triggered=self.smooth_clip)

        self.act_start = QAction("Start", self, triggered=self.start_sim)
        self.act_pause = QAction("Pause", self, triggered=self.pause_sim)
        self.act_resume = QAction("Resume", self, triggered=self.resume_sim)
        self.act_stop = QAction("Stop", self, triggered=self.stop_sim)

        self.act_refresh = QAction("Refresh Tree", self, triggered=self.refresh_tree)
        self.act_export_sel = QAction("Export Selected…", self, triggered=self.export_selected)
        self.act_plot_sel = QAction("Plot Selected", self, triggered=self.plot_selected)

    def _make_menus(self):
        m_file = self.menuBar().addMenu("File")
        m_file.addAction(self.act_new)
        m_file.addAction(self.act_open)
        m_file.addMenu(self.recent_menu)
        m_file.addAction(self.act_save_as)
        m_file.addSeparator()
        self._rebuild_recent_menu()

        m_data = self.menuBar().addMenu("Inputs")
        m_data.addAction(self.act_import_I)
        m_data.addAction(self.act_import_sigma)
        m_data.addAction(self.act_import_C)
        m_data.addSeparator()
        m_data.addAction(self.act_set_mass)
        m_data.addAction(self.act_set_T0)

        m_tools = self.menuBar().addMenu("Tools")
        m_tools.addAction(self.act_smooth_clip)
        m_tools.addAction(self.act_refresh)

        m_sim = self.menuBar().addMenu("Simulation")
        m_sim.addAction(self.act_start)
        m_sim.addAction(self.act_pause)
        m_sim.addAction(self.act_resume)
        m_sim.addAction(self.act_stop)

        m_view = self.menuBar().addMenu("View")
        m_view.addAction(self.act_plot_sel)
        m_view.addAction(self.act_export_sel)

    def _make_toolbar(self):
        tb = QToolBar("Main")
        for act in (
            self.act_new, self.act_open, self.act_save_as,
            self.act_import_I, self.act_import_sigma, self.act_import_C,
            self.act_set_mass, self.act_set_T0,
            self.act_start, self.act_pause, self.act_resume, self.act_stop,
            self.act_refresh,
        ):
            tb.addAction(act)
        self.addToolBar(tb)

    # ----- Recent files -----
    def _rebuild_recent_menu(self):
        self.recent_menu.clear()
        recents = self.settings.value("recent", [], type=list)
        for path in recents[:10]:
            if not isinstance(path, str):
                continue
            act = QAction(human_path(path), self)
            act.setData(path)
            act.triggered.connect(lambda _, p=path: self.open_project(p))
            self.recent_menu.addAction(act)
        if not recents:
            ph = QAction("(none)", self); ph.setEnabled(False)
            self.recent_menu.addAction(ph)

    def _push_recent(self, path: str):
        recents = self.settings.value("recent", [], type=list)
        recents = [p for p in recents if p != path]
        recents.insert(0, path)
        self.settings.setValue("recent", recents[:15])
        self._rebuild_recent_menu()

    # ----- File ops -----
    def new_project(self):
        fn, _ = QFileDialog.getSaveFileName(self, "Create Project File", "project.h5", "HDF5 (*.h5 *.hdf5)")
        if not fn:
            return
        try:
            with h5py.File(fn, "w") as h5:
                ensure_group(h5, "/inputs")
                ensure_group(h5, "/runs")
                h5["/"].attrs["created"] = datetime.now().isoformat()
                h5["/"].attrs["app"] = "HDF5 Simulation Project Modular"
                h5['/inputs'].attrs.update({
                    'Experiment':'Default',
                    'Material':'Cu',
                    'Density':8.9,
                    'Density unit':'g/cc',
                    'Width': 0.4,
                    'Thickness': 25e-4,
                    'Mass unit':'g',
                    'T0':300,
                    'T0 unit':'K',
                    'Mass Molar':63.546,
                    'Length':3.5,
                    'Length unit':'cm',
                })
            self.open_project(fn)
        except Exception as e:
            QMessageBox.critical(self, "Create Error", str(e))

    def open_dialog(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Open Project", "", "HDF5 (*.h5 *.hdf5)")
        if not fn:
            return
        self.open_project(fn)

    def open_project(self, path: str):
        try:
            with h5py.File(path, "r"):
                pass
        except Exception as e:
            QMessageBox.critical(self, "Open Error", str(e))
            return
        self.h5_path = path
        self.settings.setValue("last_project", self.h5_path)
        self._push_recent(self.h5_path)
        self.tree.load(self.h5_path)
        self.attr_model = AttrTableModel(self.h5_path, "/")
        self.attr_view.setModel(self.attr_model)
        self.status.showMessage(f"Opened {human_path(self.h5_path)}")
        self.canvas.canvas.message("Select a dataset to plot")

    def save_as(self):
        if not self.h5_path:
            return
        fn, _ = QFileDialog.getSaveFileName(self, "Save Project As", os.path.basename(self.h5_path), "HDF5 (*.h5 *.hdf5)")
        if not fn:
            return
        try:
            with open(self.h5_path, "rb") as src, open(fn, "wb") as dst:
                dst.write(src.read())
            self.open_project(fn)
            QMessageBox.information(self, "Saved", f"Saved as {human_path(fn)}")
        except Exception as e:
            QMessageBox.critical(self, "Save As Error", str(e))

    # ----- Import inputs -----
    def import_xy(self, dest_path: str, header_hint: str):
        if not self.h5_path:
            QMessageBox.warning(self, "No project", "Open or create a project first.")
            return
        fn, _ = QFileDialog.getOpenFileName(self, f"Import {os.path.basename(dest_path)}", "", "CSV (*.csv *.txt)")
        if not fn:
            return
        try:
            try:
                data = np.loadtxt(fn, delimiter=" ", ndmin=2)
            except:
                data = np.loadtxt(fn, skiprows=1, delimiter=",", ndmin=2)
            #data = pd.read_csv(fn, sep=" ", header=None)
            if data.shape[1] < 2:
                raise ValueError(f"CSV must have >=2 columns [{header_hint}]")
            x, y = data[:, 0], data[:, 1]
            with h5py.File(self.h5_path, "a") as h5:
                save_xy(h5, dest_path, x, y)
                h5.flush()
            self.log.appendPlainText(f"Imported {dest_path} from {human_path(fn)}")
            self.refresh_tree()
            self.attr_model.load()
        except Exception as ex:
            self._log_exception(f"Import failed", str(ex))
    def import_polynomial(self, dest_path: str, header_hint: str):
        if not self.h5_path:
            QMessageBox.warning(self, "No project", "Open or create a project first.")
            return
        fn, _ = QFileDialog.getOpenFileName(self, f"Import {os.path.basename(dest_path)}", "", "CSV (*.csv *.txt)")
        if not fn:
            return
        try:
            data = pd.read_csv(fn, sep=",")
            dt =1.0
            T_list = []
            C_list = []
            coef_dict={
                'A':0,
                'B':1,
                'C':2,
                'D':3,
                'E':-2,
            }
            for idx, raw in data.iterrows():
                T_range = np.linspace(raw['T1'], raw['T2'])
                C_range = np.zeros_like(T_range)
                for coef, pow in coef_dict.items():
                    C_range+=raw[coef]*np.power(T_range/1e3, pow)
                T_list.extend(list(T_range))
                C_list.extend(list(C_range))

            x, y = T_list, C_list
            with h5py.File(self.h5_path, "a") as h5:
                save_xy(h5, dest_path, x, y)
                h5.flush()
            self.log.appendPlainText(f"Imported {dest_path} from {human_path(fn)}")
            self.refresh_tree()
            self.attr_model.load()
        except Exception as ex:
            self._log_exception(f"Import failed", str(ex))


    def set_mass(self):
        from PyQt5.QtWidgets import QInputDialog
        if not self.h5_path:
            return
        val, ok = QInputDialog.getDouble(self, "Mass", "Mass (grams):", 1.0, 0, 1e9, 6)
        if not ok:
            return
        try:
            with h5py.File(self.h5_path, "a") as h5:
                create_scalar_ds(h5, "/inputs/mass", val)
                h5.flush()
            self.refresh_tree()
        except Exception:
            self._log_exception("Setting mass failed")

    def set_T0(self):
        from PyQt5.QtWidgets import QInputDialog
        if not self.h5_path:
            return
        val, ok = QInputDialog.getDouble(self, "T0", "Initial temperature (K):", 300.0, -1e9, 1e9, 6)
        if not ok:
            return
        try:
            with h5py.File(self.h5_path, "a") as h5:
                create_scalar_ds(h5, "/inputs/T0", val)
                h5.flush()
            self.refresh_tree()
        except Exception:
            self._log_exception("Setting T0 failed")

    # ----- Smooth & clip -----
    def smooth_clip(self):
        if not self.h5_path:
            return
        keys = ["/inputs/I", "/inputs/sigma", "/inputs/C"]
        try:
            with h5py.File(self.h5_path, "r") as h5:
                keys = [k for k in keys if k in h5]
        except Exception:
            self._log_exception("Smooth/Clip preload failed")
            return
        if not keys:
            QMessageBox.information(self, "Smooth & Clip", "No input datasets found.")
            return
        dlg = SmoothClipDialog(self, keys)
        if dlg.exec_() != dlg.Accepted:
            return
        key, win, (xmin, xmax) = dlg.params()
        try:
            with h5py.File(self.h5_path, "a") as h5:
                x, y = read_xy(h5[key])
                if xmin is not None or xmax is not None:
                    m = np.ones_like(x, dtype=bool)
                    if xmin is not None:
                        m &= x >= xmin
                    if xmax is not None:
                        m &= x <= xmax
                    x, y = x[m], y[m]
                win = max(1, int(win))
                if win > 1:
                    k = np.ones(win) / float(win)
                    y = np.convolve(y, k, mode='same')
                save_xy(h5, key, x, y)
                h5.flush()
            self.log.appendPlainText(f"Smoothed {key} (win={win}) and clipped to [{xmin},{xmax}].")
            self.refresh_tree()
        except Exception:
            self._log_exception("Smooth/Clip failed")

    # ----- Plot / Export selected -----
    def on_path_selected(self, path: str):
        if not self.h5_path or not path:
            return
        self.attr_model = AttrTableModel(self.h5_path, path)
        self.attr_view.setModel(self.attr_model)
        self.plot_selected()

    def plot_selected(self):
        if not self.h5_path:
            return
        item = self.tree.currentItem()
        if not item:
            return
        path = item.data(0, Qt.UserRole)
        if not path:
            return
        try:
            with h5py.File(self.h5_path, "r") as h5:
                if path not in h5 or isinstance(h5[path], h5py.Group):
                    self.canvas.canvas.message(f"{path} is a group")
                    return
                obj = h5[path]
                arr = np.array(obj)
                if arr.ndim == 1:
                    x = np.arange(arr.size)
                    y = arr
                elif arr.ndim == 2 and arr.shape[1] >= 2:
                    x = arr[:, 0]
                    y = arr[:, 1]
                else:
                    self.canvas.canvas.message("Unsupported dataset shape for plotting")
                    return
                self.canvas.canvas.plot_xy(x, y, labels=dict(obj.attrs))
        except Exception:
            self._log_exception("Plot failed")

    def export_selected(self):
        item = self.tree.currentItem()
        if not item:
            return
        path = item.data(0, Qt.UserRole)
        if not path:
            return
        self.tree.export_csv(path)

    def refresh_tree(self):
        if self.h5_path:
            self.tree.load(self.h5_path)

    # ----- Simulation controls -----
    def start_sim(self):
        if not self.h5_path:
            QMessageBox.warning(self, "No project", "Open or create a project first.")
            return
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self, "Busy", "Simulation already running.")
            return
        self.worker = SimulationWorker(self.h5_path)
        self.worker.progress.connect(self.progress.setValue)
        self.worker.error.connect(self._on_worker_error)
        self.worker.message.connect(self._on_worker_msg)
        self.worker.finished_ok.connect(self._on_worker_finished)
        self.progress.setValue(0)
        self.status.showMessage("Simulation started…")
        self.worker.start()

    def pause_sim(self):
        if self.worker and self.worker.isRunning():
            self.worker.pause()

    def resume_sim(self):
        if self.worker and self.worker.isRunning():
            self.worker.resume()

    def stop_sim(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()

    def _on_worker_error(self, err: str):
        self._log_exception("Worker error", details=err)
        self.status.showMessage("Simulation error")
        self.progress.setValue(0)
        self.refresh_tree()

    def _on_worker_msg(self, msg: str):
        self.log.appendPlainText(msg)

    def _on_worker_finished(self, run_name: str):
        self.status.showMessage(f"Simulation finished: {run_name}")
        self.progress.setValue(100)
        self.refresh_tree()
        # auto-plot E(t)
        try:
            with h5py.File(self.h5_path, "r") as h5:
                gpath = f"/runs/{run_name}"
                if gpath in h5:
                    t = np.array(h5[gpath+"/t"]) if gpath+"/t" in h5 else None
                    if gpath+"/E" in h5:
                        y = np.array(h5[gpath+"/E"])
                        x = t if t is not None else np.arange(y.size)
                        self.canvas.canvas.plot_xy(x, y,
                                            {'title': f"{gpath}/E"})
        except Exception:
            pass

    # ----- Logging & errors -----
    def _log_exception(self, prefix, details):
        if details is None:
            details = traceback.format_exc()
        msg = f"{prefix}:\n{details}\n{'-'*60}"
        self.log.appendPlainText(msg)
        QMessageBox.critical(self, prefix, details.splitlines()[-1] if details else prefix)
