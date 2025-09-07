# ──────────────────────────────────────────────────────────────────────────────
# Project layout
# ──────────────────────────────────────────────────────────────────────────────
# Create files with the exact paths below (same directory). Then run `python app.py`.
#
# app.py
# main_window.py
# plots.py
# h5tree.py
# attr_model.py
# dialogs.py
# sim_worker.py
# utils_h5.py
# requirements.txt
# __init__.py  (empty, optional)
# ──────────────────────────────────────────────────────────────────────────────

# ============================ file: app.py ============================
import sys
from PyQt5.QtWidgets import QApplication
from main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setOrganizationName("SimProject")
    app.setApplicationName("H5StarterModular")
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()


# ======================== file: main_window.py ========================
import os
import traceback
from datetime import datetime

import numpy as np
import h5py

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QMainWindow, QDockWidget, QAction, QFileDialog, QMenu,
    QTableView, QToolBar, QStatusBar, QProgressBar, QPlainTextEdit,
    QMessageBox
)

from plots import MplCanvas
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
        self.canvas = MplCanvas()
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
        self.act_import_C = QAction("Import C(T)…", self, triggered=lambda: self.import_xy("/inputs/C", "T,C"))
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
        self.canvas.message("Select a dataset to plot")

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
            data = np.loadtxt(fn, delimiter=",", ndmin=2)
            if data.shape[1] < 2:
                raise ValueError(f"CSV must have >=2 columns [{header_hint}]")
            x, y = data[:, 0], data[:, 1]
            with h5py.File(self.h5_path, "a") as h5:
                save_xy(h5, dest_path, x, y)
                h5.flush()
            self.log.appendPlainText(f"Imported {dest_path} from {human_path(fn)}")
            self.refresh_tree()
        except Exception:
            self._log_exception("Import failed")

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
                    self.canvas.message(f"{path} is a group")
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
                    self.canvas.message("Unsupported dataset shape for plotting")
                    return
                self.canvas.plot_xy(x, y, title=path)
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
                        self.canvas.plot_xy(x, y,
                                            {'title':f"{gpath}/E"})
        except Exception:
            pass

    # ----- Logging & errors -----
    def _log_exception(self, prefix: str, details: str | None = None):
        if details is None:
            details = traceback.format_exc()
        msg = f"{prefix}:\n{details}\n{'-'*60}"
        self.log.appendPlainText(msg)
        QMessageBox.critical(self, prefix, details.splitlines()[-1] if details else prefix)


# =========================== file: plots.py ===========================
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


class MplCanvas(FigureCanvas):
    def __init__(self):
        self.figure = Figure(constrained_layout=True)
        self.ax = self.figure.add_subplot(111)
        super().__init__(self.figure)

    def plot_xy(self, x, y, title=""):
        self.ax.clear()
        self.ax.plot(x, y)
        self.ax.set_title(title)
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.figure.canvas.draw_idle()

    def message(self, text: str):
        self.ax.clear()
        self.ax.text(0.5, 0.5, text, ha='center', va='center', transform=self.ax.transAxes)
        self.figure.canvas.draw_idle()


# ========================== file: h5tree.py ===========================
import os
import numpy as np
import h5py
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QTreeWidget, QTreeWidgetItem, QMenu, QFileDialog, QMessageBox
from utils_h5 import human_path


class H5Tree(QTreeWidget):
    pathSelected = pyqtSignal(str)  # HDF5 path

    def __init__(self):
        super().__init__()
        self.setHeaderLabels(["Project Tree"])
        self.h5_path = None
        self.itemSelectionChanged.connect(self._emit_path)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._context_menu)

    def _emit_path(self):
        item = self.currentItem()
        if item is None:
            return
        path = item.data(0, Qt.UserRole)
        if path:
            self.pathSelected.emit(path)

    def load(self, h5_path: str):
        self.clear()
        self.h5_path = h5_path
        if not h5_path:
            return
        try:
            with h5py.File(h5_path, "r") as h5:
                root_item = QTreeWidgetItem([os.path.basename(h5_path)])
                root_item.setData(0, Qt.UserRole, "/")
                self.addTopLevelItem(root_item)
                self._add_children(h5, "/", root_item)
                root_item.setExpanded(True)
        except Exception as e:
            QMessageBox.critical(self, "Open Error", str(e))

    def _add_children(self, h5, path, parent_item):
        grp = h5[path]
        for name, obj in sorted(grp.items(), key=lambda kv: kv[0]):
            child_path = path.rstrip('/') + '/' + name
            if isinstance(obj, h5py.Group):
                it = QTreeWidgetItem([name + "/"])
                it.setData(0, Qt.UserRole, child_path)
                parent_item.addChild(it)
                self._add_children(h5, child_path, it)
            else:
                shape = obj.shape
                it = QTreeWidgetItem([f"{name} {list(shape)}"])
                it.setData(0, Qt.UserRole, child_path)
                parent_item.addChild(it)

    def _context_menu(self, pos):
        item = self.itemAt(pos)
        if not item or not self.h5_path:
            return
        path = item.data(0, Qt.UserRole)
        if not path:
            return
        m = QMenu(self)
        act_plot = m.addAction("Plot")
        act_export = m.addAction("Export to CSV…")
        act = m.exec_(self.viewport().mapToGlobal(pos))
        if act == act_plot:
            self.pathSelected.emit(path)
        elif act == act_export:
            self.export_csv(path)

    def export_csv(self, path: str):
        if not self.h5_path:
            return
        try:
            with h5py.File(self.h5_path, "r") as h5:
                if path not in h5:
                    return
                obj = h5[path]
                data = np.array(obj)
            fn, _ = QFileDialog.getSaveFileName(self, "Export CSV", os.path.basename(path).replace('/', '_') + ".csv", "CSV (*.csv)")
            if not fn:
                return
            np.savetxt(fn, data, delimiter=",", header=f"Exported from {human_path(self.h5_path)}:{path}")
            QMessageBox.information(self, "Export", f"Saved to {human_path(fn)}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", str(e))


# ======================== file: attr_model.py =========================
import ast
import h5py
from PyQt5.QtCore import Qt, QAbstractTableModel, QModelIndex, QVariant


class AttrTableModel(QAbstractTableModel):
    def __init__(self, h5_path: str, obj_path: str):
        super().__init__()
        self.h5_path = h5_path
        self.obj_path = obj_path
        self.keys = []
        self.values = []
        self.load()

    def load(self):
        self.beginResetModel()
        self.keys.clear()
        self.values.clear()
        if self.h5_path and self.obj_path:
            with h5py.File(self.h5_path, "r") as h5:
                if self.obj_path in h5:
                    attrs = h5[self.obj_path].attrs
                    for k in sorted(attrs.keys()):
                        self.keys.append(k)
                        self.values.append(repr(attrs[k]))
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return len(self.keys) + 1

    def columnCount(self, parent=QModelIndex()):
        return 2

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return QVariant()
        r, c = index.row(), index.column()
        if role in (Qt.DisplayRole, Qt.EditRole):
            if r < len(self.keys):
                return self.keys[r] if c == 0 else self.values[r]
            else:
                return ""
        return QVariant()

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return QVariant()
        if orientation == 1:  # Horizontal
            return ["Key", "Value"][section]
        return str(section)

    def flags(self, index):
        if not index.isValid():
            return Qt.NoItemFlags
        return Qt.ItemIsSelectable | Qt.ItemIsEnabled | Qt.ItemIsEditable

    def setData(self, index, value, role=Qt.EditRole):
        if role != Qt.EditRole:
            return False
        r, c = index.row(), index.column()
        text = str(value)
        if r == len(self.keys):
            if c == 0:
                self.keys.append(text)
                self.values.append("")
                self.dataChanged.emit(index, index)
                return True
            else:
                if not self.keys or self.keys[-1] == "":
                    return False
                self.values[-1] = text
        else:
            if c == 0:
                self.keys[r] = text
            else:
                self.values[r] = text
        try:
            with h5py.File(self.h5_path, "a") as h5:
                obj = h5[self.obj_path]
                k = self.keys[r] if r < len(self.keys) else self.keys[-1]
                try:
                    v = ast.literal_eval(self.values[r] if r < len(self.values) else text)
                except Exception:
                    v = (self.values[r] if r < len(self.values) else text)
                obj.attrs[k] = v
        except Exception:
            pass
        self.dataChanged.emit(index, index)
        return True


# ========================== file: dialogs.py ==========================
from PyQt5.QtWidgets import QDialog, QFormLayout, QLabel, QPushButton, QHBoxLayout, QWidget, QSpinBox, QDoubleSpinBox, QDialogButtonBox, QMenu


class SmoothClipDialog(QDialog):
    def __init__(self, parent, available_keys):
        super().__init__(parent)
        self.setWindowTitle("Smooth & Clip Data")
        self.resize(380, 180)
        self.keys = available_keys
        self.key = available_keys[0] if available_keys else None

        form = QFormLayout(self)

        self.key_label = QLabel(self.key or "(none)")
        pick_btn = QPushButton("Choose dataset…")
        pick_btn.clicked.connect(self.choose_key)
        hl = QHBoxLayout(); hl.addWidget(self.key_label); hl.addWidget(pick_btn)
        w = QWidget(); w.setLayout(hl)
        form.addRow("Dataset:", w)

        self.win = QSpinBox(); self.win.setRange(1, 999); self.win.setValue(5)
        form.addRow("Moving-average window:", self.win)

        self.xmin = QDoubleSpinBox(); self.xmin.setDecimals(6); self.xmin.setRange(-1e99, 1e99)
        self.xmax = QDoubleSpinBox(); self.xmax.setDecimals(6); self.xmax.setRange(-1e99, 1e99)
        form.addRow("Clip Xmin:", self.xmin)
        form.addRow("Clip Xmax:", self.xmax)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, parent=self)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        form.addRow(self.buttons)

    def choose_key(self):
        menu = QMenu(self)
        for k in self.keys:
            act = menu.addAction(k)
            act.triggered.connect(lambda _, key=k: self.set_key(key))
        menu.exec_(self.mapToGlobal(self.key_label.pos()))

    def set_key(self, key):
        self.key = key
        self.key_label.setText(key)

    def params(self):
        return self.key, self.win.value(), (
            None if self.xmin.value() == 0 and not self.xmin.cleanText() else self.xmin.value(),
            None if self.xmax.value() == 0 and not self.xmax.cleanText() else self.xmax.value()
        )


# ======================== file: sim_worker.py ========================
import threading
from datetime import datetime
import numpy as np
import h5py
from PyQt5.QtCore import QThread, pyqtSignal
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
    def compute_step(self, t, I, E_prev, T_prev, dt, T0):
        P = I * I
        E_new = E_prev + P * dt
        alpha = 1e-3
        T_new = T_prev + alpha * (E_new - E_prev)
        return E_new, T_new

    def run(self):
        try:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.run_name = f"run_{ts}"
            with h5py.File(self.h5_path, "a") as h5:
                g = ensure_group(h5, f"/runs/{self.run_name}")
                g.attrs["status"] = "running"
                g.attrs["started_at"] = ts

                if "/inputs/I" not in h5:
                    raise RuntimeError("Missing inputs: /inputs/I")
                t, I = read_xy(h5["/inputs/I"])  # t, I(t)
                if t.size < 2:
                    raise RuntimeError("I(t) must have at least 2 points")
                dt = np.diff(t)
                dt = np.append(dt, dt[-1])

                T0 = float(h5["/inputs/T0"][()]) if "/inputs/T0" in h5 else 300.0

                for name in ("t", "E", "T"):
                    if name in g:
                        del g[name]
                g.create_dataset("t", data=t, maxshape=(t.size,), compression="gzip", compression_opts=4)
                dE = g.create_dataset("E", shape=(t.size,), maxshape=(t.size,), dtype=float, compression="gzip", compression_opts=4)
                dT = g.create_dataset("T", shape=(t.size,), maxshape=(t.size,), dtype=float, compression="gzip", compression_opts=4)

                E_prev = 0.0
                T_prev = T0

                for i in range(t.size):
                    self._pause_event.wait()
                    if self._stop_flag:
                        g.attrs["status"] = "stopped"
                        h5.flush()
                        self.message.emit("Stopped by user")
                        return

                    E_prev, T_prev = self.compute_step(t[i], I[i], E_prev, T_prev, dt[i], T0)
                    dE[i] = E_prev
                    dT[i] = T_prev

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


# ========================= file: utils_h5.py =========================
import os
import numpy as np
import h5py
from PyQt5.QtCore import QSettings


def qsettings() -> QSettings:
    return QSettings("SimProject", "H5StarterModular")


def human_path(path: str) -> str:
    home = os.path.expanduser("~")
    return path.replace(home, "~")


def ensure_group(h5, path: str):
    parts = [p for p in path.split('/') if p]
    g = h5
    for p in parts:
        if p not in g:
            g = g.create_group(p)
        else:
            g = g[p]
    return g


def create_scalar_ds(h5, path: str, value: float):
    parent, name = os.path.split(path.rstrip('/'))
    g = ensure_group(h5, parent)
    if name in g:
        del g[name]
    g.create_dataset(name, data=np.array(value, dtype=float))


def save_xy(h5, path: str, x: np.ndarray, y: np.ndarray):
    arr = np.column_stack([x, y]).astype(float)
    parent, name = os.path.split(path.rstrip('/'))
    g = ensure_group(h5, parent)
    if name in g:
        del g[name]
    g.create_dataset(name, data=arr, compression="gzip", compression_opts=4)


def read_xy(obj) -> tuple:
    data = np.array(obj)
    if data.ndim == 1:
        x = np.arange(data.size, dtype=float)
        y = data.astype(float)
    elif data.ndim == 2 and data.shape[1] >= 2:
        x = data[:, 0].astype(float)
        y = data[:, 1].astype(float)
    else:
        raise ValueError("Unsupported dataset shape for plotting/exporting.")
    return x, y


# ======================== file: requirements.txt =====================
PyQt5>=5.15
numpy>=1.24
matplotlib>=3.7
h5py>=3.10


# ============================ file: __init__.py ======================
# empty placeholder
