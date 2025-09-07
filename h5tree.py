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