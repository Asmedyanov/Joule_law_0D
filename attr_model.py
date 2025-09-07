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
                    attrs = dict(h5[self.obj_path].attrs)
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