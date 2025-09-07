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
