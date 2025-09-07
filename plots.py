from PyQt5.QtWidgets import QWidget, QVBoxLayout
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT

class PlotWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.canvas = MplCanvas(self)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)  # <-- pass the CANVAS, not figure
        layout = QVBoxLayout(self)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

class MplCanvas(FigureCanvas):
    def __init__(self, parent):
        self.figure = Figure(constrained_layout=True)
        self.ax = self.figure.add_subplot(111)
        super().__init__(self.figure)

    def plot_xy(self, x, y, labels=None):
        self.ax.clear()
        self.ax.plot(x, y)
        title = 'Title'
        x_label = 'x'
        y_label = 'y'
        if labels:
            if 'Title' in labels.keys():
                title = labels['Title']
            if 'X label' in labels.keys():
                x_label = labels['X label']
            if 'Y label' in labels.keys():
                y_label = labels['Y label']
        self.ax.set_title(title)
        self.ax.set_xlabel(x_label)
        self.ax.set_ylabel(y_label)
        self.figure.canvas.draw_idle()

    def message(self, text: str):
        self.ax.clear()
        self.ax.text(0.5, 0.5, text, ha='center', va='center', transform=self.ax.transAxes)
        self.figure.canvas.draw_idle()