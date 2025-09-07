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