""" Windows of the MetSim GUI in which the fits are set up. """

from __future__ import print_function, division, absolute_import

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QAbstractItemView, QCheckBox, QDialog, QGridLayout, QHeaderView, QLabel, \
    QPushButton, QTableWidget, QTableWidgetItem

from wmpl.Utils.Misc import precisionText



class FitStationsWindow(QDialog):
    def __init__(self, parent, light_curves, lengths, stations_off, updateFunc):
        """ Window with checkboxes which choose the stations used in the fits, separately for the light curve
            and the length.

        Arguments:
            parent: [QWidget] Main window.
            light_curves: [list] A list of VisiblePoints objects with magnitudes.
            lengths: [list] A list of VisiblePoints objects with lengths.
            stations_off: [set] Stations which are not used, as tuples of 'lum' or 'len' and the key of the
                VisiblePoints object. It is changed when a checkbox is clicked.
            updateFunc: [function] Function called without arguments after every change.
        """

        QDialog.__init__(self, parent)

        self.stations_off = stations_off
        self.updateFunc = updateFunc

        self.setWindowTitle("Stations used in the fits")

        # Count the points of every station which has them
        n_points = {}
        for points in light_curves:
            n_points[('lum',) + points.key()] = len(points.abs_mag_data)

        for points in lengths:
            if points.len_data is not None:
                n_points[('len',) + points.key()] = len(points.len_data)


        layout = QGridLayout(self)
        for column, title in enumerate(["Station", "File", "Light curve", "Length"]):
            layout.addWidget(QLabel("<b>{:s}</b>".format(title)), 0, column)

        # Add one row per station and file, in the order of the plots
        self.checkboxes = {}
        station_keys = []
        for _, source, station_id, number in n_points:

            if (source, station_id, number) in station_keys:
                continue

            station_keys.append((source, station_id, number))
            row = len(station_keys)

            layout.addWidget(QLabel(station_id), row, 0)
            layout.addWidget(QLabel(source), row, 1)

            for column, kind in enumerate(['lum', 'len']):

                key = (kind, source, station_id, number)
                if key not in n_points:
                    continue

                checkbox = QCheckBox("{:d} points".format(n_points[key]))
                checkbox.setChecked(key not in stations_off)
                checkbox.clicked.connect(lambda checked, key=key: self.changeStation(key, checked))

                layout.addWidget(checkbox, row, 2 + column)
                self.checkboxes[key] = checkbox


        close_button = QPushButton("Close")
        close_button.clicked.connect(self.close)
        layout.addWidget(close_button, len(station_keys) + 1, 3, Qt.AlignRight)



    def changeStation(self, key, used):
        """ Use a station in the fits or leave it out.

        Arguments:
            key: [tuple] 'lum' or 'len' and the key of the VisiblePoints object.
            used: [bool] Use the station.
        """

        if used:
            self.stations_off.discard(key)
        else:
            self.stations_off.add(key)

        self.updateFunc()



class HistoryWindow(QDialog):
    def __init__(self, parent, history, restoreFunc):
        """ Window with a table of the simulated solutions, from which one can be restored.

        Arguments:
            parent: [QWidget] Main window.
            history: [list] A list of SimulatedSolution objects, to which the new ones are added.
            restoreFunc: [function] Function called with the SimulatedSolution object to restore.
        """

        QDialog.__init__(self, parent)

        self.history = history
        self.restoreFunc = restoreFunc

        self.setWindowTitle("Simulated solutions")
        self.resize(1100, 350)

        columns = ["Time", "Mass (kg)", "Speed\n(km/s)", "Density\n(kg/m^3)", "Ablation\n(kg/MJ)", \
            "Erosion\nstart (km)", "Fragment\nentries", "RMS mag\n(points)", "RMS length\n(m, points)", \
            "Changed"]

        # Select whole rows, which cannot be edited
        self.table = QTableWidget(0, len(columns))
        self.table.setHorizontalHeaderLabels(columns)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.doubleClicked.connect(self.restore)

        self.restore_button = QPushButton("Restore")
        self.restore_button.setToolTip("Restore the selected solution and simulate it")
        self.restore_button.clicked.connect(self.restore)

        close_button = QPushButton("Close")
        close_button.clicked.connect(self.close)

        layout = QGridLayout(self)
        layout.addWidget(self.table, 0, 0, 1, 3)
        layout.addWidget(QLabel("The shown solution is bold."), 1, 0)
        layout.addWidget(self.restore_button, 1, 1, Qt.AlignRight)
        layout.addWidget(close_button, 1, 2)
        layout.setColumnStretch(0, 1)



    def updateTable(self, solution_shown):
        """ Fill the table with the solutions of the history.

        Arguments:
            solution_shown: [SimulatedSolution object] Solution shown in the plots, None if there is none.
        """

        self.table.setRowCount(len(self.history))

        for row, solution in enumerate(self.history):

            const = solution.state['const']

            # Give the number of points, and how many of them the simulation reaches if not all
            rms_texts = []
            for value_format, (rms, n_compared, n_points) in [("{:.2f} ({:s})", solution.rms_mag), \
                ("{:.1f} ({:s})", solution.rms_len)]:

                n_text = str(n_points)
                if n_compared < n_points:
                    n_text = "{:d} of {:d}".format(n_compared, n_points)

                rms_texts.append(value_format.format(rms, n_text) if n_points else "no points")

            texts = [solution.time.strftime("%H:%M:%S"), "{:.2e}".format(const.m_init), \
                "{:.3f}".format(const.v_init/1000), "{:.0f}".format(const.rho), \
                precisionText(1e6*const.sigma, "{:.4f}"), \
                "{:.3f}".format(const.erosion_height_start/1000) if const.erosion_on else "off", \
                str(len(const.fragmentation_entries)) if const.fragmentation_on else "off"] + rms_texts \
                + [solution.changed]

            for column, text in enumerate(texts):

                item = QTableWidgetItem(text)

                font = item.font()
                font.setBold(solution is solution_shown)
                item.setFont(font)

                self.table.setItem(row, column, item)


            if solution is solution_shown:
                self.table.selectRow(row)
                self.table.scrollToItem(self.table.item(row, 0))


        self.restore_button.setEnabled(len(self.history) > 0)



    def restore(self, event):
        """ Restore the selected solution. """

        if self.table.currentRow() >= 0:
            self.restoreFunc(self.history[self.table.currentRow()])
