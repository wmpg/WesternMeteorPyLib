""" Windows of the MetSim GUI in which the fits are set up. """

from __future__ import print_function, division, absolute_import

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QCheckBox, QDialog, QGridLayout, QLabel, QPushButton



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
