""" Windows of the MetSim GUI in which the fits are set up and run. """

from __future__ import print_function, division, absolute_import

import copy
import multiprocessing
import os
import threading
import time
import traceback

import numpy as np
from PyQt5.QtCore import Qt, QThread, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QDesktopServices
from PyQt5.QtWidgets import QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QGridLayout, \
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox, \
    QStyledItemDelegate, QTableWidget, QTableWidgetItem, QTreeWidget, QTreeWidgetItem, QVBoxLayout

from wmpl.Utils.Misc import precisionText, rangeTexts


# Parameters of the fit window by their group, with their description, the unit in which the GUI shows them,
#   the size of this unit in the units of the constants, and their format. The last group is the one of the
#   parameters of a fragmentation entry
FIT_PARAMETERS = {
    'Main': {
        'm_init': ("Mass", "kg", 1.0, "{:.3e}"),
        'v_init': ("Speed", "km/s", 1000.0, "{:.3f}"),
        'zenith_angle': ("Zenith angle", "deg", np.radians(1.0), "{:.3f}"),
        'rho': ("Bulk density", "kg/m^3", 1.0, "{:.0f}"),
        'sigma': ("Ablation coefficient", "kg/MJ", 1e-6, "{:.4f}"),
        'gamma': ("Drag coefficient", "", 1.0, "{:.3f}"),
        'rho_grain': ("Grain density", "kg/m^3", 1.0, "{:.0f}")},
    'Erosion': {
        'erosion_height_start': ("Start height", "km", 1000.0, "{:.3f}"),
        'erosion_coeff': ("Erosion coefficient", "kg/MJ", 1e-6, "{:.4f}"),
        'erosion_mass_index': ("Mass index", "", 1.0, "{:.3f}"),
        'erosion_mass_min': ("Smallest grain mass", "kg", 1.0, "{:.2e}"),
        'erosion_mass_max': ("Largest grain mass", "kg", 1.0, "{:.2e}"),
        'erosion_height_change': ("Change height", "km", 1000.0, "{:.3f}"),
        'erosion_rho_change': ("Bulk density after the change", "kg/m^3", 1.0, "{:.0f}"),
        'erosion_sigma_change': ("Ablation coeff. after the change", "kg/MJ", 1e-6, "{:.4f}"),
        'erosion_coeff_change': ("Erosion coeff. after the change", "kg/MJ", 1e-6, "{:.4f}")},
    'Disruption': {
        'compressive_strength': ("Compressive strength", "kPa", 1000.0, "{:.2f}"),
        'disruption_erosion_coeff': ("Erosion coefficient", "kg/MJ", 1e-6, "{:.4f}"),
        'disruption_mass_index': ("Mass index", "", 1.0, "{:.3f}"),
        'disruption_mass_min_ratio': ("Smallest fragment mass", "%", 0.01, "{:.3f}"),
        'disruption_mass_max_ratio': ("Largest fragment mass", "%", 0.01, "{:.3f}"),
        'disruption_mass_grain_ratio': ("Mass in grains", "%", 0.01, "{:.3f}")},
    'Entry': {
        'height': ("Height", "km", 1000.0, "{:.3f}"),
        'mass_percent': ("Mass", "%", 1.0, "{:.3f}"),
        'sigma': ("Ablation coefficient", "kg/MJ", 1e-6, "{:.4f}"),
        'gamma': ("Drag coefficient", "", 1.0, "{:.3f}"),
        'erosion_coeff': ("Erosion coefficient", "kg/MJ", 1e-6, "{:.4f}"),
        'grain_mass_min': ("Smallest grain mass", "kg", 1.0, "{:.2e}"),
        'grain_mass_max': ("Largest grain mass", "kg", 1.0, "{:.2e}"),
        'mass_index': ("Mass index", "", 1.0, "{:.3f}")}
    }

# Parameters which are chosen when the fit window is opened, and by one of its buttons
MASS_AND_SPEED = ('m_init', 'v_init')

# Largest number of fragmentation entries whose parameters are all visible when the fit window is opened
EXPANDED_ENTRIES = 2

# Size of the fit window in characters and in lines
WINDOW_WIDTH = 135
WINDOW_HEIGHT = 75

# Columns of the parameters in the fit window
COLUMN_NAME, COLUMN_UNIT, COLUMN_VALUE, COLUMN_MIN, COLUMN_MAX, COLUMN_RESULT, COLUMN_MEDIAN, \
    COLUMN_RANGE = range(8)

# Columns which are only shown with the result of a run
RUN_COLUMNS = (COLUMN_MEDIAN, COLUMN_RANGE)

# Style of the tables, and colors of the cells which can be edited, of the wrong ones, of the limits which are
#   not used, and of the errors and the results at a limit
TABLE_STYLE = "QAbstractItemView {background-color: #ececec; color: black}"
EDITABLE_COLOR = '#ffffff'
WRONG_COLOR = '#ffc9c9'
UNUSED_COLOR = '#a0a0a0'
RED_COLOR = '#d00000'

# Color of the medians and the ranges which only repeat the prior
PRIOR_COLOR = '#707070'

# Colors of the button which starts and stops the fit
START_COLOR = '#b1eea6'
STOP_COLOR = '#ffb0a0'

# Time between the updates of the progress of a fit (s)
PROGRESS_INTERVAL = 0.2

# Time between the updates of the state of the runs (s)
RUN_INTERVAL = 2.0

# Time for which the buttons of the runs are off after a click, so that a double click is taken as one (s)
CLICK_DELAY = 1.0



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



class FixedCells(QStyledItemDelegate):
    def createEditor(self, parent, option, index):
        """ Do not edit the cells of a column. """

        return None



class FitParameter(object):
    def __init__(self, name, group, description, item, value, defaults, tied_name=None):
        """ Parameter which can be fitted, and its row in the fit window.

        Arguments:
            name: [str] Name of the parameter in the constants, e.g. m_init or height_EF0.
            group: [str] Name of its group, e.g. Main or EF0.
            description: [tuple] Description, unit, size of the unit and format, see FIT_PARAMETERS.
            item: [QTreeWidgetItem] The row.
            value: [float] Value from which the fit starts, in the units of the constants.
            defaults: [tuple of float] Lowest and highest value which are used if no others are typed. None if
                they have to be typed.

        Keyword arguments:
            tied_name: [str] Name of the parameter to which this one is equal unless it is chosen. None by
                default.
        """

        self.name = name
        self.group = group
        self.label, self.unit_name, self.unit, self.value_format = description
        self.item = item
        self.value = value
        self.defaults = defaults
        self.tied_name = tied_name

        # Texts of the typed limits, None if the default ones are used
        self.typed = [None, None]



    def fullLabel(self):
        """ Describe the parameter together with its group.

        Return:
            [str] E.g. "Mass" or "Height (EF0)".
        """

        return self.label if self.group == 'Main' else "{:s} ({:s})".format(self.label, self.group)



    def valueText(self, value):
        """ Write a value in the unit of the GUI.

        Arguments:
            value: [float] Value in the units of the constants, None if there is none.

        Return:
            [str] The text.
        """

        return "" if value is None else precisionText(value/self.unit, self.value_format)



    def isChosen(self):
        """ Check if the parameter is ticked.

        Return:
            [bool] True if it is fitted.
        """

        return self.item.checkState(COLUMN_NAME) == Qt.Checked



    def limits(self):
        """ Read the lowest and the highest value, and check them.

        Return:
            [tuple of float] The limits in the units of the constants. An error with a description is raised
                if they cannot be used.
        """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.FitPriors import isInRange
        from wmpl.Dynesty.Likelihood import isPhysicalValue

        limits = []
        for text, default, side in zip(self.typed, self.defaults, ("lowest", "highest")):

            if text is None:
                if default is None:
                    raise ValueError("Type the {:s} value of: {:s}.".format(side, self.fullLabel()))
                limits.append(default)
                continue

            try:
                limits.append(float(text)*self.unit)
            except ValueError:
                raise ValueError("The {:s} value of {:s} is not a number: {:s}".format(side, \
                    self.fullLabel(), text))

            if not isPhysicalValue(self.name, limits[-1]):
                raise ValueError("The {:s} value of {:s} is not possible: {:s}".format(side, \
                    self.fullLabel(), text))

        texts = ["{:.7g}".format(value/self.unit) for value in limits + [self.value]]
        if limits[0] >= limits[1]:
            raise ValueError("The lowest value of {:s}, {:s}, is not below the highest one, {:s}.".format( \
                self.fullLabel(), *texts[:2]))

        if not isInRange(self.value, *limits):
            raise ValueError("The range of {:s} from {:s} to {:s} does not include the value now, " \
                "{:s}.".format(self.fullLabel(), *texts))

        return tuple(limits)



    def update(self):
        """ Update the limits in the row. """

        problem = ""
        try:
            self.limits()
        except ValueError as e:
            problem = str(e)

        for i, column in enumerate((COLUMN_MIN, COLUMN_MAX)):

            typed = self.typed[i] is not None
            self.item.setText(column, self.typed[i] if typed else self.valueText(self.defaults[i]))

            font = self.item.font(column)
            font.setBold(typed)
            self.item.setFont(column, font)

            wrong = bool(problem) and (typed or self.isChosen())
            self.item.setBackground(column, QBrush(QColor(WRONG_COLOR if wrong else EDITABLE_COLOR)))
            self.item.setForeground(column, QBrush(QColor('black' if self.isChosen() else UNUSED_COLOR)))
            self.item.setToolTip(column, problem or "Click twice to change it. Delete the text to get the " \
                "default value back.")



    def showResult(self, value, limit=None, posterior=None, allowed_text="", repeats_prior=False):
        """ Show the value of the fit in the row, and its range if there is one.

        Arguments:
            value: [float] Value in the units of the constants, None if there is none.

        Keyword arguments:
            limit: [str] 'min' or 'max' if the value, or the range if there is one, is at a limit of the
                allowed values. None by default.
            posterior: [tuple of float] Median, and lower and upper limit of the 95% range. None by default.
            allowed_text: [str] Description of the values which were allowed by the run. Empty string by
                default.
            repeats_prior: [bool] The range is about as wide as the one of the prior. False by default.
        """

        texts, marked_column = [self.valueText(value), "", ""], COLUMN_RESULT
        limit_text = "At the {:s} value of its range, so the best value can be outside of it"
        colors = ['black', 'black', 'black']

        # Show as many digits as the width of the range needs
        if posterior is not None:
            best, median, lower, upper = rangeTexts([number/self.unit for number in (value, ) \
                + tuple(posterior)], self.value_format)
            texts, marked_column = [best, median, "{:s} to {:s}".format(lower, upper)], COLUMN_RANGE
            limit_text = "The range reaches the {:s} value which was allowed, so the observations do not " \
                "limit it there"

            # Do not let a range which was already known look like a measurement
            if repeats_prior:
                texts[2] += " (prior)"
                colors[1:] = [PRIOR_COLOR, PRIOR_COLOR]

        for column, text, color in zip((COLUMN_RESULT, COLUMN_MEDIAN, COLUMN_RANGE), texts, colors):

            # Mark the value or the range which is at a limit
            marked = (limit is not None) and (column == marked_column)

            tool_tips = [allowed_text] if column == COLUMN_RANGE else []
            if marked:
                tool_tips.insert(0, limit_text.format("lowest" if limit == 'min' else "highest"))
            if repeats_prior and (column == COLUMN_RANGE):
                tool_tips.insert(0, "The range is about as wide as 95% of what was allowed, so the fitted " \
                    "data say nothing new about this parameter")

            self.item.setText(column, text)
            self.item.setForeground(column, QBrush(QColor(RED_COLOR if marked else color)))
            self.item.setToolTip(column, "\n".join([tool_tip for tool_tip in tool_tips if tool_tip]))

            font = self.item.font(column)
            font.setBold(marked)
            self.item.setFont(column, font)



class FitThread(QThread):

    # Signal with the QuickFitResult object of the best values so far
    progress = pyqtSignal(object)

    def __init__(self, parent, problem, sim_results, pool, max_sims):
        """ Thread in which a fit runs, so that the windows can be used at the same time.

        Arguments:
            parent: [QWidget] Fit window.
            problem: [FitProblem object] The problem.
            sim_results: [SimulationResults object] Simulation of the start values in the GUI.
            pool: [ProcessPoolExecutor object] Processes of the simulations.
            max_sims: [int] Largest number of simulations.
        """

        QThread.__init__(self, parent)

        self.problem = problem
        self.sim_results = sim_results
        self.pool = pool
        self.max_sims = max_sims

        # The fit ends with the best values so far when this event is set
        self.stop_event = threading.Event()

        # Do not simulate the result, as the window is being closed
        self.closing = False

        # Result of the fit (QuickFitResult), its simulation if it is better, and the error if there was one
        self.result = None
        self.sim_fit = None
        self.error = ""

        self.time_reported = 0.0



    def reportProgress(self, result):
        """ Send the best values so far to the window, but not after every simulation.

        Arguments:
            result: [QuickFitResult object] Result so far.
        """

        if time.time() - self.time_reported > PROGRESS_INTERVAL:
            self.time_reported = time.time()
            self.progress.emit(result)



    def run(self):
        """ Run the fit. """

        # Import them here, as they import the GUI
        from wmpl.Dynesty.FitProblem import checkSameSimulation
        from wmpl.Dynesty.QuickFit import quickFit

        # An exception would end the whole program
        try:

            different = checkSameSimulation(self.problem, self.sim_results)
            if different:
                self.error = "The fit was not started, as it does not simulate the same meteor as the GUI. " \
                    "These are different: {:s}".format(", ".join(different))
                return None

            self.result = quickFit(self.problem, pool=self.pool, callback=self.reportProgress, \
                stop_event=self.stop_event, max_sims=self.max_sims)

            if self.result.improved and (not self.closing):
                self.sim_fit = self.result.problem.simulate(self.result.values)

        except Exception as e:
            traceback.print_exc()
            self.error = "The fit has failed: {:s}: {:s}".format(type(e).__name__, str(e))



class FitWindow(QDialog):
    def __init__(self, gui):
        """ Window in which chosen parameters are fitted to the light curve and the lag. The result is shown
            next to the simulation, and is taken into the GUI when it is accepted.

        Arguments:
            gui: [MetSimGUI object] Main window.
        """

        QDialog.__init__(self, gui)

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.QuickFit import MAX_SIMS

        self.gui = gui
        self.max_sims = MAX_SIMS

        # Running fit, and the processes for its simulations, which are kept for the next fit
        self.fit_thread = None
        self.pool = None
        self.pool_size = 0

        # Solution of the GUI when the fit was started, and the constants and the problem of the start of the
        #   fit or the run
        self.start_solution = None
        self.start_const = None
        self.start_problem = None

        # Result of the last fit or run, the constants in the table when it was started or accepted, and the
        #   points in the GUI when it was accepted
        self.fit_result = None
        self.fit_const = None
        self.accepted_obs = None

        # Constants and simulation of a result which was not accepted yet, and the names of all parameters
        #   which were fitted since the start
        self.candidate_const = None
        self.candidate_sim = None
        self.fitted_names = []

        # Constants which are shown in the table, its rows and the rows of the groups, by their names
        self.const = None
        self.parameters = {}
        self.groups = {}

        # Stations in the table, and the typed frame rates by the key of their points
        self.station_keys = []
        self.typed_frame_rates = {}

        # Folders of the runs of this event by their numbers, and the processes of the ones started here
        self.runs = {}
        self.run_processes = {}

        # State of the chosen run, None if there are no runs
        self.run_status = None

        # Timer which runs after a click on a button of the runs
        self.click_timer = QTimer(self)
        self.click_timer.setSingleShot(True)
        self.click_timer.setInterval(int(1000*CLICK_DELAY))
        self.click_timer.timeout.connect(self.updateRunButtons)

        # The cells are being written by the program
        self.writing = False

        self.setWindowTitle("Fit")

        # Take the size from the font, which depends on the resolution of the screen, and fit it to the screen
        self.char_width, self.line_height = self.fontMetrics().averageCharWidth(), \
            self.fontMetrics().lineSpacing()
        self.resize(WINDOW_WIDTH*self.char_width, min(WINDOW_HEIGHT*self.line_height, \
            int(0.85*QApplication.primaryScreen().availableGeometry().height())))

        self.layout_window = QVBoxLayout(self)
        self.addParameterTable()
        self.addDataBoxes()
        self.addResultBox()
        self.addRunBox()
        self.addButtons()

        # Start with the usual first fit
        self.updateParameters(self.gui.const)
        self.chooseOnly(MASS_AND_SPEED)
        for checkbox, points_list in zip((self.lum_checkbox, self.lag_checkbox), self.gui.fitPoints()):
            checkbox.setChecked(len(points_list) > 0)

        self.updateStations()
        self.showProgress(None)
        self.updateButtons()

        # Follow the runs while the window is open
        self.run_timer = QTimer(self)
        self.run_timer.setInterval(int(1000*RUN_INTERVAL))
        self.run_timer.timeout.connect(self.updateRuns)

        if self.gui.usg_data is not None:
            self.showMessage("USG light curves cannot be fitted here, as their heights are not measured. " \
                "Use the nested sampling, which compares them in time.")



    ### Widgets ###

    def addParameterTable(self):
        """ Add the table of the parameters and the buttons which choose some of them. """

        hint = QLabel("Fit the mass and the speed first, and the heights of the fragments after that. The " \
            "fewer parameters are fitted at the same time, the faster and the more reliable is the fit.")
        hint.setWordWrap(True)
        self.layout_window.addWidget(hint)

        self.mass_speed_button = QPushButton("Mass + speed")
        self.mass_speed_button.setToolTip("Fit only the mass and the speed")
        self.mass_speed_button.clicked.connect(lambda checked: self.chooseOnly(MASS_AND_SPEED))

        self.fragment_button = QPushButton("This fragment only")
        self.fragment_button.setToolTip("Fit only the fragmentation entry which is selected in the table")
        self.fragment_button.clicked.connect(self.chooseFragment)

        self.count_label = QLabel()

        row = QHBoxLayout()
        row.addWidget(self.mass_speed_button)
        row.addWidget(self.fragment_button)
        row.addStretch()
        row.addWidget(self.count_label)
        self.layout_window.addLayout(row)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Parameter", "Unit", "Now", "Lowest", "Highest", "Result", "Median", \
            "95% range"])
        for column in RUN_COLUMNS:
            self.tree.setColumnHidden(column, True)
        self.tree.setStyleSheet(TABLE_STYLE)
        self.tree.setMinimumHeight(12*self.line_height)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(COLUMN_NAME, QHeaderView.Stretch)
        for column in (COLUMN_VALUE, COLUMN_MIN, COLUMN_MAX, COLUMN_RESULT) + RUN_COLUMNS:
            self.tree.headerItem().setTextAlignment(column, Qt.AlignRight)

        # Only the limits can be edited
        self.tree.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.SelectedClicked \
            | QAbstractItemView.AnyKeyPressed | QAbstractItemView.EditKeyPressed)
        self.fixed_cells = FixedCells(self.tree)
        for column in (COLUMN_NAME, COLUMN_UNIT, COLUMN_VALUE, COLUMN_RESULT) + RUN_COLUMNS:
            self.tree.setItemDelegateForColumn(column, self.fixed_cells)

        self.tree.itemChanged.connect(self.itemChanged)
        self.tree.currentItemChanged.connect(lambda item, previous: self.updateButtons())
        self.layout_window.addWidget(self.tree, 1)



    def addDataBoxes(self):
        """ Add the choice of the fitted points and the table of the stations. """

        self.lum_checkbox = QCheckBox("Light curve")
        self.lag_checkbox = QCheckBox("Lag")

        self.height_boxes = []
        for name, tool_tip in (("Lowest height", "Fit only the points above this height"), \
            ("Highest height", "Fit only the points below this height")):

            height_box = QLineEdit()
            height_box.setPlaceholderText("all")
            height_box.setToolTip("{:s}. All points are fitted if the box is empty.".format(tool_tip))
            self.height_boxes.append((name, height_box))

        data_layout = QGridLayout()
        data_layout.addWidget(self.lum_checkbox, 0, 0, 1, 3)
        data_layout.addWidget(self.lag_checkbox, 1, 0, 1, 3)
        for i, (name, height_box) in enumerate(self.height_boxes):
            data_layout.addWidget(QLabel(name), 2 + i, 0)
            data_layout.addWidget(height_box, 2 + i, 1)
            data_layout.addWidget(QLabel("km"), 2 + i, 2)
        data_layout.setRowStretch(4, 1)

        data_group = QGroupBox("Fitted data")
        data_group.setLayout(data_layout)

        self.station_table = QTableWidget(0, 5)
        self.station_table.setHorizontalHeaderLabels(["Station", "File", "Light curve", "Lag", "Frames/s"])
        self.station_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.station_table.horizontalHeader().setStretchLastSection(True)
        self.station_table.setStyleSheet(TABLE_STYLE)
        self.station_table.verticalHeader().hide()
        self.station_table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.station_table.setMaximumHeight(10*self.line_height)
        self.station_table.itemChanged.connect(self.frameRateChanged)

        self.stations_button = QPushButton("Choose the stations")
        self.stations_button.clicked.connect(self.gui.openFitStationsWindow)

        stations_layout = QVBoxLayout()
        stations_layout.addWidget(self.station_table)
        stations_layout.addWidget(self.stations_button, 0, Qt.AlignLeft)

        stations_group = QGroupBox("Stations")
        stations_group.setLayout(stations_layout)

        row = QHBoxLayout()
        row.addWidget(data_group)
        row.addWidget(stations_group, 1)
        self.layout_window.addLayout(row)



    def addResultBox(self):
        """ Add the comparison of the best values with the start values, and the messages. """

        progress_layout = QGridLayout()
        progress_layout.addWidget(QLabel("Before"), 0, 1)
        progress_layout.addWidget(QLabel("Best values"), 0, 2)

        self.progress_labels = {}
        for i, (name, text) in enumerate((('rms_mag', "RMS of the magnitudes"), \
            ('rms_lag', "RMS of the lag"), ('log_likelihood', "Log-likelihood"))):

            self.progress_labels[name] = (QLabel(), QLabel())
            progress_layout.addWidget(QLabel(text), 1 + i, 0)
            progress_layout.addWidget(self.progress_labels[name][0], 1 + i, 1)
            progress_layout.addWidget(self.progress_labels[name][1], 1 + i, 2)

        self.n_sims_label = QLabel()
        progress_layout.addWidget(self.n_sims_label, 0, 0)

        for column, stretch in enumerate((2, 1, 1)):
            progress_layout.setColumnStretch(column, stretch)

        self.message_label = QLabel()
        self.message_label.setWordWrap(True)
        self.message_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.message_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.message_label.setMinimumHeight(5*self.line_height)
        progress_layout.addWidget(self.message_label, 4, 0, 1, 3)

        progress_group = QGroupBox("Result")
        progress_group.setLayout(progress_layout)
        self.layout_window.addWidget(progress_group)



    def addRunBox(self):
        """ Add the runs of the nested sampling, which find the uncertainties. """

        self.run_button = QPushButton("Start a run")
        self.run_button.setToolTip("Find the uncertainties of the chosen parameters with the nested " \
            "sampling (Nautilus).\nIt starts from the values in the GUI, and all values in the ranges of " \
            "the table are allowed equally.\nOnly the speed and the zenith angle have normal priors, of " \
            "which the table shows +/-3 sigma,\nunless a range is typed.\nA run takes minutes to many " \
            "hours, and goes on if this window or the GUI is closed.")
        self.run_button.clicked.connect(self.startRun)

        self.live_points_box = QSpinBox()
        self.live_points_box.setRange(50, 20000)
        self.live_points_box.setSingleStep(100)
        self.live_points_box.setValue(2000)
        self.live_points_box.setToolTip("More live points find the best solutions more reliably, fewer are " \
            "faster. Use 2000 for final results.")

        self.runs_box = QComboBox()
        self.runs_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.runs_box.setMinimumContentsLength(20)
        self.runs_box.setToolTip("Runs of this event")
        self.runs_box.currentIndexChanged.connect(lambda index: self.updateRuns())

        self.stop_run_button = QPushButton("Stop")
        self.stop_run_button.clicked.connect(self.stopOrResumeRun)

        self.show_run_button = QPushButton("Show the result")
        self.show_run_button.setToolTip("Show the best values, the medians and the 95% ranges in the " \
            "table, and the best solution in the plots of the GUI")
        self.show_run_button.clicked.connect(self.showRun)

        self.run_folder_button = QPushButton("Open the folder")
        self.run_folder_button.setToolTip("Open the folder with the plots, the tables and the command of " \
            "the run")
        self.run_folder_button.clicked.connect(lambda checked: QDesktopServices.openUrl( \
            QUrl.fromLocalFile(self.selectedRun())))

        row = QHBoxLayout()
        row.addWidget(self.run_button)
        row.addWidget(QLabel("Live points"))
        row.addWidget(self.live_points_box)
        row.addWidget(self.runs_box, 1)
        for button in (self.stop_run_button, self.show_run_button, self.run_folder_button):
            row.addWidget(button)

        self.run_label = QLabel()
        self.run_label.setWordWrap(True)
        self.run_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.run_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.run_label.setMinimumHeight(4*self.line_height)

        run_layout = QVBoxLayout()
        run_layout.addLayout(row)
        run_layout.addWidget(self.run_label)

        run_group = QGroupBox("Uncertainties (Nautilus)")
        run_group.setLayout(run_layout)
        self.layout_window.addWidget(run_group)



    def addButtons(self):
        """ Add the number of processes and the buttons which control the fit. """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.QuickFit import MAX_CORES

        self.cores_box = QSpinBox()
        self.cores_box.setRange(1, max(multiprocessing.cpu_count(), 1))
        self.cores_box.setValue(min(multiprocessing.cpu_count(), MAX_CORES))
        self.cores_box.setToolTip("Number of simulations which run at the same time, in a fit and in a run " \
            "which is started or resumed. Choose fewer if there is not enough memory.")

        self.fit_button = QPushButton()
        self.fit_button.clicked.connect(self.fitOrStop)

        self.again_button = QPushButton("Fit again")
        self.again_button.setToolTip("Fit the same parameters again starting from the result, with new " \
            "ranges around it")
        self.again_button.clicked.connect(lambda checked: self.startFit(from_result=True))

        self.accept_button = QPushButton("Accept")
        self.accept_button.setToolTip("Take the result into the GUI and simulate it")
        self.accept_button.clicked.connect(self.acceptFit)

        self.revert_button = QPushButton("Revert")
        self.revert_button.setToolTip("Go back to the solution from before the fit")
        self.revert_button.clicked.connect(self.revertFit)

        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.close)

        row = QHBoxLayout()
        row.addWidget(QLabel("Processes"))
        row.addWidget(self.cores_box)
        row.addStretch()
        for button in (self.fit_button, self.again_button, self.accept_button, self.revert_button, \
            self.close_button):
            row.addWidget(button)
        self.layout_window.addLayout(row)

        # Do not start a fit when Enter is pressed in a box
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)



    ### Parameters ###

    def updateParameters(self, const):
        """ Show the values and the ranges of all parameters which can be fitted. The chosen parameters and
            the typed limits are kept.

        Arguments:
            const: [Constants object] Constants from which the next fit starts, relative to the ground.
        """

        # Import them here, as they import the GUI
        from wmpl.Dynesty.FitPriors import fragmentationEntryNames, tiedParameters
        from wmpl.Dynesty.Likelihood import splitFragmentationName
        from wmpl.Dynesty.QuickFit import parameterLimits
        from wmpl.MetSim.GUI import copyConstants, sortedFragmentationEntries

        const = copyConstants(const)
        const.fragmentation_entries = sortedFragmentationEntries(const.fragmentation_entries)
        entry_names = fragmentationEntryNames(const.fragmentation_entries) if const.fragmentation_on else []

        # Forget the choices of the entries if there are others now, as they are only known by their number.
        #   Entries of different types can have passed each other
        same_entries = sorted(entry_names) == sorted([name for name in self.groups \
            if name not in FIT_PARAMETERS])
        choices = {name: (parameter.isChosen(), parameter.typed) for name, parameter in \
            self.parameters.items() if same_entries or (parameter.group in FIT_PARAMETERS)}

        # Remember what is shown
        expanded = {name: item.isExpanded() for name, item in self.groups.items()}
        entry_selected = self.selectedEntry()
        position = self.tree.verticalScrollBar().value()

        self.const = const
        self.parameters = {}
        self.groups = {}

        self.writing = True
        self.tree.clear()

        # Take the parameters in the order of the groups, followed by the entries
        limits = parameterLimits(const)
        tied_parameters = tiedParameters(const)
        names = [name for group in FIT_PARAMETERS.values() for name in group if name in limits]
        for full_name in dict.fromkeys(names + list(limits)):

            value, value_min, value_max = limits[full_name]

            # Find the group of the parameter
            name, entry_suffix = splitFragmentationName(full_name)
            group = kind = entry_suffix[1:]
            if entry_suffix:
                kind = 'Entry'
            else:
                group = kind = [key for key in FIT_PARAMETERS if name in FIT_PARAMETERS[key]][0]

            if group not in self.groups:

                title = group
                if entry_suffix:
                    entry = const.fragmentation_entries[entry_names.index(group)]
                    title = "{:s}, {:.1f} km".format(group, entry.height/1000)

                item = QTreeWidgetItem(self.tree, [title])
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                item.setCheckState(COLUMN_NAME, Qt.Unchecked)
                item.setExpanded(expanded.get(group, (not entry_suffix) \
                    or (len(entry_names) <= EXPANDED_ENTRIES)))
                self.groups[group] = item

            item = QTreeWidgetItem(self.groups[group])
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable \
                | Qt.ItemIsEditable)

            parameter = FitParameter(full_name, group, FIT_PARAMETERS[kind][name], item, value, \
                (value_min, value_max), tied_name=tied_parameters.get(full_name))
            self.parameters[full_name] = parameter

            chosen, parameter.typed = choices.get(full_name, (False, parameter.typed))

            item.setCheckState(COLUMN_NAME, Qt.Checked if chosen else Qt.Unchecked)
            item.setText(COLUMN_UNIT, parameter.unit_name)
            item.setText(COLUMN_VALUE, parameter.valueText(value))
            for column in (COLUMN_VALUE, COLUMN_MIN, COLUMN_MAX, COLUMN_RESULT) + RUN_COLUMNS:
                item.setTextAlignment(column, Qt.AlignRight | Qt.AlignVCenter)

            item.setText(COLUMN_NAME, parameter.label)
            item.setToolTip(COLUMN_NAME, full_name)
            item.setToolTip(COLUMN_VALUE, "{:.10g} {:s}".format(value/parameter.unit, parameter.unit_name))


        # Name the parameters which are equal to another one
        for parameter in self.parameters.values():
            if parameter.tied_name in self.parameters:
                parameter.item.setToolTip(COLUMN_NAME, "{:s}\nIt stays equal to: {:s}\nTick it to fit it " \
                    "separately".format(parameter.name, self.parameters[parameter.tied_name].fullLabel()))
                parameter.item.setText(COLUMN_NAME, "{:s} (equal)".format(parameter.label))

        self.writing = False

        self.tree.resizeColumnToContents(COLUMN_UNIT)
        for column in (COLUMN_VALUE, COLUMN_MIN, COLUMN_MAX, COLUMN_RESULT):
            self.tree.setColumnWidth(column, 15*self.char_width)
        for column, width in zip(RUN_COLUMNS, (13, 32)):
            self.tree.setColumnWidth(column, width*self.char_width)

        if entry_selected in self.groups:
            self.tree.setCurrentItem(self.groups[entry_selected])
        self.tree.verticalScrollBar().setValue(position)

        self.updateRows()



    def updateRows(self):
        """ Update the limits, the checkboxes of the groups and the number of the chosen parameters. """

        self.writing = True

        for parameter in self.parameters.values():
            parameter.update()

        for name, group_item in self.groups.items():

            # The equal parameters are chosen separately
            chosen = [parameter.isChosen() for parameter in self.parameters.values() \
                if (parameter.group == name) and (parameter.isChosen() \
                    or (parameter.tied_name not in self.parameters))]

            state = Qt.PartiallyChecked if any(chosen) else Qt.Unchecked
            group_item.setCheckState(COLUMN_NAME, Qt.Checked if chosen and all(chosen) else state)

        self.writing = False

        n_chosen = len(self.chosenParameters())
        self.count_label.setText("{:d} parameter{:s} chosen".format(n_chosen, "" if n_chosen == 1 else "s"))



    def chosenParameters(self):
        """ Take the parameters which are fitted.

        Return:
            [list of FitParameter objects] The parameters which are ticked.
        """

        return [parameter for parameter in self.parameters.values() if parameter.isChosen()]



    def chooseGroup(self, group, chosen=True):
        """ Tick all parameters of a group which are not equal to another one.

        Arguments:
            group: [str] Name of the group.

        Keyword arguments:
            chosen: [bool] Tick them, or remove all ticks. True by default.
        """

        self.writing = True
        for parameter in self.parameters.values():
            if (parameter.group == group) and ((not chosen) or (parameter.tied_name not in self.parameters)):
                parameter.item.setCheckState(COLUMN_NAME, Qt.Checked if chosen else Qt.Unchecked)
        self.writing = False

        # Show what was chosen
        if chosen:
            self.groups[group].setExpanded(True)

        self.updateRows()



    def chooseOnly(self, names):
        """ Fit only the given parameters.

        Arguments:
            names: [list of str] Names of the parameters.
        """

        self.writing = True
        for name, parameter in self.parameters.items():
            parameter.item.setCheckState(COLUMN_NAME, Qt.Checked if name in names else Qt.Unchecked)
        self.writing = False

        self.updateRows()



    def selectedEntry(self):
        """ Find the fragmentation entry which is selected in the table.

        Return:
            [str] Name of the entry, None if no entry is selected.
        """

        item = self.tree.currentItem()
        for name, group_item in self.groups.items():
            if (item is not None) and (name not in FIT_PARAMETERS) and (item is group_item \
                or item.parent() is group_item):
                return name

        return None



    def chooseFragment(self, event):
        """ Fit only the selected fragmentation entry. """

        entry_name = self.selectedEntry()
        if entry_name is not None:
            self.chooseOnly([])
            self.chooseGroup(entry_name)
            self.tree.scrollToItem(self.groups[entry_name], QAbstractItemView.PositionAtTop)



    def itemChanged(self, item, column):
        """ Take a tick or a typed limit.

        Arguments:
            item: [QTreeWidgetItem] Row which was changed.
            column: [int] Column which was changed.
        """

        if self.writing:
            return None

        for name, group_item in self.groups.items():
            if item is group_item:
                self.chooseGroup(name, chosen=(item.checkState(COLUMN_NAME) == Qt.Checked))
                return None

        parameter = [parameter for parameter in self.parameters.values() if parameter.item is item][0]
        if column in (COLUMN_MIN, COLUMN_MAX):

            # Take the exact default value if its text was not changed
            i = (COLUMN_MIN, COLUMN_MAX).index(column)
            text = item.text(column).strip()
            parameter.typed[i] = None if text in ("", parameter.valueText(parameter.defaults[i])) else text

            # Say what is wrong at once
            try:
                parameter.limits()
                self.showMessage("")
            except ValueError as e:
                self.showMessage(str(e), error=True)

        self.updateRows()



    ### Data ###

    def updateStations(self):
        """ Show the points of all stations which are fitted, and their frame rates. """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.Observations import pointsFrameRates

        light_curves, lengths = self.gui.visiblePoints()
        lengths = [points for points in lengths if points.len_data is not None]
        frame_rates = pointsFrameRates(light_curves + lengths)

        # Take the same rates as the fit, which only knows the used points
        light_curves_fit, lengths_fit = self.gui.fitPoints()
        frame_rates.update(pointsFrameRates(light_curves_fit + lengths_fit))

        # Count the points of every station
        n_points = {'lum': {}, 'len': {}}
        for kind, points_list in (('lum', light_curves), ('len', lengths)):
            for points in points_list:
                n_points[kind][points.key()] = len(points.time_data)

        self.station_keys = list(dict.fromkeys(list(n_points['lum']) + list(n_points['len'])))

        self.writing = True
        self.station_table.setRowCount(len(self.station_keys))
        for row, key in enumerate(self.station_keys):

            source, station_id, _ = key
            texts = [station_id, source]
            for kind in ('lum', 'len'):
                n_text = "{:d} points".format(n_points[kind][key]) if key in n_points[kind] else "-"
                texts.append("not used" if (kind, ) + key in self.gui.fit_stations_off else n_text)

            # The light is averaged over the frames, so the rate is not needed for the lag
            uses_light = (key in n_points['lum']) and (('lum', ) + key not in self.gui.fit_stations_off)
            rate_text = "{:.4g}".format(frame_rates[key]) if np.isfinite(frame_rates[key]) else ""
            texts.append(self.typed_frame_rates.get(key, rate_text) if uses_light else "")

            for column, text in enumerate(texts):

                item = QTableWidgetItem(text)
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                if (column == 4) and uses_light:
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable)
                    item.setBackground(QBrush(QColor(EDITABLE_COLOR)))
                    item.setToolTip("The simulated light is averaged over the frames. The rate is computed " \
                        "from the times\nof the points, so type it if not every frame was measured. Delete " \
                        "it to get the computed one back.")

                    font = item.font()
                    font.setBold(key in self.typed_frame_rates)
                    item.setFont(font)

                self.station_table.setItem(row, column, item)

        self.writing = False



    def frameRateChanged(self, item):
        """ Take a typed frame rate.

        Arguments:
            item: [QTableWidgetItem] Cell which was changed.
        """

        if self.writing:
            return None

        self.typed_frame_rates.pop(self.station_keys[item.row()], None)
        if item.text().strip():
            self.typed_frame_rates[self.station_keys[item.row()]] = item.text().strip()

        self.updateStations()



    def makeProblem(self, const):
        """ Make the problem of a fit with the chosen parameters, ranges and points.

        Arguments:
            const: [Constants object] Constants of the start, relative to the ground.

        Return:
            [FitProblem object] The problem. An error with a description is raised if the options cannot be
                used.
        """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.FitProblem import makeFitProblem

        light_curves, lengths = self.gui.fitPoints()

        return makeFitProblem(const, light_curves, lengths, self.gui.traj.rbeg_ele, \
            file_name=self.gui.traj_path, **self.fitOptions(light_curves))



    def fitOptions(self, light_curves):
        """ Read the options of the fit, and check them.

        Arguments:
            light_curves: [list] VisiblePoints objects of the fitted light curves.

        Return:
            [dict] Options of makeFitProblem. An error with a description is raised if they cannot be used.
        """

        options = {'fit_data': tuple([name for name, checkbox in (('lum', self.lum_checkbox), \
            ('lag', self.lag_checkbox)) if checkbox.isChecked()])}
        if not options['fit_data']:
            raise ValueError("Choose the light curve, the lag or both.")

        # Take the chosen parameters, and only the ranges which were typed
        chosen = self.chosenParameters()
        if not chosen:
            raise ValueError("Choose at least one parameter.")

        options['fit_params'] = [parameter.name for parameter in chosen]
        limits = {parameter.name: parameter.limits() for parameter in chosen}
        options['ranges'] = {parameter.name: limits[parameter.name] for parameter in chosen \
            if parameter.typed != [None, None]}

        # Take the heights of the points
        height_window = [-np.inf, np.inf]
        for i, (name, height_box) in enumerate(self.height_boxes):
            if height_box.text().strip():
                try:
                    height_window[i] = 1000*float(height_box.text())
                except ValueError:
                    raise ValueError("The {:s} is not a number: {:s}".format(name.lower(), height_box.text()))

        if height_window[0] >= height_window[1]:
            raise ValueError("The lowest height of the fitted points is not below the highest one.")

        if height_window != [-np.inf, np.inf]:
            options['height_window'] = height_window

        options['frame_rates'] = self.readFrameRates(light_curves)

        return options



    def readFrameRates(self, light_curves):
        """ Read the typed frame rates of the fitted light curves.

        Arguments:
            light_curves: [list] VisiblePoints objects of the fitted light curves.

        Return:
            [dict] Frames per second by the key() of the points. A ValueError with a description is raised if
                one of them cannot be used.
        """

        frame_rates = {}
        for key in [points.key() for points in light_curves]:
            if key in self.typed_frame_rates:

                text = self.typed_frame_rates[key]
                try:
                    frame_rates[key] = float(text)
                    if not 0 < float(text) < np.inf:
                        raise ValueError

                except ValueError:
                    raise ValueError("The frame rate of the station {:s} is not a number above zero: " \
                        "{:s}".format(key[1], text))

        return frame_rates



    ### Fit ###

    def fitOrStop(self, event):
        """ Start the fit, or stop it with the best values so far if it is running. """

        if self.fit_thread is None:
            self.startFit()
            return None

        self.fit_thread.stop_event.set()
        self.updateButtons()
        self.showMessage("Stopping the fit...")



    def prepareGUI(self):
        """ Simulate the values in the GUI if this was not done yet, as the fit starts from them.

        Return:
            [bool] True if the fit can be started.
        """

        # Import it here, as it imports the GUI
        from wmpl.MetSim.GUI import changedConstants

        def _shownEntries():
            entries = self.const.fragmentation_entries if self.const.fragmentation_on else []
            return [(entry.frag_type, entry.height) for entry in entries]


        entry_chosen = any([parameter.group not in FIT_PARAMETERS for parameter in self.chosenParameters()])
        entries_shown = _shownEntries()

        # Simulate the typed values and the entries in an edited fragmentation file
        self.gui.readInputBoxes()
        if (self.gui.solution is None) or self.gui.fragmentationFileChanged() \
            or changedConstants(self.gui.const, self.gui.solution.state['const']):

            self.gui.runSimulationGUI()

        if (self.gui.solution is None) or changedConstants(self.gui.const, self.gui.solution.state['const']):
            self.showMessage("The values in the GUI could not be simulated.", error=True)
            return False

        self.guiSimulated()

        # Let the user check the choice if there are other entries now
        if entry_chosen and (_shownEntries() != entries_shown):
            self.showMessage("The fragmentation entries have changed. Check the chosen parameters and " \
                "start the fit again.", error=True)
            return False

        return True



    def startFit(self, from_result=False):
        """ Start a fit in another thread.

        Keyword arguments:
            from_result: [bool] Start from the result of the last fit, and not from the values in the GUI.
                False by default.
        """

        # Import them here, as they import the GUI
        from wmpl.Dynesty.QuickFit import makeFitPool
        from wmpl.MetSim.GUI import copyConstants

        # Take the text of a cell which is still being edited
        self.setFocus()

        if from_result:

            const, sim_results = self.candidate_const, self.candidate_sim
            self.updateParameters(const)

            # The entries are only known by their number, which changes if they have passed each other
            if any([self.parameters[name].value != value for name, value in self.fit_result.values.items() \
                if name.startswith('height_')]):

                self.guiSimulated()
                self.showMessage("Two fragmentation entries have passed each other. Accept the result, " \
                    "check the chosen parameters and start the next fit from it.", error=True)
                return None

            # Use new ranges for the parameters which are at the limit of a typed one
            for name in self.fit_result.at_limit:
                self.parameters[name].typed = [None, None]
            self.updateRows()

        else:
            if not self.prepareGUI():
                return None

            const, sim_results = self.gui.const, self.gui.simulation_results

        try:
            problem = self.makeProblem(const)
        except ValueError as e:

            # Show the values in the GUI again
            if from_result:
                self.guiSimulated()

            self.showMessage(str(e), error=True)
            return None

        # Keep the solution from before the first fit if the fits follow each other
        if not from_result:
            self.setCandidate(None, None)
            self.start_solution = self.gui.solution
            self.start_const = copyConstants(self.gui.const)
            self.fitted_names = []
            self.fit_result = None

        self.start_problem = problem
        self.fit_const = self.const

        # Keep the processes between the fits
        if (self.pool is not None) and (self.pool_size != self.cores_box.value()):
            self.endPool()

        if self.pool is None:
            self.pool_size = self.cores_box.value()
            self.pool = makeFitPool(self.pool_size)

        self.fit_thread = FitThread(self, problem, sim_results, self.pool, self.max_sims)
        self.fit_thread.progress.connect(self.fitProgress)
        self.fit_thread.finished.connect(self.fitFinished)
        self.fit_thread.start()

        self.showProgress(None)
        self.showMessage("Starting the fit...")
        self.updateButtons()



    def fitProgress(self, result):
        """ Show the progress of the running fit.

        Arguments:
            result: [QuickFitResult object] Result so far.
        """

        if (self.fit_thread is not None) and (not self.fit_thread.stop_event.is_set()):
            self.showProgress(result)
            self.showMessage("{:s}...".format(result.message))



    def fitFinished(self):
        """ Take the result of the fit, which is shown in the plots of the GUI until it is accepted. """

        # Skip a fit which was ended together with the window
        if self.fit_thread is None:
            return None

        thread, self.fit_thread = self.fit_thread, None
        thread.wait()
        thread.deleteLater()

        # Make new processes for the next fit if some of them have failed
        result = thread.result
        if thread.error or (result.status == 'pool failed'):
            self.endPool()

        if result is not None:

            self.fit_result = result

            if thread.sim_fit is not None:
                self.fitted_names += [name for name in result.limits if name not in self.fitted_names]
                self.setCandidate(result.problem.fittedConstants(result.values, self.start_const), \
                    thread.sim_fit)

        # Show the values of a solution which was simulated during the fit
        if self.gui.solution is not self.start_solution:
            self.updateParameters(self.gui.const)

        # Show the result of the fit before this one if there is no new one
        if (result is not None) or (self.candidate_const is not None):
            self.showProgress(self.fit_result)

        message = thread.error or result.message
        if (not thread.error) and result.improved and result.at_limit:
            message += " The red values are at a limit of their range, so better ones can be outside of " \
                "it. Click Fit again to go on from the result with new ranges."

        failed = bool(thread.error) or (result.status in ('no start', 'pool failed'))
        self.showMessage(message, error=failed)
        self.updateButtons()



    def setCandidate(self, const, sim_results):
        """ Set the result which was not accepted yet, and show it in the plots of the GUI.

        Arguments:
            const: [Constants object] Constants of the result relative to the ground, None if there is none.
            sim_results: [SimulationResults object] Its simulation, None if there is none.
        """

        self.candidate_const = const
        self.candidate_sim = sim_results

        self.gui.showFitCandidate(sim_results if self.isVisible() else None)



    def showProgress(self, result):
        """ Show the best values of the fit so far.

        Arguments:
            result: [QuickFitResult object] Result so far, None to remove the last one.
        """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.QuickFit import valuesRelativeToGround
        from wmpl.MetSim.GUI import changedConstants

        self.n_sims_label.setText("" if result is None else "{:d} simulations".format(result.n_sims))

        for name, value_format in (('rms_mag', "{:.3f} mag"), ('rms_lag', "{:.1f} m"), \
            ('log_likelihood', "{:.1f}")):

            values = (None, None)
            if result is not None:
                values = (getattr(result, 'start_' + name), getattr(result, name))

            for label, value in zip(self.progress_labels[name], values):
                label.setText("-" if (value is None) or (not np.isfinite(value)) \
                    else value_format.format(value))

        # Show the values of the fitted parameters if there is a simulation which covers all points
        values, at_limit = {}, {}
        if (result is not None) and np.isfinite(result.log_likelihood):
            values = valuesRelativeToGround(result.problem, result.values, self.start_const)
            at_limit = result.at_limit if result.improved else {}

        # Only the runs have ranges
        posterior = None if result is None else result.posterior
        self.tree.headerItem().setText(COLUMN_RESULT, "Result" if posterior is None else "Best")
        for column in RUN_COLUMNS:
            self.tree.setColumnHidden(column, posterior is None)

        # Describe the values which were allowed by the run, relative to the ground as in the table
        allowed = {}
        for name in (posterior or {}):
            allowed[name] = [valuesRelativeToGround(result.problem, {name: limit}, self.start_const)[name] \
                for limit in result.limits[name]]
            allowed[name].append(" (+/-3 sigma of a normal prior)" if 'norm' in \
                result.problem.flags_dict[name] else "")

        # The entries in the table can be others than the ones of the fit, which have the same names
        same_entries = (result is None) or any(['fragmentation_entries' not in changedConstants(self.const, \
            const) for const in (self.fit_const, self.start_const)])

        self.writing = True
        for name, parameter in self.parameters.items():

            if (parameter.group not in FIT_PARAMETERS) and (not same_entries):
                name = None

            # A parameter which stays equal to another one changes with it
            elif (name not in values) and (parameter.tied_name in values):
                name = parameter.tied_name

            allowed_text = ""
            if name in allowed:
                allowed_text = "The run allowed {:s} to {:s} {:s}{:s}".format(parameter.valueText( \
                    allowed[name][0]), parameter.valueText(allowed[name][1]), parameter.unit_name, \
                    allowed[name][2])

            parameter.showResult(values.get(name), limit=at_limit.get(name), \
                posterior=(posterior or {}).get(name), allowed_text=allowed_text, \
                repeats_prior=(posterior is not None) and (name in result.repeats_prior))

        self.writing = False



    def guiSimulated(self):
        """ Update the table after a simulation in the GUI, unless it is used by a running fit. """

        # Import it here, as it imports the GUI
        from wmpl.MetSim.GUI import changedConstants

        if self.fit_thread is not None:
            return None

        self.updateParameters(self.gui.const)

        # Keep the result which was not accepted yet
        if self.candidate_const is not None:
            self.showProgress(self.fit_result)

        # Show the ranges of an accepted run only next to its solution
        elif (self.fit_result is not None) and (self.fit_result.posterior is not None):

            hidden = self.tree.isColumnHidden(COLUMN_RANGE)
            values_changed = changedConstants(self.gui.const, self.fit_const)
            if not (values_changed or self.pointChanges(self.accepted_obs)):
                self.showProgress(self.fit_result)
                if hidden:
                    self.showMessage("The GUI has the best solution of the run again.")

            elif not hidden:
                self.showProgress(None)
                self.showMessage("The medians and the ranges of the run are hidden, as they do not belong " \
                    "to the {:s} which are in the GUI now.".format("values" if values_changed else "points"))



    def constantChanges(self):
        """ Compare the constants in the GUI with the ones from which the fit or the run was started.

        Return:
            [list of str] Descriptions of the changes. Empty if the GUI already has the result.
        """

        # Import it here, as it imports the GUI
        from wmpl.MetSim.GUI import changedConstants

        labels = {name: group[name][0] for key, group in FIT_PARAMETERS.items() if key != 'Entry' \
            for name in group}
        labels['fragmentation_entries'] = "Fragmentation entries"

        self.gui.readInputBoxes()
        if (self.candidate_const is not None) and (not self.gui.fragmentationFileChanged()) \
            and (not changedConstants(self.gui.const, self.candidate_const)):

            return []

        changes = [labels.get(name, name) for name in changedConstants(self.gui.const, self.start_const)]

        if self.gui.fragmentationFileChanged():
            changes.append("Fragmentation file")

        if self.gui.const.fit_lag_time_offset != self.start_const.fit_lag_time_offset:
            changes.append("Fit time offset t0")

        return changes



    def combinePoints(self):
        """ Combine the points which are in the GUI now in the same way as for the fit or the run, in the same
            range of heights.

        Return:
            [ObservationData object] The points.
        """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.Observations import ObservationData

        return ObservationData.fromPoints(*self.gui.fitPoints(), self.gui.const, self.gui.traj.rbeg_ele, \
            height_window=self.start_problem.obs.height_window)



    def pointChanges(self, obs):
        """ Compare the points in the GUI with other ones. Only the light curve or the lag is compared if the
            other one was not fitted, and only the points in the fitted range of heights.

        Arguments:
            obs: [ObservationData object] The points which were fitted, or the ones from an earlier time.

        Return:
            [list of str] Descriptions of the changes.
        """

        obs_now = self.combinePoints()


        def _isSame(name):
            values, values_now = getattr(obs, name), getattr(obs_now, name)
            return (np.shape(values) == np.shape(values_now)) and np.allclose(values, values_now, rtol=1e-9, \
                atol=1e-6, equal_nan=True)


        changes = []

        # The run can be of another trajectory in the same folder
        if not (_isSame('height_ref') and _isSame('v_rotation')):
            changes.append("Trajectory (fitted: {:s})".format(os.path.basename( \
                self.start_problem.obs.file_name)))

        for data_name, label, names in (('lum', "light curve", ('time_lum', 'height_lum', \
            'absolute_magnitudes')), ('lag', "lag", ('time_lag', 'height_lag', 'length'))):

            if data_name not in self.start_problem.obs.fit_data:
                continue

            stations, stations_now = [sorted(set([name.strip() for name in \
                getattr(points, 'stations_' + data_name).tolist()])) for points in (obs, obs_now)]
            if stations != stations_now:
                changes.append("Stations of the {:s} (fitted: {:s})".format(label, ", ".join(stations)))

            elif not all([_isSame(name) for name in names]):
                changes.append("Points of the {:s}".format(label))

        return changes



    def frameRateChanges(self):
        """ Compare the frame rates in the table of the stations with the ones which were used in the fit.

        Return:
            [list of str] Descriptions of the changes.
        """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.Observations import pointsFrameRates

        # The frame rates are only used for the light curve
        obs = self.start_problem.obs
        if 'lum' not in obs.fit_data:
            return []

        light_curves, lengths = self.gui.fitPoints()
        try:
            rates_now = pointsFrameRates(light_curves + lengths, \
                frame_rates=self.readFrameRates(light_curves))
        except ValueError as e:
            return [str(e).rstrip(".")]

        rates, keys = dict(obs.frame_rates), [points.key() for points in light_curves]
        changed = ["{:s} {:.4g}".format(key[1], rates[key]) for key in keys if (key in rates) \
            and (not np.isclose(rates[key], rates_now[key], rtol=1e-6, equal_nan=True))]

        return ["Frames/s (fitted: {:s})".format(", ".join(changed))] if changed else []



    def changesSinceStart(self):
        """ Find what is different in the GUI than at the start of the fit or the run.

        Return:
            [list of str] Descriptions of the changes.
        """

        return self.constantChanges() + self.pointChanges(self.start_problem.obs) + self.frameRateChanges()



    def acceptFit(self, event):
        """ Take the result into the GUI and simulate it. It is added to the history. """

        # Import them here, as they import the GUI
        from wmpl.Dynesty.FitProblem import GUI_SETTINGS, simulationDifferences
        from wmpl.MetSim.GUI import copyConstants

        changes = self.changesSinceStart()
        if changes:

            question, explanation = "The GUI was changed since the fit was started. Accept the result " \
                "anyway?", "Changed: {:s}.\n\nThe result belongs to the values and the points from before " \
                "these changes."

            if self.fit_result.posterior is not None:
                question, explanation = "The run has fitted something else than what is in the GUI now. " \
                    "Accept its best solution anyway?", "Different: {:s}.\n\nThe solution belongs to the " \
                    "values and the points with which the run was started."

            explanation += " The changed values are replaced, and the ones which were not simulated are lost."
            if not self.ask("Accept the fit", question, explanation.format(", ".join(changes))):
                return None

        const, sim_results = copyConstants(self.candidate_const), self.candidate_sim

        # Keep the options of the plots and of the wake, but take the fragmentation file of the fit
        for name in GUI_SETTINGS:
            if name != 'fragmentation_file_name':
                setattr(const, name, getattr(self.gui.const, name))
        self.gui.setSimulationState(self.start_solution.state)

        # The entries of the GUI are the ones of the result now
        self.setCandidate(None, None)
        self.fit_const = const
        self.accepted_obs = self.combinePoints()
        n_solutions = len(self.gui.history)
        self.gui.simulateConstants(const)

        # Name the settings which were lowered by one of the fits
        name = "{:s} of {:s}".format("fit" if self.fit_result.posterior is None else "Nautilus run", \
            ", ".join(self.fitted_names))
        lowered = [setting for setting in ('h_kill', 'v_kill') \
            if getattr(const, setting) < getattr(self.start_const, setting)]
        if lowered:
            name += " with a lower {:s}".format(" and ".join(lowered))
        self.gui.nameSolution(name, n_solutions)

        # Check that the GUI shows the result
        different = simulationDifferences(self.gui.simulation_results, sim_results)
        if different:
            self.showMessage("The GUI does not simulate the same meteor as the fit. These are different: " \
                "{:s}".format(", ".join(different)), error=True)
        else:
            self.showMessage("The result was taken into the GUI and added to the history{:s}. Click Save " \
                "fit parameters to keep it.".format(", with a lower " + " and ".join(lowered) if lowered \
                else ""))

        self.updateButtons()



    def revertFit(self, event):
        """ Go back to the solution from before the fit. """

        self.setCandidate(None, None)
        self.fit_result = None

        # Simulate the solution only if the GUI shows something else
        if (self.gui.solution is not self.start_solution) or self.changesSinceStart():
            self.gui.restoreSolution(self.start_solution)
        else:
            self.updateParameters(self.gui.const)

        self.start_solution = None
        self.showProgress(None)
        self.showMessage("The GUI shows the solution from before the fit.")
        self.updateButtons()



    ### Runs ###

    def selectedRun(self):
        """ Find the run which is chosen in the window.

        Return:
            [str] Path to the folder of the run, None if there is none.
        """

        return self.runs.get(self.runs_box.currentData())



    def updateRuns(self):
        """ Show the runs of this event and the state of the chosen one. """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.FitRun import currentStatus, describeRun, describeStatus, findRuns, readStatus

        # Try again at the next update if the folder cannot be read now
        try:
            runs = findRuns(self.gui.traj_path)
        except OSError:
            return None

        if runs != self.runs:

            # Keep the choice, or choose the last run if there is a new one
            number = self.runs_box.currentData()
            if (number not in runs) or (len(runs) > len(self.runs)):
                number = max(runs, default=None)

            self.runs = runs
            self.runs_box.blockSignals(True)
            self.runs_box.clear()
            for run_number, run_dir in runs.items():
                status = readStatus(run_dir)
                self.runs_box.addItem(describeRun(run_number, status), run_number)
                self.runs_box.setItemData(self.runs_box.count() - 1, status.get('description', ""), \
                    Qt.ToolTipRole)
            self.runs_box.setCurrentIndex(self.runs_box.findData(number))
            self.runs_box.blockSignals(False)

        run_dir = self.selectedRun()
        self.run_status = None
        text = "There are no runs of this event yet."
        if run_dir is not None:
            try:
                status = currentStatus(run_dir, process=self.run_processes.get(run_dir))
                text = "\n".join([line for line in (describeStatus(status), status.get('description')) \
                    if line])
                self.run_status = status

            except (OSError, KeyError, ValueError) as e:
                text = "The state of the run cannot be read. {:s}: {}".format(type(e).__name__, e)

        # Do not change the same text, as it can be selected
        if text != self.run_label.text():
            self.run_label.setText(text)
            failed = (self.run_status is not None) and (self.run_status['state'] == 'failed')
            self.run_label.setStyleSheet("color: {:s}".format(RED_COLOR) if failed else "")

        self.updateRunButtons()



    def updateRunButtons(self):
        """ Turn on the buttons of the runs which can be used now. """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.FitRun import ACTIVE_STATES

        fitting = self.fit_thread is not None
        clicked = self.click_timer.isActive()
        status = self.run_status or {'state': None}
        active = status['state'] in ACTIVE_STATES

        self.run_button.setEnabled((self.gui.usg_data is None) and (not fitting) and (not clicked))

        self.stop_run_button.setText("Resume" if status['state'] in ('stopped', 'failed') else "Stop")
        self.stop_run_button.setToolTip("Stop the run, which can be resumed later" if active else \
            "Go on with the run, with the number of processes chosen below")
        self.stop_run_button.setEnabled((not clicked) and ((active and (status['state'] != 'plotting') \
            and (not status['stopping'])) or (status['state'] in ('stopped', 'failed'))))

        self.show_run_button.setEnabled(('result' in status) and (not fitting))
        self.run_folder_button.setEnabled(self.run_status is not None)



    def packagesFound(self):
        """ Check if the optional packages which are needed for a run are installed, and show how to install
            them if not.

        Return:
            [bool] True if they are installed.
        """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.FitRun import missingPackages, packagesMessage

        missing = missingPackages()
        if missing:
            self.showMessage(packagesMessage(missing), error=True)

        return not missing



    def pauseRunButtons(self):
        """ Turn off the buttons which start and stop the runs for a short time after a click, as the second
            click of a double click would start another run or stop the one which was just resumed.
        """

        self.click_timer.start()
        self.updateRunButtons()



    def describeProblem(self, problem, n_live):
        """ Describe what a run fits, as other runs can have the same parameters.

        Arguments:
            problem: [FitProblem object] The problem with the choices of the window.
            n_live: [int] Number of live points.

        Return:
            [str] The data, the stations, the heights, the live points, and the typed frame rates and
                ranges.
        """

        obs = problem.obs

        fitted = []
        for data_name, label in (('lum', "light curve"), ('lag', "lag")):
            if data_name in obs.fit_data:
                stations = sorted(set([name.strip() for name in \
                    getattr(obs, 'stations_' + data_name).tolist()]))
                fitted.append("the {:s} of {:s}".format(label, ", ".join(stations)))

        heights = "at all heights"
        if obs.height_window is not None:
            heights = " and ".join(["{:s} {:g} km".format(side, height/1000) for side, height in \
                zip(("above", "below"), obs.height_window) if np.isfinite(height)])

        text = "It fits {:s}, {:s}, with {:d} live points.".format(" and ".join(fitted), heights, n_live)

        # Name the typed frame rates and ranges, as the others are always the same for the same start
        frame_rates = ["{:s} {:.4g}".format(key[1], fps) for key, fps in obs.frame_rates \
            if (key in self.typed_frame_rates) and ('lum' in obs.fit_data)]
        if frame_rates:
            text += " Typed frames/s: {:s}.".format(", ".join(frame_rates))

        ranges = ["{:s} {:s} to {:s} {:s}".format(parameter.fullLabel(), parameter.item.text(COLUMN_MIN), \
            parameter.item.text(COLUMN_MAX), parameter.unit_name).strip() for parameter in \
            self.chosenParameters() if parameter.typed != [None, None]]
        if ranges:
            text += " Typed ranges: {:s}.".format(", ".join(ranges))

        return text



    def startRun(self, event):
        """ Start a nested sampling run of the chosen parameters in its own process, which goes on when the
            GUI is closed.
        """

        try:
            self.startNewRun()

        # Wait after the start, as the second click of a double click comes after it
        finally:
            self.pauseRunButtons()



    def startNewRun(self):
        """ Check the choices, save the files of a new run and start it. """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.FitRun import COMMAND_FILE, prepareRun, sameRuns, saveRun, startRun

        if not self.packagesFound():
            return None

        if self.candidate_const is not None:
            self.showMessage("The run starts from the values in the GUI. Click Accept to take the result " \
                "into the GUI first, or Revert to go back.", error=True)
            return None

        # Take the text of a cell which is still being edited
        self.setFocus()

        if not self.prepareGUI():
            return None

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            problem, note = prepareRun(self.makeProblem(self.gui.const), self.gui.simulation_results)

            same_runs = sameRuns(problem, self.gui.traj_path)
            if same_runs and (not self.ask("Start a run", "Run {:d} with the same parameters, ranges and " \
                "points is still running. Start another one anyway?".format(same_runs[0]), "Both would " \
                "find the same result, and slow each other down.")):

                return None

            run_dir = saveRun(problem, self.gui.const, self.gui.traj_path, self.cores_box.value(), \
                self.live_points_box.value(), description=self.describeProblem(problem, \
                self.live_points_box.value()))
            self.run_processes[run_dir] = startRun(run_dir, self.cores_box.value())

        except (OSError, ValueError) as e:
            self.showMessage(str(e), error=True)
            return None

        # Do not end the GUI because of any other error
        except Exception as e:
            traceback.print_exc()
            self.showMessage("The run could not be started. {:s}: {}".format(type(e).__name__, e), error=True)
            return None

        finally:
            QApplication.restoreOverrideCursor()

        self.updateRuns()
        self.showMessage("The run was started. It goes on if the GUI is closed, and it is shown here again " \
            "when this event is opened. Its folder is {:s}, and the command is in the file {:s} " \
            "there.{:s}".format(run_dir, COMMAND_FILE, note))



    def stopOrResumeRun(self, event):
        """ Stop the chosen run, or resume it if it is not running. """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.FitRun import startRun, stopRun

        run_dir = self.selectedRun()
        try:
            if self.run_status['state'] in ('stopped', 'failed'):
                if self.packagesFound():
                    self.run_processes[run_dir] = startRun(run_dir, self.cores_box.value())

            else:
                stopRun(run_dir)

        except OSError as e:
            self.showMessage(str(e), error=True)

        self.updateRuns()
        self.pauseRunButtons()



    def showRun(self, event):
        """ Show the result of the chosen run as a fit which was not accepted yet. """

        # Import them here, as they import the GUI
        from wmpl.Dynesty.FitRun import loadRunResult
        from wmpl.Dynesty.QuickFit import loweredNote

        if (self.candidate_const is not None) and (self.fit_result.posterior is None) \
            and (not self.ask("Show the result", "The result of the last fit was not accepted yet. Show " \
            "the run instead?", "The result of the fit is lost. Click Accept first to keep it.")):

            return None

        # The GUI has to have a solution to go back to
        if not self.prepareGUI():
            return None

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            result = loadRunResult(self.selectedRun())
            sim_results = result.problem.simulate(result.values)

        except Exception as e:
            traceback.print_exc()
            self.showMessage("The result of the run could not be loaded. {:s}: {}".format(type(e).__name__, \
                e), error=True)
            return None

        finally:
            QApplication.restoreOverrideCursor()

        # The run can have been started from other values than the ones in the GUI
        self.start_solution = self.gui.solution
        self.start_problem = result.problem
        self.start_const = self.fit_const = result.problem.fittedConstants({}, self.gui.const)

        # The run was started with these settings, and has lowered them
        for name, (value, _) in result.lowered.items():
            setattr(self.start_const, name, value)

        self.fit_result = result
        self.fitted_names = list(result.posterior)
        self.setCandidate(result.problem.fittedConstants(result.values, self.gui.const), sim_results)

        # Choose the same parameters, so that they can be fitted again
        self.chooseOnly(self.fitted_names)
        self.showProgress(result)

        message = "The best solution of the run is shown in the plots, and the median and the 95% range of " \
            "every parameter in the table. Click Accept to take the best solution into the GUI."
        if result.at_limit:
            message += " The red ranges reach a limit of the values which were allowed, so the " \
                "observations do not limit these parameters there."
        if result.repeats_prior:
            message += " The ranges with (prior) are about as wide as 95% of what was allowed, so the " \
                "fitted data say nothing new about these parameters."
        if result.lowered:
            message += " {:s}".format(loweredNote("run", result.lowered))
        if result.message:
            message += " {:s}".format(result.message)

        # Name what is different from the GUI
        for text, changes in (("was started from other values", self.constantChanges()), \
            ("has fitted other points", self.pointChanges(self.start_problem.obs)), \
            ("has used other frame rates", self.frameRateChanges())):

            if changes:
                message += " The run {:s} than the ones in the GUI: {:s}.".format(text, ", ".join(changes))

        self.showMessage(message)
        self.updateButtons()



    ### Window ###

    def showMessage(self, text, error=False):
        """ Show a message below the result.

        Arguments:
            text: [str] The message.

        Keyword arguments:
            error: [bool] Show it in red. False by default.
        """

        self.message_label.setText(text)
        self.message_label.setStyleSheet("color: {:s}".format(RED_COLOR) if error else "")



    def ask(self, title, question, explanation):
        """ Ask the user before something is replaced or done twice.

        Arguments:
            title: [str] Title of the window with the question.
            question: [str] The question.
            explanation: [str] What happens.

        Return:
            [bool] True if the answer is OK.
        """

        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Warning)
        msg.setWindowTitle(title)
        msg.setText(question)
        msg.setInformativeText(explanation)
        msg.setStandardButtons(QMessageBox.Ok | QMessageBox.Cancel)

        # Do not show the cursor of a program which is busy
        QApplication.setOverrideCursor(Qt.ArrowCursor)
        try:
            return msg.exec_() == QMessageBox.Ok
        finally:
            QApplication.restoreOverrideCursor()



    def updateButtons(self):
        """ Turn on the buttons which can be used now. """

        running = self.fit_thread is not None
        candidate = self.candidate_const is not None

        self.fit_button.setText("Stop" if running else "Fit")
        self.fit_button.setToolTip("End the fit and keep the best values so far" if running else \
            "Fit the chosen parameters, starting from the values in the GUI")
        stopping = running and self.fit_thread.stop_event.is_set()
        self.fit_button.setEnabled((self.gui.usg_data is None) and (not stopping))
        self.fit_button.setStyleSheet("" if self.gui.usg_data is not None else \
            "background-color: {:s}; color: black".format(STOP_COLOR if running else START_COLOR))

        self.fragment_button.setEnabled(self.selectedEntry() is not None)
        self.cores_box.setEnabled(not running)
        self.again_button.setEnabled(candidate and (not running))
        self.accept_button.setEnabled(candidate and (not running))
        self.revert_button.setEnabled((self.start_solution is not None) and (not running))
        self.updateRunButtons()



    def endPool(self):
        """ End the processes of the simulations. """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.QuickFit import endFitPool

        if self.pool is not None:
            endFitPool(self.pool)
            self.pool = None



    def endFit(self):
        """ Stop a running fit without taking its result, and end all its processes. The nested sampling runs
            go on.
        """

        self.run_timer.stop()

        if self.fit_thread is not None:

            thread, self.fit_thread = self.fit_thread, None
            thread.progress.disconnect()
            thread.finished.disconnect()

            thread.closing = True
            thread.stop_event.set()
            thread.wait()
            thread.deleteLater()

            self.guiSimulated()
            if self.candidate_const is None:
                self.showProgress(None)
            self.showMessage("The fit was stopped, as the window was closed.")

        self.endPool()
        self.updateButtons()



    def showEvent(self, event):
        """ Show the result which was not accepted yet when the window is opened again. """

        QDialog.showEvent(self, event)

        self.gui.showFitCandidate(self.candidate_sim)

        # Find the runs which were started before
        self.updateRuns()
        self.run_timer.start()



    def reject(self):
        """ Stop a running fit and hide the result when the window is closed. """

        self.endFit()
        QDialog.reject(self)

        self.gui.showFitCandidate(None)
