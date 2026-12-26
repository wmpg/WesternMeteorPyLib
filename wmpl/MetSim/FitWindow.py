""" Windows of the MetSim GUI in which the fits are set up and run. """

from __future__ import print_function, division, absolute_import

import multiprocessing
import os
import re
import threading
import time
import traceback
from html import escape

import numpy as np
from PyQt5.QtCore import Qt, QThread, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QDesktopServices
from PyQt5.QtWidgets import QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, \
    QDoubleSpinBox, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, \
    QMessageBox, QProgressBar, QPushButton, QScrollArea, QSpinBox, QSplitter, QStackedWidget, QStyle, \
    QTableWidget, QTableWidgetItem, QTextEdit, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget, \
    QWIDGETSIZE_MAX

from wmpl.MetSim.FitWidgets import COLUMN_MAX, COLUMN_MIN, COLUMN_NAME, COLUMN_PRIOR, COLUMN_RESULT, \
    COLUMN_UNIT, COLUMN_VALUE, EDITABLE_COLOR, FIT_PARAMETERS, RED_COLOR, TABLE_STYLE, FitParameter, \
    FixedCells, LivePlots, PriorBox, RunTable, describeConstants, numberText, \
    parameterDescription, parameterLabel
from wmpl.Utils.Misc import durationRangeText, plainFormat, precisionText


# Steps of the fit
STEP_NAMES = ("Data", "Parameters and priors", "Settings", "Fit")
STEP_DATA, STEP_PARAMETERS, STEP_SETTINGS, STEP_FIT = range(4)

# Parameters which are chosen when the fit window is opened, and by one of its buttons
MASS_AND_SPEED = ('m_init', 'v_init')

# Largest number of fragmentation entries whose parameters are all visible when the fit window is opened
EXPANDED_ENTRIES = 2

# Size of the fit window in characters and in lines, which fits on the screen of a small laptop
WINDOW_WIDTH = 160
WINDOW_HEIGHT = 42

# Largest height of a message below the steps (lines)
MESSAGE_LINES = 5

# Largest part of the width of the last step for the table of a run, with and without the values of the start
FULL_TABLE_PART = 0.5
TABLE_PART = 0.6

# Columns of the table of the stations
STATION_NAME, STATION_FILE, STATION_LUM, STATION_LUM_RMS, STATION_LEN, STATION_LEN_RMS, \
    STATION_FPS = range(7)

# A station is far from the simulation if its residuals are this many times larger than the ones of the other
#   stations, and larger than these values for the magnitudes and the lengths (m)
FAR_STATION_RATIO = 3.0
FAR_STATION_MIN = {'lum': 0.5, 'len': 50.0}

# Colors of the buttons which start and stop the fits
START_COLOR = '#b1eea6'
STOP_COLOR = '#ffb0a0'

# Message if no run was started yet
NO_RUNS_MESSAGE = "There are no runs of this event yet. A run finds the best values and their " \
    "uncertainties. It goes on if this window or the GUI is closed."

# Default number of live points
LIVE_POINTS = 2000

# Where the meteor was measured in the frames, which is only seen on long frames
PICK_POSITION = 0.5

# Reason why the light curves of the USG sensors are not fitted
USG_MESSAGE = "USG light curves cannot be fitted here, as their heights are not measured. Use the nested " \
    "sampling from the command line, which compares them in time."

# Choices for the noise of the light curve
NOISE_CHOICES = (("Automatic", None), ("The same at all magnitudes", False), \
    ("Also relative to the brightness", True))

# Largest number of differences between a run and the GUI which are listed
MAX_CHANGES = 6

# Time between the updates of the progress of a fit (s)
PROGRESS_INTERVAL = 0.2

# Time between the updates of the state of the runs (s)
RUN_INTERVAL = 2.0

# Time for which the buttons of the runs are off after a click, so that a double click is taken as one (s)
CLICK_DELAY = 1.0



def shortStationNames(names):
    """ List stations without the file and the number which are added to a name that is used twice.

    Arguments:
        names: [list of str] Names of the stations, e.g. "XX0001" or "XX0001 (trajectory 2)".

    Return:
        [list of str] The sorted names, each only once.
    """

    return sorted(set([re.sub(r" \([a-z ]+ \d+\)$", "", name).strip() for name in names]))



def farStations(rms):
    """ Find the stations whose points are much further from the simulation than the ones of the others.

    Arguments:
        rms: [dict] Root mean square of the residuals by the tuple of 'lum' or 'len' and the key of the
            points, see MetSimGUI.stationRMS.

    Return:
        [list of tuple] Keys of the stations.
    """

    far = []
    for key, value in rms.items():
        others = [other for other_key, other in rms.items() if (other_key != key) \
            and (other_key[0] == key[0]) and np.isfinite(other)]
        if others and (value > max(FAR_STATION_RATIO*np.median(others), FAR_STATION_MIN[key[0]])):
            far.append(key)

    return far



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

            texts = [solution.time.strftime("%H:%M:%S"), numberText(const.m_init, plainFormat( \
                const.m_init, "{:.2e}")), \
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

        # Result of the last fit or run, and the constants in the table when it was started
        self.fit_result = None
        self.fit_const = None

        # Constants and simulation of a result which was not accepted yet, and the names of all parameters
        #   which were fitted since the start
        self.candidate_const = None
        self.candidate_sim = None
        self.fitted_names = []

        # Constants which are shown in the table, its rows and the rows of the groups, by their names
        self.const = None
        self.parameters = {}
        self.groups = {}

        # Time of a simulation (s), and the constants with which it was measured
        self.sim_time = None
        self.sim_time_const = None

        # Stations in the table, and the typed frame rates by the key of their points
        self.station_keys = []
        self.typed_frame_rates = {}

        # Folders of the runs of this event by their numbers, and the processes of the ones started here
        self.runs = {}
        self.run_processes = {}

        # State of the chosen run, None if there are no runs
        self.run_status = None

        # Ranges of the parameters during the chosen run, and the folder and the time of the file with them
        self.run_records = []
        self.records_version = (None, None)

        # Folder of the run whose best solution was shown last
        self.shown_run = None

        # Timer which runs after a click on a button of the runs
        self.click_timer = QTimer(self)
        self.click_timer.setSingleShot(True)
        self.click_timer.setInterval(int(1000*CLICK_DELAY))
        self.click_timer.timeout.connect(self.updateRunButtons)

        # Shown step
        self.step = STEP_DATA

        # The cells are being written by the program, also until all widgets are filled
        self.writing = True

        self.setWindowTitle("Fit")

        # Take the size from the font, which depends on the resolution of the screen, and fit it to the screen
        self.char_width, self.line_height = self.fontMetrics().averageCharWidth(), \
            self.fontMetrics().lineSpacing()
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(WINDOW_WIDTH*self.char_width, int(0.95*screen.width())), \
            min(WINDOW_HEIGHT*self.line_height, int(0.85*screen.height())))

        self.layout_window = QVBoxLayout(self)
        self.addStepList()

        self.pages = QStackedWidget()
        for addFunc in (self.addDataPage, self.addParameterPage, self.addSettingsPage, self.addFitPage):
            page = QWidget()
            layout = QVBoxLayout(page)
            layout.setContentsMargins(0, 0, 0, 0)
            addFunc(layout)
            self.pages.addWidget(page)
        self.layout_window.addWidget(self.pages, 1)

        self.addResultRow()
        self.addNavigation()

        # Do not start a fit when Enter is pressed in a box
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)

        # Start with the usual first fit
        for checkbox, points_list in zip((self.lum_checkbox, self.lag_checkbox), self.gui.fitPoints()):
            checkbox.setChecked(len(points_list) > 0)
        self.writing = False
        self.updateParameters(self.gui.const)
        self.tree.setCurrentItem(self.parameters['m_init'].item)
        self.chooseOnly(MASS_AND_SPEED)

        self.updateStations()
        self.showProgress(None)
        self.updateButtons()
        self.goToStep(STEP_DATA)

        # Follow the runs while the window is open
        self.run_timer = QTimer(self)
        self.run_timer.setInterval(int(1000*RUN_INTERVAL))
        self.run_timer.timeout.connect(self.updateRuns)

        if self.gui.usg_data is not None:
            self.showMessage(USG_MESSAGE)



    ### Widgets ###

    def addStepList(self):
        """ Add the list of the steps, which can also be clicked. """

        self.step_buttons = QButtonGroup(self)

        row = QHBoxLayout()
        for step, name in enumerate(STEP_NAMES):

            button = QPushButton("{:d}. {:s}".format(step + 1, name))
            button.setCheckable(True)
            button.setStyleSheet("QPushButton:checked {font-weight: bold}")
            button.clicked.connect(lambda checked, step=step: self.goToStep(step))
            self.step_buttons.addButton(button, step)
            row.addWidget(button, 1)

        self.layout_window.addLayout(row)



    def addHint(self, layout, text):
        """ Add a description of what is done in a step.

        Arguments:
            layout: [QVBoxLayout] Layout of the step.
            text: [str] The description.
        """

        hint = QLabel(text)
        hint.setWordWrap(True)
        layout.addWidget(hint)



    def addDataPage(self, layout):
        """ Add the choice of the fitted points and the table of the stations.

        Arguments:
            layout: [QVBoxLayout] Layout of the step.
        """

        self.addHint(layout, "Choose the observations which are fitted. In the plots of the GUI, the " \
            "points which are not used are faint, and the heights which are not used are grey.")

        self.lum_checkbox = QCheckBox("Light curve")
        self.lag_checkbox = QCheckBox("Lag")
        for checkbox in (self.lum_checkbox, self.lag_checkbox):
            checkbox.toggled.connect(lambda checked: self.updateSteps())

        self.height_boxes = []
        for name, tool_tip in (("Lowest height", "Fit only the points above this height"), \
            ("Highest height", "Fit only the points below this height")):

            height_box = QLineEdit()
            height_box.setPlaceholderText("all")
            height_box.setToolTip("{:s}. All points are fitted if the box is empty.".format(tool_tip))
            height_box.setMaximumWidth(12*self.char_width)
            height_box.textChanged.connect(lambda text: self.updateSteps())
            height_box.editingFinished.connect(self.showHeights)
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

        self.station_table = QTableWidget(0, 7)
        self.station_table.setHorizontalHeaderLabels(["Station", "File", "Light curve", "RMS (mag)", \
            "Lag", "RMS (m)", "Frames/s"])
        self.station_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.station_table.horizontalHeader().setStretchLastSection(True)
        self.station_table.setStyleSheet(TABLE_STYLE)
        self.station_table.verticalHeader().hide()
        self.station_table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.station_table.itemChanged.connect(self.stationChanged)

        self.stations_label = QLabel()
        self.stations_label.setWordWrap(True)

        stations_layout = QVBoxLayout()
        stations_layout.addWidget(self.station_table)
        stations_layout.addWidget(self.stations_label)

        stations_group = QGroupBox("Stations, remove a tick to leave out the points")
        stations_group.setLayout(stations_layout)

        row = QHBoxLayout()
        row.addWidget(data_group)
        row.addWidget(stations_group, 1)
        layout.addLayout(row, 1)



    def addParameterPage(self, layout):
        """ Add the table of the parameters, the buttons which choose some of them, and the box of the prior.

        Arguments:
            layout: [QVBoxLayout] Layout of the step.
        """

        self.addHint(layout, "Tick the parameters which are fitted. All others stay as they are in the " \
            "GUI. The fewer parameters are fitted at the same time, the faster and the more reliable is " \
            "the fit, so begin with the mass and the speed, and add the fragments after that.")

        self.mass_speed_button = QPushButton("Mass + speed")
        self.mass_speed_button.setToolTip("Fit only the mass and the speed")
        self.mass_speed_button.clicked.connect(lambda checked: self.chooseOnly(MASS_AND_SPEED))

        self.usual_button = QPushButton("All usual ones")
        self.usual_button.setToolTip("Fit all parameters which are used, without the zenith angle, the " \
            "drag coefficient and the grain density of the main fragment, which are known well enough")
        self.usual_button.clicked.connect(self.chooseUsual)

        self.heights_button = QPushButton("Heights of the fragments")
        self.heights_button.setToolTip("Fit only the heights of all fragmentation entries")
        self.heights_button.clicked.connect(lambda checked: self.chooseOnly([name for name in \
            self.parameters if name.startswith('height_')]))

        self.fragment_button = QPushButton("This fragment only")
        self.fragment_button.setToolTip("Fit only the fragmentation entry which is selected in the table")
        self.fragment_button.clicked.connect(self.chooseFragment)

        self.count_label = QLabel()

        row = QHBoxLayout()
        for button in (self.mass_speed_button, self.usual_button, self.heights_button, self.fragment_button):
            row.addWidget(button)
        row.addStretch()
        row.addWidget(self.count_label)
        layout.addLayout(row)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Parameter", "Unit", "Now", "Prior", "Lowest", "Highest", "Result"])
        self.tree.setStyleSheet(TABLE_STYLE)
        self.tree.setMinimumHeight(10*self.line_height)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(COLUMN_NAME, QHeaderView.Stretch)
        for column in (COLUMN_VALUE, COLUMN_MIN, COLUMN_MAX, COLUMN_RESULT):
            self.tree.headerItem().setTextAlignment(column, Qt.AlignRight)

        # Only the limits can be edited
        self.tree.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.SelectedClicked \
            | QAbstractItemView.AnyKeyPressed | QAbstractItemView.EditKeyPressed)
        self.fixed_cells = FixedCells(self.tree)
        for column in (COLUMN_NAME, COLUMN_UNIT, COLUMN_VALUE, COLUMN_PRIOR, COLUMN_RESULT):
            self.tree.setItemDelegateForColumn(column, self.fixed_cells)

        self.tree.itemChanged.connect(self.itemChanged)
        self.tree.currentItemChanged.connect(self.rowSelected)

        self.prior_box = PriorBox(self.priorChanged)

        row = QHBoxLayout()
        row.addWidget(self.tree, 5)
        row.addWidget(self.prior_box, 2)
        layout.addLayout(row, 1)

        self.addQuickFit(layout)



    def addQuickFit(self, layout):
        """ Add the quick fit, which improves the start of the run.

        Arguments:
            layout: [QVBoxLayout] Layout of the step.
        """

        self.fit_button = QPushButton()
        self.fit_button.clicked.connect(self.fitOrStop)

        self.again_button = QPushButton("Improve again")
        self.again_button.setToolTip("Fit the same parameters again starting from the result, with new " \
            "ranges around it")
        self.again_button.clicked.connect(lambda checked: self.startFit(from_result=True))

        hint = QLabel("Optional: find the best values of the ticked parameters, without their uncertainties.")

        row = QHBoxLayout()
        row.addWidget(self.fit_button)
        row.addWidget(self.again_button)
        row.addWidget(hint)
        row.addStretch()
        layout.addLayout(row)



    def addSettingsPage(self, layout):
        """ Add the settings of the run, and the summary of all choices.

        Arguments:
            layout: [QVBoxLayout] Layout of the step.
        """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.QuickFit import MAX_CORES

        self.addHint(layout, "The defaults are good for a final result. Check the summary before you go on.")

        self.live_points_box = QSpinBox()
        self.live_points_box.setRange(50, 20000)
        self.live_points_box.setSingleStep(100)
        self.live_points_box.setValue(LIVE_POINTS)
        self.live_points_box.valueChanged.connect(lambda value: self.updateSteps())

        n_cores = max(multiprocessing.cpu_count(), 1)
        self.cores_box = QSpinBox()
        self.cores_box.setRange(1, n_cores)
        self.cores_box.setValue(min(n_cores, MAX_CORES))
        self.cores_box.valueChanged.connect(lambda value: self.updateSteps())

        settings_layout = QGridLayout()
        for row, (name, box, text) in enumerate((("Live points", self.live_points_box, "More are more " \
            "reliable, fewer are faster. Use {:d} for a final result, and 500 for a first look.".format( \
            LIVE_POINTS)), ("Processes", self.cores_box, "Simulations which run at the same time. This " \
            "computer has {:d}. Choose fewer to go on working, or if there is not enough memory.".format( \
            n_cores)))):

            hint = QLabel(text)
            hint.setWordWrap(True)
            settings_layout.addWidget(QLabel(name), row, 0)
            settings_layout.addWidget(box, row, 1)
            settings_layout.addWidget(hint, row, 2)
        settings_layout.setColumnStretch(2, 1)
        layout.addLayout(settings_layout)

        self.noise_box = QComboBox()
        for text, rel_noise in NOISE_CHOICES:
            self.noise_box.addItem(text, rel_noise)
        self.noise_box.currentIndexChanged.connect(lambda index: self.updateSteps())

        self.pick_box = QDoubleSpinBox()
        self.pick_box.setRange(0.0, 1.0)
        self.pick_box.setSingleStep(0.1)
        self.pick_box.setValue(PICK_POSITION)
        self.pick_box.valueChanged.connect(lambda value: self.updateSteps())

        # The box is empty until it is ticked
        more_widget = QWidget()
        more_layout = QGridLayout(more_widget)
        for row, (name, box, text) in enumerate((("Noise of the light curve", self.noise_box, "The size of " \
            "the noise is always fitted. A part relative to the brightness is added for fireballs which " \
            "brighten by many magnitudes."), ("Position in the frames", self.pick_box, "Where the meteor " \
            "was measured on long frames: 0 for its leading edge, 0.5 for its centre."))):

            hint = QLabel(text)
            hint.setWordWrap(True)
            more_layout.addWidget(QLabel(name), row, 0)
            more_layout.addWidget(box, row, 1)
            more_layout.addWidget(hint, row, 2)
        more_layout.setColumnStretch(2, 1)

        self.more_checkbox = QCheckBox("More settings")
        self.more_checkbox.toggled.connect(more_widget.setVisible)
        more_widget.setVisible(False)
        layout.addWidget(self.more_checkbox)
        layout.addWidget(more_widget)

        self.summary_text = QTextEdit()
        self.summary_text.setReadOnly(True)
        self.summary_text.setStyleSheet("background-color: {:s}; color: black".format(EDITABLE_COLOR))
        self.summary_text.setMinimumHeight(8*self.line_height)
        layout.addWidget(self.summary_text, 1)



    def addFitPage(self, layout):
        """ Add the runs of the nested sampling, which find the best values and their uncertainties.

        Arguments:
            layout: [QVBoxLayout] Layout of the step.
        """

        self.run_button = QPushButton("Start")
        self.run_button.setToolTip("Start a new run with the choices of the steps 1 to 3, from the values " \
            "in the GUI")
        self.run_button.clicked.connect(self.startRun)

        self.runs_box = QComboBox()
        self.runs_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.runs_box.setMinimumContentsLength(20)
        self.runs_box.setToolTip("Runs of this event")
        self.runs_box.currentIndexChanged.connect(lambda index: self.updateRuns())

        self.stop_run_button = QPushButton("Stop")
        self.stop_run_button.clicked.connect(self.stopOrResumeRun)

        self.show_run_button = QPushButton("Show the best so far")
        self.show_run_button.setToolTip("Show the best solution in the plots of the GUI, where it can be " \
            "accepted. A run goes on")
        self.show_run_button.clicked.connect(self.showRun)

        self.run_folder_button = QPushButton("Open the folder")
        self.run_folder_button.setToolTip("Open the folder with the plots, the tables and the command of " \
            "the run")
        self.run_folder_button.clicked.connect(lambda checked: QDesktopServices.openUrl( \
            QUrl.fromLocalFile(self.selectedRun())))

        row = QHBoxLayout()
        row.addWidget(self.run_button)
        row.addWidget(self.runs_box, 1)
        for button in (self.stop_run_button, self.show_run_button, self.run_folder_button):
            row.addWidget(button)
        layout.addLayout(row)

        self.run_bar = QProgressBar()
        self.run_time_label = QLabel()
        row = QHBoxLayout()
        row.addWidget(self.run_bar, 1)
        row.addWidget(self.run_time_label)
        layout.addLayout(row)

        # State of the run, and what it fits
        self.run_label, self.run_data_label = QLabel(), QLabel()
        for label in (self.run_label, self.run_data_label):
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.insertWidget(0, self.run_label)

        # Show the numbers and the messages next to the plots, which have the whole height
        self.run_table = RunTable()
        self.live_plots = LivePlots()
        numbers_widget = QWidget()
        self.numbers_layout = QVBoxLayout(numbers_widget)
        self.numbers_layout.setContentsMargins(0, 0, 0, 0)
        self.numbers_layout.addWidget(self.run_data_label)
        self.numbers_layout.addWidget(self.run_table)

        # Widths of both and of the table for which the border between them was placed
        self.table_widths = None
        self.run_splitter = QSplitter()
        self.run_splitter.setChildrenCollapsible(False)
        self.run_splitter.addWidget(numbers_widget)
        self.run_splitter.addWidget(self.live_plots)
        layout.addWidget(self.run_splitter, 1)



    def addResultRow(self):
        """ Add the comparison of a result with the start values, and the buttons which take it into the GUI,
            and the messages. They are below the steps, and next to the plots of a run in the last one.
        """

        self.comparison_label = QLabel()
        self.comparison_label.setWordWrap(True)
        self.comparison_label.setTextInteractionFlags(Qt.TextSelectableByMouse)

        self.accept_button = QPushButton("Accept")
        self.accept_button.setToolTip("Take the result into the GUI and simulate it")
        self.accept_button.clicked.connect(self.acceptFit)

        self.revert_button = QPushButton("Revert")
        self.revert_button.setToolTip("Go back to the solution from before the fit")
        self.revert_button.clicked.connect(self.revertFit)

        self.result_row = QWidget()
        row = QHBoxLayout(self.result_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.comparison_label, 1)
        row.addWidget(self.accept_button)
        row.addWidget(self.revert_button)

        self.message, self.message_notes = "", []
        self.message_label = QLabel()
        self.message_label.setWordWrap(True)
        self.message_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.message_label.setTextInteractionFlags(Qt.TextSelectableByMouse)

        # A long message can be scrolled, so that it does not cover anything
        self.message_area = QScrollArea()
        self.message_area.setFrameShape(QFrame.NoFrame)
        self.message_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.message_area.setWidgetResizable(True)
        self.message_area.setWidget(self.message_label)

        self.result_area = QWidget()
        layout = QVBoxLayout(self.result_area)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.result_row)
        layout.addWidget(self.message_area, 1)
        self.layout_window.addWidget(self.result_area)



    def addNavigation(self):
        """ Add what is missing in a step, and the buttons which go to the other ones. """

        self.problem_label = QLabel()
        self.problem_label.setWordWrap(True)
        self.problem_label.setStyleSheet("color: {:s}".format(RED_COLOR))

        self.back_button = QPushButton("< Back")
        self.back_button.clicked.connect(lambda checked: self.goToStep(self.step - 1))

        self.next_button = QPushButton("Next >")
        self.next_button.clicked.connect(lambda checked: self.goToStep(self.step + 1))

        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.close)

        row = QHBoxLayout()
        row.addWidget(self.back_button)
        row.addWidget(self.next_button)
        row.addWidget(self.problem_label, 1)
        row.addWidget(self.close_button)
        self.layout_window.addLayout(row)



    ### Steps ###

    def goToStep(self, step):
        """ Show a step.

        Arguments:
            step: [int] Number of the step from 0 to 3.
        """

        # Take the text of a cell which is still being edited
        self.setFocus()

        self.step = step
        self.step_buttons.button(step).setChecked(True)
        self.pages.setCurrentIndex(step)

        self.back_button.setEnabled(step > 0)
        self.next_button.setVisible(step < len(STEP_NAMES) - 1)
        self.result_row.setVisible(step in (STEP_PARAMETERS, STEP_FIT))

        if step == STEP_FIT:
            self.numbers_layout.addWidget(self.result_area, 1)
        else:
            self.layout_window.insertWidget(self.layout_window.indexOf(self.pages) + 1, self.result_area)
        self.message_label.setText("\n".join([self.message] + (self.message_notes if step == STEP_FIT else \
            [])))
        self.placeTable()
        self.fitMessageArea()

        self.showHeights()
        self.updateSteps()



    def fitMessageArea(self):
        """ Make the area of the message as high as its text, up to MESSAGE_LINES, and hide it if there is no
            message. In the last step it has all of the space below the table.
        """

        lowest, highest = 2*self.line_height, MESSAGE_LINES*self.line_height
        height = min(max(self.message_label.heightForWidth(self.message_area.viewport().width()), lowest), \
            highest)
        self.message_area.setMinimumHeight(height if self.step != STEP_FIT else lowest)
        self.message_area.setMaximumHeight(height if self.step != STEP_FIT else QWIDGETSIZE_MAX)
        self.message_area.setVisible((self.step == STEP_FIT) or bool(self.message_label.text()))



    def resizeEvent(self, event):
        """ Fit the area of the message to the new width. """

        QDialog.resizeEvent(self, event)
        self.placeTable()
        self.fitMessageArea()



    def markNextButton(self):
        """ Mark the button with which the fit goes on now, and only this one. """

        state = None if self.run_status is None else self.run_status['state']

        if self.fit_thread is not None:
            next_button = None
        elif (self.candidate_const is not None) and (self.step in (STEP_PARAMETERS, STEP_FIT)):
            next_button = self.accept_button
        elif self.step != STEP_FIT:
            next_button = self.next_button
        elif state is None:
            next_button = self.run_button
        elif state in ('stopped', 'failed'):
            next_button = self.stop_run_button
        elif ('result' in self.run_status) and (self.shown_run != self.selectedRun()):
            next_button = self.show_run_button
        else:
            next_button = None

        for button in (self.next_button, self.run_button, self.stop_run_button, self.show_run_button, \
            self.accept_button):

            button.setStyleSheet("QPushButton:enabled {{background-color: {:s}; color: black}}".format( \
                START_COLOR) if button is next_button else "")



    def stepProblems(self):
        """ Find what is missing or wrong in the steps.

        Return:
            [list of str] Description for every step, which is empty if it is complete.
        """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.FitRun import missingPackages, packagesMessage

        problems = [""]*len(STEP_NAMES)
        for step, readFunc in ((STEP_DATA, self.readData), (STEP_PARAMETERS, self.readParameters)):
            try:
                readFunc()
            except ValueError as e:
                problems[step] = str(e)

        # The packages can be installed while the window is open
        missing = missingPackages()
        problems[STEP_SETTINGS] = packagesMessage(missing) if missing else ""

        return problems



    def updateSteps(self):
        """ Show what is missing in the steps, and the summary of the choices. """

        if self.writing:
            return None

        problems = self.stepProblems()
        for step, problem in enumerate(problems[:STEP_FIT]):
            self.step_buttons.button(step).setIcon(self.style().standardIcon(QStyle.SP_MessageBoxWarning \
                if problem else QStyle.SP_DialogApplyButton))
            self.step_buttons.button(step).setToolTip(problem)

        problem = problems[self.step]
        self.next_button.setEnabled(not problem)

        # Name the first step which is not complete before the start
        if self.step == STEP_FIT:
            wrong = [step for step in range(STEP_FIT) if problems[step]]
            if wrong:
                problem = "Step {:d}: {:s}".format(wrong[0] + 1, problems[wrong[0]])

        # Do not write the same as the message
        self.problem_label.setText("" if problem == self.message_label.text() else problem)
        self.markNextButton()

        if self.step == STEP_SETTINGS:
            self.summary_text.setHtml(self.describeChoices(problems))



    def describeChoices(self, problems):
        """ Describe the choices of all steps in words.

        Arguments:
            problems: [list of str] What is missing in the steps, see stepProblems.

        Return:
            [str] The description as HTML.
        """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.FitRun import eventName, RUN_DIR_LABEL

        texts = []

        if problems[STEP_DATA]:
            texts.append(("Data", problems[STEP_DATA]))
        else:
            options = self.readData()
            stations = [sorted(set([points.station_id.strip() for points in points_list])) for points_list \
                in self.gui.fitPoints()]
            text = self.describeData([(name, names) for name, names in zip(('lum', 'lag'), stations) \
                if name in options['fit_data']], options.get('height_window'))
            texts.append(("Data", "{:s}{:s}.".format(text[0].upper(), text[1:])))

        if problems[STEP_PARAMETERS]:
            texts.append(("Parameters", problems[STEP_PARAMETERS]))
        else:
            chosen = self.chosenParameters()
            texts.append(("Fitted parameters ({:d})".format(len(chosen)), "\n".join( \
                ["{:s}: {:s}".format(parameter.fullLabel(), parameter.describePrior()) for parameter in \
                chosen]) + "\nThe noise of the points is also fitted. Everything else stays as it is in " \
                "the GUI."))

        text = "{:d} live points, and {:d} simulation{:s} at the same time.".format( \
            self.live_points_box.value(), self.cores_box.value(), "" if self.cores_box.value() == 1 else "s")
        if not (problems[STEP_DATA] or problems[STEP_PARAMETERS]):
            text += "\n{:s}".format(self.describeRunTime())
        texts.append(("Run", text))

        texts.append(("Files", "All files are saved next to the event in a new folder {:s}{:s}{:d}.".format( \
            eventName(self.gui.traj_path), RUN_DIR_LABEL, max(self.runs, default=0) + 1)))

        return "".join(["<p><b>{:s}</b><br>{:s}</p>".format(title, escape(text).replace("\n", "<br>")) \
            for title, text in texts])



    def describeRunTime(self):
        """ Estimate how long a run with the choices of the window takes.

        Return:
            [str] The estimate, or the reason why there is none.
        """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.FitProgress import expectedRunTime

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            problem = self.makeProblem(self.const)

            # Measure the time of a simulation once for every solution of the GUI, without the first one,
            #   which has to load the tables
            if self.sim_time_const is not self.const:

                times = []
                for _ in range(2):
                    time_start = time.time()
                    problem.simulate()
                    times.append(time.time() - time_start)

                self.sim_time, self.sim_time_const = min(times), self.const

        # The start says what is wrong
        except Exception:
            return "The time cannot be estimated, as the simulation has failed."

        finally:
            QApplication.restoreOverrideCursor()

        time_range = expectedRunTime(len(problem.flags_dict), self.live_points_box.value(), \
            self.cores_box.value(), self.sim_time)

        return "It will probably take {:s}, as one simulation takes {:s} s. The time left is shown during " \
            "the run.".format(durationRangeText(*time_range), precisionText(self.sim_time, "{:.2f}", \
            sig_digits=1))



    ### Parameters ###

    def updateParameters(self, const):
        """ Show the values and the priors of all parameters which can be fitted. The chosen parameters and
            the changed priors are kept.

        Arguments:
            const: [Constants object] Constants from which the next fit starts, relative to the ground.
        """

        # Import them here, as they import the GUI
        from wmpl.Dynesty.FitPriors import PRIOR_KINDS, fragmentationEntryNames, parameterRanges, \
            tiedParameters
        from wmpl.Dynesty.QuickFit import parameterLimits
        from wmpl.MetSim.GUI import copyConstants, sortedFragmentationEntries

        const = copyConstants(const)
        const.fragmentation_entries = sortedFragmentationEntries(const.fragmentation_entries)
        entry_names = fragmentationEntryNames(const.fragmentation_entries) if const.fragmentation_on else []

        # Forget the choices of the entries if there are others now, as they are only known by their number.
        #   Entries of different types can have passed each other
        same_entries = sorted(entry_names) == sorted([name for name in self.groups \
            if name not in FIT_PARAMETERS])
        choices = {name: parameter for name, parameter in self.parameters.items() \
            if same_entries or (parameter.group in FIT_PARAMETERS)}
        chosen_names = [name for name, parameter in choices.items() if parameter.isChosen()]

        # Remember what is shown
        expanded = {name: item.isExpanded() for name, item in self.groups.items()}
        entry_selected = self.selectedEntry()
        name_selected = None if self.prior_box.parameter is None else self.prior_box.parameter.name
        position = self.tree.verticalScrollBar().value()

        self.const = const
        self.parameters = {}
        self.groups = {}
        self.group_titles = {}

        self.writing = True
        self.tree.clear()

        # Take the parameters in the order of the groups, followed by the entries
        limits = parameterLimits(const)
        kinds = {name: PRIOR_KINDS[value_range[0]] for name, value_range in parameterRanges(const).items()}
        tied_parameters = tiedParameters(const)
        names = [name for group in FIT_PARAMETERS.values() for name in group if name in limits]
        for full_name in dict.fromkeys(names + list(limits)):

            value, value_min, value_max = limits[full_name]

            group, description = parameterDescription(full_name)
            if group not in self.groups:

                title, is_entry = group, group not in FIT_PARAMETERS
                if is_entry:
                    entry = const.fragmentation_entries[entry_names.index(group)]
                    title = "{:s}, {:.1f} km".format(group, entry.height/1000)

                self.group_titles[group] = title
                item = QTreeWidgetItem(self.tree, [title])
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                item.setCheckState(COLUMN_NAME, Qt.Unchecked)
                item.setExpanded(expanded.get(group, (not is_entry) \
                    or (len(entry_names) <= EXPANDED_ENTRIES)))
                self.groups[group] = item

            item = QTreeWidgetItem(self.groups[group])
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable \
                | Qt.ItemIsEditable)

            # There is no logarithm of zero
            parameter = FitParameter(full_name, group, description, item, value, (value_min, value_max), \
                kinds[full_name] if value > 0 else 'uniform', tied_name=tied_parameters.get(full_name))
            self.parameters[full_name] = parameter

            # Keep the prior if it was changed
            if (full_name in choices) and (not choices[full_name].hasUsualPrior()):
                parameter.kind, parameter.typed = choices[full_name].kind, choices[full_name].typed

            item.setCheckState(COLUMN_NAME, Qt.Checked if full_name in chosen_names else Qt.Unchecked)
            item.setText(COLUMN_UNIT, parameter.unit_name)
            item.setText(COLUMN_VALUE, parameter.valueText(value))
            for column in (COLUMN_VALUE, COLUMN_MIN, COLUMN_MAX, COLUMN_RESULT):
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
        for column in (COLUMN_VALUE, COLUMN_PRIOR, COLUMN_MIN, COLUMN_MAX, COLUMN_RESULT):
            self.tree.setColumnWidth(column, 10*self.char_width)

        # The column is shown again together with a result
        self.tree.setColumnHidden(COLUMN_RESULT, True)

        self.prior_box.parameter = self.parameters.get(name_selected)
        if name_selected in self.parameters:
            self.tree.setCurrentItem(self.parameters[name_selected].item)
        elif entry_selected in self.groups:
            self.tree.setCurrentItem(self.groups[entry_selected])
        self.tree.verticalScrollBar().setValue(position)

        self.updateRows()



    def updateRows(self):
        """ Update the priors, the checkboxes of the groups and the number of the chosen parameters. """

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

            # Show in a closed group that there are ticks
            n_ticked = len([parameter for parameter in self.chosenParameters() if parameter.group == name])
            group_item.setText(COLUMN_NAME, self.group_titles[name] + (" ({:d} ticked)".format(n_ticked) \
                if n_ticked else ""))

        self.writing = False

        chosen = self.chosenParameters()
        self.count_label.setText("{:d} parameter{:s} chosen".format(len(chosen), "" if len(chosen) == 1 \
            else "s"))
        self.count_label.setToolTip("\n".join([parameter.fullLabel() for parameter in chosen]))

        self.heights_button.setEnabled(any([name.startswith('height_') for name in self.parameters]))
        self.prior_box.showParameter(self.prior_box.parameter)
        self.updateSteps()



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
            if name in names:
                self.groups[parameter.group].setExpanded(True)
        self.writing = False

        self.updateRows()



    def chooseUsual(self, event):
        """ Fit the same parameters as a run from the command line without a choice. """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.FitPriors import SAMPLED_IF_CHOSEN

        names = [name for name, parameter in self.parameters.items() if (name not in SAMPLED_IF_CHOSEN) \
            and (parameter.tied_name not in self.parameters) and (None not in parameter.defaults)]

        # A density which decreases in flight cannot be fitted together with the first one
        if self.const.erosion_rho_change < self.const.rho:
            names = [name for name in names if name != 'erosion_rho_change']

        self.chooseOnly(names)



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
            parameter.typeLimit((COLUMN_MIN, COLUMN_MAX).index(column), item.text(column))
            self.tree.setCurrentItem(item)
            self.priorChanged()

        else:
            self.updateRows()



    def rowSelected(self, item, previous):
        """ Show the prior of the selected parameter.

        Arguments:
            item: [QTreeWidgetItem] Selected row, None if there is none.
            previous: [QTreeWidgetItem] Row which was selected before.
        """

        if self.writing:
            return None

        selected = [parameter for parameter in self.parameters.values() if parameter.item is item]
        self.prior_box.showParameter(selected[0] if selected else None)
        self.updateButtons()



    def priorChanged(self):
        """ Update the table after the prior of a parameter was changed, and say at once if it is wrong. """

        self.updateRows()

        try:
            self.prior_box.parameter.limits()
            self.showMessage("")
        except ValueError as e:
            self.showMessage(str(e), error=True)



    ### Data ###

    def updateStations(self):
        """ Show the points of all stations, which of them are fitted, how far they are from the simulation,
            and their frame rates.
        """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.Observations import pointsFrameRates

        light_curves, lengths = self.gui.visiblePoints()
        lengths = [points for points in lengths if points.len_data is not None]
        frame_rates = pointsFrameRates(light_curves + lengths)

        # Take the same rates as the fit, which only knows the used points
        light_curves_fit, lengths_fit = self.gui.fitPoints()
        frame_rates.update(pointsFrameRates(light_curves_fit + lengths_fit))

        # Count the points of every station
        n_points = {('lum', ) + points.key(): len(points.time_data) for points in light_curves}
        n_points.update({('len', ) + points.key(): len(points.time_data) for points in lengths})
        self.station_keys = list(dict.fromkeys([key[1:] for key in n_points]))

        rms = self.gui.stationRMS()
        far = farStations(rms)

        fixed = Qt.ItemIsEnabled | Qt.ItemIsSelectable


        def _addItem(column, text, flags=fixed):

            item = QTableWidgetItem(text)
            item.setFlags(flags)
            self.station_table.setItem(row, column, item)

            return item


        self.writing = True
        self.station_table.setRowCount(len(self.station_keys))
        for row, key in enumerate(self.station_keys):

            _addItem(STATION_NAME, key[1])
            _addItem(STATION_FILE, key[0])

            for kind, column, column_rms, value_format in (('lum', STATION_LUM, STATION_LUM_RMS, "{:.2f}"), \
                ('len', STATION_LEN, STATION_LEN_RMS, "{:.1f}")):

                kind_key = (kind, ) + key
                if kind_key not in n_points:
                    _addItem(column, "-")
                    _addItem(column_rms, "")
                    continue

                item = _addItem(column, "{:d} points".format(n_points[kind_key]), \
                    flags=(fixed | Qt.ItemIsUserCheckable))
                item.setCheckState(Qt.Unchecked if kind_key in self.gui.fit_stations_off else Qt.Checked)

                value = rms.get(kind_key, np.nan)
                item = _addItem(column_rms, value_format.format(value) if np.isfinite(value) else "")
                if kind_key in far:
                    item.setForeground(QBrush(QColor(RED_COLOR)))
                    item.setToolTip("Much further from the simulation than the other stations")

            # The light is averaged over the frames, so the rate is not needed for the lag
            if (('lum', ) + key in n_points) and (('lum', ) + key not in self.gui.fit_stations_off):

                rate_text = "{:.4g}".format(frame_rates[key]) if np.isfinite(frame_rates[key]) else ""
                item = _addItem(STATION_FPS, self.typed_frame_rates.get(key, rate_text), \
                    flags=(fixed | Qt.ItemIsEditable))
                item.setBackground(QBrush(QColor(EDITABLE_COLOR)))
                item.setToolTip("The simulated light is averaged over the frames. The rate is computed " \
                    "from the times\nof the points, so type it if not every frame was measured. Delete it " \
                    "to get the computed one back.")

                font = item.font()
                font.setBold(key in self.typed_frame_rates)
                item.setFont(font)

            else:
                _addItem(STATION_FPS, "")

        self.writing = False

        # Name the stations which can be wrong, but only the ones which are used
        far = [key for key in far if key not in self.gui.fit_stations_off]
        text = "The RMS is the one of the residuals of the simulation in the GUI."
        if far:
            text = "Much further from the simulation than the other stations: {:s}. Leave them out if " \
                "their points are wrong.".format(", ".join(["{:s} of {:s}".format({'lum': "light curve", \
                'len': "lag"}[key[0]], key[2].strip()) for key in far]))
        self.stations_label.setText(text)
        self.stations_label.setStyleSheet("color: {:s}".format(RED_COLOR) if far else "")

        self.updateSteps()



    def stationChanged(self, item):
        """ Use the points of a station or leave them out, or take a typed frame rate.

        Arguments:
            item: [QTableWidgetItem] Cell which was changed.
        """

        if self.writing:
            return None

        key = self.station_keys[item.row()]
        if item.column() == STATION_FPS:

            self.typed_frame_rates.pop(key, None)
            if item.text().strip():
                self.typed_frame_rates[key] = item.text().strip()

            self.updateStations()
            return None

        kind_key = ({STATION_LUM: 'lum', STATION_LEN: 'len'}[item.column()], ) + key
        if item.checkState() == Qt.Checked:
            self.gui.fit_stations_off.discard(kind_key)
        else:
            self.gui.fit_stations_off.add(kind_key)

        self.gui.fitStationsChanged()



    def readData(self):
        """ Read the choices of the first step, and check them.

        Return:
            [dict] Options of makeFitProblem. An error with a description is raised if they cannot be used.
        """

        if self.gui.usg_data is not None:
            raise ValueError(USG_MESSAGE)

        options = {'fit_data': tuple([name for name, checkbox in (('lum', self.lum_checkbox), \
            ('lag', self.lag_checkbox)) if checkbox.isChecked()])}
        if not options['fit_data']:
            raise ValueError("Choose the light curve, the lag or both.")

        # Take the heights of the points
        height_window = [-np.inf, np.inf]
        for i, (name, height_box) in enumerate(self.height_boxes):
            if height_box.text().strip():
                try:
                    height_window[i] = 1000*float(height_box.text())
                except ValueError:
                    raise ValueError("The {:s} is not a number: {:s}".format(name.lower(), height_box.text()))

        if not height_window[0] < height_window[1]:
            raise ValueError("The lowest height of the fitted points is not below the highest one.")

        if height_window != [-np.inf, np.inf]:
            options['height_window'] = height_window

        # Check that there are points
        light_curves, lengths = self.gui.fitPoints()
        for name, label, points_list in (('lum', "light curve", light_curves), ('lag', "lag", \
            [points for points in lengths if points.len_data is not None])):

            if name in options['fit_data']:

                heights = np.concatenate([np.empty(0)] + [points.height_data for points in points_list])
                if not len(heights):
                    raise ValueError("No station with a {:s} is ticked.".format(label))

                if not np.any((heights >= height_window[0]) & (heights <= height_window[1])):
                    raise ValueError("The {:s} has no points between these heights.".format(label))

        options['frame_rates'] = self.readFrameRates(light_curves) if 'lum' in options['fit_data'] else {}

        return options



    def readParameters(self):
        """ Read the choices of the second step, and check them.

        Return:
            [dict] Options of makeFitProblem. An error with a description is raised if they cannot be used.
        """

        chosen = self.chosenParameters()
        if not chosen:
            raise ValueError("Choose at least one parameter.")

        # Take only the priors which were changed
        ranges = {parameter.name: parameter.chosenPrior() for parameter in chosen}

        return {'fit_params': [parameter.name for parameter in chosen], \
            'ranges': {name: prior for name, prior in ranges.items() if prior is not None}}



    def makeProblem(self, const):
        """ Make the problem of a fit with the chosen parameters, priors and points.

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
            file_name=self.gui.traj_path, rel_noise=self.noise_box.currentData(), \
            pick_position=self.pick_box.value(), **dict(self.readData(), **self.readParameters()))



    def showHeights(self):
        """ Show in the plots of the GUI which heights are fitted, as long as the window is open. """

        heights = None
        if self.isVisible():
            try:
                heights = self.readData().get('height_window')
            except ValueError:
                heights = self.gui.fit_heights

        if heights != self.gui.fit_heights:
            self.gui.fit_heights = heights
            self.gui.updateComparison()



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
                self.parameters[name].resetPrior()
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
                "it. Click Improve again to go on from the result with new ranges."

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

        # Compare it with the start
        texts = []
        for name, value_format in (('rms_mag', "magnitudes {:s} -> {:s} mag"), ('rms_lag', \
            "lag {:s} -> {:s} m"), ('log_likelihood', "log-likelihood {:s} -> {:s}")):

            values = [None, None] if result is None else [getattr(result, 'start_' + name), \
                getattr(result, name)]
            if values != [None, None]:
                digits = "{:.3f}" if name == 'rms_mag' else "{:.1f}"
                texts.append(value_format.format(*["-" if (value is None) or (not np.isfinite(value)) \
                    else digits.format(value) for value in values]))

        self.comparison_label.setText("" if result is None else "{:d} simulations. RMS of the {:s}".format( \
            result.n_sims, ", ".join(texts)))

        # Show the values of the fitted parameters if there is a simulation which covers all points
        values, at_limit = {}, {}
        if (result is not None) and np.isfinite(result.log_likelihood):
            values = valuesRelativeToGround(result.problem, result.values, self.start_const)
            at_limit = result.at_limit if result.improved and (result.posterior is None) else {}

        self.tree.setColumnHidden(COLUMN_RESULT, not values)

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

            parameter.showResult(values.get(name), limit=at_limit.get(name))

        self.writing = False



    def guiSimulated(self):
        """ Update the tables after a simulation in the GUI, unless they are used by a running fit. """

        if self.fit_thread is not None:
            return None

        self.updateParameters(self.gui.const)
        self.updateStations()

        # Keep the result which was not accepted yet
        if self.candidate_const is not None:
            self.showProgress(self.fit_result)



    def constantChanges(self):
        """ Compare the constants in the GUI with the ones from which the fit or the run was started.

        Return:
            [list of str] Descriptions of the changes. Empty if the GUI already has the result.
        """

        # Import it here, as it imports the GUI
        from wmpl.MetSim.GUI import changedConstants

        self.gui.readInputBoxes()
        if (self.candidate_const is not None) and (not self.gui.fragmentationFileChanged()) \
            and (not changedConstants(self.gui.const, self.candidate_const)):

            return []

        changes = describeConstants(changedConstants(self.gui.const, self.start_const), self.start_const)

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

            # The number which is added to a name depends on the other chosen stations
            stations, stations_now = [shortStationNames(getattr(points, 'stations_' + data_name).tolist()) \
                for points in (obs, obs_now)]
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
                labels = [parameterLabel(name) for name in status.get('fit_params', [])]
                self.runs_box.addItem(describeRun(run_number, dict(status, fit_params=labels)), run_number)
                self.runs_box.setItemData(self.runs_box.count() - 1, status.get('description', ""), \
                    Qt.ToolTipRole)
            self.runs_box.setCurrentIndex(self.runs_box.findData(number))
            self.runs_box.blockSignals(False)

        run_dir = self.selectedRun()
        self.run_status = None
        text, description = NO_RUNS_MESSAGE, ""
        if run_dir is not None:
            try:
                status = currentStatus(run_dir, process=self.run_processes.get(run_dir))
                text, description = describeStatus(status), status.get('description', "")
                self.run_status = status

            except (OSError, KeyError, ValueError) as e:
                text = "The state of the run cannot be read. {:s}: {}".format(type(e).__name__, e)

        self.showRunProgress(run_dir)

        # Do not change the same text, as it can be selected
        if text != self.run_label.text():
            self.run_label.setText(text)
            failed = (self.run_status is not None) and (self.run_status['state'] == 'failed')
            self.run_label.setStyleSheet("color: {:s}".format(RED_COLOR) if failed else "")
        if description != self.run_data_label.text():
            self.run_data_label.setText(description)

        self.updateRunButtons()
        self.updateSteps()



    def showRunProgress(self, run_dir):
        """ Show how far the chosen run is, and the ranges of its parameters.

        Arguments:
            run_dir: [str] Path to the folder of the run, None if there is none.
        """

        # Import them here, as they import the GUI
        from wmpl.Dynesty.FitProgress import HISTORY_FILE, readHistory
        from wmpl.Dynesty.FitRun import ACTIVE_STATES, describeTime, summarizeRecord

        status = self.run_status or {'state': None}
        active = status['state'] in ACTIVE_STATES
        progress = 1.0 if 'result' in status else status.get('progress')

        # The bar moves without a value while the time is not known
        unknown = active and (progress is None)
        self.run_bar.setRange(0, 0 if unknown else 100)
        self.run_bar.setValue(0 if progress is None else int(round(100*progress)))
        self.run_bar.setTextVisible((status['state'] is not None) and (not unknown))

        phase = {'starting': "Starting", 'plotting': "Making the plots", 'finished': "Finished", 'stopped': \
            "Stopped", 'failed': "Failed"}.get(status['state'], "Final samples" if status.get('explored') \
            else "Search")
        self.run_bar.setFormat("{:s}{:s}".format(phase, ", %p%" if progress is not None else ""))
        self.run_time_label.setText(describeTime(status))

        # Read the history only if it has changed, and keep it if it cannot be read now
        try:
            version = (run_dir, os.stat(os.path.join(run_dir or "", HISTORY_FILE)).st_mtime_ns)
        except OSError:
            version = (run_dir, None)

        if version != self.records_version:
            records = readHistory(run_dir) if version[1] is not None else []
            if records or (run_dir != self.records_version[0]):
                self.run_records, self.records_version = records, version

        # Take the values so far until there is a result
        summary = status.get('result')
        preliminary = (summary is None) and bool(self.run_records)
        if preliminary:
            summary = summarizeRecord(self.run_records[-1])

        self.run_table.showRun(run_dir, summary, preliminary=preliminary)
        self.live_plots.showRun(self.run_table.run_parameters, self.run_records, finished=('result' in \
            status))

        self.placeTable()



    def placeTable(self):
        """ Give the table of the run the width which it needs, unless the user has moved the border. The
            values of the start are only shown if there is enough space for the plots.
        """

        width = self.run_splitter.width() - self.run_splitter.handleWidth()
        needed_width = self.run_table.neededWidth()
        if ((width, needed_width) == self.table_widths) or (self.step != STEP_FIT) or (not self.isVisible()):
            return None

        self.table_widths = (width, needed_width)
        if needed_width > FULL_TABLE_PART*width:
            needed_width = min(self.run_table.neededWidth(with_start=False), int(TABLE_PART*width))

        self.run_splitter.setSizes([needed_width, width - needed_width])



    def updateRunButtons(self):
        """ Turn on the buttons of the runs which can be used now. """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.FitRun import ACTIVE_STATES

        fitting = self.fit_thread is not None
        clicked = self.click_timer.isActive()
        status = self.run_status or {'state': None}
        active = status['state'] in ACTIVE_STATES

        self.run_button.setText("Start" if self.run_status is None else "New run")
        self.run_button.setEnabled((self.gui.usg_data is None) and (not fitting) and (not clicked))

        self.stop_run_button.setText("Resume" if status['state'] in ('stopped', 'failed') else "Stop")
        self.stop_run_button.setToolTip("Stop the run, which can be resumed later" if active else \
            "Go on with the run, with the number of processes of step 3")
        self.stop_run_button.setEnabled((not clicked) and ((active and (status['state'] != 'plotting') \
            and (not status['stopping'])) or (status['state'] in ('stopped', 'failed'))))

        self.show_run_button.setText("Show the result" if 'result' in status else "Show the best so far")
        self.show_run_button.setEnabled((('result' in status) or bool(self.run_records)) and (not fitting))
        self.run_folder_button.setEnabled(self.run_status is not None)
        self.markNextButton()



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
            [str] The data, the stations, the heights, the live points, and the typed frame rates and the
                changed priors.
        """

        obs = problem.obs
        stations = [(name, shortStationNames(getattr(obs, 'stations_' + name).tolist())) \
            for name in obs.fit_data]

        text = "It fits {:s}, with {:d} live points.".format(self.describeData(stations, \
            obs.height_window), n_live)

        # Name the typed frame rates and the priors, as the others are always the same for the same start
        frame_rates = ["{:s} {:.4g}".format(key[1], fps) for key, fps in obs.frame_rates \
            if (key in self.typed_frame_rates) and ('lum' in obs.fit_data)]
        if frame_rates:
            text += " Typed frames/s: {:s}.".format(", ".join(frame_rates))

        priors = ["{:s} {:s}".format(parameter.fullLabel(), parameter.describePrior()) for parameter in \
            self.chosenParameters() if not parameter.hasUsualPrior()]
        if priors:
            text += " Changed priors: {:s}.".format("; ".join(priors))

        if self.noise_box.currentData() is not None:
            text += " Noise of the light curve: {:s}.".format(self.noise_box.currentText().lower())

        if self.pick_box.value() != PICK_POSITION:
            text += " Position in the frames: {:g}.".format(self.pick_box.value())

        return text



    def describeData(self, stations, height_window):
        """ Describe which points are fitted.

        Arguments:
            stations: [list of tuple] 'lum' or 'lag' and the names of the stations.
            height_window: [tuple of float] Lowest and highest height of the points (m), None for all heights.

        Return:
            [str] The description.
        """

        fitted = ["the {:s} of {:s}".format({'lum': "light curve", 'lag': "lag"}[name], ", ".join(names)) \
            for name, names in stations]

        heights = "at all heights"
        if height_window is not None:
            heights = " and ".join(["{:s} {:g} km".format(side, height/1000) for side, height in \
                zip(("above", "below"), height_window) if np.isfinite(height)])

        return "{:s}, {:s}".format(" and ".join(fitted), heights)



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
        """ Show the result of the chosen run, or its best solution so far, as a fit which was not accepted
            yet.
        """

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

        self.shown_run = self.selectedRun() if 'result' in self.run_status else None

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

        # Another step only shows what to do
        text = "The best solution {:s} is shown in the plots of the GUI. Click Accept to take it, or " \
            "Revert to go back.".format("of the run" if 'result' in self.run_status else "so far")

        lines = []
        if ('result' not in self.run_status) and (result.log_likelihood < result.start_log_likelihood):
            lines.append("It is still worse than the start of the run.")
        if result.at_limit:
            lines.append("The red ranges reach a limit of the values which were allowed, so the " \
                "observations do not limit these parameters there.")
        if result.repeats_prior:
            lines.append("The ranges with (prior) are about as wide as 95% of what was allowed, so the " \
                "fitted data say nothing new about these parameters.")
        if result.lowered:
            lines.append(loweredNote("run", result.lowered))
        if result.message:
            lines.append(result.message)

        changes = self.changesSinceStart()
        if changes:
            lines.append("Differences from the GUI:")
            lines += ["- {:s}".format(change) for change in changes[:MAX_CHANGES]]
            if len(changes) > MAX_CHANGES:
                lines.append("- and {:d} more, which are listed by Accept".format(len(changes) \
                    - MAX_CHANGES))

        self.showMessage(text, notes=lines)
        self.updateButtons()



    ### Window ###

    def showMessage(self, text, error=False, notes=()):
        """ Show a message below the steps.

        Arguments:
            text: [str] The message.

        Keyword arguments:
            error: [bool] Show it in red. False by default.
            notes: [list of str] Lines about a run, which are only shown until another step is opened. Empty
                by default.
        """

        self.message, self.message_notes = text, list(notes)
        self.message_label.setText("\n".join([text] + self.message_notes))
        self.fitMessageArea()
        self.message_label.setStyleSheet("color: {:s}".format(RED_COLOR) if error else "")
        self.updateSteps()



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

        self.fit_button.setText("Stop" if running else "Improve the start (seconds)")
        self.fit_button.setToolTip("End the fit and keep the best values so far" if running else \
            "Find the best values of the ticked parameters, starting from the values in the GUI.\nThe " \
            "result can be accepted as a better start of the run.")
        stopping = running and self.fit_thread.stop_event.is_set()
        self.fit_button.setEnabled((self.gui.usg_data is None) and (not stopping))
        self.fit_button.setStyleSheet("background-color: {:s}; color: black".format(STOP_COLOR) if running \
            else "")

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

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.FitRun import ACTIVE_STATES

        QDialog.showEvent(self, event)

        self.gui.showFitCandidate(self.candidate_sim)

        # Find the runs which were started before, and show the one which is running
        self.updateRuns()
        self.run_timer.start()
        if (self.run_status is not None) and (self.run_status['state'] in ACTIVE_STATES):
            self.goToStep(STEP_FIT)

        self.showHeights()



    def reject(self):
        """ Stop a running fit and hide the result when the window is closed. """

        self.endFit()
        QDialog.reject(self)

        self.gui.showFitCandidate(None)
        self.showHeights()
