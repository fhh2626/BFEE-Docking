import csv
import importlib.util
import json
import pathlib
import sys
import traceback
from PySide6.QtGui import QIntValidator
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QCheckBox,
    QGroupBox, QDoubleSpinBox, QComboBox, QProgressBar, QFileDialog, QMessageBox, QSizePolicy
)
from PySide6.QtCore import QObject, QCoreApplication, QLocale, QProcess, QProcessEnvironment, QSignalBlocker, QThread, QTimer, Qt, Signal, Slot

from .. import docking
from ..optimizer_policy import (
    BACKEND_REGISTRY_PROBE, CAPABILITY_PROBE_SCRIPT, DEFAULT_GLOBAL, FALLBACK_GLOBAL,
    GUI_GLOBAL_CAPABILITIES, GlobalCapabilities, LOCAL_OPTIMIZER_UNAVAILABLE,
)

_SERVER_ONLY = frozenset(('DSDP', 'gnina'))
_SERVER_CAPABLE = _SERVER_ONLY | {docking.DEFAULT_ENGINE}

# Optional overrides keyed by (engine, global optimizer). Omitted values use the
# common defaults below or the optimizer's declared default for niches.
_DEFAULT_SEARCH_PROFILE = {'exhaustiveness': 32, 'search_steps': docking.DEFAULT_SEARCH_STEPS}
_SEARCH_PROFILE_OVERRIDES = {
    ('DSDP', None): {'exhaustiveness': 384},
    (docking.DEFAULT_ENGINE, 'pso'): {'exhaustiveness': 640, 'search_steps': 3000, 'niches': 16},
    (docking.DEFAULT_ENGINE, 'shade_cmaes'): {'exhaustiveness': 640, 'search_steps': 3000, 'niches': 16},
}


def _positive_int_edit():
    field = QLineEdit()
    validator = QIntValidator(1, 2_147_483_647, field)
    locale = QLocale.c()
    locale.setNumberOptions(QLocale.RejectGroupSeparator)
    validator.setLocale(locale)
    field.setValidator(validator)
    field.setMaximumWidth(80)
    return field


_GRADIENT_PROBE_TIMEOUT_MS = 30000
_GRADIENT_PROBE_SCRIPT = CAPABILITY_PROBE_SCRIPT % (
    'from pydock.scoring import scoring_supports_gradients\n'
    '        answer = scoring_supports_gradients(sys.argv[1])')
_OPTIMIZER_PROBE_SCRIPT = CAPABILITY_PROBE_SCRIPT % (
    'from dataclasses import asdict\n'
    '        from bfee_docking.optimizer_policy import describe_gui_global\n'
    '        answer = asdict(describe_gui_global(sys.argv[1]))')
_LOCAL_GRADIENT_PROBE_SCRIPT = CAPABILITY_PROBE_SCRIPT % (
    'from bfee_docking.optimizer_policy import local_requires_gradients\n'
    '        answer = local_requires_gradients(sys.argv[1])')


def _stop_gradient_probes(probes):
    # QProcess destruction can emit finished while its Python wrapper is already invalid.
    for process in probes:
        process.blockSignals(True)
        process.close()  # Kill and reap before Qt destroys the object or stops its event loop.
        process.deleteLater()
    probes.clear()


class _BackendRegistryDiscovery(QObject):
    finished = Signal()

    def __init__(self, app):
        super().__init__(app)
        self._probes = probes = {}
        self.destroyed.connect(lambda: _stop_gradient_probes(probes))
        app.aboutToQuit.connect(self.stop)
        DockingTab._start_backend_probe(self, self._probes, ('registry', None), BACKEND_REGISTRY_PROBE, self._complete)

    @property
    def pending(self):
        return bool(self._probes)

    def _complete(self, answer, reason):
        docking.set_backend_catalog(answer)
        self.finished.emit()

    @Slot()
    def stop(self):
        _stop_gradient_probes(self._probes)


class DockingWorker(QThread):
    """Worker thread for running docking in background with progress updates."""
    progress_updated = Signal(int, int)  # (current, total)
    docking_finished = Signal(list)  # docking results
    docking_error = Signal(str)  # error message
    
    def __init__(self, docking_instance):
        super().__init__()
        self.docking_instance = docking_instance
    
    def run(self):
        """Run docking in background thread using Docking.run_docking."""
        try:
            # Relay progress updates from Docking class to GUI signals
            def progress_callback(current, total):
                self.progress_updated.emit(current, total)

            # Execution
            # Get results
            # The docking instance stores results internally, but run_docking also returns them.
            results = self.docking_instance.run_docking(progress_callback=progress_callback)
            
            # Emit completion
            self.docking_finished.emit(results)
            
        except Exception as e:
            traceback.print_exc()
            self.docking_error.emit(str(e))

class DockingTab(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self._flexible_residues_need_review = False
        self._previous_engine = None
        self._engine_scoring = {}
        self._search_profile = None
        self._gradient_cache = dict.fromkeys(docking.PYDOCK_VINA_SCORERS, True)  # Backend's built-in Vina family.
        self._local_gradient_cache = {'bfgs': True}
        self._gradient_probes = probes = {}
        self.destroyed.connect(lambda: _stop_gradient_probes(probes))
        QCoreApplication.instance().aboutToQuit.connect(self._on_app_quit)
        self._has_backend = all(importlib.util.find_spec(name) is not None for name in ('pydock', 'torch'))
        self._global_capabilities = {} if self._has_backend else GUI_GLOBAL_CAPABILITIES.copy()
        self._preferred_global = DEFAULT_GLOBAL
        self._preferred_local = 'bfgs'
        self._scorer_ready = True
        self._setup_ui()
        self._discover_backend_options()

    def _setup_ui(self):
        main_layout = QVBoxLayout(self)
        
        # Create GroupBox for Docking
        docking_group = QGroupBox("Docking")
        layout = QVBoxLayout(docking_group)
        
        # Single row: All docking parameters centered
        # Row 1: Basic numeric parameters
        row1_layout = QHBoxLayout()
        row1_layout.addStretch()
        
        self._exhaustiveness_label = QLabel("Exhaustiveness:")
        row1_layout.addWidget(self._exhaustiveness_label)
        self._exhaustiveness_input = _positive_int_edit()
        row1_layout.addWidget(self._exhaustiveness_input)
        
        row1_layout.addWidget(QLabel("Number of Modes:"))
        self._num_modes_input = QDoubleSpinBox()
        self._num_modes_input.setRange(1, 100)
        self._num_modes_input.setValue(10)
        self._num_modes_input.setDecimals(0)
        self._num_modes_input.setMaximumWidth(80)
        row1_layout.addWidget(self._num_modes_input)
        
        row1_layout.addWidget(QLabel("Energy Range:"))
        self._energy_range_input = QDoubleSpinBox()
        self._energy_range_input.setRange(1.0, 10.0)
        self._energy_range_input.setValue(3.0)
        self._energy_range_input.setSingleStep(0.1)
        self._energy_range_input.setDecimals(1)
        self._energy_range_input.setMaximumWidth(80)
        row1_layout.addWidget(self._energy_range_input)
        
        row1_layout.addStretch()
        layout.addLayout(row1_layout)
        
        # Row 2: Engine and Scoring
        row2_layout = QHBoxLayout()
        row2_layout.addStretch()
        
        row2_layout.addWidget(QLabel("Engine:"))
        self._engine_combo = QComboBox()
        for engine in docking.DOCKING_ENGINES:
            label = "BFEE-Docking-Backend" if engine == docking.DEFAULT_ENGINE else engine
            self._engine_combo.addItem(label, engine)
        initial_engine = docking.DEFAULT_ENGINE if self._has_backend else 'smina'
        self._engine_combo.setCurrentIndex(self._engine_combo.findData(initial_engine))
        self._engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        row2_layout.addWidget(self._engine_combo)
        
        self._scoring_label = QLabel("Scoring Function:")
        row2_layout.addWidget(self._scoring_label)
        self._scoring_combo = QComboBox()
        row2_layout.addWidget(self._scoring_combo)
        
        row2_layout.addWidget(QLabel("Flexible Residues:"))
        self._flexible_residues_input = QLineEdit()
        self._flexible_residues_input.setPlaceholderText("e.g. A:45,A:82,B:120")
        self._flexible_residues_input.setMaximumWidth(180)
        self._flexible_residues_input.textChanged.connect(self._clear_flexible_residue_review)
        row2_layout.addWidget(self._flexible_residues_input)
        
        row2_layout.addStretch()
        layout.addLayout(row2_layout)
        
        self._backend_options = QWidget()
        backend_layout = QVBoxLayout(self._backend_options)
        backend_layout.setContentsMargins(0, 0, 0, 0)
        opt_layout = QHBoxLayout()
        backend_layout.addLayout(opt_layout)
        opt_layout.addStretch()
        opt_layout.addWidget(QLabel("BFEE-Docking Backend Options:"))
        opt_layout.addWidget(QLabel("Global Optimization:"))
        self._global_optimizer_combo = QComboBox()
        self._populate_global_optimizers()
        opt_layout.addWidget(self._global_optimizer_combo)
        opt_layout.addWidget(QLabel("Local Optimization:"))
        self._local_optimizer_combo = QComboBox()
        self._update_local_optimizer_options()
        opt_layout.addWidget(self._local_optimizer_combo)
        opt_layout.addStretch()

        steps_layout = QHBoxLayout()
        steps_layout.addStretch()
        self._search_steps_label = QLabel("Search Steps:")
        steps_layout.addWidget(self._search_steps_label)
        self._search_steps_input = _positive_int_edit()
        self._search_steps_input.setToolTip("Search iteration budget for the selected global optimizer.")
        steps_layout.addWidget(self._search_steps_input)
        self._sub_swarms_label = QLabel("Sub-swarms:")
        self._sub_swarms_input = _positive_int_edit()
        self._sub_swarms_input.setToolTip("Requested PSO sub-swarms. The backend may use fewer if the particle count is too low.")
        steps_layout.addWidget(self._sub_swarms_label)
        steps_layout.addWidget(self._sub_swarms_input)
        steps_layout.addWidget(QLabel("Compute Device:"))
        self._device_combo = QComboBox()
        self._device_combo.addItem('CPU', 'cpu')
        self._device_combo.addItem('GPU', 'cuda')
        self._device_combo.setToolTip('CPU prefers a physical core count when available. GPU selects the CUDA device with the most total memory.')
        steps_layout.addWidget(self._device_combo)
        steps_layout.addStretch()
        backend_layout.addLayout(steps_layout)

        rescore_layout = QHBoxLayout()
        rescore_layout.addStretch()
        self._rescoring_check = QCheckBox('Rescoring')
        self._rescoring_check.setToolTip('Use a separate function for final pose scoring and ranking.')
        self._rescoring_label = QLabel('Rescoring Function:')
        self._rescoring_combo = QComboBox()
        self._populate_scoring_options(self._rescoring_combo, docking.DEFAULT_ENGINE, 'vina')
        for widget in (self._rescoring_label, self._rescoring_combo):
            widget.setEnabled(False)
            self._rescoring_check.toggled.connect(widget.setEnabled)
        for widget in (self._rescoring_check, self._rescoring_label, self._rescoring_combo):
            rescore_layout.addWidget(widget)
        rescore_layout.addStretch()
        backend_layout.addLayout(rescore_layout)
        layout.addWidget(self._backend_options)
        self._gradient_note = QLabel()
        self._gradient_note.setTextFormat(Qt.PlainText)
        self._gradient_note.setWordWrap(True)
        self._gradient_note.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        layout.addWidget(self._gradient_note)

        # GNINA-specific options
        row3_layout = QHBoxLayout()
        row3_layout.addStretch()
        
        self._cnn_mode_label = QLabel("CNN Mode (GNINA):")
        row3_layout.addWidget(self._cnn_mode_label)
        self._cnn_mode_combo = QComboBox()
        self._cnn_mode_combo.addItems(["none", "rescore", "refinement", "all"])
        self._cnn_mode_combo.setCurrentText("rescore")  # Default to rescore
        self._cnn_mode_combo.setMaximumWidth(120)
        self._cnn_mode_combo.setEnabled(False)  # Disabled by default, enabled only for gnina
        row3_layout.addWidget(self._cnn_mode_combo)
        
        row3_layout.addStretch()
        layout.addLayout(row3_layout)
        
        # Button row: Start Docking button
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        
        self._start_docking_btn = QPushButton("Start Docking")
        self._start_docking_btn.clicked.connect(self.start_docking)
        button_layout.addWidget(self._start_docking_btn)

        self._generate_server_inputs_btn = QPushButton("Generate Server Inputs")
        self._generate_server_inputs_btn.clicked.connect(self.generate_server_inputs)
        button_layout.addWidget(self._generate_server_inputs_btn)

        self._load_results_btn = QPushButton("Import Server Results")
        self._load_results_btn.clicked.connect(self.load_results)
        button_layout.addWidget(self._load_results_btn)
        
        button_layout.addStretch()
        layout.addLayout(button_layout)
        
        # Progress bar row
        self._docking_progress = QProgressBar()
        self._docking_progress.setMinimum(0)
        self._docking_progress.setMaximum(100)
        self._docking_progress.setValue(0)
        self._docking_progress.setFormat("0% (0/0 ligands)")
        layout.addWidget(self._docking_progress)
        
        # Add GroupBox to main layout
        main_layout.addWidget(docking_group)
        main_layout.addStretch()
        
        # Initialize the enabled/disabled state based on default engine
        self._scoring_combo.currentTextChanged.connect(self._refresh_scorer)
        self._global_optimizer_combo.currentIndexChanged.connect(self._on_global_optimizer_changed)
        self._local_optimizer_combo.currentIndexChanged.connect(self._on_local_optimizer_changed)
        self._on_engine_changed()

    def _populate_global_optimizers(self):
        combo = self._global_optimizer_combo
        builtins = docking.pydock_registered_names('global_optimizers')
        labels = {'pso': 'PSO', 'monte_carlo': 'Monte Carlo', 'shade_cmaes': 'SHADE/CMA-ES'}
        previous = combo.currentData() or self._preferred_global
        with QSignalBlocker(combo):
            combo.clear()
            for name in docking.backend_options('global_optimizers', builtins):
                label = labels.get(name, name) if name in builtins else f'{name} (plugin)'
                combo.addItem(label, name)
            index = combo.findData(previous)
            combo.setCurrentIndex(index if index >= 0 else 0)
        if combo.findData(self._preferred_global) < 0:
            self._preferred_global = combo.currentData()
        excluded = docking.ambiguous_backend_plugins('global_optimizers', builtins)
        combo.setToolTip('Unavailable (multiple installed PyDock providers): ' + ', '.join(excluded) if excluded else '')

    def _update_local_optimizer_options(self):
        group = 'local_optimizers'
        builtins = docking.pydock_registered_names(group)
        labels = {'bfgs': 'BFGS', 'trust_sr1': 'Trust-Region SR1'}
        self._local_optimizer_labels = {
            name: labels.get(name, name) if name in builtins else f'{name} (plugin)'
            for name in docking.backend_options(group, builtins)
        }
        excluded = docking.ambiguous_backend_plugins(group, builtins)
        self._local_optimizer_combo.setToolTip(
            'Unavailable (multiple installed PyDock providers): ' + ', '.join(excluded) if excluded else '')

    def _populate_scoring_options(self, combo, engine, preferred):
        choices = docking.scoring_options(engine)
        with QSignalBlocker(combo):
            combo.clear()
            combo.addItems(choices)
            combo.setCurrentText(preferred if preferred in choices else choices[0])
        excluded = (docking.ambiguous_backend_plugins('scorers', docking.pydock_registered_names('scorers'))
                    if engine == docking.DEFAULT_ENGINE else ())
        combo.setToolTip('Unavailable (multiple installed PyDock providers): ' + ', '.join(excluded) if excluded else '')
        return len(choices) > 1

    def _discover_backend_options(self):
        if docking.has_backend_catalog() or not self._has_backend:
            return

        app = QCoreApplication.instance()
        discovery = getattr(app, '_bfee_backend_registry_discovery', None)
        if discovery is None:
            discovery = app._bfee_backend_registry_discovery = _BackendRegistryDiscovery(app)
        discovery.finished.connect(self._on_backend_registry_finished)

    @Slot()
    def _on_backend_registry_finished(self):
        self._populate_global_optimizers()
        self._update_local_optimizer_options()
        has_choices = self._populate_scoring_options(self._scoring_combo, self._engine_combo.currentData(),
                                                     self._scoring_combo.currentText())
        self._scoring_combo.setEnabled(has_choices)
        self._scoring_label.setEnabled(has_choices)
        self._populate_scoring_options(self._rescoring_combo, docking.DEFAULT_ENGINE,
                                       self._rescoring_combo.currentText())
        self._refresh_scorer()

    def _on_global_optimizer_changed(self):
        self._preferred_global = self._global_optimizer_combo.currentData()
        self._refresh_scorer()

    def _on_local_optimizer_changed(self):
        self._preferred_local = self._local_optimizer_combo.currentData()
        self._refresh_scorer()

    def _search_fields(self):
        return (
            ('exhaustiveness', self._exhaustiveness_label, self._exhaustiveness_input),
            ('search_steps', self._search_steps_label, self._search_steps_input),
            ('niches', self._sub_swarms_label, self._sub_swarms_input),
        )

    def _search_parameters(self, engine, optimizer):
        if engine != docking.DEFAULT_ENGINE:
            return ('exhaustiveness',)
        caps = self._global_capabilities.get(optimizer)
        return (caps.supported_search_parameters or ()) if caps is not None else ()

    def _update_search_profile(self):
        engine = self._engine_combo.currentData()
        optimizer = self._global_optimizer_combo.currentData() if engine == docking.DEFAULT_ENGINE else None
        key = (engine, optimizer)
        caps = self._global_capabilities.get(optimizer)
        parameters = self._search_parameters(engine, optimizer)
        fields = self._search_fields()
        # A pending capability probe can still switch the optimizer and its preset.
        for name, label, field in fields:
            enabled = self._scorer_ready and name in parameters
            label.setEnabled(enabled)
            field.setEnabled(enabled)
        if self._scorer_ready and key != self._search_profile:
            self._search_profile = key
            defaults = {**_DEFAULT_SEARCH_PROFILE, **_SEARCH_PROFILE_OVERRIDES.get(key, {})}
            if 'niches' in parameters:
                defaults.setdefault('niches', caps.default_niches)
            for name, _, field in fields:
                field.setText(str(defaults[name]) if name in parameters else '')

    def _on_app_quit(self):
        _stop_gradient_probes(self._gradient_probes)

    def _refresh_scorer(self):
        scorer = self._scoring_combo.currentText()
        backend = self._engine_combo.currentData() == docking.DEFAULT_ENGINE
        has_gradients = self._gradient_cache.get(scorer)
        target = None
        if backend and not self._has_backend and scorer in docking.PYDOCK_VINA_SCORERS:
            has_gradients = True
        if backend:
            caps = self._global_capabilities.get(self._preferred_global)
            if has_gradients is None:
                target = ('scorer', scorer)
            elif caps is None:
                target = ('optimizer', self._preferred_global)
            elif not has_gradients and any(name not in self._local_gradient_cache
                                           for name in self._local_optimizer_labels):
                target = ('local', next(
                    name for name in self._local_optimizer_labels if name not in self._local_gradient_cache))
            else:
                local_capabilities = {name: self._local_gradient_cache.get(name)
                                      for name in self._local_optimizer_labels}
                current_choices = caps.local_choices(has_gradients, local_capabilities)
                if self._preferred_global == 'monte_carlo':
                    current_choices = tuple(name for name in current_choices if name == 'bfgs')
                if (not current_choices and FALLBACK_GLOBAL not in self._global_capabilities
                        and self._global_optimizer_combo.findData(FALLBACK_GLOBAL) >= 0):
                    target = ('optimizer', FALLBACK_GLOBAL)
        probes = self._gradient_probes
        for process, pending in list(probes.items()):
            if pending is not None and pending != target:
                probes[process] = None  # Keep tracking it for teardown until it exits.
                process.kill()
        if target is None:
            self._apply_compatibility(has_gradients if backend else True)
            return
        kind, name = target
        check = {'scorer': 'gradients', 'local': 'gradient requirements', 'optimizer': 'optimizer capabilities'}[kind]
        self._apply_compatibility(None, f'Checking {check} for {name}…', allow_global=kind == 'optimizer')
        if target in probes.values():
            return
        def completed(answer, reason):
            if kind == 'scorer' and isinstance(answer, bool):
                self._gradient_cache[name] = answer
            elif kind == 'local' and isinstance(answer, bool):
                self._local_gradient_cache[name] = answer
            elif kind == 'optimizer' and isinstance(answer, dict):
                try:
                    self._global_capabilities[name] = GlobalCapabilities(**answer)
                except (TypeError, ValueError) as exc:
                    reason = str(exc)
            cache = {'scorer': self._gradient_cache, 'local': self._local_gradient_cache,
                     'optimizer': self._global_capabilities}[kind]
            if kind == 'local' and name not in cache:
                # A broken optional refinement plugin must not block standalone search or
                # other local optimizers. Treat it as unavailable and leave it out.
                cache[name] = LOCAL_OPTIMIZER_UNAVAILABLE
            if name not in cache:
                self._apply_compatibility(None, f'Cannot check {check} for {name}: {reason or "No valid capability response."}',
                                          allow_global=kind == 'optimizer')
            else:
                self._refresh_scorer()

        script = {'scorer': _GRADIENT_PROBE_SCRIPT, 'local': _LOCAL_GRADIENT_PROBE_SCRIPT,
                  'optimizer': _OPTIMIZER_PROBE_SCRIPT}[kind]
        self._start_backend_probe(self, probes, target, script, completed)

    @staticmethod
    def _start_backend_probe(owner, probes, target, script, completed):
        # Keep backend imports off the UI thread and out of the GUI process.
        process = QProcess(owner)
        probes[process] = target
        process.setStandardErrorFile(QProcess.nullDevice())
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert('PYTHONIOENCODING', 'utf-8')
        process.setProcessEnvironment(environment)
        timer = QTimer(process)
        timer.setSingleShot(True)
        timed_out = False

        def finish(answer, reason=''):
            active = probes.pop(process, None) == target
            timer.stop()
            process.deleteLater()
            if active:
                completed(answer, reason)

        def finished(code, status):
            if timed_out:
                finish(None, 'Capability check timed out.')
                return
            try:
                answer = json.loads(bytes(process.readAllStandardOutput()))
            except (ValueError, UnicodeError):
                answer = None
            if isinstance(answer, str):
                finish(None, answer[:240])
            elif status == QProcess.NormalExit and code == 0:
                finish(answer)
            else:
                finish(None, f'No valid capability response (exit code {code}).')

        def timeout():
            nonlocal timed_out
            timed_out = True
            process.kill()

        def started():
            if timed_out or probes.get(process) is None:
                process.kill()

        process.started.connect(started)
        process.finished.connect(finished)
        process.errorOccurred.connect(lambda err: finish(None, process.errorString()) if err == QProcess.FailedToStart else None)
        timer.timeout.connect(timeout)
        timer.start(_GRADIENT_PROBE_TIMEOUT_MS)
        process.start(sys.executable, ['-c', script, *([target[1]] if target[1] is not None else [])])

    def _apply_compatibility(self, has_gradients, note='', *, allow_global=False):
        global_combo, local_combo = self._global_optimizer_combo, self._local_optimizer_combo
        ready = has_gradients is not None
        if ready and self._engine_combo.currentData() == docking.DEFAULT_ENGINE:
            if self._preferred_global not in self._global_capabilities:
                self._apply_compatibility(None, 'Optimizer capabilities are not available.', allow_global=True)
                return
            local_capabilities = {name: self._local_gradient_cache.get(name)
                                  for name in self._local_optimizer_labels}
            choices = {name: caps.local_choices(has_gradients, local_capabilities)
                       for name, caps in self._global_capabilities.items()}
            if 'monte_carlo' in choices:
                choices['monte_carlo'] = tuple(name for name in choices['monte_carlo'] if name == 'bfgs')
            wanted = self._preferred_global
            effective = wanted if choices[wanted] else FALLBACK_GLOBAL
            allowed = choices.get(effective, ())
            if global_combo.findData(effective) < 0 or not allowed:
                self._apply_compatibility(None, 'No compatible fallback optimizer is available.', allow_global=True)
                return
            local = self._global_capabilities[effective].choose_local(self._preferred_local, allowed)
            # Block signals so a compatibility fallback never replaces the user's preferences.
            with QSignalBlocker(global_combo), QSignalBlocker(local_combo):
                selectable = 0
                for i in range(global_combo.count()):
                    name = global_combo.itemData(i)
                    enabled = name not in choices or bool(choices[name])
                    global_combo.model().item(i).setEnabled(enabled)
                    selectable += enabled
                global_combo.setCurrentIndex(global_combo.findData(effective))
                local_combo.clear()
                for name in allowed:
                    local_combo.addItem('None' if name is None else self._local_optimizer_labels.get(name, name), name)
                local_combo.setCurrentIndex(allowed.index(local))
            global_combo.setEnabled(selectable > 1)
            local_combo.setEnabled(len(allowed) > 1)
            if not has_gradients:
                note = ('This scoring function has no coordinate gradients. Only gradient-free local optimizers are available.'
                        if any(name is not None for name in allowed) else
                        'This scoring function has no coordinate gradients. Local optimization is unavailable.')
            if effective != wanted:
                note += (' ' if note else '') + f'Using {global_combo.currentText()} because the selected optimizer is incompatible.'
        else:
            if ready:
                # Other engines manage optimization internally. Keep the user's PyDock preferences.
                with QSignalBlocker(global_combo), QSignalBlocker(local_combo):
                    global_combo.setCurrentIndex(-1)
                    local_combo.setCurrentIndex(-1)
            elif global_combo.currentIndex() < 0:
                # Show the requested optimizer while its capabilities are being checked.
                with QSignalBlocker(global_combo):
                    global_combo.setCurrentIndex(global_combo.findData(self._preferred_global))
            global_combo.setEnabled(allow_global)
            local_combo.setEnabled(False)
        self._gradient_note.setText(note)
        self._gradient_note.setVisible(bool(note))
        self._scorer_ready = ready
        self._update_search_profile()
        self._update_action_buttons()

    def _update_action_buttons(self):
        idle = self.main_window._docking_worker is None
        engine = self._engine_combo.currentData()
        self._start_docking_btn.setEnabled(idle and engine not in _SERVER_ONLY and self._scorer_ready)
        self._generate_server_inputs_btn.setEnabled(idle and engine in _SERVER_CAPABLE and self._scorer_ready)
        self._load_results_btn.setEnabled(idle and engine in _SERVER_CAPABLE)

    def _on_engine_changed(self):
        """Handle engine selection changes."""
        engine_name = self._engine_combo.currentData()
        if self._previous_engine is not None:
            self._engine_scoring[self._previous_engine] = self._scoring_combo.currentText()
        scoring = self._engine_scoring.get(engine_name, 'vina')
        has_choices = self._populate_scoring_options(self._scoring_combo, engine_name, scoring)
        self._scoring_combo.setEnabled(has_choices)
        self._scoring_label.setEnabled(has_choices)
        self._previous_engine = engine_name
        self._backend_options.setEnabled(engine_name == docking.DEFAULT_ENGINE)
        self._refresh_scorer()
        
        # Disable Energy Range for DSDP and gnina
        if engine_name in _SERVER_ONLY:
            self._energy_range_input.setEnabled(False)
        else:
            self._energy_range_input.setEnabled(True)
        
        self._flexible_residues_input.setEnabled(engine_name in docking.FLEXIBLE_ENGINES)
            
        # CNN mode is only available for gnina
        self._cnn_mode_combo.setEnabled(engine_name == 'gnina')
        self._cnn_mode_label.setEnabled(engine_name == 'gnina')
            
    def mark_flexible_residues_for_review(self):
        if self._flexible_residues_input.text().strip():
            self._flexible_residues_need_review = True
            self._flexible_residues_input.setToolTip("Verify these residues for the new redocking box.")

    def _clear_flexible_residue_review(self):
        self._flexible_residues_need_review = False
        self._flexible_residues_input.setToolTip("")

    def start_docking(self):
        """Start a local docking run."""
        self._prepare_job(for_server=False)

    def generate_server_inputs(self):
        """Write a server job package without starting a local worker."""
        self._prepare_job(for_server=True)

    def _prepare_job(self, *, for_server):
        engine = self._engine_combo.currentData()
        if self.main_window._docking_worker is not None or not self._scorer_ready:
            return
        if (for_server and engine not in _SERVER_CAPABLE) or (not for_server and engine in _SERVER_ONLY):
            return
        try:
            # Validate output directory
            if not self.main_window._output_directory:
                self.main_window._show_warning("Error", "Please select an output directory first.")
                return
            
            # Validate protein parser and PDBQT
            if not self.main_window._protein_parser:
                self.main_window._show_warning("Error", "Please process the protein first (Protein tab).")
                return
            
            protein_pdbqt = self.main_window._protein_parser.get_generated_pdbqt_path()
            if not protein_pdbqt:
                self.main_window._show_warning("Error", "Protein PDBQT file not found. Please process the protein first.")
                return
            
            # Validate ligand processing results
            if not self.main_window._ligand_pdbqt_files:
                self.main_window._show_warning("Error", "No ligand PDBQT files found. Please process ligands first (Ligand tab).")
                return
            
            if not self.main_window._ligand_smiles_list:
                self.main_window._show_warning("Error", "No ligand SMILES found. Please process ligands first.")
                return
            
            # Validate PDBQT and SMILES counts match
            if len(self.main_window._ligand_pdbqt_files) != len(self.main_window._ligand_smiles_list):
                self.main_window._show_warning("Error", 
                    f"Ligand data mismatch: {len(self.main_window._ligand_pdbqt_files)} PDBQT files but "
                    f"{len(self.main_window._ligand_smiles_list)} SMILES. Please re-process ligands.")
                return
            
            # Validate docking range
            docking_range = self.main_window._protein_parser.get_generated_docking_range()
            if not docking_range:
                self.main_window._show_warning("Error", 
                    "Docking range not set. Please select a docking region mode in Protein tab.")
                return
            
            scoring = self._scoring_combo.currentText()
            optimizer = self._global_optimizer_combo.currentData() if engine == docking.DEFAULT_ENGINE else None
            parameters = self._search_parameters(engine, optimizer)
            overrides = {}
            for name, label, field in self._search_fields():
                if name not in parameters:
                    continue
                if not field.hasAcceptableInput():
                    self.main_window._show_warning('Error', f'{label.text().rstrip(":")} must be a positive integer.')
                    field.setFocus()
                    return
                overrides[name] = int(field.text())
            exhaustiveness = overrides.get('exhaustiveness')
            num_modes = int(self._num_modes_input.value())
            energy_range = self._energy_range_input.value()
            backend_params = {}
            if engine == docking.DEFAULT_ENGINE:
                backend_params = dict(global_optimizer=optimizer,
                                      local_optimizer=self._local_optimizer_combo.currentData(),
                                      search_steps=overrides.get('search_steps'),
                                      niches=overrides.get('niches'),
                                      device=self._device_combo.currentData())
                if self._rescoring_check.isChecked():
                    backend_params['rescoring'] = self._rescoring_combo.currentText()
                if for_server:
                    backend_params['server_job'] = True

            flexible_residues = ""
            if engine in docking.FLEXIBLE_ENGINES:
                flexible_residues = self._flexible_residues_input.text().strip()
                if flexible_residues and self._flexible_residues_need_review:
                    answer = QMessageBox.question(
                        self, "Review flexible residues",
                        f"The redocking box changed. Use these flexible residues for the new box?\n\n{flexible_residues}",
                        QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                    )
                    if answer != QMessageBox.Yes:
                        self._flexible_residues_input.setFocus()
                        return
                    self._clear_flexible_residue_review()
            
            # Get CNN scoring mode (only for gnina)
            cnn_scoring = "rescore"  # Default
            if engine == "gnina":
                cnn_scoring = self._cnn_mode_combo.currentText()
            
            # Prepare output directory
            output_dir = pathlib.Path(self.main_window._output_directory)
            result_dir = output_dir / "result"
            result_dir.mkdir(parents=True, exist_ok=True)
            
            # Create Docking object
            print("Creating Docking object...")
            candidate = docking.Docking(
                protein_pdbqt=str(protein_pdbqt),
                ligand_pdbqts=[str(p) for p in self.main_window._ligand_pdbqt_files],
                ligand_smiles=self.main_window._ligand_smiles_list,
                docking_range=docking_range,
                exhaustiveness=exhaustiveness,
                num_modes=num_modes,
                scoring=scoring,
                output_dir=str(result_dir),
                energy_range=energy_range,
                engine=engine,
                flexible_residues=flexible_residues,
                cnn_scoring=cnn_scoring,
                **backend_params,
            )
            
            print("Docking object created")
            print(f"  Protein: {protein_pdbqt}")
            print(f"  Ligands: {len(self.main_window._ligand_pdbqt_files)}")
            print(f"  Exhaustiveness: {exhaustiveness if exhaustiveness is not None else 'backend default'}")
            print(f"  Num modes: {num_modes}")
            print(f"  Scoring: {scoring}")
            print(f"  Energy range: {energy_range}")
            print(f"  Engine: {engine}")
            if engine == docking.DEFAULT_ENGINE:
                print(f"  Compute device requested: {self._device_combo.currentText()}")
            if flexible_residues:
                print(f"  Flexible residues: {flexible_residues}")
            if engine == "gnina":
                print(f"  CNN mode: {cnn_scoring}")
            print(f"  Output: {result_dir}")
            
            if engine == docking.DEFAULT_ENGINE and for_server:
                job_path = candidate.generate_pydock_job_package()
                self.main_window._show_info(
                    'BFEE-Docking-Backend Job Generated',
                    f'Copy this entire folder to the server:\n{job_path}\n\n'
                    'Activate a Python environment with BFEE-Docking-Backend, PyTorch, joblib and any selected plugins. '
                    'For GPU jobs, use a CUDA-enabled PyTorch build.\n'
                    'Run sh run_pydock.sh inside the folder. When finished, copy the folder back, '
                    f"click '{self._load_results_btn.text()}' and select it.",
                )
                return

            # Special handling for DSDP engine
            if engine == "DSDP":
                job_path = candidate.generate_dsdp_job_package()
                self.main_window._show_info(
                    "DSDP Job Generated",
                    f"Job package generated at:\n{job_path}\n\n"
                    "1. Copy this folder to your Linux machine.\n"
                    "2. Run 'sh run_dsdp.sh' inside the folder.\n"
                    "3. When finished, copy the folder back to Windows.\n"
                    f"4. Click '{self._load_results_btn.text()}' and select the copied folder."
                )
                return

            # Special handling for gnina engine
            if engine == "gnina":
                job_path = candidate.generate_gnina_job_package()
                self.main_window._show_info(
                    "Gnina Job Generated",
                    f"Job package generated at:\n{job_path}\n\n"
                    "1. Copy this folder to your Linux machine.\n"
                    "2. Run 'sh run_gnina.sh' inside the folder.\n"
                    "3. When finished, copy the folder back to Windows.\n"
                    f"4. Click '{self._load_results_btn.text()}' and select the copied folder."
                )
                return

            # Initialize progress bar
            total_ligands = len(self.main_window._ligand_pdbqt_files)
            self._docking_progress.setMaximum(total_ligands)
            self._docking_progress.setValue(0)
            self._docking_progress.setFormat(f"0% (0/{total_ligands} ligands)")
            
            # Local runs can overwrite the previous output files.
            worker = DockingWorker(candidate)
            worker.progress_updated.connect(self._on_docking_progress)
            worker.docking_finished.connect(self._on_docking_finished)
            worker.docking_error.connect(self._on_docking_error)
            worker.finished.connect(self._on_local_worker_stopped)
            worker.finished.connect(worker.deleteLater)
            self.main_window._docking_worker = worker
            self.main_window._docking_instance = candidate
            self._update_action_buttons()
            self.main_window._results_tab.update_results_table()
            print("\nStarting docking process...")
            worker.start()
        
        except Exception as e:
            self.main_window._show_error("Error", f"Error setting up docking:\n{str(e)}")
            traceback.print_exc()

    def _on_docking_progress(self, current, total):
        """Handle docking progress updates."""
        self._docking_progress.setValue(current)
        percentage = int((current / total) * 100) if total > 0 else 0
        self._docking_progress.setFormat(f"{percentage}% ({current}/{total} ligands)")
        print(f"Progress: {current}/{total} ligands ({percentage}%)")
    
    def _on_local_worker_stopped(self):
        self.main_window._docking_worker = None
        self._update_action_buttons()

    def _on_docking_finished(self, results, result_dir=None):
        """Handle docking completion or a successful server import."""
        print("Docking results are ready.")

        # Update results table - delegating to ResultsTab
        if hasattr(self.main_window, '_results_tab'):
             self.main_window._results_tab.update_results_table()
        
        # Count successful docking results and report failures explicitly.
        successful_docks = len([r for r in results if r.get('success', False)])
        failed_docks = [r for r in results if not r.get('success', False)]
        if result_dir is None:
            # Every local ligand references the same per-run receptor snapshot.
            # The editable output field may already refer to a different task.
            result_dir = pathlib.Path(results[0]['receptor']).parent

        if failed_docks:
            failure_lines = []
            for result in failed_docks[:3]:
                ligand_name = pathlib.Path(result.get('ligand', 'ligand')).name
                error, stderr = result.get('error'), result.get('stderr')
                # A worker exit of zero can still fail frontend pose validation or publication.
                diagnostic = (error or stderr) if result.get('return_code') == 0 else (stderr or error)
                diagnostic = diagnostic or ''
                diagnostic_lines = [
                    line.strip() for line in str(diagnostic).splitlines()
                    if line.strip()
                ]
                reason = diagnostic_lines[-1] if diagnostic_lines else (
                    f"return code {result.get('return_code', 'unknown')}"
                )
                failure_lines.append(f"{ligand_name}: {reason}")

            more = "" if len(failed_docks) <= 3 else "\n..."
            self.main_window._show_warning(
                "Docking completed with errors",
                f"Docking finished with failures.\n\n"
                f"Total ligands: {len(results)}\n"
                f"Successful dockings: {successful_docks}\n"
                f"Failed dockings: {len(failed_docks)}\n\n"
                f"Diagnostics:\n{chr(10).join(failure_lines)}{more}\n\n"
                f"Full logs: {result_dir}"
            )
        else:
            self.main_window._show_info(
                "Success",
                f"Docking completed successfully!\n\n"
                f"Total ligands: {len(results)}\n"
                f"Successful dockings: {successful_docks}\n"
                f"Output directory: {result_dir}"
            )
    
    def _on_docking_error(self, error_msg):
        """Handle docking errors."""
        print(f"Error during docking: {error_msg}")
        self.main_window._show_error("Error", f"Error during docking:\n{error_msg}")

    def load_results(self):
        """Dispatch by package metadata, independently of the next search's settings."""
        selected = self._engine_combo.currentData()
        if self.main_window._docking_worker is not None or selected not in _SERVER_CAPABLE:
            return
        try:
            if not self.main_window._protein_parser or not self.main_window._ligand_pdbqt_files:
                self.main_window._show_warning("Error", "Please make sure Protein and Ligands are processed and loaded first.")
                return

            # Select results directory
            result_dir = QFileDialog.getExistingDirectory(
                self, 
                "Select Docking Results Directory (containing index.csv)",
                self.main_window._last_dir
            )
            
            if not result_dir:
                return
                
            self.main_window._last_dir = result_dir
            
            if not (pathlib.Path(result_dir) / "index.csv").exists():
                self.main_window._show_warning("Error", "Select the copied job folder containing index.csv, not its results subfolder.")
                return

            root = pathlib.Path(result_dir)
            config_path = root / 'docking_config.json'
            config = json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
            # Legacy jobs can lack metadata. Never interpret a damaged backend package as legacy flex.
            engine = config.get('engine', selected if selected in _SERVER_ONLY else 'DSDP')
            is_backend = engine == docking.DEFAULT_ENGINE
            with (root / 'index.csv').open(encoding='utf-8', newline='') as stream:
                backend_index = 'SHA256' in next(csv.reader(stream), [])
            if not is_backend and (backend_index or (root / 'run_pydock.sh').exists()
                                   or (root / 'bfee_job').exists() or 'format' in config):
                raise ValueError('Missing or inconsistent BFEE-Docking-Backend job configuration.')
            if engine not in _SERVER_CAPABLE:
                raise ValueError(f'Unknown server engine: {engine!r}.')
            parser = self.main_window._protein_parser
            receptor = parser.get_generated_pdbqt_path()
            if not receptor:
                self.main_window._show_warning('Error', 'Process the protein before importing results.')
                return
            candidate = docking.Docking(
                protein_pdbqt=receptor,
                ligand_pdbqts=self.main_window._ligand_pdbqt_files,
                ligand_smiles=self.main_window._ligand_smiles_list,
                docking_range=config['docking_range'] if is_backend else None,
                scoring=config.get('scoring', 'vina'), output_dir=result_dir, engine=engine,
                flexible_residues=config.get('flexible_residues', ''), cnn_scoring=config.get('cnn_scoring', 'rescore'),
                server_job=True,
            )
            results = (candidate.load_pydock_results(root) if is_backend else candidate.load_dsdp_results(root))
            if not any(candidate.get_affinity_values()):
                reason = next((r['error'] for r in results if r.get('error')), 'Check the index and completed files.')
                self.main_window._show_warning('No docking poses loaded',
                    f'No usable results were found for the current ligands in:\n{result_dir}\n\n{reason}')
                return
            self.main_window._docking_instance = candidate
            self._on_docking_finished(results, result_dir)
            if (is_backend and candidate.get_last_docking_type() == 'flexible'
                    and any(importlib.util.find_spec(m) is None for m in ('pydock', 'torch'))):
                self.main_window._show_warning('Flexible poses imported', 'Scores and redocking boxes are available. '
                    'Install BFEE-Docking-Backend and PyTorch locally for flexible pose preview and MD export.')
        except Exception as e:
            self.main_window._show_error('Error', f'Failed to load results:\n{e}')
            traceback.print_exc()
