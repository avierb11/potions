"""
Reactive-transport differential-evolution calibration for the GUI.

The window's *Calibrate* button optimizes the joint hydrology and
reactive-transport parameter vector against the objective terms checked
in the objective table, in full mode.  Only parameters whose current cell
range has a positive width are searched; a pinned parameter keeps its
current value.  The objective is the equal-weighted sum of the selected
terms, maximized (the optimizer minimizes its negative), exactly like the
line search's objective.

The job runs one `RtCalibrationSession` in a worker thread, and every
generation's points run in one warm `ModelRunSession` pool that stays open
for the whole job: the record is parsed once per worker process, and each
point is scored in the parent from the run it returns.

A full-mode generation costs one model run per population member, so it is
by far the slowest unit of work the GUI has.  The job can therefore be
paused, and a pause lands **between generations**: the generation already
under way always runs to its end, and the session resumes from the
population and random-stream position it had stopped at.  A paused and
resumed job therefore ends on exactly the same parameters, objective value,
and evaluation count as the same job with the same seed that was never
paused.  *Finish now* ends the job at the next generation boundary and
keeps the best point found so far.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final, Optional

import numpy as np
import potions as pt
from numpy.typing import NDArray
from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from potions.gui.calibration import CalibrationOutcome
from potions.gui.data import GuiInputData, GuiRunResults
from potions.gui.gradients import objective_vector
from potions.gui.proc_pool import ModelRunSession
from potions.gui.state import MODE_FULL

# ==== Constants ==== #
# The defaults offered by the reactive-transport calibration dialog.  A
# generation of a full-mode calibration is one model run per population
# member, so it starts from smaller counts than the hydrology dialog's.
DEFAULT_RT_GENERATIONS: Final[int] = 20
DEFAULT_RT_POPULATION_SIZE: Final[int] = 10
DEFAULT_RT_SEED: Final[int] = 0

# How long a paused worker waits between checks of the user's *Resume* or
# *Finish now* click.
RESUME_POLL_SECONDS: Final[float] = 0.2

# The largest seed a legacy random generator accepts.
MAX_SEED: Final[int] = 2_147_483_647
# =================== #


# ==== Types ==== #
@dataclass(frozen=True, slots=True)
class RtCalibrationSettings:
    """
    The user-settable options of a full-mode calibration.

    Attributes:
        generations: The maximum number of generations the optimizer
            evolves before stopping.
        population_size: The population-size multiplier; the population
            holds ``population_size`` members per varied parameter (and
            never fewer than five).
        seed: The optimizer's random seed.  The same seed and bounds
            produce the same results whether or not the job was paused.
    """

    generations: int = DEFAULT_RT_GENERATIONS
    population_size: int = DEFAULT_RT_POPULATION_SIZE
    seed: int = DEFAULT_RT_SEED


class RtCalibrationWorker(QThread):
    """
    A worker thread running one full-mode differential-evolution calibration.

    The worker optimizes the joint hydrology and reactive-transport
    parameters the window's panel shows, scoring every point against the
    checked objective terms at their weight coefficients, and returns the
    best full parameter vector and its run to the window.  It evolves one generation at a time and only
    looks at the pause request between generations, so
    ``request_pause``, ``resume``, and ``finish_now`` can be called from the
    window's thread at any moment without cutting a generation in half.  On
    completion it emits ``finished_calibration``.

    Signals:
        finished_calibration: Emitted (on the main thread) with the
            `CalibrationOutcome`.
        progress_line: Emitted with each generation's progress line.
        progress_step: Emitted with (done, total) generation counts.
        paused_changed: Emitted with ``True`` when the job stops at a
            generation boundary and with ``False`` when it starts
            evolving again.

    Args:
        x: The current full parameter vector, in the bounds' key order.
        input_data: The assembled calibration inputs.
        bounds: The current bounds of every parameter, keyed by parameter
            name.
        terms: The objective terms to optimize, as ``"target: metric"``
            labels.
        settings: The optimizer options.
        data_path: The path of the record file the pool workers load.
        column_map: The record's role → column mapping; None for an
            auto-detected record.
        model_key: The key of the model spec the window shows; the window
            discards an outcome from another model.
        weights: The per-term coefficients (a term absent here weighs
            1.0) each checked term carries in the scored sum.
        parent: The parent object (the window); defaults to None.
    """

    finished_calibration = Signal(object)
    progress_line = Signal(str)
    progress_step = Signal(int, int)
    paused_changed = Signal(bool)

    def __init__(
        self,
        x: NDArray[np.float64],
        input_data: GuiInputData,
        bounds: dict[str, tuple[float, float]],
        terms: list[str],
        settings: RtCalibrationSettings,
        data_path: str,
        column_map: dict[str, str | None] | None = None,
        model_key: str = "",
        weights: dict[str, float] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._x: NDArray[np.float64] = np.array(x, dtype=np.float64)
        self._input_data: GuiInputData = input_data
        self._bounds: dict[str, tuple[float, float]] = dict(bounds)
        self._terms: list[str] = list(terms)
        self._weights: dict[str, float] = dict(weights or {})
        self._settings: RtCalibrationSettings = settings
        self._data_path: str = data_path
        self._column_map: dict[str, str | None] | None = column_map
        self._model_key: str = model_key or input_data.spec.key
        self._names: tuple[str, ...] = tuple(input_data.bounds)
        self._calibration: Optional[pt.RtCalibrationSession] = None
        self._run_pool: Optional[ModelRunSession] = None

    def run(self) -> None:
        """Run the calibration and emit its outcome."""
        self.finished_calibration.emit(self._compute())

    def request_pause(self) -> None:
        """Ask the job to stop after the generation it is running now.

        Safe to call from the window's thread while the worker runs: the
        session reads the request only before starting a generation.  A job
        that is not running a calibration session yet ignores it.
        """
        calibration = self._calibration
        if calibration is not None:
            calibration.request_pause()

    def resume(self) -> None:
        """Let a paused job evolve its next generation."""
        calibration = self._calibration
        if calibration is not None:
            calibration.resume()

    def finish_now(self) -> None:
        """End the job at the next generation boundary, keeping the best point.

        Safe to call while the job is paused: a paused worker resumes into
        the finish instead of waiting for *Resume*.
        """
        calibration = self._calibration
        if calibration is not None:
            calibration.finish_now()

    def is_paused(self) -> bool:
        """Whether the job is stopped at a generation boundary, waiting."""
        calibration = self._calibration
        return calibration is not None and calibration.is_paused()

    def _compute(self) -> CalibrationOutcome:
        """
        Evolve the calibration and build the job's outcome.

        Returns:
            The successful outcome: the best full parameter vector, a fresh
            run of it, the terms optimized, and their best summed value; the
            failed outcome carrying the exception's formatted message
            otherwise.
        """
        started: float = time.perf_counter()
        run_pool: ModelRunSession | None = None
        calibration: pt.RtCalibrationSession | None = None
        try:
            search_bounds: dict[str, tuple[float, float]] = {
                name: (float(self._bounds[name][0]), float(self._bounds[name][1]))
                for name in self._names
            }
            varied: int = sum(
                1 for low, high in search_bounds.values() if high > low
            )
            if varied == 0:
                raise ValueError(
                    "No parameters to calibrate: give at least one "
                    "parameter cell a range."
                )

            run_pool = ModelRunSession(
                self._data_path,
                self._model_key,
                self._input_data.network,
                self._column_map,
            )
            self._run_pool = run_pool
            calibration = pt.start_rt_calibration_session(
                bounds=search_bounds,
                options=rt_calibration_options(self._settings),
                objective=self._score_point,
                evaluate_batch=self._evaluate_batch,
            )
            self._calibration = calibration

            total: int = self._settings.generations
            self.progress_step.emit(0, total)
            self.progress_line.emit(
                f"{varied} varied parameters, "
                f"{calibration.evaluations_per_generation} model runs "
                "per generation"
            )

            while True:
                # One generation per call, so the window's bar counts
                # generations and a pause can only be honored at the step
                # boundary the bar just reported.
                finished: bool = calibration.run_until_paused_or_done(
                    max_generations=1
                )
                self.progress_step.emit(calibration.generations_done, total)
                self.progress_line.emit(
                    f"generation {calibration.generations_done}/{total} "
                    f"(convergence {calibration.convergence:.3g}, best "
                    f"{-calibration.best_objective:.4g}, "
                    f"{calibration.evaluations_done} runs)"
                )
                if finished:
                    break
                if not calibration.is_paused():
                    # This call's single generation ran out; the session's
                    # own budget has not.
                    continue
                # Stopped at a generation boundary: wait for the window's
                # *Resume calibration* or *Finish now* click, reporting the
                # pause so the window's button becomes the resume control.
                self.paused_changed.emit(True)
                while calibration.is_paused():
                    time.sleep(RESUME_POLL_SECONDS)
                self.paused_changed.emit(False)

            best_point: NDArray[np.float64] = calibration.best_point
            if not np.isfinite(calibration.best_objective):
                raise ValueError(
                    "No calibrated point produced a scoreable run: every "
                    "model run failed or left a selected objective missing."
                )

            x_best: NDArray[np.float64] = self._x.copy()
            for index, _name in enumerate(self._names):
                x_best[index] = float(best_point[index])

            payloads: list[GuiRunResults | str] = run_pool.map(
                [best_point], MODE_FULL
            )
            payload: GuiRunResults | str = payloads[0]
            if isinstance(payload, str):
                raise ValueError(
                    f"The best calibrated point's run failed: {payload}"
                )
            return CalibrationOutcome(
                error=None,
                x_best=x_best,
                results=payload,
                terms=list(self._terms),
                best_value=-float(calibration.best_objective),
                evaluations=calibration.evaluations_done,
                elapsed_seconds=time.perf_counter() - started,
                model_key=self._model_key,
                mode=MODE_FULL,
            )
        except Exception as err:
            return CalibrationOutcome(
                error=f"{type(err).__name__}: {err}",
                x_best=None,
                results=None,
                terms=list(self._terms),
                best_value=float("nan"),
                evaluations=(
                    calibration.evaluations_done if calibration is not None else 0
                ),
                elapsed_seconds=time.perf_counter() - started,
                model_key=self._model_key,
                mode=MODE_FULL,
            )
        finally:
            if calibration is not None:
                calibration.close()
            if run_pool is not None:
                run_pool.close()
            self._run_pool = None
            self._calibration = None

    def _evaluate_batch(
        self,
        _objective: Callable[[NDArray[np.float64]], float],
        points: Sequence[NDArray[np.float64]],
    ) -> list[float]:
        """
        Score one generation's whole batch in the job's run pool.

        The model run *is* the objective evaluation, so the batch evaluator
        runs every point and scores the results it gets back; the objective
        callable the optimizer hands in is the same score applied to one
        point, and running the points is what produces them.

        Args:
            _objective: The optimizer's per-point objective (unused: the
                runs are done here).
            points: The generation's parameter arrays, in solver order.

        Returns:
            The objective value of each point, aligned with ``points``.
        """
        point_list: list[NDArray[np.float64]] = [
            np.asarray(point, dtype=np.float64) for point in points
        ]
        payloads: list[GuiRunResults | str] = self._run_pool_map(point_list)
        return [
            (
                objective_of_run(payload, self._terms, self._weights)
                if not isinstance(payload, str)
                else float("inf")
            )
            for payload in payloads
        ]

    def _run_pool_map(
        self, points: list[NDArray[np.float64]]
    ) -> list[GuiRunResults | str]:
        """
        Run one batch of points in the job's warm model-run pool.

        Args:
            points: The parameter arrays to run, one per pool task.

        Returns:
            One entry per point, in input order: the point's
            ``GuiRunResults``, or its ``"ExceptionType: message"`` string.

        Raises:
            RuntimeError: Raised when the job's pool is not open, which
                means a point was asked for outside a calibration run.
        """
        run_pool: ModelRunSession | None = self._run_pool
        if run_pool is None:
            raise RuntimeError(
                "The calibration job's model-run pool is not open: its "
                "points cannot be evaluated."
            )
        return run_pool.map(points, MODE_FULL)

    def _score_point(self, arr: NDArray[np.float64]) -> float:
        """
        Score one parameter point by running the model on it.

        The session's per-point objective.  With deferred updating and no
        optimizer polish, every generation is evaluated as a whole batch
        through :meth:`_evaluate_batch`, so the solver reaches this method
        only on a path that scores one point at a time; it exists so the
        session always has a well-defined objective.

        Args:
            arr: The flat parameter array to score.

        Returns:
            The point's objective value, or infinity when its run failed.
        """
        payload: GuiRunResults | str = self._run_pool_map(
            [np.asarray(arr, dtype=np.float64)]
        )[0]
        if isinstance(payload, str):
            return float("inf")
        return objective_of_run(payload, self._terms, self._weights)


# ==== Functions ==== #
def objective_of_run(
    results: GuiRunResults,
    terms: Sequence[str],
    weights: dict[str, float] | None = None,
) -> float:
    """
    The negative weighted sum of a run's selected objective terms.

    Differential evolution minimizes its objective, so the sum the window
    maximizes is negated here.  A term the run did not report, or a
    non-finite one, makes the point unscoreable and returns infinity: an
    unscoreable point is never better than a scored one.

    Args:
        results: The run's results.
        terms: The objective terms to sum, as ``"target: metric"`` labels.
        weights: The per-term coefficients; a term absent here weighs 1.0.

    Returns:
        The negated weighted sum of the selected terms, or infinity when a
        term is missing or not finite.
    """
    labels, vector = objective_vector(results)
    stored: dict[str, float] = weights or {}
    try:
        values: list[float] = [
            stored.get(term, 1.0) * float(vector[labels.index(term)])
            for term in terms
        ]
    except ValueError:
        return float("inf")
    if not all(np.isfinite(values)):
        return float("inf")
    return -float(sum(values))


def rt_calibration_options(
    settings: RtCalibrationSettings,
) -> pt.CalibrationOptions:
    """
    The library's optimizer options for the dialog's settings.

    Args:
        settings: The options the user entered.

    Returns:
        The `CalibrationOptions` a session runs with.  Differential
        evolution's own polish is off: local refinement is the GUI's *Line
        search* job, and the session evolves deferred generations so that
        one generation is one batch of runs.
    """
    return pt.CalibrationOptions(
        maxiter=settings.generations,
        popsize=settings.population_size,
        seed=settings.seed,
        polish=False,
        updating="deferred",
    )


class RtCalibrationDialog(QDialog):
    """
    The dialog that asks for the full-mode calibration's options.

    The dialog carries a spin box for the generation count, one for the
    population-size multiplier, and one for the random seed, and states how
    many of the window's parameters the job will vary and pin.  A full-mode
    generation runs the model once per population member, so the label
    naming the searched parameters is part of what the user needs before
    accepting the job.

    Args:
        parent: The dialog's parent widget; defaults to None.
        bounds: The current bounds of every parameter, keyed by name; the
            dialog counts the varied and pinned ones from their widths.
        settings: The values the controls start at; defaults to the standard
            `RtCalibrationSettings`.
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        bounds: Optional[dict[str, tuple[float, float]]] = None,
        settings: Optional[RtCalibrationSettings] = None,
    ) -> None:
        super().__init__(parent)
        initial: RtCalibrationSettings = settings or RtCalibrationSettings()
        self.setWindowTitle("Calibrate hydrology and reactive transport")

        self._generations: QSpinBox = QSpinBox()
        self._generations.setRange(1, 100_000)
        self._generations.setValue(initial.generations)

        self._population_size: QSpinBox = QSpinBox()
        self._population_size.setRange(5, 10_000)
        self._population_size.setValue(initial.population_size)

        self._seed: QSpinBox = QSpinBox()
        self._seed.setRange(0, MAX_SEED)
        self._seed.setValue(initial.seed)
        self._seed.setToolTip(
            "The same seed and bounds give the same results, whether or "
            "not the job is paused."
        )

        varied: int = 0
        pinned: int = 0
        for low, high in (bounds or {}).values():
            if high > low:
                varied += 1
            else:
                pinned += 1
        summary: QLabel = QLabel(
            "Calibrating the hydrology and reactive-transport parameters "
            f"at once: {varied} varied, {pinned} pinned at their current "
            "value.  Each generation runs the model once per population "
            "member, and can be paused only between generations."
        )
        summary.setWordWrap(True)

        form: QFormLayout = QFormLayout()
        form.addRow(summary)
        form.addRow("Generations", self._generations)
        form.addRow("Population size", self._population_size)
        form.addRow("Seed", self._seed)

        buttons: QDialogButtonBox = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout: QVBoxLayout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)

    def settings(self) -> RtCalibrationSettings:
        """
        The options currently shown by the controls.

        Returns:
            The `RtCalibrationSettings` the user entered.
        """
        return RtCalibrationSettings(
            generations=self._generations.value(),
            population_size=self._population_size.value(),
            seed=self._seed.value(),
        )


def ask_rt_calibration_settings(
    parent: QWidget | None = None,
    bounds: Optional[dict[str, tuple[float, float]]] = None,
) -> Optional[RtCalibrationSettings]:
    """
    Ask the user for the full-mode calibration's options.

    Args:
        parent: The dialog's parent widget; defaults to None.
        bounds: The current bounds of every parameter, for the dialog's
            varied-and-pinned summary.

    Returns:
        The entered settings, or None when the dialog was cancelled.
    """
    dialog: RtCalibrationDialog = RtCalibrationDialog(parent, bounds)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    return dialog.settings()
