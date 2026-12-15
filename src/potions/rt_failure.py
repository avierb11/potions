"""Notebook loader for ``RtNumericalError`` reactive-transport failures.

When a reactive-transport step fails, ``ReactiveTransportModel.step_rt_model``
attaches a self-describing *repro context* (built by
``_failed_repro_context``) to the error, and the GUI offers to save that context
as a pickle.  This module turns such a pickle back into a fully usable
:class:`RtFailure`, so the failing state can be inspected and re-solved in a
notebook::

    import potions as pt

    failure = pt.load_rt_failure("rt_failure.pkl")
    failure.zone            # the reconstructed failing zone
    failure.subsystem       # "kinetic" or "speciation"
    failure.residual(x)     # the failing root-finding residual
    failure.jacobian(x)     # its Jacobian
    failure.initial_guess   # a warm start for an alternative root-finder
    failure.reproduce()     # re-trigger the failure in isolation

The failing root-finding problem is exposed as callable ``residual`` /
``jacobian`` objects, so alternative solvers can be tested against the exact
failing state without re-running the whole model.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .core import ReactionNetwork, RiverZone, RtForcing, RtStep, RtZone

# The keys every repro context must carry for the loader to reconstruct the
# failing zone, state and forcing.  ``optimization_error`` is intentionally not
# required: a failure without an ``OptimizationError`` simply carries no math
# info, and still loads (its ``residual`` / ``jacobian`` then refuse).
_REQUIRED_KEYS: tuple[str, ...] = (
    "zone_name",
    "do_reactions",
    "do_speciation",
    "zone_parameter_array",
    "state_s_i",
    "forcing",
    "dt_days",
    "step_index",
    "network",
    "summary",
)


@dataclass(frozen=True, slots=True, repr=False)
class RtFailure:
    """A reconstructed reactive-transport failure, ready for notebook debugging.

    Attributes:
        network:
            The reaction network the failing zone was built over.

        zone:
            The failing zone, reconstructed from its recorded parameter array
            (an ``RtZone``, or a ``RiverZone`` when the failure was recorded on
            the river).

        state:
            The zone state at the start of the failing step (the ``c_0`` the
            solver was handed).

        forcing:
            The full forcing applied to the zone for the failing step.

        dt_days:
            The time-step length, in days, of the failing step.

        step_index:
            The step / time index that was being advanced when the failure
            occurred.

        subsystem:
            The failing subsystem tag (``"kinetic"`` / ``"speciation"``), or
            ``None`` when the failure carried no ``OptimizationError`` math info.

        optimization_error:
            The recorded solver math info (iterations, final error, last
            iterate, warm-start candidates, message, ...), or ``None`` when the
            failure was not an ``OptimizationError``.

        summary:
            The one-line human-readable description recorded with the failure.

        post_reaction_state:
            For a speciation failure, the deterministic kinetic replay (the
            post-reaction concentrations the speciation solve re-equilibrated);
            ``None`` for a kinetic failure or a zone that cannot replay its
            kinetic step (e.g. the river).
    """

    network: ReactionNetwork
    zone: RtZone
    state: NDArray[np.float64]
    forcing: RtForcing
    dt_days: float
    step_index: int
    subsystem: str | None
    optimization_error: dict[str, Any] | None
    summary: str
    post_reaction_state: NDArray[np.float64] | None

    def __repr__(self) -> str:
        """A concise, notebook-friendly summary of the failure."""
        return (
            f"RtFailure(zone='{self.zone.name}', subsystem={self.subsystem!r}, "
            f"step_index={self.step_index}, dt_days={self.dt_days})"
        )

    @property
    def initial_guess(self) -> NDArray[np.float64] | None:
        """A warm-start vector for re-solving the failing problem, or ``None``.

        The solver's own candidates are offered first, in order of preference:
        ``best_x`` then ``initial_x`` — each accepted only when it is finite and
        dimensioned for the failing subsystem (the aqueous block for a kinetic
        failure, the free-variable space for a speciation one).  A kinetic
        failure that records neither usable candidate falls back to the state's
        aqueous block.  ``None`` when nothing dimensionally valid is available.
        """
        dimension: int | None = self._variable_dimension()
        math_info: dict[str, Any] | None = self.optimization_error
        if math_info is not None and dimension is not None:
            for key in ("best_x", "initial_x"):
                candidate: Any = math_info.get(key)
                if candidate is None:
                    continue
                vector: NDArray[np.float64] = np.asarray(
                    candidate, dtype=np.float64
                ).reshape(-1)
                if vector.shape[0] == dimension and bool(np.all(np.isfinite(vector))):
                    return vector
        if self.subsystem == "kinetic":
            return self.state[: self.network.num_aqueous_species]
        return None

    def residual(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate the failing root-finding residual at ``x``.

        Dispatches on the failing ``subsystem``: the aqueous-block residual of
        the fused step (minerals frozen) for a kinetic failure, the equilibrium
        free-variable residual for a speciation one.

        Args:
            x:
                The candidate solution vector — the aqueous block for a kinetic
                failure, the free-variable vector for a speciation one.

        Returns:
            The residual vector at ``x``.

        Raises:
            ValueError:
                Raised when the failure's subsystem is unknown or missing, or
                when the zone cannot reconstruct the residual for that
                subsystem (e.g. the river, which carries no step residual).
        """
        x_array: NDArray[np.float64] = np.asarray(x, dtype=np.float64)
        if self.subsystem == "kinetic":
            return self._kinetic_residual(x_array)
        if self.subsystem == "speciation":
            return self._speciation_residual(x_array)
        raise ValueError(self._unknown_subsystem_message("residual"))

    def jacobian(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate the failing root-finding Jacobian at ``x``.

        Dispatches on the failing ``subsystem``: the aqueous-aqueous block of
        the fused step residual for a kinetic failure, the equilibrium
        free-variable Jacobian for a speciation one.

        Args:
            x:
                The point at which to evaluate the Jacobian (same convention as
                :meth:`residual`).

        Returns:
            The Jacobian matrix at ``x``.

        Raises:
            ValueError:
                Raised when the failure's subsystem is unknown or missing, or
                when the zone cannot reconstruct the Jacobian for that
                subsystem.
        """
        x_array: NDArray[np.float64] = np.asarray(x, dtype=np.float64)
        if self.subsystem == "kinetic":
            return self._kinetic_jacobian(x_array)
        if self.subsystem == "speciation":
            return self._speciation_jacobian(x_array)
        raise ValueError(self._unknown_subsystem_message("jacobian"))

    def reproduce(self) -> RtStep:
        """Re-invoke the failing zone step in isolation.

        This re-triggers the original failure: the underlying solver exception
        propagates unchanged.  It is the quickest way to confirm a pickle
        reproduces the reported problem before testing alternative solvers.

        Returns:
            The step result, if the step unexpectedly succeeds.

        Raises:
            Exception:
                Whatever the zone's solver raises for the failing state (this is
                the point of the method — the failure is re-triggered).
        """
        return self.zone.step(self.state, self.forcing, self.dt_days)

    # -- private helpers ----------------------------------------------------

    def _variable_dimension(self) -> int | None:
        """The number of unknowns the failing subsystem solves for.

        Returns:
            ``network.num_aqueous_species`` for a kinetic failure, the
            stoichiometric null-space width for a speciation one, or ``None``
            for an unknown / missing subsystem.
        """
        if self.subsystem == "kinetic":
            return self.network.num_aqueous_species
        if self.subsystem == "speciation":
            return int(self.zone.eq.get_stoich_null_space().shape[1])
        return None

    def _unknown_subsystem_message(self, which: str) -> str:
        """A clear message for a failure whose subsystem cannot be dispatched."""
        tag: object = self.subsystem if self.subsystem is not None else "<none recorded>"
        return (
            f"Cannot build the {which} for a failure tagged subsystem {tag!r}: "
            f"only 'kinetic' and 'speciation' failures are reconstructable "
            f"(zone '{self.zone.name}', step {self.step_index})."
        )

    def _kinetic_residual(self, x_aq: NDArray[np.float64]) -> NDArray[np.float64]:
        """The fused step residual with the mineral tail frozen (kinetic recipe)."""
        n_aq: int = self.network.num_aqueous_species
        x_full: NDArray[np.float64] = np.concatenate([x_aq, self.state[n_aq:]])
        return self.zone.residual_function(
            self.state, x_full, self.forcing, self.dt_days
        )[:n_aq]

    def _kinetic_jacobian(self, x_aq: NDArray[np.float64]) -> NDArray[np.float64]:
        """The aqueous-aqueous block of the fused step residual's Jacobian."""
        n_aq: int = self.network.num_aqueous_species
        x_full: NDArray[np.float64] = np.concatenate([x_aq, self.state[n_aq:]])
        return self.zone.jacobian_residual_function(
            self.state, x_full, self.forcing, self.dt_days
        )[:n_aq, :n_aq]

    def _speciation_residual(
        self, x_free: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """The equilibrium free-variable residual (speciation recipe)."""
        if self.post_reaction_state is None:
            raise ValueError(
                f"The speciation residual needs the post-reaction state, which "
                f"was not recorded for zone '{self.zone.name}' (step "
                f"{self.step_index}): this zone cannot replay its kinetic step, "
                f"so the speciation problem cannot be reconstructed."
            )
        return self.zone.eq.speciation_residual(self.post_reaction_state, x_free)

    def _speciation_jacobian(self, x_free: NDArray[np.float64]) -> NDArray[np.float64]:
        """The equilibrium free-variable Jacobian (speciation recipe)."""
        if self.post_reaction_state is None:
            raise ValueError(
                f"The speciation Jacobian needs the post-reaction state, which "
                f"was not recorded for zone '{self.zone.name}' (step "
                f"{self.step_index}): this zone cannot replay its kinetic step, "
                f"so the speciation problem cannot be reconstructed."
            )
        return self.zone.eq.speciation_jacobian(x_free)


def load_rt_failure(path: str | Path) -> RtFailure:
    """Load a saved reactive-transport failure repro context.

    Args:
        path:
            Path (or path-like) to a pickle saved from an ``RtNumericalError``'s
            repro context (as offered by the GUI's failure dialog).

    Returns:
        The reconstructed :class:`RtFailure`.

    Raises:
        ValueError:
            Raised when the pickle is not a repro-context dict, when it is
            missing keys the reconstruction needs, or when the speciation
            failure's kinetic replay fails (an inconsistent pickle).
    """
    with open(path, "rb") as fh:
        context: Any = pickle.load(fh)

    if not isinstance(context, dict):
        raise ValueError(
            f"Expected a reactive-transport repro-context dict (as saved from an "
            f"RtNumericalError), but {path} contains "
            f"{type(context).__name__!r}. Re-save the failure from the GUI's "
            f"failure dialog."
        )

    missing: list[str] = [key for key in _REQUIRED_KEYS if key not in context]
    if missing:
        raise ValueError(
            f"The repro context in {path} is missing required key(s): "
            f"{missing}. It is not a complete reactive-transport failure pickle."
        )

    zone_name: str = str(context["zone_name"])
    network: ReactionNetwork = context["network"]
    do_reactions: bool = bool(context["do_reactions"])
    do_speciation: bool = bool(context["do_speciation"])
    zone_parameter_array: NDArray[np.float64] = np.asarray(
        context["zone_parameter_array"], dtype=np.float64
    )
    state: NDArray[np.float64] = np.asarray(context["state_s_i"], dtype=np.float64)
    forcing: RtForcing = context["forcing"]
    dt_days: float = float(context["dt_days"])
    step_index: int = int(context["step_index"])
    summary: str = str(context["summary"])
    math_info: dict[str, Any] | None = context.get("optimization_error")

    # Reconstruct the failing zone.  ``natural_scales=False`` is the exact
    # inverse of ``to_array()`` (which emits natural rate constants), so the
    # rebuilt zone is numerically identical to the one that failed.  The river
    # is a distinct zone type, dispatched on the recorded zone name.
    if zone_name == "river":
        zone: RtZone = RiverZone.from_array(
            zone_parameter_array,
            network,
            do_reactions=do_reactions,
            do_speciation=do_speciation,
            name=zone_name,
            natural_scales=False,
        )
    else:
        zone = RtZone.from_array(
            zone_parameter_array,
            network,
            do_reactions=do_reactions,
            do_speciation=do_speciation,
            name=zone_name,
            natural_scales=False,
        )

    raw_subsystem: Any = math_info.get("subsystem") if math_info is not None else None
    subsystem: str | None = (
        str(raw_subsystem) if isinstance(raw_subsystem, str) else None
    )

    # A speciation failure's residual is defined against the post-reaction
    # concentrations: replay the (succeeded) kinetic step eagerly so the
    # caller can inspect them.  A river zone carries no ``solve_rt_step`` and
    # simply keeps ``None``; a replay failure means the pickle is inconsistent.
    post_reaction_state: NDArray[np.float64] | None = None
    if subsystem == "speciation" and hasattr(zone, "solve_rt_step"):
        try:
            post_reaction_state = np.asarray(
                zone.solve_rt_step(state, forcing, dt_days), dtype=np.float64
            )
        except Exception as replay_error:
            raise ValueError(
                f"Failed to replay the kinetic step of the speciation failure in "
                f"{path} (zone '{zone_name}', step {step_index}): {replay_error}. "
                f"The pickle is inconsistent — the post-reaction state could not "
                f"be reproduced."
            ) from replay_error

    return RtFailure(
        network=network,
        zone=zone,
        state=state,
        forcing=forcing,
        dt_days=dt_days,
        step_index=step_index,
        subsystem=subsystem,
        optimization_error=math_info,
        summary=summary,
        post_reaction_state=post_reaction_state,
    )