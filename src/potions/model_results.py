"""Result pairings for a full hydrology + reactive-transport model run.

`ModelResults` is the pairing returned by `Model.run_both_models`: the
hydrology run's `HydroModelResults` alongside the `RtModelResults` of the
reactive-transport run driven by it.  The class lives in its own module so
run-pairing functionality can grow here without reopening
`potions.common_types`; `potions.common_types` re-exports it for
backward compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .hydro_results import HydroModelResults
    from .rt_results import RtModelResults


@dataclass
class ModelResults:
    """A type containing the results of a full hydro + reactive-transport run.

    Attributes:
        hydro: The `HydroModelResults` of the hydrology run.
        reactive_transport: The `RtModelResults` of the reactive-transport
            run driven by that hydrology output.
    """

    hydro: HydroModelResults
    reactive_transport: RtModelResults

    @property
    def rt(self) -> RtModelResults:
        """Alias for :attr:`reactive_transport`, matching the attribute
        name used by ``gui.data.GuiRunResults``.

        Returns the reactive-transport results, which may be
        ``None``-substituted by callers that hold a hydro-only run in
        this field's slot.
        """
        return self.reactive_transport

