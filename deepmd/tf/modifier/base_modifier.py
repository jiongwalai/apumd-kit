# SPDX-License-Identifier: LGPL-3.0-or-later
from abc import (
    abstractmethod,
)
from typing import (
    TYPE_CHECKING,
)

if TYPE_CHECKING:
    from deepmd.tf.infer import (
        DeepEval,
    )

from deepmd.dpmodel.modifier.base_modifier import (
    make_base_modifier,
)


class BaseModifier(make_base_modifier()):
    """Register TF modifiers without imposing an energy model on tensor evaluators."""

    @staticmethod
    @abstractmethod
    def get_params_from_frozen_model(model: "DeepEval") -> dict:
        """Extract the modifier parameters from a model.

        This method should extract the necessary parameters from a model
        to create an instance of this modifier.

        Parameters
        ----------
        model
            The model from which to extract parameters

        Returns
        -------
        dict
            The modifier parameters
        """
        pass
