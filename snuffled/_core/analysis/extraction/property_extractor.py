from abc import ABC, abstractmethod

from snuffled._core.analysis.sampling import FunctionSampler
from snuffled._core.models import NamedArray


class PropertyExtractor[NamedArrayT: NamedArray](ABC):
    """This base class extracts the properties of a sampled function into a named array of type `NamedArrayT`."""

    # --------------------------------------------------------------------------
    #  Main API
    # --------------------------------------------------------------------------
    def __init__(self, function_sampler: FunctionSampler) -> None:
        self.function_sampler = function_sampler

    def extract_all(self) -> NamedArrayT:
        """Extract all properties and return them as a `NamedArrayT`."""
        named_array = self._new_named_array()
        for property_name in named_array.names():
            named_array[property_name] = self.extract_property(property_name)
        return named_array

    # --------------------------------------------------------------------------
    #  Abstract methods
    # --------------------------------------------------------------------------
    @abstractmethod
    def extract_property(self, prop: str) -> float:
        """Extract 1 property by its name.

        Raises:
            ValueError: If the extractor has no property with this name.
        """
        raise NotImplementedError

    @abstractmethod
    def _new_named_array(self) -> NamedArrayT:
        raise NotImplementedError
