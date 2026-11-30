"""The package was TRIBES (1.0-1.2) and PeachTrees (before 1.0); both old class names stay usable."""
import morphen
from morphen import Morphen, PeachTrees, Tribes


def test_old_names_are_aliases():
    assert Tribes is Morphen and PeachTrees is Morphen
    assert {"Morphen", "Tribes", "PeachTrees"} <= set(morphen.__all__)
