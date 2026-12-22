"""The declared dependency ranges of the installed package."""
from importlib.metadata import requires

import pytest
from packaging.requirements import Requirement


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="ovos-memory-plugins#20")
def test_accepts_ovos_plugin_manager_3():
    deps = [Requirement(r) for r in requires("ovos-memory-plugins")]
    opm = next(d for d in deps if d.name == "ovos-plugin-manager")
    assert opm.specifier.contains("3.2.0a1", prereleases=True)
