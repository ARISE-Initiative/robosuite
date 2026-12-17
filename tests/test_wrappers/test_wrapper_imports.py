"""
Tests that robosuite wrappers can be imported without h5py installed.

h5py is listed in requirements-extra.txt rather than setup.py, so a plain
`pip install robosuite` does not include it. Only DemoSamplerWrapper needs h5py,
so all other wrappers must import cleanly without it.
"""

import subprocess
import sys

import pytest


def _run(code):
    # Setting sys.modules["h5py"] = None makes `import h5py` raise ImportError,
    # which simulates h5py not being installed.
    return subprocess.run(
        [sys.executable, "-c", "import sys; sys.modules['h5py'] = None; " + code],
        capture_output=True,
        text=True,
    )


def test_wrappers_import_without_h5py():
    result = _run(
        "from robosuite.wrappers import DataCollectionWrapper, DemoSamplerWrapper, "
        "DomainRandomizationWrapper, VisualizationWrapper, Wrapper"
    )
    assert result.returncode == 0, result.stderr


def test_demo_sampler_wrapper_without_h5py_raises_clear_error():
    result = _run(
        "import robosuite as suite; "
        "from robosuite.wrappers import DemoSamplerWrapper; "
        "env = suite.make('Lift', robots='Panda', has_renderer=False, "
        "has_offscreen_renderer=False, use_camera_obs=False); "
        "DemoSamplerWrapper(env, demo_path='unused')"
    )
    assert result.returncode != 0
    assert "DemoSamplerWrapper requires h5py" in result.stderr


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
