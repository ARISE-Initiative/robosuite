"""
Tests that MJCF <extension> plugin declarations and <sensor><plugin .../> references
are preserved, prefixed, and merged across MujocoXML models.
"""

import ctypes
import importlib.util
import sys
import types
from unittest.mock import MagicMock


def _ensure_stub_deps(monkeypatch):
    """Install lightweight stubs for optional runtime packages if unavailable."""
    for mod_name in ("termcolor", "cv2", "h5py", "pynput", "hid", "numba"):
        if importlib.util.find_spec(mod_name) is None and mod_name not in sys.modules:
            stub = types.ModuleType(mod_name)
            if mod_name == "termcolor":
                stub.colored = lambda text, *args, **kwargs: text
            elif mod_name == "numba":
                stub.jit = lambda *args, **kwargs: lambda fn: fn
            monkeypatch.setitem(sys.modules, mod_name, stub)

    if importlib.util.find_spec("mujoco") is None and "mujoco" not in sys.modules:
        mujoco_mod = types.ModuleType("mujoco")
        mujoco_mod.MjModel = MagicMock
        mujoco_mod.MjData = MagicMock
        mujoco_mod.__file__ = ""
        mujoco_viewer_mod = types.ModuleType("mujoco.viewer")
        mujoco_mod.viewer = mujoco_viewer_mod
        monkeypatch.setitem(sys.modules, "mujoco", mujoco_mod)
        monkeypatch.setitem(sys.modules, "mujoco.viewer", mujoco_viewer_mod)
        monkeypatch.setattr(ctypes, "WinDLL", MagicMock())


class _DummyXMLModel:
    """Factory wrapper helper to avoid subclass boilerplate in tests."""

    @staticmethod
    def create(fname, idn):
        from robosuite.models.base import MujocoXMLModel

        class _Model(MujocoXMLModel):
            @property
            def contact_geom_rgba(self):
                return [0.5, 0.5, 0.5, 1.0]

            @property
            def top_offset(self):
                return [0.0, 0.0, 0.0]

            @property
            def horizontal_radius(self):
                return 0.1

            @property
            def _important_sites(self):
                return {}

            @property
            def _important_geoms(self):
                return {}

            @property
            def _important_sensors(self):
                return {}

        return _Model(str(fname), idn=idn)


def test_mujoco_xml_merges_and_prefixes_extension_plugins(monkeypatch, tmp_path):
    """Verify MujocoXML.merge preserves <extension> plugins and prefixes instance references."""
    _ensure_stub_deps(monkeypatch)
    from robosuite.models.base import MujocoXML

    world_xml = tmp_path / "world.xml"
    world_xml.write_text('<mujoco model="world"><worldbody/></mujoco>', encoding="utf-8")

    child_xml = tmp_path / "child.xml"
    child_xml.write_text(
        """<mujoco model="child">
    <extension>
        <plugin plugin="mujoco.sensor.touch_grid">
            <instance name="touch_grid">
                <config key="size" value="4 4"/>
            </instance>
        </plugin>
    </extension>
    <worldbody>
        <body name="base" pos="0 0 0">
            <site name="ft_frame" pos="0 0 0" size="0.01"/>
        </body>
    </worldbody>
    <sensor>
        <plugin
            name="touch_grid"
            plugin="mujoco.sensor.touch_grid"
            instance="touch_grid"
            objtype="site"
            objname="ft_frame"
        />
    </sensor>
</mujoco>""",
        encoding="utf-8",
    )

    world = MujocoXML(str(world_xml))
    left = _DummyXMLModel.create(child_xml, idn="left")
    right = _DummyXMLModel.create(child_xml, idn="right")

    assert "left_touch_grid" in left.sensors

    world.merge([left, right])

    ext_plugins = world.root.findall("./extension/plugin")
    assert len(ext_plugins) == 1
    assert ext_plugins[0].get("plugin") == "mujoco.sensor.touch_grid"

    instance_names = [el.get("name") for el in ext_plugins[0].findall("./instance")]
    assert instance_names == ["left_touch_grid", "right_touch_grid"]

    sensor_plugins = world.root.findall("./sensor/plugin")
    assert len(sensor_plugins) == 2
    assert [(s.get("name"), s.get("instance"), s.get("objname"), s.get("plugin")) for s in sensor_plugins] == [
        ("left_touch_grid", "left_touch_grid", "left_ft_frame", "mujoco.sensor.touch_grid"),
        ("right_touch_grid", "right_touch_grid", "right_ft_frame", "mujoco.sensor.touch_grid"),
    ]
