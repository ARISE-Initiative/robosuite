"""Check model loading from current and legacy demonstration files."""

import h5py
import numpy as np
import pytest

from robosuite.wrappers import DemoSamplerWrapper


class DemoEnv:
    def edit_model_xml(self, xml):
        return xml.strip()


@pytest.mark.parametrize("storage", ["inline", "bytes", "filename"])
def test_sample_demo_model_xml(tmp_path, storage):
    xml = '<mujoco model="demo"><worldbody/></mujoco>'
    model_file = "\n  " + xml
    if storage == "filename":
        model_file = "demo.xml"
        (tmp_path / "models").mkdir()
        (tmp_path / "models" / model_file).write_text(xml)
    elif storage == "bytes":
        model_file = np.bytes_(xml)

    with h5py.File(tmp_path / "demo.hdf5", "w") as file:
        data = file.create_group("data")
        data.attrs["env"] = "DemoEnv"
        episode = data.create_group("demo_1")
        episode.attrs["model_file"] = model_file
        episode.create_dataset("states", data=[[1.0, 2.0]])

    sampler = DemoSamplerWrapper(
        DemoEnv(), tmp_path, need_xml=True, sampling_schemes=("uniform",), scheme_ratios=(1.0,)
    )
    with sampler.demo_file:
        state, model = sampler.sample()
    np.testing.assert_array_equal(state, [1.0, 2.0])
    assert model == xml
