import json

import numpy as np
from scipy.spatial.transform import Rotation

from service_workbench import plain


def test_the_report_takes_poses_arrays_and_numbers_without_failing():
    report = {"over": (np.array([0., .1, 1.2]), Rotation.identity()), "grip": np.float32(1.5), "turns": np.arange(3),
              "odd": object()}
    text = json.loads(json.dumps(report, default=plain))
    assert text["over"] == [[0., .1, 1.2], [0., 0., 0., 1.]]
    assert text["grip"] == 1.5 and text["turns"] == [0, 1, 2] and text["odd"].startswith("<object")
