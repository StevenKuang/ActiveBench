"""Transport for explicitly declared upstream simulator dependencies."""

import numpy as np


def candidate_depth(callback, c2w_cv):
    if callback is None:
        raise RuntimeError("method requires the declared candidate_depth simulator service")
    response = callback({"service": "candidate_depth", "c2w_cv": np.asarray(c2w_cv).tolist()})
    return np.load(response["depth_path"], allow_pickle=False)
