"""Validate the checkpoint's declared filtered or unfiltered inference path."""


def uses_filter(config, calibration):
    """Require the declared filtering mode; the caller verifies calibration/weight consistency."""
    trained_filter = config["cache_config"].get("filter_dir")
    if trained_filter is None:
        if config["mode"] != "hybrid" or calibration is not None:
            raise ValueError("Only an unfiltered hybrid may omit calibration; do not add a filter at inference.")
        return False
    if calibration is None:
        raise ValueError("A filtered tracker requires an explicit frozen calibration directory.")
    return True
