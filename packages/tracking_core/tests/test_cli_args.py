"""Common evaluator arguments have one definition and one forwarding path."""

import argparse
import inspect
import subprocess
import sys

import pytest
from tracking_core.cli import add_eval_args, eval_kwargs


def parser():
    result = argparse.ArgumentParser()
    add_eval_args(
        result, num_events=1, num_threads=1, min_measurements=5, selections=("technical",), working_points=False
    )
    return result


@pytest.mark.parametrize("events,threads", [("--events", "--threads"), ("--num-events", "--num-threads")])
def test_aliases_share_destinations(events, threads):
    args = parser().parse_args([events, "8", threads, "2", "--skip-events", "3"])
    options = eval_kwargs(args)
    assert options["num_events"] == 8 and options["num_threads"] == 2
    assert options["skip_events"] == 3 and options["working_points"] is None


def test_unknown_selection_is_rejected():
    with pytest.raises(SystemExit):
        parser().parse_args(["--selections", "unknown"])


def test_shared_defaults_match_eval_checkout():
    result = argparse.ArgumentParser()
    add_eval_args(result)
    args = result.parse_args([])
    assert (args.num_events, args.num_threads, args.min_measurements) == (None, 4, 7)
    assert args.selections == ["physics", "physics_hs", "technical"]
    assert args.working_points
    assert args.reco_pt_min_gev == 0.9
    assert args.max_holes == args.max_outliers == 2
    assert args.chi2_cut == 100


def test_fitting_options_use_normal_evaluation_cli():
    options = eval_kwargs(
        parser().parse_args(
            [
                '--chi2-cut',
                '80',
                '--reco-pt-min-gev',
                '.8',
                '--max-holes',
                '3',
                '--max-outliers',
                '1',
                '--samples',
                'reference',
                '--resolution-window',
                '1',
                '2',
                '--resolution-window',
                '5',
                '15',
            ]
        )
    )
    assert options['chi2_cut'] == 80
    assert options['reco_pt_min_gev'] == 0.8
    assert options['max_holes'] == 3 and options['max_outliers'] == 1
    assert options['samples'] == ['reference']
    assert options['resolution_windows'] == {'1-2': (1.0, 2.0), '5-15': (5.0, 15.0)}


def test_cli_defaults_match_python_api():
    from tracking_core.eval import dump_eval_histograms

    result = argparse.ArgumentParser()
    add_eval_args(result)
    options = eval_kwargs(result.parse_args([]))
    parameters = inspect.signature(dump_eval_histograms).parameters
    for name in (
        "pt_min_gev",
        "eta_max",
        "bfield_tesla",
        "min_measurements",
        "working_points",
        "reco_pt_min_gev",
        "max_holes",
        "max_outliers",
        "chi2_cut",
    ):
        assert options[name] == parameters[name].default
    assert tuple(options["selections"]) == parameters["selections"].default


def test_cli_forwarding_does_not_import_evaluator():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                [
                    "import argparse, sys",
                    "from tracking_core.cli import add_eval_args, eval_kwargs",
                    "parser = argparse.ArgumentParser()",
                    "add_eval_args(parser)",
                    "assert eval_kwargs(parser.parse_args([]))['working_points']",
                    "assert 'tracking_core.eval' not in sys.modules",
                    "assert 'polars' not in sys.modules",
                    "assert 'acts' not in sys.modules",
                ]
            ),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
