import pytest
from figscripts.figures.calibration_panels import APPENDIX, MAIN, compose, load_cohorts, select_series
from matplotlib import pyplot as plt


def test_selecting_a_single_series_limits_the_curves_and_outlines():
    inclusive, _ = load_cohorts()
    filtered = select_series(inclusive, {"window2048_continued"})
    assert {r["point"]["model"] for r in filtered["results"]} == {"window2048_continued"}
    assert filtered["chosen"] == {"window2048_continued-maskformer-2fe0a61ef628"}
    with pytest.raises(ValueError, match="calibration series"):
        select_series(inclusive, {"typo"})


@pytest.mark.parametrize("panels", [MAIN, APPENDIX])
def test_paper_panels_share_one_legend_and_use_the_common_cohorts(panels):
    cohorts = load_cohorts()
    assert [len(cohort["events"]) for cohort in cohorts] == [100, 400]
    fig = compose(panels, cohorts)
    try:
        assert len(fig.axes) == len(panels)
        if panels == MAIN:
            assert all(int(t.get_text()) % 5 == 0 for t in fig.axes[0].get_yticklabels())
        assert fig._suptitle is None
        (legend,) = fig.legends
        labels = [label.get_text() for label in legend.get_texts()]
        assert labels.count("CKF tracks") == labels.count("Chosen point") == 1
        assert all(axis.get_legend() is None for axis in fig.axes)
        assert labels.count("Pale = dominated") == 1
        assert labels.count("GNN CC&JR") == int(panels == APPENDIX)
        assert labels.count("GNN pure CC") == int(panels == APPENDIX)
        assert labels.count("GNN FastWalkthrough") == 1
        assert "GraphMF (84k)" in labels and "GraphMF-kNN (84k)" in labels
        assert labels.count("VanillaMF, window 512 (69k)") == int(panels == APPENDIX)
        for axis, (index, stage, match) in zip(fig.axes, panels, strict=True):
            cohort = cohorts[index]
            ref = ("technical", stage, match) in cohort["reference"]
            count = sum(
                panels == APPENDIX
                or (row["point"]["decoder"] not in {"ccjr", "cc"} and row["point"]["model"] != "window512")
                for row in cohort["results"]
            )
            assert len(axis.collections) == count + int(ref)
            for plot in (axis, *axis.child_axes):
                chosen = [c for c in plot.collections if tuple(c.get_edgecolors()[0][:3]) == (0, 0, 0)]
                assert len(chosen) == len(cohort["chosen"])
                assert min(c.get_zorder() for c in chosen) > max(
                    c.get_zorder() for c in plot.collections if c not in chosen
                )
            if (index, stage, match) == (1, "proto", "tight"):
                assert len(axis.child_axes) == 1
                if panels == MAIN:
                    assert not axis.get_title()
                    assert "10" in axis.get_ylabel() and "Tight" in axis.get_ylabel()
                    assert "Tight DM" in fig.axes[0].get_ylabel() and "1" in fig.axes[0].get_ylabel()
                selected = [row for row in cohort["results"] if row["point"]["id"] in cohort["chosen"]]
                expected = []
                for row in selected:
                    fn, fd = row["counts"]["proto/fake_ratio"]
                    en, ed = row["counts"]["proto@tight/efficiency"]
                    expected.append((100 * fn / fd, 100 * en / ed))
                actual = sorted(tuple(c.get_offsets()[0]) for c in chosen)
                for value, target in zip(actual, sorted(expected), strict=True):
                    assert value == pytest.approx(target)
                assert tuple(axis.collections[-1].get_offsets()[0]) == pytest.approx(
                    (
                        cohort["reference"]["technical", "proto", "very_loose"][0],
                        cohort["reference"]["technical", "proto", "tight"][1],
                    )
                )
        assert MAIN == ((0, "proto", "tight"), (1, "proto", "tight"))
        assert len(set(APPENDIX)) == 4 and {m for _, _, m in APPENDIX} == {"very_loose"}
    finally:
        plt.close(fig)
