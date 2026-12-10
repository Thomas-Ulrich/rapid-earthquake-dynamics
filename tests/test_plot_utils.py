import runpy
from itertools import product

import matplotlib.pyplot as plt
import pandas as pd

from dynworkflow.plot_utils import plot_combined_gof_plot, plot_xy_panel


def test_combined_output_renders_gof_with_rupture_speed_contours(tmp_path):
    data = pd.DataFrame(
        [
            {"B": b, "R": r, "C": c, "combined_gof": b - r + c, "supershear": 100 * r}
            for b, r, c in product([0.8, 0.9], [0.5, 0.6], [0.1, 0.2])
        ]
    )
    destination = tmp_path / "combined.pdf"
    plot_combined_gof_plot(
        data,
        ["combined_gof"],
        1,
        {"B": 0.9, "R": 0.6, "C": 0.2},
        combine_B_in_one_fig=True,
        share_colorbar=False,
        output_prefix=str(destination),
        contour_map={"combined_gof": {"col": "supershear", "levels": [55]}},
    )
    assert destination.read_bytes().startswith(b"%PDF")


def test_gof_panel_masks_missing_parameter_combinations():
    data = pd.DataFrame(
        {
            "R": [0.5, 0.5, 0.6],
            "C": [0.1, 0.2, 0.2],
            "B": [0.9] * 3,
            "score": [0.8, 0.7, 0.9],
        }
    )
    dim_vars = {
        "x": {"col": "R"},
        "y": {"col": "C"},
        "z": {"col": "B"},
        "v": {"col": "score", "label": "GOF"},
    }
    fig, (panel, empty) = plt.subplots(1, 2)
    try:
        plot_xy_panel(
            fig,
            panel,
            data,
            dim_vars,
            0.9,
            "viridis",
            plot_type="pcolormesh",
            vmin=0.0,
            vmax=1.0,
        )
        plot_xy_panel(fig, empty, data, dim_vars, 1.0, "viridis")
        assert list(panel.get_xticks()) == [0.5, 0.6]
        assert panel.collections[0].get_clim() == (0.0, 1.0)
        assert any(collection.get_hatch() == "//" for collection in panel.collections)
        assert fig.axes[-1].get_ylabel() == "GOF"
        assert empty.get_title() == "B=1.0 (No Data)"
    finally:
        plt.close(fig)


def test_combined_gof_histogram_counts_every_simulation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scores = [0.2, 0.4, 0.7, 0.7, 0.9]
    pd.DataFrame({"combined_gof": scores}).to_pickle("compiled_results.pkl")

    with plt.rc_context():
        output = runpy.run_module(
            "dynworkflow.plot_combined_gof_histogram", run_name="__main__"
        )
        plt.close(output["fig"])

    assert output["n"].sum() == len(scores)
    assert output["n"].max() == 2
    assert (
        (tmp_path / "figures/gof_combined_histogram.pdf")
        .read_bytes()
        .startswith(b"%PDF")
    )
