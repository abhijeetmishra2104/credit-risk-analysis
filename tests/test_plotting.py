"""Shared figure style for the report figures."""

import matplotlib as mpl
import matplotlib.pyplot as plt

from credit_risk import plotting


def test_apply_style_sets_the_house_style():
    plotting.apply_style()
    assert mpl.rcParams["axes.spines.top"] is False
    assert mpl.rcParams["axes.prop_cycle"].by_key()["color"][0] == plotting.PRIMARY


def test_save_writes_a_png_under_the_figures_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(plotting, "FIGURES", tmp_path / "figures")
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    path = plotting.save(fig, "line")
    plt.close(fig)
    assert path == tmp_path / "figures" / "line.png"
    assert path.read_bytes().startswith(b"\x89PNG")
