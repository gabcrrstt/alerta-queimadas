from datetime import date

import numpy as np

from alerta.inpe import cell_of, cell_counts
from alerta.spatial import FEATURES, Grid, capture, climatology, frame, rolling


def test_cell_of_uses_floor_for_negative_coordinates():
    # Porto Velho is south and west: floor, not truncation
    assert cell_of(-8.76, -63.94) == (-88, -640)
    assert cell_of(-8.74, -63.86) == (-88, -639)
    assert cell_of(-8.69, -63.86) == (-87, -639)


def test_cell_counts():
    pts = [(date(2025, 8, 1), -8.76, -63.94), (date(2025, 8, 1), -8.71, -63.95), (date(2025, 8, 2), -8.76, -63.94)]
    assert cell_counts(pts) == {(date(2025, 8, 1), -88, -640): 2, (date(2025, 8, 2), -88, -640): 1}


def test_rolling_sum():
    x = np.array([[1], [2], [3], [4]], dtype=np.float32)
    assert rolling(x, 2).ravel().tolist() == [1, 3, 5, 7]


def counts_for(values_a, values_b):
    out = {}
    for t, (a, b) in enumerate(zip(values_a, values_b)):
        d = date(2025, 7, 1 + t).isoformat()
        if a:
            out[(d, -88, -640)] = a
        if b:
            out[(d, -88, -639)] = b
    return out


def test_grid_neighbours_and_features_do_not_see_tomorrow():
    g = Grid(counts_for([1, 0, 2, 0, 5], [0, 3, 0, 0, 1]))
    assert g.cells == [(-88, -640), (-88, -639)]
    assert g.nb == [[1], [0]]
    f = frame(g, climatology(g, 3))
    assert f["nb_1"][1].tolist() == [3, 0]
    # change the last day: features of the day before stay the same
    g2 = Grid(counts_for([1, 0, 2, 0, 50], [0, 3, 0, 0, 10]))
    f2 = frame(g2, climatology(g2, 3))
    for k in FEATURES:
        assert np.array_equal(f[k][3], f2[k][3]), k


def test_capture_counts_hotspots_in_the_top_cells():
    prob = np.array([[0.9, 0.1, 0.2, 0.0]])
    real = np.array([[3, 1, 0, 0]])
    assert capture(prob, real, top=0.25) == 0.75  # 1 of 4 cells, 3 of 4 hotspots
