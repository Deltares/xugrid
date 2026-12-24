from typing import NamedTuple

import numpy as np
import pytest
import xarray as xr
from scipy import sparse, spatial

import xugrid
from xugrid.ugrid.crs import CrsPlaceholder

from . import (
    has_geopandas,
    requires_geopandas,
    requires_matplotlib,
    requires_meshkernel,
    requires_numba_celltree,
    requires_pyproj,
    requires_shapely,
)

try:
    import meshkernel as mk
except ImportError:
    pass

if has_geopandas:
    import pyproj
    import shapely

NAME = "network1d"


def grid1d(dataset=None, indexes=None, crs=None, attrs=None):
    xy = np.array(
        [
            [0.0, 0.0],
            [1.0, 1.0],
            [2.0, 2.0],
        ]
    )
    grid = xugrid.Ugrid1d(
        node_x=xy[:, 0],
        node_y=xy[:, 1],
        fill_value=-1,
        edge_node_connectivity=np.array([[0, 1], [1, 2]]),
        dataset=dataset,
        indexes=indexes,
        crs=crs,
        attrs=attrs,
    )
    return grid


def test_ugrid1d_init():
    grid = grid1d()
    assert grid.name == NAME
    assert grid._dataset is None
    assert grid.node_x.flags["C_CONTIGUOUS"]
    assert grid.node_y.flags["C_CONTIGUOUS"]


@pytest.mark.parametrize("edges", [[[0, 1]], []])
def test_node_adjacency_includes_isolated_nodes(edges):
    grid = xugrid.Ugrid1d(
        np.arange(3, dtype=float),
        np.zeros(3),
        fill_value=-1,
        edge_node_connectivity=np.array(edges, dtype=int).reshape(-1, 2),
    )
    for matrix in (grid.node_node_connectivity, grid.directed_node_node_connectivity):
        assert matrix.shape == (3, 3)
        assert matrix.getrow(2).nnz == 0
    np.testing.assert_array_equal(np.sort(grid.topological_sort_by_dfs()), [0, 1, 2])


def test_interpolate_na_with_isolated_node():
    grid = xugrid.Ugrid1d(
        np.arange(3, dtype=float),
        np.zeros(3),
        fill_value=-1,
        edge_node_connectivity=np.array([[0, 1]]),
    )
    values = xr.DataArray([1.0, np.nan, 3.0], dims=[grid.node_dimension])
    result = xugrid.UgridDataArray(values, grid).ugrid.interpolate_na()
    np.testing.assert_array_equal(result.values, [1.0, 1.0, 3.0])


def test_safe_attrs():
    # .attrs should return a copy
    grid = grid1d()
    assert grid.attrs == grid.attrs
    assert grid._attrs is not grid.attrs


def test_ugrid1d_alternative_init():
    custom_attrs = {
        "node_dimension": "nNetNode",
        "name": "mesh1d",
        "node_coordinates": "mesh1d_node_x mesh1d_node_y",
    }
    indexes = {"node_x": "mesh1d_node_x", "node_y": "mesh1d_node_y"}
    grid = grid1d(indexes=indexes, attrs=custom_attrs)
    assert grid.node_dimension == "nNetNode"
    assert grid.name == NAME
    # name in attrs should be overwritten by given name.
    assert grid._attrs["name"] == NAME

    with pytest.raises(ValueError, match="Provide either dataset or attrs, not both"):
        grid1d(dataset=xr.Dataset, attrs=custom_attrs)

    with pytest.raises(ValueError, match="indexes must be provided for dataset"):
        grid1d(dataset=xr.Dataset, indexes=None)

    with pytest.raises(ValueError, match="indexes must be provided for attrs"):
        grid1d(attrs=custom_attrs)


def test_ugrid1d_properties():
    # These are defined in the base class
    grid = grid1d()
    assert grid.node_dimension == f"{NAME}_nNodes"
    assert grid.edge_dimension == f"{NAME}_nEdges"
    assert grid.n_node == 3
    assert grid.n_edge == 2
    assert grid.facets == {"node": grid.node_dimension, "edge": grid.edge_dimension}
    expected_coords = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    assert np.allclose(grid.node_coordinates, expected_coords)
    assert np.allclose(grid.edge_x, [0.5, 1.5])
    assert np.allclose(grid.edge_y, [0.5, 1.5])
    assert np.allclose(grid.edge_coordinates, np.column_stack([[0.5, 1.5], [0.5, 1.5]]))
    assert grid.bounds == (0.0, 0.0, 2.0, 2.0)
    assert isinstance(grid.node_edge_connectivity, sparse.csr_matrix)
    assert isinstance(grid.node_node_connectivity, sparse.csr_matrix)
    assert isinstance(grid.directed_node_node_connectivity, sparse.csr_matrix)
    assert isinstance(grid.directed_edge_edge_connectivity, sparse.csr_matrix)

    expected_coords = [
        [[0.0, 0.0], [1.0, 1.0]],
        [[1.0, 1.0], [2.0, 2.0]],
    ]
    actual_coords = grid.edge_node_coordinates
    assert actual_coords.shape == (2, 2, 2)
    assert np.allclose(actual_coords, expected_coords)
    assert isinstance(grid.attrs, dict)

    coords = grid.coords
    assert isinstance(coords, dict)
    assert np.array_equal(coords[grid.node_dimension], grid.node_coordinates)
    assert np.array_equal(coords[grid.edge_dimension], grid.edge_coordinates)

    with pytest.raises(ValueError, match="start_index must be 0 or 1, received: 2"):
        grid.start_index = 2
    grid.start_index = 1
    assert grid._start_index == 1

    assert isinstance(grid.node_kdtree, spatial.KDTree)
    assert isinstance(grid.edge_kdtree, spatial.KDTree)


def test_ugrid1d_optional_attributes():
    # Check whether edge coordinates end up in the _indexes
    ds = grid1d().to_dataset(optional_attributes=True)
    grid = xugrid.Ugrid1d.from_dataset(ds)
    assert grid._indexes == {
        "node_x": "network1d_node_x",
        "node_y": "network1d_node_y",
        "edge_x": "network1d_edge_x",
        "edge_y": "network1d_edge_y",
    }


def test_ugrid1d_clip_box():
    grid = grid1d()
    # The edge centroids are at (0.5, 0.5) and (1.5, 1.5).
    actual = grid.clip_box(0.0, 0.0, 1.0, 1.0)
    assert actual.n_edge == 1
    assert np.array_equal(actual.edge_node_connectivity, [[0, 1]])
    assert np.array_equal(actual.node_x, [0.0, 1.0])
    # A box around the whole grid returns the grid itself.
    assert grid.clip_box(*grid.bounds) is grid


def test_ugrid1d_egde_bounds():
    grid = grid1d()
    expected = np.array(
        [
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 2.0, 2.0],
        ]
    )
    actual = grid.edge_bounds
    assert actual.shape == (2, 4)
    assert np.allclose(actual, expected)


@requires_pyproj
def test_validate_crs():
    import pyproj

    grid = grid1d()
    assert grid._validate_crs(None, True) == (None, True)
    assert grid._validate_crs(None, False) == (None, False)

    placeholder = CrsPlaceholder({})
    assert grid._validate_crs(placeholder, True) == (placeholder, True)
    assert grid._validate_crs(placeholder, False) == (placeholder, False)

    crs = pyproj.CRS.from_epsg(28992)
    # CRS overrides projected argument
    expected = (crs, True)
    assert grid._validate_crs(crs, True) == expected
    assert grid._validate_crs(crs, False) == expected
    assert grid._validate_crs("EPSG:28992", True) == expected
    assert grid._validate_crs("EPSG:28992", False) == expected
    expected = (pyproj.CRS.from_epsg(4326), False)
    assert grid._validate_crs("EPSG:4326", True) == expected
    assert grid._validate_crs("EPSG:4326", False) == expected

    with pytest.raises(ValueError, match="Unsupported CRS"):
        # Test a geocentric non-projected, non-geographic CRS
        grid._validate_crs("EPSG:4328", True) == expected


@requires_pyproj
def test_ugrid1d_update_coordinate_attrs():
    grid = grid1d()
    obj = xr.DataArray(np.ones(grid.n_edge), dims=(grid.edge_dimension,))
    obj = grid.assign_edge_coords(obj)
    grid._indexes["edge_x"] = "network1d_edge_x"
    grid._indexes["edge_y"] = "network1d_edge_y"
    grid.set_crs(epsg=4326)
    grid._update_coordinate_attrs(obj)
    assert obj["network1d_edge_x"].attrs["standard_name"] == "longitude"
    assert obj["network1d_edge_y"].attrs["standard_name"] == "latitude"


@requires_pyproj
def test_set_crs():
    grid = grid1d()

    with pytest.raises(ValueError, match="Must pass either"):
        grid.set_crs()

    grid.set_crs("epsg:28992")
    assert grid.crs == pyproj.CRS.from_epsg(28992)

    # This is allowed: the same crs
    grid.set_crs("epsg:28992")
    assert grid.crs == pyproj.CRS.from_epsg(28992)

    # This is not allowed ...
    with pytest.raises(ValueError, match="The Ugrid already has a CRS"):
        grid.set_crs("epsg:4326")

    # Unless explicitly set with allow_override
    grid.set_crs("epsg:4326", allow_override=True)
    assert grid.crs == pyproj.CRS.from_epsg(4326)

    # Test espg alternative arg
    grid.crs = None
    grid.set_crs(epsg=28992)
    assert grid.crs == pyproj.CRS.from_epsg(28992)

    # Cannot set crs if a placeholder is in place.
    grid.crs = xugrid.ugrid.crs.CrsPlaceholder({})
    with pytest.raises(ValueError, match="The Ugrid already has a CRS"):
        grid.set_crs(epsg=28992)
    # Unless allow_override
    grid.set_crs(epsg=28992, allow_override=True)
    assert grid.crs == pyproj.CRS.from_epsg(28992)


def test_ugrid1d_assign_derived_coordinates():
    grid = grid1d()
    obj = xr.DataArray(np.ones(grid.n_edge), dims=(grid.edge_dimension,))
    obj = grid._assign_derived_coords(obj)
    assert "network1d_edge_x" in obj.coords
    assert "network1d_edge_y" in obj.coords


@requires_pyproj
def test_to_crs():
    grid = grid1d()

    with pytest.raises(ValueError, match="Cannot transform naive geometries"):
        grid.to_crs("epsg:28992")

    grid.set_crs("epsg:4326")

    # Skip reprojection
    same = grid.to_crs("epsg:4326")
    assert np.allclose(same.node_coordinates, grid.node_coordinates)

    reprojected = grid.to_crs("epsg:28992")
    assert reprojected.crs == pyproj.CRS.from_epsg(28992)
    assert (~(grid.node_coordinates == reprojected.node_coordinates)).all()

    grid.crs = xugrid.ugrid.crs.CrsPlaceholder({})
    with pytest.raises(ValueError, match="Cannot transform geometries"):
        grid.to_crs(epsg=28992)


@requires_pyproj
def test_ugrid1d_write_grid_mapping():
    grid = grid1d()
    grid.set_crs(epsg=28992)
    dataset = grid.to_dataset()
    assert "network1d_crs" in dataset
    attrs = dataset["network1d_crs"].attrs
    assert "name" in attrs
    assert attrs["epsg"] == 28992
    assert pyproj.CRS.from_wkt(attrs["crs_wkt"]).to_epsg() == 28992


def test_to_dataset():
    def check_attrs(ds):
        attrs = ds[NAME].attrs.copy()
        attrs.pop("cf_role")
        attrs.pop("long_name")
        attrs.pop("topology_dimension")
        ds_contents = tuple(ds.dims) + tuple(ds.coords) + tuple(ds.data_vars)
        for values in attrs.values():
            # e.g node_coordinates are joined by a whitespace.
            for value in values.split(" "):
                assert value in ds_contents

    grid = grid1d()
    ds = grid.to_dataset()
    assert isinstance(ds, xr.Dataset)
    assert f"{NAME}" in ds
    assert f"{NAME}_nNodes" in ds.dims
    assert f"{NAME}_nEdges" in ds.dims
    assert f"{NAME}_node_x" in ds.coords
    assert f"{NAME}_node_y" in ds.coords
    assert f"{NAME}_edge_nodes" in ds
    check_attrs(ds)

    ds = grid.to_dataset(optional_attributes=True)
    assert f"{NAME}_edge_x" in ds.coords
    assert f"{NAME}_edge_y" in ds.coords
    check_attrs(ds)


def test_ugrid1d_dataset_roundtrip():
    grid = grid1d()
    ds = grid.to_dataset()
    grid2 = xugrid.Ugrid1d.from_dataset(grid.to_dataset())
    assert isinstance(grid2._dataset, xr.Dataset)
    assert grid2._dataset == ds


def test_ugrid1d_from_meshkernel():
    class Mesh1d(NamedTuple):
        node_x: np.ndarray
        node_y: np.ndarray
        edge_nodes: np.ndarray

    mesh1d = Mesh1d(
        node_x=np.array(
            [
                0.0,
                0.8975979,
                1.7951958,
                2.6927937,
                3.5903916,
                4.48798951,
                5.38558741,
                6.28318531,
            ]
        ),
        node_y=np.array(
            [
                0.00000000e00,
                7.81831482e-01,
                9.74927912e-01,
                4.33883739e-01,
                -4.33883739e-01,
                -9.74927912e-01,
                -7.81831482e-01,
                -2.44929360e-16,
            ]
        ),
        edge_nodes=np.array([0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 0, 0]),
    )

    grid = xugrid.Ugrid1d.from_meshkernel(mesh1d)
    assert grid.n_edge == 8
    assert np.allclose(mesh1d.node_x, grid.node_x)
    assert np.allclose(mesh1d.node_y, grid.node_y)
    assert np.allclose(grid.edge_node_connectivity, mesh1d.edge_nodes.reshape((8, 2)))


def test_ugrid1d_from_dataset_transposed():
    grid = grid1d()
    ds_T = grid.to_dataset().transpose()
    new = xugrid.Ugrid1d.from_dataset(ds_T)
    assert np.array_equal(new.edge_node_connectivity, grid.edge_node_connectivity)


def test_clear_geometry_properties():
    grid = grid1d()
    for attr in [
        "_mesh",
        "_meshkernel",
        "_node_kdtree",
        "_edge_kdtree",
        "_celltree",
        "_xmin",
        "_xmax",
        "_ymin",
        "_ymax",
        "_edge_x",
        "_edge_y",
    ]:
        setattr(grid, attr, 1)
        grid._clear_geometry_properties()
        assert getattr(grid, attr) is None


def test_topology_dimension():
    grid = grid1d()
    assert grid.topology_dimension == 1


def test_dimensions():
    grid = grid1d()
    assert grid.node_dimension == f"{NAME}_nNodes"
    assert grid.edge_dimension == f"{NAME}_nEdges"
    assert grid.dims == {f"{NAME}_nNodes", f"{NAME}_nEdges"}
    assert grid.sizes == {
        f"{NAME}_nNodes": 3,
        f"{NAME}_nEdges": 2,
    }
    with pytest.warns(FutureWarning):
        assert grid.dimensions == grid.sizes


@requires_meshkernel
def test_mesh():
    grid = grid1d()
    assert isinstance(grid.mesh, mk.Mesh1d)


@requires_meshkernel
def test_meshkernel():
    grid = grid1d()
    assert isinstance(grid.meshkernel, mk.MeshKernel)


def test_is_cyclic():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 1.0, 0.0])
    edge_nodes = np.array(
        [
            [0, 1],
            [1, 2],
            [2, 0],
        ]
    )
    cycle = xugrid.Ugrid1d(x, y, -1, edge_nodes)
    assert cycle.is_cyclic

    edge_nodes = np.array(
        [
            [0, 1],
            [1, 2],
            [0, 2],
        ]
    )
    dag = xugrid.Ugrid1d(x, y, -1, edge_nodes)
    assert not dag.is_cyclic


@requires_shapely
def test_from_shapely():
    with pytest.raises(TypeError):
        xy = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 0.0],
            ]
        )
        xugrid.Ugrid1d.from_shapely(geometry=[shapely.polygons(xy)])

    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 0.0, 0.0])
    grid = xugrid.Ugrid1d.from_shapely(geometry=shapely.linestrings(x, y))
    assert isinstance(grid, xugrid.Ugrid1d)


@requires_geopandas
def test_from_geodataframe():
    import geopandas as gpd
    import shapely

    with pytest.raises(TypeError, match="Expected GeoDataFrame"):
        xugrid.Ugrid1d.from_geodataframe(1)

    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 0.0, 0.0])
    gdf = gpd.GeoDataFrame(geometry=[shapely.linestrings(x, y)])
    grid = xugrid.Ugrid1d.from_geodataframe(gdf)
    assert isinstance(grid, xugrid.Ugrid1d)


@requires_shapely
def test_to_shapely():
    grid = grid1d()

    points = grid.to_shapely(f"{NAME}_nNodes")
    assert isinstance(points[0], shapely.Geometry)

    lines = grid.to_shapely(f"{NAME}_nEdges")
    assert isinstance(lines[0], shapely.Geometry)


def test_sel():
    grid = grid1d()
    obj = xr.DataArray(
        data=[0, 1],
        dims=[grid.edge_dimension],
    )
    with pytest.raises(ValueError, match="Ugrid1d only supports slice indexing"):
        grid.sel(obj=obj, x=1.0, y=1.0)
    with pytest.raises(ValueError, match="Ugrid1d does not support steps"):
        grid.sel(obj=obj, x=slice(0, 2, 1), y=slice(0, 2, 1))
    with pytest.raises(ValueError, match="slice start should be smaller"):
        grid.sel(obj, x=slice(2, 0), y=slice(0, 2))

    actual = grid.sel(obj=obj, x=slice(0, 1), y=slice(0, 1))
    assert isinstance(actual, tuple)
    new_obj, new_grid = actual

    assert isinstance(new_obj, xr.DataArray)
    assert isinstance(new_grid, xugrid.Ugrid1d)
    assert new_obj.dims[0] == f"{NAME}_nEdges"
    assert new_grid.edge_dimension == f"{NAME}_nEdges"
    assert np.array_equal(new_obj.values, [0])


@requires_numba_celltree
def test_sel_points():
    grid = grid1d()
    obj = xr.DataArray(
        data=[10, 11],
        dims=[grid.edge_dimension],
    )
    x = [1.5, 0.5, 0.0]
    y = [1.5, 0.5, 0.1]

    actual = grid.sel_points(obj=obj, x=x, y=y, out_of_bounds="ignore")
    np.testing.assert_allclose(actual.values, [11, 10, np.nan])
    np.testing.assert_allclose(actual["network1d_x"].values, x)
    np.testing.assert_allclose(actual["network1d_y"].values, y)

    # Check if out_of_bounds raises ValueError
    with pytest.raises(ValueError):
        grid.sel_points(obj=obj, x=x, y=y, out_of_bounds="raise")

    # Test with tolerance
    actual = grid.sel_points(obj=obj, x=x, y=y, tolerance=0.1, out_of_bounds="ignore")
    np.testing.assert_allclose(actual.values, [11, 10, 10])

    obj = xr.DataArray(
        data=np.arange(grid.n_node),
        dims=[grid.node_dimension],
    )
    actual = grid.sel_points(obj=obj, x=x, y=y, out_of_bounds="ignore")
    np.testing.assert_allclose(actual.values, [1, 0, np.nan])


@requires_numba_celltree
def test_intersect_line():
    grid = grid1d()
    obj = xr.DataArray([0, 1, 2, 3], dims=[grid.edge_dimension])

    p0 = (2.0, 0.0)
    p1 = (0.0, 1.0)
    actual = grid.intersect_line(obj, start=p0, end=p1)
    expected_s = np.sqrt((2 / 3) ** 2 + (1 + 1 / 3) ** 2)
    assert isinstance(actual, xr.DataArray)
    assert actual.dims == (grid.edge_dimension,)
    assert np.array_equal(actual.to_numpy(), [0])
    assert np.allclose(actual[f"{NAME}_x"], [(2 / 3)])
    assert np.allclose(actual[f"{NAME}_y"], [(2 / 3)])
    assert np.allclose(actual[f"{NAME}_s"], [expected_s])

    actual = grid.intersect_line(obj, start=p1, end=p0)
    assert np.array_equal(actual.to_numpy(), [0])


@requires_shapely
def test_intersect_linestring():
    grid = grid1d()
    obj = xr.DataArray([0, 1, 2], dims=[grid.edge_dimension])
    linestring = shapely.geometry.LineString(
        [
            [0.0, 2.0],
            [1.0, 0.0],
            [1.5, 2.0],
        ]
    )
    actual = grid.intersect_linestring(obj, linestring)
    assert isinstance(actual, xr.DataArray)
    assert actual.dims == (grid.edge_dimension,)
    assert np.array_equal(actual.to_numpy(), [0, 1])
    assert np.allclose(actual[f"{NAME}_x"], [(2 / 3), 1 + (1 / 3)])
    assert np.allclose(actual[f"{NAME}_y"], [(2 / 3), 1 + (1 / 3)])
    assert np.allclose(actual[f"{NAME}_s"], [1.491, 3.610], atol=1e-3)


def test_topology_subset():
    grid = grid1d()
    edge_indices = np.array([1])
    actual = grid.topology_subset(edge_indices)
    assert np.array_equal(actual.edge_node_connectivity, [[0, 1]])
    assert np.array_equal(actual.node_x, [1.0, 2.0])
    assert np.array_equal(actual.node_y, [1.0, 2.0])


def test_reindex_like():
    grid = grid1d()
    index = np.array([1, 0])
    reordered = grid.topology_subset(index)
    obj = xr.DataArray(index, dims=(reordered.edge_dimension))
    reindexed = reordered.reindex_like(grid, obj=obj)
    assert np.array_equal(reindexed, [0, 1])


@requires_matplotlib
def test_ugrid1d_plot():
    from matplotlib.collections import LineCollection

    grid = grid1d()
    primitive = grid.plot()
    assert isinstance(primitive, LineCollection)


def test_ugrid1d_rename():
    grid = grid1d()
    original_indexes = grid._indexes.copy()
    original_attrs = grid._attrs.copy()

    renamed = grid.rename("__renamed")

    # Check that original is unchanged
    assert grid._attrs == original_attrs
    assert grid._indexes == original_indexes
    assert renamed._attrs == {
        "cf_role": "mesh_topology",
        "long_name": "Topology data of 1D network",
        "topology_dimension": 1,
        "node_dimension": "__renamed_nNodes",
        "edge_dimension": "__renamed_nEdges",
        "edge_node_connectivity": "__renamed_edge_nodes",
        "node_coordinates": "__renamed_node_x __renamed_node_y",
        "edge_coordinates": "__renamed_edge_x __renamed_edge_y",
    }
    assert renamed._indexes == {
        "node_x": "__renamed_node_x",
        "node_y": "__renamed_node_y",
    }
    assert renamed.name == "__renamed"


def test_ugrid1d_rename_with_dataset():
    grid = grid1d()
    grid2 = xugrid.Ugrid1d.from_dataset(grid.to_dataset())
    original_dataset = grid2._dataset.copy()

    renamed2 = grid2.rename("__renamed")
    dataset = renamed2._dataset
    assert grid2._dataset.equals(original_dataset)
    assert sorted(dataset.data_vars) == ["__renamed", "__renamed_edge_nodes"]
    assert sorted(dataset.dims) == ["__renamed_nEdges", "__renamed_nNodes", "two"]
    assert sorted(dataset.coords) == ["__renamed_node_x", "__renamed_node_y"]


def test_topology_sort_by_dfs():
    grid = grid1d()
    vertices = grid.topological_sort_by_dfs()
    assert isinstance(vertices, np.ndarray)
    assert np.array_equal(vertices, [0, 1, 2])


def test_contract_vertices():
    grid = grid1d()
    new = grid.contract_vertices(indices=[0, 2])
    assert isinstance(new, xugrid.Ugrid1d)
    assert new.n_node == 2
    # The nodes have been renumbered
    assert np.array_equal(new.edge_node_connectivity, [[0, 1]])


def test_remove_self_loops():
    xy = np.array(
        [
            [0.0, 10.0],
            [3.0, 13.0],  # Disconnected
            [1.0, 11.0],
            [2.0, 12.0],
        ]
    )
    edges = np.array(
        [
            [0, 0],
            [1, 1],
            [0, 2],
            [2, 2],
            [2, 3],
            [3, 3],
        ]
    )
    grid = xugrid.Ugrid1d(*xy.T, -1, edges)
    actual = grid.remove_self_loops()
    assert isinstance(actual, xugrid.Ugrid1d)
    assert actual.n_node == 3
    assert actual.n_edge == 2
    assert np.array_equal(actual.node_x, [0.0, 1.0, 2.0])
    assert np.array_equal(actual.node_y, [10.0, 11.0, 12.0])
    assert np.array_equal(actual.edge_node_connectivity, [[0, 1], [1, 2]])


def test_get_connectivity_matrix():
    xy = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [3.0, 0.0],
        ]
    )
    grid = xugrid.Ugrid1d(
        node_x=xy[:, 0],
        node_y=xy[:, 1],
        fill_value=-1,
        edge_node_connectivity=np.array([[0, 1], [1, 2]]),
    )
    with pytest.raises(ValueError, match="Expected network1d_nNodes; got: abc"):
        grid.get_connectivity_matrix(dim="abc", xy_weights=True)

    connectivity = grid.get_connectivity_matrix(grid.node_dimension, True)
    assert isinstance(connectivity, sparse.csr_matrix)
    assert np.allclose(connectivity.data, [1.5, 1.5, 0.75, 0.75])
    assert np.array_equal(connectivity.indices, [1, 0, 2, 1])


def test_get_coordinates():
    xy = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [3.0, 0.0],
        ]
    )
    grid = xugrid.Ugrid1d(
        node_x=xy[:, 0],
        node_y=xy[:, 1],
        fill_value=-1,
        edge_node_connectivity=np.array([[0, 1], [1, 2]]),
    )
    with pytest.raises(
        ValueError, match="Expected network1d_nNodes or network1d_nEdges; got: abc"
    ):
        grid.get_coordinates(dim="abc")

    assert isinstance(grid.get_coordinates(grid.node_dimension), np.ndarray)
    assert isinstance(grid.get_coordinates(grid.edge_dimension), np.ndarray)


def test_equals():
    grid = grid1d()
    grid_copy = grid1d()
    assert grid.equals(grid)
    assert grid.equals(grid_copy)
    xr_grid = grid.to_dataset()
    assert not grid.equals(xr_grid)
    grid_copy._attrs["attr"] = "something_else"
    # Dataset.identical is called so returns False
    assert not grid.equals(grid_copy)


def test_ugrid1d_create_data_array():
    grid = grid1d()

    uda = grid.create_data_array(np.zeros(grid.n_node), facet="node")
    assert isinstance(uda, xugrid.UgridDataArray)

    uda = grid.create_data_array(np.zeros(grid.n_edge), facet="edge")
    assert isinstance(uda, xugrid.UgridDataArray)

    # Error on facet
    with pytest.raises(ValueError, match="Invalid facet"):
        grid.create_data_array([1, 2, 3], facet="face")

    # Error on on dimensions
    with pytest.raises(ValueError, match="Can only create DataArrays from 1D arrays"):
        grid.create_data_array([[1, 2, 3]], facet="node")

    # Error on size
    with pytest.raises(ValueError, match="Conflicting sizes"):
        grid.create_data_array([1, 2, 3, 4], facet="node")


def test_ugrid1d_format_connectivity():
    grid = grid1d()
    assert isinstance(grid.edge_node_connectivity, np.ndarray)
    assert isinstance(
        grid.format_connectivity_as_sparse(grid.edge_node_connectivity),
        sparse.csr_matrix,
    )
    assert isinstance(grid.node_node_connectivity, sparse.csr_matrix)
    assert isinstance(
        grid.format_connectivity_as_dense(grid.node_node_connectivity), np.ndarray
    )
    assert isinstance(
        grid.format_connectivity_as_sparse(grid.node_node_connectivity.tocoo()),
        sparse.csr_matrix,
    )


def test_ugrid1d_length():
    grid = grid1d()
    length = grid.edge_length
    assert isinstance(length, np.ndarray)
    assert length.shape == (grid.n_edge,)
    assert np.allclose(length, [np.sqrt(2), np.sqrt(2)])


@requires_numba_celltree
def test_ugrid1d_refine_by_vertices():
    node_xy = np.array(
        [
            [0.0, 0.0],
            [5.0, 5.0],
            [10.0, 5.0],
            [15.0, 0.0],
            [15.0, 10.0],
        ]
    )
    edge_nodes = np.array(
        [
            [0, 1],
            [1, 2],
            [2, 3],
            [2, 4],
        ]
    )
    grid = xugrid.Ugrid1d(*node_xy.T, -1, edge_nodes)
    vertices = np.array(
        [
            [7.5, 5.0],
            [12.5, 2.5],
            [12.5, 7.5],
            [1.0, 1.0],
            [4.0, 4.0],
        ]
    )
    expected_edge_node_coordinates = np.array(
        [
            [[0.0, 0.0], [1.0, 1.0]],
            [[1.0, 1.0], [4.0, 4.0]],
            [[4.0, 4.0], [5.0, 5.0]],
            [[5.0, 5.0], [7.5, 5.0]],
            [[7.5, 5.0], [10.0, 5.0]],
            [[10.0, 5.0], [12.5, 2.5]],
            [[12.5, 2.5], [15.0, 0.0]],
            [[10.0, 5.0], [12.5, 7.5]],
            [[12.5, 7.5], [15.0, 10.0]],
        ]
    )
    expected_edge_node_connectivity = np.array(
        [[0, 8], [8, 9], [9, 1], [1, 5], [5, 2], [2, 6], [6, 3], [2, 7], [7, 4]]
    )
    expected_new_index = np.array([8, 9, 5, 6, 7])
    new = grid.refine_by_vertices(vertices)
    np.testing.assert_allclose(
        new.edge_node_coordinates, expected_edge_node_coordinates
    )
    np.testing.assert_equal(new.edge_node_connectivity, expected_edge_node_connectivity)
    # Test with return_index option = True
    new, new_index = grid.refine_by_vertices(vertices, return_index=True)
    np.testing.assert_allclose(
        new.edge_node_coordinates, expected_edge_node_coordinates
    )
    np.testing.assert_equal(new_index, expected_new_index)
    actual_vertices = new.node_coordinates[new_index]
    # Test if returned indices indeed point to inserted vertices (regardless of order)
    np.testing.assert_array_almost_equal(
        np.sort(actual_vertices.flat), np.sort(vertices.flat)
    )

    # Test if error upon trying to insert vertices that are not present
    vertices_wrong = np.array(
        [
            [5.0, 6.0],
            [12.5, 2.5],
            [12.5, 7.5],
        ]
    )
    with pytest.raises(
        ValueError, match="The following vertices are not located on any edge"
    ):
        grid.refine_by_vertices(vertices_wrong)

    # Test tolerance passed through correctly
    vertices[:, 0] += 0.01
    expected_edge_node_coordinates = np.array(
        [
            [[0.0, 0.0], [1.01, 1.0]],
            [[1.01, 1.0], [4.01, 4.0]],
            [[4.01, 4.0], [5.0, 5.0]],
            [[5.0, 5.0], [7.51, 5.0]],
            [[7.51, 5.0], [10.0, 5.0]],
            [[10.0, 5.0], [12.51, 2.5]],
            [[12.51, 2.5], [15.0, 0.0]],
            [[10.0, 5.0], [12.51, 7.5]],
            [[12.51, 7.5], [15.0, 10.0]],
        ]
    )
    new = grid.refine_by_vertices(vertices, tolerance=0.01)
    np.testing.assert_allclose(
        new.edge_node_coordinates, expected_edge_node_coordinates
    )
    np.testing.assert_equal(new.edge_node_connectivity, expected_edge_node_connectivity)


def test_nearest_interpolate():
    node_x = np.array([0.0, 1.0, 1.9, 3.0, 4.0])
    node_y = np.zeros_like(node_x)
    edge_node_connectivity = np.array(
        [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 4],
        ]
    )
    grid = xugrid.Ugrid1d(node_x, node_y, -1, edge_node_connectivity)
    data = np.array([0.0, np.nan, np.nan, np.nan, 4.0])
    nodedim = grid.node_dimension
    actual = grid._nearest_interpolate(data, nodedim, np.inf)
    assert np.allclose(actual, np.array([0.0, 0.0, 0.0, 4.0, 4.0]))

    actual = grid._nearest_interpolate(data, nodedim, 1.1)
    assert np.allclose(actual, np.array([0.0, 0.0, np.nan, 4.0, 4.0]), equal_nan=True)

    with pytest.raises(ValueError, match="All values are NA."):
        grid._nearest_interpolate(np.full_like(data, np.nan), nodedim, np.inf)

    # Test for edge dimension
    data = np.array([0.0, np.nan, np.nan, 4.0])
    actual = grid._nearest_interpolate(data, grid.edge_dimension, np.inf)
    assert np.allclose(actual, np.array([0.0, 0.0, 4.0, 4.0]))


def test_locate_nearest():
    grid = grid1d()
    xy = np.array(
        [
            [0.0, 0.0],
            [1.0, 1.0],
            [2.0, 2.0],
        ]
    )
    indices = grid.locate_nearest_node(xy)
    assert np.array_equal(indices, [0, 1, 2])

    indices = grid.locate_nearest_edge(grid.edge_coordinates)
    assert np.array_equal(indices, [0, 1])

    indices = grid.locate_nearest_node([[0.0, 10.0]], max_distance=1.0)
    assert np.array_equal(indices, [-1])

    indices = grid.locate_nearest_edge([[0.0, 10.0]], max_distance=1.0)
    assert np.array_equal(indices, [-1])
