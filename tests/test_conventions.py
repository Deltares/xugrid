from collections import ChainMap

import numpy as np
import pytest
import xarray as xr

import xugrid
from xugrid.ugrid import conventions as cv


def test_infer_xy_coords():
    def assign_node_coords(ds: xr.Dataset, name: str, stdname: str = None):
        if stdname:
            attrs = {"standard_name": stdname}
        else:
            attrs = None

        da = xr.DataArray([0.0, 1.0], dims=["node"], attrs=attrs)
        return ds.assign_coords({name: da})

    # All have standard names: take all
    ds = xr.Dataset()
    ds = assign_node_coords(ds, "x", "projection_x_coordinate")
    ds = assign_node_coords(ds, "y", "projection_y_coordinate")
    ds = assign_node_coords(ds, "lon", "longitude")
    ds = assign_node_coords(ds, "lat", "latitude")
    candidates = ["x", "y", "lon", "lat"]
    x, y = cv._infer_xy_coords(ds, candidates)
    assert x == ["x", "lon"]
    assert y == ["y", "lat"]

    # Only lon and lat have standard names: take them.
    ds = xr.Dataset()
    ds = assign_node_coords(ds, "x")
    ds = assign_node_coords(ds, "y")
    ds = assign_node_coords(ds, "lon", "longitude")
    ds = assign_node_coords(ds, "lat", "latitude")
    x, y = cv._infer_xy_coords(ds, candidates)
    assert x == ["lon"]
    assert y == ["lat"]

    # Non have standard names: take the first two.
    ds = xr.Dataset()
    ds = assign_node_coords(ds, "x")
    ds = assign_node_coords(ds, "y")
    ds = assign_node_coords(ds, "lon")
    ds = assign_node_coords(ds, "lat")
    candidates = ["x", "y", "lon", "lat"]
    with pytest.warns(UserWarning):
        x, y = cv._infer_xy_coords(ds, candidates)
    assert x == ["x"]
    assert y == ["y"]

    # Only one: error
    ds = xr.Dataset()
    ds = assign_node_coords(ds, "x", "projection_x_coordinate")
    ds = assign_node_coords(ds, "y")
    candidates = ["x", "y"]
    with pytest.raises(cv.UgridCoordinateError):
        x, y = cv._infer_xy_coords(ds, candidates)

    # Only one: error
    ds = xr.Dataset()
    ds = assign_node_coords(ds, "x")
    ds = assign_node_coords(ds, "y", "projection_y_coordinate")
    candidates = ["x", "y"]
    with pytest.raises(cv.UgridCoordinateError):
        x, y = cv._infer_xy_coords(ds, candidates)


def test_get_dims_transposed():
    ds = xr.Dataset()
    edge_nodes = np.array(
        [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 4],
        ]
    ).transpose()
    ds["edge_nodes"] = xr.DataArray(data=edge_nodes, dims=("two", "n_edge"))
    ds["network1d"] = xr.DataArray(
        0,
        attrs={
            "edge_node_connectivity": "edge_nodes",
            "edge_dimension": "n_edge",
            "topology_dimension": 1,
        },
    )
    dimensions = cv._get_dimensions(
        ds,
        topologies=["network1d"],
        connectivity={"network1d": {"edge_node_connectivity": "edge_nodes"}},
        coordinates={"network1d": {}},
    )
    expected = {"network1d": {"edge_dimension": "n_edge"}}
    assert dimensions == expected


@pytest.fixture
def elevation_dataset():
    """One triangle with the topology and projected coordinates of elevation_nl."""
    node = "mesh2d_nNodes"
    face = "mesh2d_nFaces"
    x_attrs = {"standard_name": "projection_x_coordinate"}
    y_attrs = {"standard_name": "projection_y_coordinate"}
    topology = {
        "cf_role": "mesh_topology",
        "topology_dimension": 2,
        "node_dimension": node,
        "node_coordinates": "mesh2d_node_x mesh2d_node_y",
        "edge_dimension": "mesh2d_nEdges",
        "edge_node_connectivity": "mesh2d_edge_nodes",
        "face_dimension": face,
        "face_node_connectivity": "mesh2d_face_nodes",
        "max_face_nodes_dimension": "mesh2d_nMax_face_nodes",
        "face_coordinates": "mesh2d_face_x mesh2d_face_y",
    }
    return xr.Dataset(
        data_vars={
            "mesh2d": ((), 0, topology),
            "mesh2d_face_nodes": (
                (face, "nmax_face"),
                [[0, 1, 2]],
                {"cf_role": "face_node_connectivity", "start_index": 0},
            ),
            "elevation": (face, [5.0]),
        },
        coords={
            "mesh2d_node_x": (node, [0.0, 3.0, 0.0], x_attrs),
            "mesh2d_node_y": (node, [0.0, 0.0, 3.0], y_attrs),
            "mesh2d_face_x": (face, [1.0], x_attrs),
            "mesh2d_face_y": (face, [1.0], y_attrs),
        },
    )


class TestConventionsElevation:
    @pytest.fixture(autouse=True)
    def setup(self, elevation_dataset):
        self.ds = elevation_dataset
        self.coordinates = {
            "mesh2d": {
                "node_coordinates": (
                    ["mesh2d_node_x"],
                    ["mesh2d_node_y"],
                ),
                "face_coordinates": (
                    ["mesh2d_face_x"],
                    ["mesh2d_face_y"],
                ),
            }
        }
        self.connectivity = {
            "mesh2d": {
                "face_node_connectivity": "mesh2d_face_nodes",
            }
        }
        self.dimensions = {
            "mesh2d": {
                "edge_dimension": "mesh2d_nEdges",
                "face_dimension": "mesh2d_nFaces",
                "node_dimension": "mesh2d_nNodes",
            },
        }

    def test_get_topology(self):
        assert cv._get_topology(self.ds) == ["mesh2d"]

    def test_get_coordinates(self):
        actual = cv._get_coordinates(self.ds, ["mesh2d"])
        assert actual == self.coordinates

        ds = self.ds.copy()
        ds["mesh2d"].attrs["edge_coordinates"] = "mesh2d_edge_x mesh2d_edge_y"
        with pytest.warns(UserWarning):
            cv._get_coordinates(ds, ["mesh2d"])

        ds["mesh2d"].attrs["edge_coordinates"] = "mesh2d_edge_x"
        ds["mesh2d_edge_x"] = 0  # Put a dummy value in the dataset
        with pytest.raises(cv.UgridCoordinateError):
            cv._get_coordinates(ds, ["mesh2d"])

    def test_get_connectivity(self):
        actual = cv._get_connectivity(self.ds, ["mesh2d"])
        assert actual == self.connectivity

    def test_get_dimensions(self):
        ds = self.ds
        connectivity = cv._get_connectivity(ds, ["mesh2d"])
        coordinates = cv._get_coordinates(ds, ["mesh2d"])
        actual = cv._get_dimensions(ds, ["mesh2d"], connectivity, coordinates)
        assert actual == self.dimensions

    def test_get_dimensions__error(self):
        ds = self.ds.copy()
        ds["mesh2d_face_nodes"] = ds["mesh2d_face_nodes"].isel(nmax_face=0, drop=True)
        connectivity = cv._get_connectivity(ds, ["mesh2d"])
        coordinates = cv._get_coordinates(ds, ["mesh2d"])
        with pytest.raises(cv.UgridDimensionError):
            cv._get_dimensions(ds, ["mesh2d"], connectivity, coordinates)

    def test_topology(self):
        assert self.ds.ugrid_roles.topology == ["mesh2d"]

    def test_coordinates(self):
        assert self.ds.ugrid_roles.coordinates == self.coordinates

    def test_dimensions(self):
        assert self.ds.ugrid_roles.dimensions == self.dimensions

    def test_connectivity(self):
        assert self.ds.ugrid_roles.connectivity == self.connectivity

    def test_getitem(self):
        result = self.ds.ugrid_roles["mesh2d"]
        assert isinstance(result, ChainMap)

        with pytest.raises(KeyError):
            self.ds.ugrid_roles["mesh1d"]

        assert self.ds.ugrid_roles["mesh2d"]["node_coordinates"] == (
            ["mesh2d_node_x"],
            ["mesh2d_node_y"],
        )

    def test_repr(self):
        result = self.ds.ugrid_roles.__repr__()
        assert isinstance(result, str)

    def test_transposed(self):
        ds_T = self.ds.transpose()
        assert ds_T.ugrid_roles.topology == ["mesh2d"]
        assert ds_T.ugrid_roles.connectivity == self.connectivity
        assert ds_T.ugrid_roles.dimensions == self.dimensions
        assert ds_T.ugrid_roles.coordinates == self.coordinates


class TestCrsConventions:
    @pytest.fixture(autouse=True)
    def setup(self, elevation_dataset):
        self.ds = elevation_dataset
        self.coordinates = {
            "mesh2d": {
                "node_coordinates": (
                    ["mesh2d_node_x"],
                    ["mesh2d_node_y"],
                ),
                "face_coordinates": (
                    ["mesh2d_face_x"],
                    ["mesh2d_face_y"],
                ),
            }
        }
        self.connectivity = {
            "mesh2d": {
                "face_node_connectivity": "mesh2d_face_nodes",
            }
        }
        self.dimensions = {
            "mesh2d": {
                "edge_dimension": "mesh2d_nEdges",
                "face_dimension": "mesh2d_nFaces",
                "node_dimension": "mesh2d_nNodes",
            },
        }

    def test_get_grid_mapping_names(self):
        pyproj = pytest.importorskip("pyproj")

        # Setup doesn't contain any CRS data.
        expected = {"mesh2d": None}
        assert (
            cv._get_grid_mapping_names(self.ds, ["mesh2d"], self.dimensions) == expected
        )
        assert self.ds.ugrid_roles.grid_mapping_names == expected

        # Now add the CRS
        attrs = xugrid.ugrid.crs.crs_to_attrs(pyproj.CRS.from_epsg(28992))
        expected = {"mesh2d": "mesh2d_crs"}
        # Via attrs
        ds = self.ds.copy()
        ds["mesh2d_crs"] = xr.Variable((), 0, attrs=attrs)
        ds["elevation"].attrs["grid_mapping"] = "mesh2d_crs"
        assert cv._get_grid_mapping_names(ds, ["mesh2d"], self.dimensions) == expected
        assert ds.ugrid_roles.grid_mapping_names == expected
        # Via encoding
        ds = self.ds.copy()
        ds["mesh2d_crs"] = xr.Variable((), 0, attrs=attrs)
        ds["elevation"].encoding["grid_mapping"] = "mesh2d_crs"
        assert cv._get_grid_mapping_names(ds, ["mesh2d"], self.dimensions) == expected
        assert ds.ugrid_roles.grid_mapping_names == expected

        # Multiple grid mappings should raise
        ds["elevation2"] = ds["elevation"].copy()
        ds["elevation"].attrs["grid_mapping"] = "mesh2d_crs2"
        with pytest.raises(
            ValueError, match="Multiple grid mappings found for topology"
        ):
            ds.ugrid_roles.grid_mapping_names

    def test_grid_mapping_not_in_dataset(self):
        ds = self.ds.copy()
        ds["elevation"].attrs["grid_mapping"] = "mesh2d_crs"
        expected = {"mesh2d": None}
        with pytest.warns(UserWarning):
            assert (
                cv._get_grid_mapping_names(ds, ["mesh2d"], self.dimensions) == expected
            )

    def test_infer_projected(self):
        ds = self.ds.copy()
        result = cv._infer_projected(ds, ["mesh2d"], self.coordinates)
        assert result == {"mesh2d": True}

        # Test accessor as well
        assert ds.ugrid_roles.is_projected == {"mesh2d": True}

        coordnames = (
            "mesh2d_node_x",
            "mesh2d_node_y",
            "mesh2d_face_x",
            "mesh2d_face_y",
        )
        # Remove two.
        for name in coordnames[:2]:
            ds[name].attrs["standard_name"] = None
        result = cv._infer_projected(ds, ["mesh2d"], self.coordinates)
        assert result == {"mesh2d": True}

        # Remove all.
        for name in coordnames:
            ds[name].attrs["standard_name"] = None
        result = cv._infer_projected(ds, ["mesh2d"], self.coordinates)
        assert result == {"mesh2d": None}

        # Pop two.
        ds = self.ds.copy()
        for name in coordnames[:2]:
            ds[name].attrs.pop("standard_name")
        result = cv._infer_projected(ds, ["mesh2d"], self.coordinates)
        assert result == {"mesh2d": True}

        # Pop all.
        ds = self.ds.copy()
        for name in coordnames:
            ds[name].attrs.pop("standard_name")
        result = cv._infer_projected(ds, ["mesh2d"], self.coordinates)
        assert result == {"mesh2d": None}

        # Make it inconsistent
        ds = self.ds.copy()
        ds["mesh2d_node_x"].attrs["standard_name"] = "longitude"
        ds["mesh2d_node_y"].attrs["standard_name"] = "latitude"
        with pytest.warns(UserWarning):
            cv._infer_projected(ds, ["mesh2d"], self.coordinates)

        # Make it geograhic
        ds["mesh2d_face_x"].attrs["standard_name"] = "longitude"
        ds["mesh2d_face_y"].attrs["standard_name"] = "latitude"
        result = cv._infer_projected(ds, ["mesh2d"], self.coordinates)
        assert result == {"mesh2d": False}


class TestCompleteSpecification:
    """
    This test contains all attributes and variables.

    It is based on some D-Flow output dataset with data on nodes, edges, faces.
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        ds = xr.Dataset()
        ds["mesh2d"] = xr.DataArray(
            0,
            attrs={
                "cf_role": "mesh_topology",
                "long_name": "Topology data of 2D mesh",
                "topology_dimension": 2,
                "node_coordinates": "mesh2d_node_x mesh2d_node_y",
                "node_dimension": "mesh2d_nNodes",
                "max_face_nodes_dimension": "mesh2d_nMax_face_nodes",
                "edge_node_connectivity": "mesh2d_edge_nodes",
                "edge_dimension": "mesh2d_nEdges",
                "edge_coordinates": "mesh2d_edge_x mesh2d_edge_y",
                "face_node_connectivity": "mesh2d_face_nodes",
                "face_dimension": "mesh2d_nFaces",
                "edge_face_connectivity": "mesh2d_edge_faces",
                "face_coordinates": "mesh2d_face_x mesh2d_face_y",
            },
        )
        xy = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 1.0],
            ]
        )
        xy_edge = np.array(
            [
                [0.5, 0.0],
                [1.0, 0.5],
                [0.5, 1.0],
                [0.0, 0.5],
            ]
        )
        x_attrs = {"standard_name": "projection_x_coordinate"}
        y_attrs = {"standard_name": "projection_y_coordinate"}
        ds = ds.assign_coords(
            mesh2d_node_x=xr.DataArray(xy[:, 0], dims=["mesh2d_nNodes"], attrs=x_attrs)
        )
        ds = ds.assign_coords(
            mesh2d_node_y=xr.DataArray(xy[:, 1], dims=["mesh2d_nNodes"], attrs=y_attrs)
        )
        ds = ds.assign_coords(
            mesh2d_edge_x=xr.DataArray(
                xy_edge[:, 0], dims=["mesh2d_nEdges"], attrs=x_attrs
            )
        )
        ds = ds.assign_coords(
            mesh2d_edge_y=xr.DataArray(
                xy_edge[:, 1], dims=["mesh2d_nEdges"], attrs=y_attrs
            )
        )
        ds = ds.assign_coords(
            mesh2d_face_x=xr.DataArray([0.5], dims=["mesh2d_nFaces"], attrs=x_attrs)
        )
        ds = ds.assign_coords(
            mesh2d_face_y=xr.DataArray([0.5], dims=["mesh2d_nFaces"], attrs=y_attrs)
        )
        ds["mesh2d_face_nodes"] = xr.DataArray(
            data=[[0, 1, 2, 3]],
            dims=["mesh2d_nFaces", "mesh2d_nMax_face_nodes"],
            attrs={"_FillValue": -1, "start_index": 0},
        )
        ds["mesh2d_edge_nodes"] = xr.DataArray(
            data=[
                [0, 1],
                [1, 2],
                [2, 3],
                [3, 0],
            ],
            dims=["mesh2d_nEdges", "Two"],
            attrs={"_FillValue": -1, "start_index": 0},
        )
        ds["mesh2d_edge_faces"] = xr.DataArray(
            data=[
                [0, -1],
                [0, -1],
                [0, -1],
                [0, -1],
            ],
            dims=["mesh2d_nEdges", "Two"],
            attrs={"_FillValue": -1, "start_index": 0},
        )
        self.ds = ds

        self.coordinates = {
            "mesh2d": {
                "node_coordinates": (
                    ["mesh2d_node_x"],
                    ["mesh2d_node_y"],
                ),
                "edge_coordinates": (
                    ["mesh2d_edge_x"],
                    ["mesh2d_edge_y"],
                ),
                "face_coordinates": (
                    ["mesh2d_face_x"],
                    ["mesh2d_face_y"],
                ),
            }
        }
        self.connectivity = {
            "mesh2d": {
                "face_node_connectivity": "mesh2d_face_nodes",
                "edge_node_connectivity": "mesh2d_edge_nodes",
                "edge_face_connectivity": "mesh2d_edge_faces",
            }
        }
        self.dimensions = {
            "mesh2d": {
                "edge_dimension": "mesh2d_nEdges",
                "face_dimension": "mesh2d_nFaces",
                "node_dimension": "mesh2d_nNodes",
            },
        }

    def test_topology(self):
        assert self.ds.ugrid_roles.topology == ["mesh2d"]

    def test_coordinates(self):
        assert self.ds.ugrid_roles.coordinates == self.coordinates

    def test_dimensions(self):
        assert self.ds.ugrid_roles.dimensions == self.dimensions

    def test_connectivity(self):
        assert self.ds.ugrid_roles.connectivity == self.connectivity

    def test_dimension_name_mismatch_error(self):
        ds = self.ds.copy()

        ds["mesh2d_edge_nodes"] = xr.DataArray(
            data=[
                [0, 1],
                [1, 2],
                [2, 3],
                [3, 0],
            ],
            dims=["nEdges", "Two"],
            attrs={"_FillValue": -1, "start_index": 0},
        )

        with pytest.raises(
            cv.UgridDimensionError,
            match="edge_dimension: mesh2d_nEdges not in edge_node_connectivity",
        ):
            ds.ugrid_roles.dimensions

    def test_dimension_size_error(self):
        ds = self.ds.copy()

        ds["mesh2d_edge_nodes"] = xr.DataArray(
            data=[
                [0, 1, -1],
                [1, 2, -1],
                [2, 3, -1],
                [3, 0, -1],
            ],
            dims=["mesh2d_nEdges", "Three"],
            attrs={"_FillValue": -1, "start_index": 0},
        )

        with pytest.raises(cv.UgridDimensionError, match="Expected size 2"):
            ds.ugrid_roles.dimensions
