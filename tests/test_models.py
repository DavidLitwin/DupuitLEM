"""
Tests of DupuitLEM streampower models. Shear stress models are not tested
and are currently not recommended for use.

Date: 8 Oct 2020
"""

import numpy as np
import xarray as xr
from numpy.testing import assert_equal, assert_array_equal

from landlab import HexModelGrid, RasterModelGrid
from landlab.components import (
    GroundwaterDupuitPercolator,
    LinearDiffuser,
    FastscapeEroder,
)

from DupuitLEM import StreamPowerModel
from DupuitLEM.auxiliary_models import (
    HydrologySteadyStreamPower,
    RegolithConstantThickness,
)
from DupuitLEM.io import (
    load_fields_from_dataset,
    load_grid_from_dataset,
)


def test_stream_power_run_step():
    """
    Test that streampower model erodes material and
    maintains the permeable thickness.
    """
    mg = RasterModelGrid((3, 3), xy_spacing=10.0)
    mg.set_status_at_node_on_edges(
        right=mg.BC_NODE_IS_CLOSED,
        top=mg.BC_NODE_IS_CLOSED,
        left=mg.BC_NODE_IS_CLOSED,
        bottom=mg.BC_NODE_IS_FIXED_VALUE,
    )
    z = mg.add_ones("node", "topographic__elevation")
    z[1] = 1e-15
    zb = mg.add_zeros("node", "aquifer_base__elevation")
    mg.add_ones("node", "water_table__elevation")

    gdp = GroundwaterDupuitPercolator(mg, recharge_rate=1e-4)
    hm = HydrologySteadyStreamPower(mg, groundwater_model=gdp)
    sp = FastscapeEroder(
        mg,
        K_sp=1e-10,
        m_sp=1,
        n_sp=1,
        discharge_field="surface_water_area_norm__discharge",
    )
    ld = LinearDiffuser(mg, linear_diffusivity=1e-10)
    rm = RegolithConstantThickness(mg, uplift_rate=0.0)

    mdl = StreamPowerModel(
        mg,
        hydrology_model=hm,
        diffusion_model=ld,
        erosion_model=sp,
        regolith_model=rm,
    )

    mdl.run_step(1e5)

    assert z[4] < 1.0
    assert_equal(z[4] - zb[4], 1.0)


def test_stream_power_save_output(tmpdir):
    """
    Test that the streampower model saves the output fields
    requested.
    """
    mg = RasterModelGrid((3, 3), xy_spacing=10.0)
    mg.set_status_at_node_on_edges(
        right=mg.BC_NODE_IS_CLOSED,
        top=mg.BC_NODE_IS_CLOSED,
        left=mg.BC_NODE_IS_CLOSED,
        bottom=mg.BC_NODE_IS_FIXED_VALUE,
    )
    mg.add_ones("node", "topographic__elevation")
    mg.add_zeros("node", "aquifer_base__elevation")
    mg.add_ones("node", "water_table__elevation")

    gdp = GroundwaterDupuitPercolator(mg, recharge_rate=1e-4)
    hm = HydrologySteadyStreamPower(mg, groundwater_model=gdp)
    sp = FastscapeEroder(
        mg,
        K_sp=1e-10,
        m_sp=1,
        n_sp=1,
        discharge_field="surface_water_area_norm__discharge",
    )
    ld = LinearDiffuser(mg, linear_diffusivity=1e-10)
    rm = RegolithConstantThickness(mg, uplift_rate=0.0)

    output = {}
    output["output_interval"] = 10
    output["output_fields"] = [
        "at_node:topographic__elevation",
        "at_node:aquifer_base__elevation",
        "at_node:water_table__elevation",
    ]
    output["base_output_path"] = tmpdir.strpath + "test_"
    output["run_id"] = 0  # make this task_id if multiple runs

    mdl = StreamPowerModel(
        mg,
        hydrology_model=hm,
        diffusion_model=ld,
        erosion_model=sp,
        regolith_model=rm,
        total_morphological_time=1e9,
        output_dict=output,
    )

    mdl.run_model()

    ds = xr.open_dataset(mdl._output_path)
    mg1 = load_grid_from_dataset(ds)
    load_fields_from_dataset(ds, mg1)

    keys = [
        "topographic__elevation",
        "aquifer_base__elevation",
        "water_table__elevation",
    ]
    assert isinstance(mg1, RasterModelGrid)
    assert set(mg1.at_node.keys()) == set(keys)
    assert_equal(mg1.status_at_node, mg.status_at_node)


def test_stream_power_save_output_hex(tmpdir):
    """
    Test that streampower model saves the output on a
    hexagonal grid.
    """

    mg = HexModelGrid((3, 3), node_layout="rect", spacing=10.0)
    mg.status_at_node[mg.status_at_node == 1] = 4
    mg.status_at_node[1] = 1
    mg.add_ones("node", "topographic__elevation")
    mg.add_zeros("node", "aquifer_base__elevation")
    mg.add_ones("node", "water_table__elevation")

    gdp = GroundwaterDupuitPercolator(mg, recharge_rate=1e-4)
    hm = HydrologySteadyStreamPower(
        mg, groundwater_model=gdp, routing_method="Steepest"
    )
    sp = FastscapeEroder(
        mg,
        K_sp=1e-10,
        m_sp=1,
        n_sp=1,
        discharge_field="surface_water_area_norm__discharge",
    )
    ld = LinearDiffuser(mg, linear_diffusivity=1e-10)
    rm = RegolithConstantThickness(mg, uplift_rate=0.0)
    output = {}
    output["output_interval"] = 10
    output["output_fields"] = [
        "at_node:topographic__elevation",
        "at_node:aquifer_base__elevation",
        "at_node:water_table__elevation",
    ]
    output["base_output_path"] = "test_hex_"
    output["run_id"] = 0  # make this task_id if multiple runs

    mdl = StreamPowerModel(
        mg,
        hydrology_model=hm,
        diffusion_model=ld,
        erosion_model=sp,
        regolith_model=rm,
        total_morphological_time=1e9,
        output_dict=output,
    )

    mdl.run_model()

    ds = xr.open_dataset(mdl._output_path)
    mg1 = load_grid_from_dataset(ds)
    load_fields_from_dataset(ds, mg1)

    keys = [
        "topographic__elevation",
        "aquifer_base__elevation",
        "water_table__elevation",
    ]
    assert isinstance(mg1, HexModelGrid)
    assert set(mg1.at_node.keys()) == set(keys)
    assert_equal(mg1.status_at_node, mg.status_at_node)


def test_stream_power_run_step_subdivide():
    """
    Test that the streampower model subdivides the
    geomorphic timestep, and that this still updates
    topography and maintains permeable thickness.
    """
    mg = RasterModelGrid((3, 3), xy_spacing=10.0)
    mg.set_status_at_node_on_edges(
        right=mg.BC_NODE_IS_CLOSED,
        top=mg.BC_NODE_IS_CLOSED,
        left=mg.BC_NODE_IS_CLOSED,
        bottom=mg.BC_NODE_IS_FIXED_VALUE,
    )
    z = mg.add_ones("node", "topographic__elevation")
    z[1] = 1e-15
    zb = mg.add_zeros("node", "aquifer_base__elevation")
    mg.add_ones("node", "water_table__elevation")

    gdp = GroundwaterDupuitPercolator(mg, recharge_rate=1e-4)
    hm = HydrologySteadyStreamPower(mg, groundwater_model=gdp)
    sp = FastscapeEroder(
        mg,
        K_sp=1e-10,
        m_sp=1,
        n_sp=1,
        discharge_field="surface_water_area_norm__discharge",
    )
    ld = LinearDiffuser(mg, linear_diffusivity=1e-10)
    rm = RegolithConstantThickness(mg, uplift_rate=0.0)

    mdl = StreamPowerModel(
        mg,
        hydrology_model=hm,
        diffusion_model=ld,
        erosion_model=sp,
        regolith_model=rm,
    )

    mdl.run_step(1e5, dt_m_max=2e4)

    assert z[4] < 1.0
    assert_equal(z[4] - zb[4], 1.0)
    assert_equal(mdl.num_substeps, 5)


def test_stream_power_run_model_subdivide():
    """
    Test that the streampower model subdivides
    the geomorphic timestep when using the run_model
    method.

    (Check this - might not be right)
    """

    mg = RasterModelGrid((3, 3), xy_spacing=10.0)
    mg.set_status_at_node_on_edges(
        right=mg.BC_NODE_IS_CLOSED,
        top=mg.BC_NODE_IS_CLOSED,
        left=mg.BC_NODE_IS_CLOSED,
        bottom=mg.BC_NODE_IS_FIXED_VALUE,
    )
    z = mg.add_ones("node", "topographic__elevation")
    z[1] = 1e-15
    zb = mg.add_zeros("node", "aquifer_base__elevation")
    mg.add_ones("node", "water_table__elevation")

    gdp = GroundwaterDupuitPercolator(mg, recharge_rate=1e-4)
    hm = HydrologySteadyStreamPower(mg, groundwater_model=gdp)
    sp = FastscapeEroder(
        mg,
        K_sp=1e-10,
        m_sp=1,
        n_sp=1,
        discharge_field="surface_water_area_norm__discharge",
    )
    ld = LinearDiffuser(mg, linear_diffusivity=1e-10)
    rm = RegolithConstantThickness(mg, uplift_rate=0.0)

    mdl = StreamPowerModel(
        mg,
        hydrology_model=hm,
        diffusion_model=ld,
        erosion_model=sp,
        regolith_model=rm,
        total_morphological_time=1e8,
        maximum_morphological_dt=2e7,
    )

    mdl.run_step(1e5, dt_m_max=2e4)

    assert z[4] < 1.0
    assert_equal(z[4] - zb[4], 1.0)
    assert_equal(mdl.num_substeps, 5)


def test_stream_power_restart_appends_output(tmpdir):
    """
    Test that restarting from an earlier output file appends to its history
    (including when restart_file is the output path itself) and that times
    continue from the last non-NaN saved time.
    """

    def build(grid, output):
        gdp = GroundwaterDupuitPercolator(grid, recharge_rate=1e-4)
        hm = HydrologySteadyStreamPower(grid, groundwater_model=gdp)
        sp = FastscapeEroder(
            grid,
            K_sp=1e-10,
            m_sp=1,
            n_sp=1,
            discharge_field="surface_water_area_norm__discharge",
        )
        ld = LinearDiffuser(grid, linear_diffusivity=1e-10)
        rm = RegolithConstantThickness(grid, uplift_rate=1e-10)
        return StreamPowerModel(
            grid,
            hydrology_model=hm,
            diffusion_model=ld,
            erosion_model=sp,
            regolith_model=rm,
            total_morphological_time=1e9,
            output_dict=output,
        )

    mg = RasterModelGrid((3, 3), xy_spacing=10.0)
    mg.set_status_at_node_on_edges(
        right=mg.BC_NODE_IS_CLOSED,
        top=mg.BC_NODE_IS_CLOSED,
        left=mg.BC_NODE_IS_CLOSED,
        bottom=mg.BC_NODE_IS_FIXED_VALUE,
    )
    mg.add_ones("node", "topographic__elevation")
    mg.add_zeros("node", "aquifer_base__elevation")
    mg.add_ones("node", "water_table__elevation")

    output = {
        "output_interval": 10,
        "output_fields": [
            "at_node:topographic__elevation",
            "at_node:aquifer_base__elevation",
            "at_node:water_table__elevation",
        ],
        "base_output_path": tmpdir.strpath + "test_",
        "run_id": 0,
    }
    mdl = build(mg, output)
    mdl.run_model()
    path = mdl._output_path

    with xr.open_dataset(path) as ds1:
        ds1 = ds1.load()
    n1 = ds1.sizes["time"]

    # restart from the output file itself
    mg2 = load_grid_from_dataset(ds1)
    load_fields_from_dataset(ds1, mg2, last_non_nan=True)
    output2 = dict(output, restart_file=path)
    mdl2 = build(mg2, output2)
    mdl2.run_model()

    with xr.open_dataset(path) as ds2:
        ds2 = ds2.load()
    assert ds2.sizes["time"] == 2 * n1
    # history untouched
    assert_array_equal(
        ds2["topographic__elevation"].isel(time=slice(0, n1)).values,
        ds1["topographic__elevation"].values,
    )
    # times continue monotonically and new slots are filled
    assert np.all(np.diff(ds2["time"].values) > 0)
    assert not np.isnan(ds2["topographic__elevation"].isel(time=slice(n1, None))).any()
