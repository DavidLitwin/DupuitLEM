"""
StreamPowerModel class of DupuitLEM. Core model for use.

Author: David Litwin

26 May 2020
"""
import os
import numpy as np
from tqdm import tqdm

from DupuitLEM.io import (
    initialize_output_dataset,
    extend_output_dataset,
    write_output_step,
)
import xarray as xr


class StreamPowerModel:
    """
    Landscape evolution model using the GroundwaterDupuitPercolator in which flow
    that results from overland flow is tracked and averaged to update topography
    using a streampower formulation and FastscapeEroder.
    """

    def __init__(
        self,
        grid,
        hydrology_model=None,
        diffusion_model=None,
        erosion_model=None,
        regolith_model=None,
        morphologic_scaling_factor=500,
        total_morphological_time=1e6 * 365 * 24 * 3600,
        maximum_morphological_dt=None,
        output_dict=None,
        verbose=False,
    ):
        """
        Initialize StreamPowerModel.

        Parameters:
        --------
        hydrology_model: HydrologicalModel
            An instance of a DupuitLEM hydrology model.
            Default: None
        diffusion_model: Landlab.Component
            An instance of a landlab diffusion component.
            Default: None
        erosion_model: FastScapeEroder
            An instance of the landlab FastscapeEroder component.
            Default: None
        regolith_model: RegolithModel
            An instance of a DupuitLEM regolith model.
            Default: None
        morphologic_scaling_factor: float
            Multiplying factor on the hydrological timestep to calculate
            the morphologic timestep.
            Default: 500.0
        total_morphological_time: float
            Total model duration.
            Default: 1e6*365*24*3600 (1Myr)
        maximum_morphological_dt: float
            The maximum allowable morphologic timestep.
            Default: None
        output_dict: dict
            Dictionary containing fields to specify output behavior.
            Contains the following fields:
                output_interval: int. The number of model iterations between saving output
                output_fields: list of strings. Fields at node that will be saved
                    to netcdf file.
                base_path: string. The path and folder base name where the output will
                    be saved.
                id: int. The identifying number of the particular run. Output files
                    are saved to (base_path)-(id)/grid_(id).nc
                restart_file: (optional) string. Path to the netcdf output of an
                    earlier run. Its saved history (up to the last non-NaN
                    time) is kept, and the new output is appended after it, with
                    times continuing from the last saved time. The file written
                    to (base_path)(id).nc is replaced atomically, so
                    restart_file may be that same path. The grid and fields
                    must be loaded from this file by the caller.
            Default: None
        steady_state_condition: dict
            Dictionary containing information for stopping model if a condition on
            elevation change is met. Stopping conditions are currently implemented
            only for the rate of change between the present elevation state, and the
            state recorded in the most recently saved output. So, using
            steady_state_condition is conditional on saving output with output_dict.
            Contains the following fields:
                stop_at_rate: float. the critical rate of elevation change [m/yr]
                how: string. Either 'mean' (find the mean elevation change rate)
                    or 'percentile' (find the corresponding percentile of change)
                percentile_value: float. if 'how' is 'percentile', this is the chosen percentile.
            Default: None
        """

        self.verboseprint = print if verbose else lambda *a, **k: None

        self._grid = grid
        self._cores = self._grid.core_nodes
        self._elev = self._grid.at_node["topographic__elevation"]
        self._base = self._grid.at_node["aquifer_base__elevation"]
        self._wt = self._grid.at_node["water_table__elevation"]
        self._gw_flux = self._grid.add_zeros(
            "node", "groundwater__specific_discharge_node"
        )

        self.hm = hydrology_model
        self.dm = diffusion_model
        self.rm = regolith_model
        self.sp = erosion_model

        # configure timesteps
        self.MSF = morphologic_scaling_factor  # morphologic scaling factor [-]
        self.T_m = total_morphological_time  # total model time [s]
        self.dt_m_max = maximum_morphological_dt  # max morphologic timestep [s]
        if self.T_m and self.MSF:
            self.dt_m = self.hm.T_h * self.MSF
            self.N = int(self.T_m // self.dt_m)

        # configure outputs
        if output_dict:
            
            # set flag to save output, and store output dictionary
            self.save_output = True
            self.output = output_dict

            # store for easier access
            self.output_interval = output_dict["output_interval"]
            self.output_fields = output_dict["output_fields"]
            self.base_path = output_dict["base_output_path"]
            self.id = output_dict["run_id"]

            # initialize output dataset
            self._initialize_output()

        else:
            self.save_output = False


        self.verboseprint("Model initialized")


    def _initialize_output(self):
        n_output = self.N // self.output_interval # + 1 ## TO DO: how to save final step if not on interval?
        dt_output = self.output_interval * self.dt_m
        self._output_path = self.base_path + f"{self.id}.nc"
        restart_file = self.output.get("restart_file", None)

        if restart_file:
            self._output_ds, self._output_index = extend_output_dataset(
                restart_file, self._grid, self.output, dt_output, n_output
            )
            self.output_times = self._output_ds["time"].values
            self.verboseprint(
                "Appending to %s after %d existing output steps"
                % (restart_file, self._output_index)
            )
        else:
            if os.path.exists(self._output_path):
                print(
                    "WARNING: %s exists and will be overwritten. Use "
                    "restart_file to append instead." % self._output_path
                )
            self.output_times = np.arange(n_output) * dt_output
            self._output_ds = initialize_output_dataset(
                self._grid, self.output, self.output_times
            )
            self._output_index = 0

        # write to temp file then replace, so an existing restart file is
        # never left half-written
        tmp_path = self._output_path + ".tmp"
        self._output_ds.to_netcdf(tmp_path, mode="w")
        os.replace(tmp_path, self._output_path)


    def run_step(self, dt_m, dt_m_max=None):
        """
        Run geomorphic step:
        - update discharge field based on stochastic precipitation
        - diffusion and erosion based on discharge field
        - uplift and regolith change
        - check for boundary issues

        Parameters:
        --------
        dt_m: float
            Morphoplogic timestep.
        dt_m_max: float
            Maximum morphoplogic timestep. If provided,
            geomorphic timestep dt_m is subdivided so that
            no substep exceeds dt_m_max.
            Default: None
        """

        # run gw model, calculate discharge fields
        self.hm.run_step()

        if dt_m_max is not None:
            remaining_time = dt_m
            self.num_substeps = 0

            while remaining_time > 0.0:
                substep_dt = min(remaining_time, dt_m_max)
                # run diffusion, erosion
                self.dm.run_one_step(substep_dt)
                self.sp.run_one_step(substep_dt)

                # uplift and regolith production
                self.rm.run_step(substep_dt)

                remaining_time -= substep_dt
                self.num_substeps += 1

        else:
            # run diffusion, erosion
            self.dm.run_one_step(dt_m)
            self.sp.run_one_step(dt_m)

            # uplift and regolith production
            self.rm.run_step(dt_m)

        # check for places where erosion below baselevel occurs, or water table falls below base or above elev
        # if (self._elev < self._base).any():
        #     self.verboseprint("Eroded to bedrock")
        #     self._base[self._elev < self._base] = (
        #         self._elev[self._elev < self._base] - np.finfo(float).eps
        #     )

        # if (self._elev < 0.0).any():
        #     self.verboseprint("Eroded below baselevel")
        # self._elev[self._elev<0.0] = 0.0

        if (self._wt < self._base).any():
            self.verboseprint("Water table below base")
            self._wt[self._wt < self._base] = (
                self._base[self._wt < self._base] + np.finfo(float).eps
            )
            self._grid.at_node["aquifer__thickness"][self._cores] = (
                self._wt - self._base
            )[self._cores]

        if (self._wt > self._elev).any():
            self.verboseprint("Water table above surface")
            self._wt[self._wt > self._elev] = self._elev[self._wt > self._elev]
            self._grid.at_node["aquifer__thickness"][self._cores] = (
                self._wt - self._base
            )[self._cores]

    def run_model(self):
        """
        Run StreamPowerModel for full duration specified by total_morphological_time.
        If output dictionary was provided, record output as a netcdf file. 
        """


        # Run model forward
        for i in tqdm(range(self.N), desc="Completion"):
            self.run_step(self.dt_m, dt_m_max=self.dt_m_max)

            if np.isnan(self._wt).any():
                raise ValueError('NaN value found in water_table__elevation. This will cause unintended behavior.')
            

            if self.save_output and i % self.output_interval == 0:
                write_output_step(
                    self._output_ds,
                    self._grid,
                    self.output,
                    self._output_index,
                )

                self._output_index += 1

                self._output_ds.to_netcdf(self._output_path, mode="a")
