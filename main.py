from numba import cuda
import numpy as np


STATE_RUNOFF = 0
STATE_PRECIP = 1
STATE_ACTUALET = 2
STATE_STATIC = 3
STATE_SURFACE = 4
STATE_TOPLAYER = 5
STATE_BOTTOMLAYER = 6
STATE_SURFACE_FLOW = 7
STATE_INTERFLOW = 8
STATE_TDFLOW = 9
STATE_BASEFLOW = 10
STATE_SWE = 11

PARAM_MAX_STATIC = 0
PARAM_SURFACE_FACTOR = 1
PARAM_INTERFLOW_FACTOR = 2
PARAM_TILE_DRAIN_FACTOR = 3
PARAM_BASEFLOW_FACTOR = 4
PARAM_DEPTH_TD = 5
PARAM_SURFACE_EXPONENT = 6
PARAM_INTERFLOW_EXPONENT = 7
PARAM_TILE_DRAIN_EXPONENT = 8
PARAM_BASEFLOW_EXPONENT = 9
PARAM_TEMPERATURE_LIMIT = 10
PARAM_MELT_FACTOR = 11
PARAM_INF_FACTOR = 12
PARAM_PER_FACTOR = 13


def get_name_outputs():
  return {
      'STATE_RUNOFF': STATE_RUNOFF,
      'STATE_PRECIP': STATE_PRECIP,
      'STATE_ACTUALET': STATE_ACTUALET,
      'STATE_STATIC': STATE_STATIC,
      'STATE_SURFACE': STATE_SURFACE,
      'STATE_TOPLAYER': STATE_TOPLAYER,
      'STATE_BOTTOMLAYER': STATE_BOTTOMLAYER,
      'STATE_SURFACE_FLOW': STATE_SURFACE_FLOW,
      'STATE_INTERFLOW': STATE_INTERFLOW,
      'STATE_TDFLOW': STATE_TDFLOW,
      'STATE_BASEFLOW': STATE_BASEFLOW,
      'STATE_SWE': STATE_SWE,
  }


def get_n_outputs():
  return len(get_name_outputs())


@cuda.jit
def hlm_kernel(timesteps, nhills,
    model_output,
    precipitation,
    evapotranspiration,
    temperature,
    area_hillslope,
    static, #state
    surface, #state
    toplayer, #state
    bottomlayer,#state
    swe, #state
    bedrock, #param,meters
    toplayer_porosity, #param, average porosity from 0 to 15cm,m/m
    bottomlayer_porosity,#param,average porosity from 15 to 200cm,m/m
    ksat_toplayer, #param, infiltration when toplayer is saturated, mm/h
    ksat_bottomlayer,#param, percolation when bottomlayer is saturated,mm/h
    td_factor,#param, 0 to 1 degree of tile drain
    parameters):

  



  # Expected C-order array layouts (hillslope axis last for coalesced warp access):
  #   model_output:                        (n_outputs, timesteps, nhills)
  #   precipitation, evapotranspiration,
  #   temperature:                         (timesteps, nhills)
  #   parameters:                          (n_params, nhills)
  #   1D states/params (area, bedrock,
  #   static, surface, toplayer,
  #   bottomlayer, swe, porosity, ksat,
  #   td_factor):                          (nhills,)
  TOPLAYER_DEPTH = float(15. / 100.)  # [m] fixed 15 cm top soil layer
  CF_MMHR_M_MIN = (float)(1./1000.)*(1/60.) #factor .converts [mm/hr] to [m/min]
  CF_MELTFACTOR= (float)((1/(24*60.0)) *(1/1000.0)) # mm/day/degree to m/min/degree
  CF_MMDAY_M_MIN = (float)(1./1000.)*(1/60)*(1/24) #mm/day to m/min
  CF_METER_TO_MM = float(1000)
  DT = float(60) #minutes
  DT_SECONDS = DT * float(60)  # seconds per timestep; keeps runoff [m3/s] consistent with DT
  
  #index
  
  tx = cuda.threadIdx.x # this is the unique thread ID within a 1D block
  ty = cuda.blockIdx.x  # Similarly, this is the unique block ID within the 1D grid
  block_size = cuda.blockDim.x  # number of threads per block
  grid_size = cuda.gridDim.x    # number of blocks in the grid

  start = tx + ty * block_size
  end = nhills
  stride = block_size * grid_size
  
  for i in range(start, end, stride):
    soil_temperature = 0
    if i < end:
      # Clamp capacities/rates to non-negative values so malformed parameters
      # cannot introduce negative storages or reverse fluxes.
      max_static = max(0.0, parameters[PARAM_MAX_STATIC, i])
      surface_factor = parameters[PARAM_SURFACE_FACTOR, i] #0-1
      interflow_factor = parameters[PARAM_INTERFLOW_FACTOR, i] #0-1
      tile_drain_factor = parameters[PARAM_TILE_DRAIN_FACTOR, i] #0-1
      baseflow_factor = parameters[PARAM_BASEFLOW_FACTOR, i] #0-1
      depth_td = parameters[PARAM_DEPTH_TD, i] #m
      surface_exponent = parameters[PARAM_SURFACE_EXPONENT, i]
      interflow_exponent = parameters[PARAM_INTERFLOW_EXPONENT, i]
      tile_drain_exponent = parameters[PARAM_TILE_DRAIN_EXPONENT, i]
      baseflow_exponent = parameters[PARAM_BASEFLOW_EXPONENT, i]
      temperature_limit = parameters[PARAM_TEMPERATURE_LIMIT, i]
      melt_factor = parameters[PARAM_MELT_FACTOR, i]
      inf_factor = parameters[PARAM_INF_FACTOR, i]
      per_factor = parameters[PARAM_PER_FACTOR, i]

      # Work on a local copy of bedrock instead of mutating the caller's input
      # array in place inside the timestep loop. If bedrock < 15 cm, bottom
      # layer thickness is zero.
      _bedrock = bedrock[i]
      if _bedrock < TOPLAYER_DEPTH:
        _bedrock = TOPLAYER_DEPTH

      # Tile drain depth is measured from the surface into the bottom layer
      # [TOPLAYER_DEPTH, _bedrock]. Bounding below by TOPLAYER_DEPTH prevents
      # bottomlayer_below_td_max_storage from exceeding bottom_max (which would
      # misallocate capacity above the bottom layer and block tile flow);
      # bounding above by _bedrock prevents negative storage below the drain.
      if depth_td < TOPLAYER_DEPTH:
        depth_td = TOPLAYER_DEPTH
      if depth_td > _bedrock:
        depth_td = _bedrock

      # Layer capacities [m]; clamped to >= 0 against negative porosity inputs.
      top_max = max(0.0, toplayer_porosity[i] * TOPLAYER_DEPTH)
      bottom_max = max(0.0, bottomlayer_porosity[i] * (_bedrock - TOPLAYER_DEPTH))
      bottomlayer_below_td_max_storage = max(
          0.0, (_bedrock - depth_td) * bottomlayer_porosity[i]
      )
      # Cap percolation and max infiltration at >= 0 to prevent upward/reverse
      # fluxes from negative Ksat or scaling factors.
      infiltration_max = max(0.0, ksat_toplayer[i] * inf_factor * CF_MMHR_M_MIN * DT)
      percolation = max(0.0, ksat_bottomlayer[i] * per_factor * CF_MMHR_M_MIN * DT)

      # Keep hillslope states in registers across timesteps; write back once
      # after the loop to avoid repeated global memory traffic.
      _static = static[i]
      _surface = surface[i]
      _toplayer = toplayer[i]
      _bottomlayer = bottomlayer[i]
      _swe = swe[i]
      _area = area_hillslope[i]
      _td_factor = td_factor[i]

      for t in range(timesteps):
        # Clamp forcing rates to >= 0 so corrupt negative values cannot remove
        # water from SWE or inject negative ET demand. STATE_PRECIP records the
        # same value used in the water balance.
        _precipitation = max(0.0, precipitation[t, i]) #mm/hour
        _evapotranspiration = max(0.0, evapotranspiration[t, i]) #mm/day
        _temperature = temperature[t, i] #celsius
        soil_temperature = soil_temperature + 0.33*(_temperature - soil_temperature)
        x1=0.0 # input to static storage [m]
        snowmelt=0.0
        precip_m = CF_MMHR_M_MIN * DT * _precipitation #[m]
        if _temperature >= temperature_limit:
          # Use degree-hours above temperature_limit (and clamp >= 0) instead of
          # raw _temperature. Previously, when temperature_limit < 0 and
          # temperature_limit <= _temperature < 0, snowmelt became negative,
          # artificially creating SWE and subtracting from liquid precipitation.
          snowmelt = (_temperature - temperature_limit) * melt_factor * CF_MELTFACTOR * DT #m
          snowmelt = max(0.0, snowmelt)
          swe_avail = max(0.0, _swe)
          if snowmelt > swe_avail:
            snowmelt = swe_avail
          _swe = _swe - snowmelt #m
          x1 = precip_m + snowmelt #m
        else:
          _swe += precip_m
          x1 = 0.0
        
        x2=0.0 # water that goes to the surface
        x3=0.0 # water that goes to toplayer
        d1=0.0 #water that goes to static
        
        infiltration = infiltration_max #infiltration rate [m/min] to [m]

        # Static storage: route any pre-existing excess above max_static onto
        # the surface rather than silently discarding it via clamping. This
        # conserves mass even when initial static storage exceeds max_static.
        static_overflow = max(0.0, _static - max_static)
        _static -= static_overflow

        if soil_temperature <= 0.0:
          # Frozen soil bypasses static retention (existing model behavior);
          # any pre-existing static overflow is also routed to surface.
          x2 = x1 + static_overflow #m
          d1 = 0.0
        else:
          x2_from_x1 = max(0.0, x1 + _static - max_static)
          d1 = x1 - x2_from_x1
          x2 = x2_from_x1 + static_overflow

        # Actual ET from static storage. Note: ET is still allowed from static
        # when soil_temperature <= 0 (existing model behavior); mass is
        # conserved because out1 is both removed from static and recorded in
        # STATE_ACTUALET.
        et = _evapotranspiration * CF_MMDAY_M_MIN * DT #mm/day to m/min to m
        out1 = min(et, max(0.0, _static))
        et2 = et - out1
        _static += d1 - out1

        # Surface storage
        # Cannot infiltrate more than infiltration rate, input x2, or positive
        # available room in toplayer. Clamping available room to >= 0 prevents
        # negative infiltration (backflow from toplayer to surface) when
        # _toplayer > top_max.
        if soil_temperature <= 0.0:
          infiltration = 0.0
        top_available_room = max(0.0, top_max - _toplayer)
        x3 = min(x2, infiltration, top_available_room)
        d2 = x2 - x3
        surface_avail = max(0.0, _surface)
        out2 = 0.0
        if surface_avail > 0.0 and surface_factor > 0.0:
          out2 = surface_factor * surface_avail**surface_exponent #[m]
          out2 = min(out2, surface_avail)
        _surface += d2 - out2

        # Top layer storage
        # Cannot percolate more than percolation rate, input x3, or positive
        # available room in bottomlayer. Clamping available room to >= 0
        # prevents negative percolation (backflow from bottomlayer to toplayer)
        # when _bottomlayer > bottom_max.
        bottom_available_room = max(0.0, bottom_max - _bottomlayer)
        x4 = min(x3, percolation, bottom_available_room)
        d3 = x3 - x4
        top_avail_water = max(0.0, _toplayer)
        out3 = 0.0
        if top_avail_water > 0.0 and interflow_factor > 0.0:
          out3 = interflow_factor * top_avail_water ** interflow_exponent #[m]
          out3 = min(out3, top_avail_water)
          # Note: ET from toplayer is currently disabled (remaining ET et2 is
          # applied to bottomlayer below). Mass remains strictly conserved
          # because only extracted ET is added to out1 (STATE_ACTUALET).
          #et3 = et2
          #et2 = min(et2,_toplayer)
          #et3 -=et2
          #out1+=et2
        _toplayer += d3 - out3 #[m]

        # Bottom layer and tile drain storage
        d4 = x4
        _bottomlayer += d4

        # Take remaining ET demand from available positive bottomlayer storage.
        et_bottom = min(et2, max(0.0, _bottomlayer))
        out1 += et_bottom
        _bottomlayer -= et_bottom

        bottom_avail_water = max(0.0, _bottomlayer)
        if _td_factor > 0.2:
          # Partition bottomlayer strictly into storage below and above the
          # tile drain so below_td + excess == bottom_avail_water.
          below_td = min(bottom_avail_water, bottomlayer_below_td_max_storage)
          excess = max(0.0, bottom_avail_water - bottomlayer_below_td_max_storage)

          # Clamp tile flow to excess above the drain and baseflow to storage
          # below the drain. Previously both were unclamped and bottomlayer was
          # forced >= 0 afterward, which silently created runoff water.
          out4 = 0.0
          if excess > 0.0 and tile_drain_factor > 0.0:
            out4 = tile_drain_factor * excess ** tile_drain_exponent
            out4 = min(out4, excess)
          out5 = 0.0
          if below_td > 0.0 and baseflow_factor > 0.0:
            out5 = baseflow_factor * below_td ** baseflow_exponent
            out5 = min(out5, below_td)
        else:
          # Non-tiled branch uses the same power-law form and storage clamp as
          # the tiled branch so baseflow_factor > 1 cannot create water.
          # (Previously this omitted baseflow_exponent and was unclamped.)
          out4 = 0.0 #no td output
          out5 = 0.0
          if bottom_avail_water > 0.0 and baseflow_factor > 0.0:
            out5 = baseflow_factor * bottom_avail_water ** baseflow_exponent
            out5 = min(out5, bottom_avail_water)

        # Guard against 1-ULP floating-point overshoot so out4 + out5 can never
        # exceed the available positive storage before subtraction.
        total_bottom_out = out4 + out5
        if total_bottom_out > bottom_avail_water and total_bottom_out > 0.0:
          scale = bottom_avail_water / total_bottom_out
          out4 *= scale
          out5 *= scale
        _bottomlayer -= (out4 + out5)
        # Clamp only tiny floating-point rounding residuals around zero when
        # positive storage was drained (clamping negative caller-supplied
        # initial states would inject phantom water).
        if bottom_avail_water > 0.0 and _bottomlayer < 0.0:
          _bottomlayer = 0.0

        #aux variables
        model_output[STATE_RUNOFF,t,i] = (out2 + out3 + out4 + out5) * _area / DT_SECONDS #m3/s
        model_output[STATE_PRECIP,t,i] = _precipitation * _area # mm x m2
        model_output[STATE_ACTUALET,t,i] = CF_METER_TO_MM * out1 * _area #[mm x m2]
        model_output[STATE_STATIC,t,i] = _static # [m]
        model_output[STATE_SURFACE,t,i] = _surface # [m]
        model_output[STATE_TOPLAYER,t,i] = _toplayer # m
        model_output[STATE_BOTTOMLAYER,t,i] = _bottomlayer # m
        model_output[STATE_SURFACE_FLOW,t,i] = out2 * _area / DT_SECONDS # [m3/s]
        model_output[STATE_INTERFLOW,t,i] = out3 * _area / DT_SECONDS # [m3/s]
        model_output[STATE_TDFLOW,t,i] = out4 * _area / DT_SECONDS # [m3/s]
        model_output[STATE_BASEFLOW,t,i] = out5 * _area / DT_SECONDS # [m3/s]
        model_output[STATE_SWE,t,i] = _swe # [m]

      # Write final hillslope states back to global memory once per thread.
      static[i] = _static
      surface[i] = _surface
      toplayer[i] = _toplayer
      bottomlayer[i] = _bottomlayer
      swe[i] = _swe


def run_simulation(
    precipitation,
    evapotranspiration,
    temperature,
    area_hillslope,
    static,
    surface,
    toplayer,
    bottomlayer,
    swe,
    bedrock,
    toplayer_porosity,
    bottomlayer_porosity,
    ksat_toplayer,
    ksat_bottomlayer,
    td_factor,
    parameters,
    threads_per_block=256,
):
    timesteps, nhills = precipitation.shape
    n_outputs = get_n_outputs()

    d_model_output = cuda.to_device(
        np.empty(shape=(n_outputs, timesteps, nhills), dtype=np.float32)
    )
    d_precipitation = cuda.to_device(np.ascontiguousarray(precipitation, dtype=np.float32))
    d_evapotranspiration = cuda.to_device(np.ascontiguousarray(evapotranspiration, dtype=np.float32))
    d_temperature = cuda.to_device(np.ascontiguousarray(temperature, dtype=np.float32))
    d_area_hillslope = cuda.to_device(np.ascontiguousarray(area_hillslope, dtype=np.float32))
    d_static = cuda.to_device(np.ascontiguousarray(static, dtype=np.float32))
    d_surface = cuda.to_device(np.ascontiguousarray(surface, dtype=np.float32))
    d_toplayer = cuda.to_device(np.ascontiguousarray(toplayer, dtype=np.float32))
    d_bottomlayer = cuda.to_device(np.ascontiguousarray(bottomlayer, dtype=np.float32))
    d_swe = cuda.to_device(np.ascontiguousarray(swe, dtype=np.float32))
    d_bedrock = cuda.to_device(np.ascontiguousarray(bedrock, dtype=np.float32))
    d_toplayer_porosity = cuda.to_device(np.ascontiguousarray(toplayer_porosity, dtype=np.float32))
    d_bottomlayer_porosity = cuda.to_device(np.ascontiguousarray(bottomlayer_porosity, dtype=np.float32))
    d_ksat_toplayer = cuda.to_device(np.ascontiguousarray(ksat_toplayer, dtype=np.float32))
    d_ksat_bottomlayer = cuda.to_device(np.ascontiguousarray(ksat_bottomlayer, dtype=np.float32))
    d_td_factor = cuda.to_device(np.ascontiguousarray(td_factor, dtype=np.float32))
    d_parameters = cuda.to_device(np.ascontiguousarray(parameters, dtype=np.float32))

    blocks_per_grid = (nhills + threads_per_block - 1) // threads_per_block
    hlm_kernel[blocks_per_grid, threads_per_block](
        timesteps,
        nhills,
        d_model_output,
        d_precipitation,
        d_evapotranspiration,
        d_temperature,
        d_area_hillslope,
        d_static,
        d_surface,
        d_toplayer,
        d_bottomlayer,
        d_swe,
        d_bedrock,
        d_toplayer_porosity,
        d_bottomlayer_porosity,
        d_ksat_toplayer,
        d_ksat_bottomlayer,
        d_td_factor,
        d_parameters,
    )
    cuda.synchronize()
    return d_model_output.copy_to_host()


def run_cuda():
    N = 1000
    timesteps = 8000

    precipitation = np.random.uniform(0, 1, size=(timesteps, N)).astype(np.float32)
    area_hillslope = np.random.uniform(1, 100, size=N).astype(np.float32)
    evapotranspiration = np.random.uniform(1, 700, size=(timesteps, N)).astype(np.float32)
    temperature = np.random.uniform(0, 10, size=(timesteps, N)).astype(np.float32)

    static = np.ones(N, dtype=np.float32)
    swe = np.ones(N, dtype=np.float32)
    surface = np.zeros(N, dtype=np.float32)
    toplayer = np.ones(N, dtype=np.float32)
    bottomlayer = np.ones(N, dtype=np.float32)
    bedrock = np.full(N, 1.5, dtype=np.float32)  # m
    toplayer_porosity = np.full(N, 0.5, dtype=np.float32)  # m/m
    bottomlayer_porosity = np.full(N, 0.5, dtype=np.float32)  # m/m
    ksat_toplayer = np.full(N, 8.0, dtype=np.float32)  # mm/h
    ksat_bottomlayer = np.full(N, 6.0, dtype=np.float32)  # mm/h
    td_factor = np.ones(N, dtype=np.float32)

    max_static = 0.15  # m
    surface_factor = 0.01  # adim, 0 to 1
    toplayer_factor = 0.01  # adim
    tile_drain_factor = 0.01
    bf_factor = 0.1
    depth_td = 1.4
    surface_exponent = 2
    interflow_exponent = 2
    tiledrain_exponent = 2
    baseflow_exponent = 2
    temperature_limit = 0
    melt_factor = 1
    inf_factor = 1
    per_factor = 1
    _par = [
        max_static,
        surface_factor,
        toplayer_factor,
        tile_drain_factor,
        bf_factor,
        depth_td,
        surface_exponent,
        interflow_exponent,
        tiledrain_exponent,
        baseflow_exponent,
        temperature_limit,
        melt_factor,
        inf_factor,
        per_factor,
    ]

    parameters = np.ones(shape=(len(_par), N), dtype=np.float32)
    for i, val in enumerate(_par):
        parameters[i, :] = val

    run_simulation(
        precipitation,
        evapotranspiration,
        temperature,
        area_hillslope,
        static,
        surface,
        toplayer,
        bottomlayer,
        swe,
        bedrock,
        toplayer_porosity,
        bottomlayer_porosity,
        ksat_toplayer,
        ksat_bottomlayer,
        td_factor,
        parameters,
    )
    print('done generation')


if __name__ == "__main__":
  run_cuda()
