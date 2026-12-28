from numba import cuda
import numpy as np


def get_name_outputs():
  d={'STATE_RUNOFF':0,
        'STATE_PRECIP':1,
        'STATE_ACTUALET':2,
        'STATE_STATIC':3,
        'STATE_SURFACE':4,
        'STATE_TOPLAYER':5,
        'STATE_BOTTOMLAYER':6,
        'STATE_SURFACE_FLOW':7,
        'STATE_INTERFLOW':8,
        'STATE_TDFLOW':9,
        'STATE_BASEFLOW':10,
        'STATE_SWE':11}
  return d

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
  #CF_ET = (float)((1e-3 / (30.0*24.0*60.0))) #mm/month to m/min
  CF_MMDAY_M_MIN = (float)(1./1000.)*(1/60)*(1/24) #mm/day to m/min
  CF_METER_TO_MM = float(1000)
  CF_DAYS_TO_MINUTES = float(24 * 60)
  DT = float(60) #minutes
  DT_SECONDS = DT * float(60)  # seconds per timestep; keeps runoff [m3/s] consistent with DT
  
  #

  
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
      max_static = max(0.0, parameters[0, i])
      surface_factor = parameters[1, i] #0-1
      interflow_factor = parameters[2, i] #0-1
      tile_drain_factor = parameters[3, i] #0-1
      baseflow_factor = parameters[4, i] #0-1
      depth_td = parameters[5, i] #m
      surface_exponent = parameters[6, i]
      interflow_exponent = parameters[7, i]
      tile_drain_exponent = parameters[8, i]
      baseflow_exponent = parameters[9, i]
      temperature_limit = parameters[10, i]
      melt_factor = parameters[11, i]
      inf_factor = parameters[12, i]
      per_factor = parameters[13, i]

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
          swe_avail = max(0.0, swe[i])
          if snowmelt > swe_avail:
            snowmelt = swe_avail
          swe[i] = swe[i] - snowmelt #m
          x1 = precip_m + snowmelt #m
        else:
          swe[i] += precip_m
          x1 = 0.0
        
        x2=0.0 # water that goes to the surface
        x3=0.0 # water that goes to toplayer
        d1=0.0 #water that goes to static
        
        infiltration = infiltration_max #infiltration rate [m/min] to [m]

        # Static storage: route any pre-existing excess above max_static onto
        # the surface rather than silently discarding it via clamping. This
        # conserves mass even when initial static storage exceeds max_static.
        static_overflow = max(0.0, static[i] - max_static)
        static[i] -= static_overflow

        if soil_temperature <= 0.0:
          # Frozen soil bypasses static retention (existing model behavior);
          # any pre-existing static overflow is also routed to surface.
          x2 = x1 + static_overflow #m
          d1 = 0.0
        else:
          x2_from_x1 = max(0.0, x1 + static[i] - max_static)
          d1 = x1 - x2_from_x1
          x2 = x2_from_x1 + static_overflow

        # Actual ET from static storage. Note: ET is still allowed from static
        # when soil_temperature <= 0 (existing model behavior); mass is
        # conserved because out1 is both removed from static and recorded in
        # STATE_ACTUALET.
        et = _evapotranspiration * CF_MMDAY_M_MIN * DT #mm/day to m/min to m
        out1 = min(et, max(0.0, static[i]))
        et2 = et - out1
        static[i] += d1 - out1

        # Surface storage
        # Cannot infiltrate more than infiltration rate, input x2, or positive
        # available room in toplayer. Clamping available room to >= 0 prevents
        # negative infiltration (backflow from toplayer to surface) when
        # toplayer[i] > top_max.
        if soil_temperature <= 0.0:
          infiltration = 0.0
        top_available_room = max(0.0, top_max - toplayer[i])
        x3 = min(x2, infiltration, top_available_room)
        d2 = x2 - x3
        surface_avail = max(0.0, surface[i])
        out2 = 0.0
        if surface_avail > 0.0 and surface_factor > 0.0:
          out2 = surface_factor * surface_avail**surface_exponent #[m]
          out2 = min(out2, surface_avail)
        surface[i] += d2 - out2

        # Top layer storage
        # Cannot percolate more than percolation rate, input x3, or positive
        # available room in bottomlayer. Clamping available room to >= 0
        # prevents negative percolation (backflow from bottomlayer to toplayer)
        # when bottomlayer[i] > bottom_max.
        bottom_available_room = max(0.0, bottom_max - bottomlayer[i])
        x4 = min(x3, percolation, bottom_available_room)
        d3 = x3 - x4
        top_avail_water = max(0.0, toplayer[i])
        out3 = 0.0
        if top_avail_water > 0.0 and interflow_factor > 0.0:
          out3 = interflow_factor * top_avail_water ** interflow_exponent #[m]
          out3 = min(out3, top_avail_water)
          # Note: ET from toplayer is currently disabled (remaining ET et2 is
          # applied to bottomlayer below). Mass remains strictly conserved
          # because only extracted ET is added to out1 (STATE_ACTUALET).
          #et3 = et2
          #et2 = min(et2,toplayer[i])
          #et3 -=et2
          #out1+=et2
        toplayer[i] += d3 - out3 #[m]

        # Bottom layer and tile drain storage
        d4 = x4
        bottomlayer[i] += d4

        # Take remaining ET demand from available positive bottomlayer storage.
        et_bottom = min(et2, max(0.0, bottomlayer[i]))
        out1 += et_bottom
        bottomlayer[i] -= et_bottom

        bottom_avail_water = max(0.0, bottomlayer[i])
        if td_factor[i] > 0.2:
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
        bottomlayer[i] -= (out4 + out5)
        # Clamp only tiny floating-point rounding residuals around zero when
        # positive storage was drained (clamping negative caller-supplied
        # initial states would inject phantom water).
        if bottom_avail_water > 0.0 and bottomlayer[i] < 0.0:
          bottomlayer[i] = 0.0

        #aux variables
        STATE_RUNOFF=0
        model_output[STATE_RUNOFF,t,i] = (out2 + out3 + out4 + out5)* area_hillslope[i] / DT_SECONDS #m3/s
        STATE_PRECIP=1
        model_output[STATE_PRECIP,t,i] = _precipitation * area_hillslope[i] # mm x m2
        STATE_ACTUALET=2
        model_output[STATE_ACTUALET,t,i] = CF_METER_TO_MM * out1 * area_hillslope[i] #[mm x m2]
        STATE_STATIC=3
        model_output[STATE_STATIC,t,i] = static[i] # [m]
        STATE_SURFACE=4
        model_output[STATE_SURFACE,t,i] = surface[i] # [m]
        STATE_TOPLAYER=5
        #model_output[STATE_TOPLAYER,t,i]=  CF_METER_TO_MM * toplayer[i] * area_hillslope[i] # mm x m2
        model_output[STATE_TOPLAYER,t,i]=  toplayer[i] # m
        STATE_BOTTOMLAYER=6
        #model_output[STATE_BOTTOMLAYER,t,i]=  CF_METER_TO_MM * bottomlayer[i] * area_hillslope[i] # mm x m2
        model_output[STATE_BOTTOMLAYER,t,i]=  bottomlayer[i] # m
        STATE_SURFACE_FLOW=7
        model_output[STATE_SURFACE_FLOW,t,i]=  out2 * area_hillslope[i]/ DT_SECONDS # [m3/s]
        STATE_INTERFLOW=8
        model_output[STATE_INTERFLOW,t,i]=  out3 * area_hillslope[i]/ DT_SECONDS # [m3/s]
        STATE_TDFLOW=9
        model_output[STATE_TDFLOW,t,i]=  out4 * area_hillslope[i]/ DT_SECONDS # [m3/s]
        STATE_BASEFLOW=10
        model_output[STATE_BASEFLOW,t,i]=  out5 * area_hillslope[i]/ DT_SECONDS # [m3/s]
        STATE_SWE=11
        model_output[STATE_SWE,t,i]=  swe[i] # [m]


def run_cuda():

    N = 1000
    timesteps = 30*24
    timesteps = 8000
    doy = 1
    n_outputs = get_n_outputs()
    precipitation = cuda.to_device((np.random.uniform(0,1,size=(timesteps,N))))
    area_hillslope = cuda.to_device((np.random.uniform(1,100,size=N)))
    evapotranspiration= cuda.to_device((np.random.uniform(1,700,size=(timesteps,N))))
    temperature = cuda.to_device((np.random.uniform(0,10,size=(timesteps,N))))


    static=cuda.to_device(np.ones(N))
    swe=cuda.to_device(np.ones(N))
    surface=cuda.to_device(np.zeros(N))
    toplayer=cuda.to_device(np.ones(N))
    bottomlayer=cuda.to_device(np.ones(N))
    bedrock=cuda.to_device(np.ones(N)* float(1.5))  #m
    toplayer_max =cuda.to_device(np.ones(N)*float(0.5))#m
    bottomlayer_max =cuda.to_device(np.ones(N)*float(0.5))#m
    ksat_toplayer =cuda.to_device(np.ones(N)*float(8))#mm/h
    ksat_bottomlayer =cuda.to_device(np.ones(N)*float(6))#mm/h
    td_factor = cuda.to_device(np.ones(N))

    model_output = cuda.to_device(np.empty(shape=(n_outputs,timesteps,N),dtype=np.float32))

    max_static=0.15 #m
    surface_factor= 0.01 # adim, 0 to 1
    toplayer_factor = 0.01 #adim
    tile_drain_factor = 0.01
    bf_factor = 0.1
    depth_td = 1.4
    surface_exponent=2
    interflow_exponent=2
    tiledrain_exponent=2
    baseflow_exponent=2
    temperature_limit=0
    melt_factor=1
    inf_factor=1
    per_factor=1
    _par = [max_static,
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
      melt_factor,inf_factor,per_factor]
    
    parameters = np.ones(shape=(len(_par),N),dtype=np.float32)
    for i in range(len(_par)):
        parameters[i,:]=_par[i]
    parameters = cuda.to_device(parameters)
    #nvidia-settings -q CUDACores -t  .
    threads_per_block = 512
    blocks_per_grid = (N + threads_per_block - 1) // threads_per_block

    hlm_kernel[blocks_per_grid, threads_per_block](
      timesteps,N,
      model_output,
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
      toplayer_max,
      bottomlayer_max,
      ksat_toplayer,
      ksat_bottomlayer,
      td_factor,
      parameters)
    cuda.synchronize()
    print('done generation')

if __name__ == "__main__":
  run_cuda()
