def _filter_sources_by_range(lon_list, lat_list, lon_range=None, lat_range=None):
    """
    过滤初始波源，使其只保留在指定水平范围内的源点。
    lon_range/lat_range 单位为 degree，例如 [105, 115], [18, 26]。
    """
    import numpy as np

    lon_list = np.asarray(lon_list, dtype=float)
    lat_list = np.asarray(lat_list, dtype=float)

    if lon_range is not None:
        lon0, lon1 = float(lon_range[0]), float(lon_range[1])
        if lon0 > lon1:
            lon0, lon1 = lon1, lon0
        lon_mask = (lon_list >= lon0) & (lon_list <= lon1)
        lon_list = lon_list[lon_mask]

    if lat_range is not None:
        lat0, lat1 = float(lat_range[0]), float(lat_range[1])
        if lat0 > lat1:
            lat0, lat1 = lat1, lat0
        lat_mask = (lat_list >= lat0) & (lat_list <= lat1)
        lat_list = lat_list[lat_mask]

    if lon_list.size == 0 or lat_list.size == 0:
        raise ValueError('No wave sources remain inside lon_range/lat_range.')

    return lon_list, lat_list


def IGWRT(Lx, Ly, lon_list, lat_list, p_list,
          freq, dt, tstart, tstart_YYYYmmddHHMM, tstep, ttotal, xcyclic,
          read_dtype, cal_dtype, inputfile, wrfile, lon_range=None, lat_range=None):
    from wr_IGW import WR

    # 区域模式：先过滤初始波源；波射线越界后由插值返回 NaN，并在积分中截断。
    lon_list, lat_list = _filter_sources_by_range(lon_list, lat_list, lon_range, lat_range)

    if lon_range is not None or lat_range is not None:
        # 区域资料不能再做经度周期边界，否则射线越过右边界会从左边界“绕回来”。
        xcyclic = False

    print('Initializing the array of IGWRT WR class ...')
    wr1 = WR(Lx, Ly,
        lon_list, lat_list, p_list,
        dt,
        tstep, ttotal,
        freq,
        tstart = tstart,
        tstart_YYYYmmddHHMM = tstart_YYYYmmddHHMM,
        read_dtype = read_dtype,
        cal_dtype = cal_dtype,
        inputfile = inputfile,
        lon_range = lon_range,
        lat_range = lat_range)
    wr1.check_time_broad()

    print(f'Reading data from: {inputfile} ...')
    print(f'Regional range: lon_range={lon_range}, lat_range={lat_range}, xcyclic={xcyclic}')
    wr1.bf.loadbf_ncfile(inputfile, lon_range=lon_range, lat_range=lat_range)
    wr1.bf.ready(xcyclic=xcyclic)

    wr1.set_source_array(lon_list, lat_list)
    wr1.ray_info()
    wr1.ray_run()
    wr1.output(wrfile)


if __name__ == '__main__':
    import numpy as np
    from constants import hour, km
    import time

    # import warnings
    # warnings.filterwarnings("ignore")

    start = time.perf_counter()
    bjthour = 3
    tstart = (24 + bjthour - 8)
    parameters = {
        # 'Lx' : np.concatenate((np.arange(-300, -50+0.01, 50), np.arange(50, 300+0.01, 50))) * km,
        # 'Ly' : np.concatenate((np.arange(-300, -50+0.01, 50), np.arange(50, 300+0.01, 50))) * km,
        'Lx' : np.arange(50, 300+0.01, 50) * km,
        'Ly' : np.arange(50, 300+0.01, 50) * km,
        'lon_list': np.arange(109.00, 109.50 + 0.0001, 0.25),
        'lat_list': np.arange(22.00, 22.25 + 0.0001, 0.25),
        'p_list': np.array([100, 200, 500, 850]),

        'freq': 2 * np.pi /( 2 * hour),
        'dt': 1 * hour,
        'tstart': tstart * hour,
        'tstart_YYYYmmddHHMM': f'20260427{bjthour:02d}00',
        'tstep': 1/60 * hour,
        'ttotal': 2 * hour,

        # 只读取指定区域；单位为 degree。建议比初始波源范围略大一些，给射线传播留出缓冲区。
        'lon_range': [105.0, 115.0],
        'lat_range': [18.0, 26.0],

        'xcyclic': True,  # 区域模式下 IGWRT() 内部会自动改成 False
        'read_dtype': 'float32',
        'cal_dtype':'float64',

        'inputfile' : '/home/liuyifan/myPython/IGWRT/data/input/input_airuv_S20260426_E20260427.nc',
        'wrfile'    : f'/home/liuyifan/myPython/IGWRT/data/result/wr_2026_2_{bjthour:02d}BJT.nc',
        }
    IGWRT(**parameters)

    end = time.perf_counter()
    print(f"Running time: {end-start:.3f} s")
