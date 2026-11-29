"""Direct storm-relative KiD squall-line wind on Warp CPU and CUDA."""

import warp as wp

from particula.flow.kinematic._kid_warp import PI, F, M, density


@wp.func
def horizontal(x: F, center: F, width: F):
    phase = PI / F(2.0) * wp.clamp((x - center) / width, F(-1.0), F(1.0))
    dx = F(0.0)
    if wp.abs(x - center) < width:
        dx = wp.cos(phase)
    return F(2.0) * width / PI * wp.sin(phase), dx


@wp.func
def vertical(z: F, base: F, height: F):
    angle = PI * wp.clamp((z - base) / height, F(0.0), F(1.0))
    value = F(0.0)
    slope = F(0.0)
    if z >= base and z < base + height:
        value = wp.sin(angle)
        slope = PI / height * wp.cos(angle)
    return value, slope


@wp.kernel
def squall(points: M, table: M, out: M, scale: F):
    i = wp.tid()
    x = points[i, 0]
    z = points[i, 2]
    mass, _ = density(z, table)
    rho, slope = density(z + F(250.0), table)
    core, cx = horizontal(x, F(40000.0), F(10000.0))
    sheet, sx = horizontal(x, F(120000.0), F(40000.0))
    cv, cz = vertical(z, F(0.0), F(11000.0))
    low, lz = vertical(z, F(500.0), F(4000.0))
    high, hz = vertical(z, F(4500.0), F(4000.0))
    amp = -(F(13.0) / F(10.0)) * low * low + F(1.5) * high * high
    core_z = F(10.0) * rho * (F(2.0) * slope * cv + rho * cz) / scale
    sheet_z = slope * amp + rho * (
        -(F(26.0) / F(10.0)) * low * lz + F(3.0) * high * hz
    )
    out[i, 0] = (
        -core * core_z - sheet * sheet_z + F(4.0) + z / F(10000.0)
    ) / mass
    out[i, 1] = F(0.0)
    out[i, 2] = (cx * F(10.0) * rho * rho * cv / scale + sx * rho * amp) / mass
