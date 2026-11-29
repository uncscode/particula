"""Independent prescribed-speed trajectories. Units are metres, seconds and UTC minutes."""

import warp as wp


@wp.kernel
def paths(
    arrival: wp.array(dtype=wp.float64),
    kind: wp.array(dtype=wp.float64),
    v: wp.array(dtype=wp.float64),
    nodes: wp.array(dtype=wp.float64),
    height: wp.array2d(dtype=wp.float64),
    scale: wp.array(dtype=wp.float64),
    delay: wp.array(dtype=wp.float64),
    offset: wp.array(dtype=wp.float64),
    latest: wp.array(dtype=wp.float64),
    nn: int,
    out: wp.array2d(dtype=wp.float64),
    hits: wp.array2d(dtype=wp.int32),
):
    case, j = wp.tid()
    a = arrival[j] + offset[case]
    speed = v[j]
    if kind[j] > wp.float64(0.5):
        a = a - delay[case]
        speed = speed * scale[case]
    inv = wp.float64(1.0) / (wp.float64(60.0) * speed)
    prev = nodes[0] + height[case, 0] * inv
    value = wp.float64(-999.0)
    nh = int(0)
    for i in range(1, nn):
        curr = nodes[i] + height[case, i] * inv
        if (prev <= a and a < curr) or (curr < a and a <= prev):
            if nh == 0 or latest[case] > wp.float64(0.5):
                value = nodes[i - 1] + (a - prev) / (curr - prev) * (
                    nodes[i] - nodes[i - 1]
                )
            nh += 1
        prev = curr
    out[case, j] = value
    hits[case, j] = nh
