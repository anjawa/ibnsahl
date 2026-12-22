import torch
from mpmath import mp

from ibnsahl.geometry import Sphere
from ibnsahl.materials import AIR, Constant
from ibnsahl.tracer import Surface, trace

# biconvex lens with its first vertex at z = 0 and an image plane
# curvatures front and back, refractive index, thickness and position of image
PARAMETERS = [0.02, -0.01, 1.52, 5.3, 70.1]


def traced(rays):
    """Position, direction and path length of the rays on the image plane."""
    front, back, nindex, thickness, image = PARAMETERS
    surfaces = [
        Surface(Sphere(z_vertex=0.0, curvature=front), Constant(nindex)),
        Surface(Sphere(z_vertex=thickness, curvature=back), AIR),
        Surface(Sphere(z_vertex=image, curvature=0.0), AIR),
    ]
    rays = trace(rays, surfaces)[-1]
    return torch.cat([rays.position, rays.direction, rays.opl.unsqueeze(-1)], dim=-1)


def reference_ray(position, direction):
    position, direction = mp.matrix(position), mp.matrix(direction)
    front, back, nindex, thickness, image = map(mp.mpf, PARAMETERS)
    path = 0
    for z_vertex, radius, nindex1, nindex2 in [
        (0, 1 / front, 1, nindex),
        (thickness, 1 / back, nindex, 1),
    ]:
        centre = mp.matrix([0, 0, z_vertex + radius])
        offset = position - centre
        b = mp.fdot(direction, offset)
        root = mp.sqrt(b**2 - mp.fdot(offset, offset) + radius**2)
        distance = -b - root if radius > 0 else -b + root
        position += distance * direction
        path += nindex1 * distance

        normal = (position - centre) / radius
        across = nindex1 / nindex2 * (direction - mp.fdot(direction, normal) * normal)
        direction = across - mp.sqrt(1 - mp.fdot(across, across)) * normal

    distance = (image - position[2]) / direction[2]
    position += distance * direction
    return [*position, *direction, path + distance]


@mp.workdps(50)
def reference(rays):
    rows = []
    for position, direction in zip(rays.position.tolist(), rays.direction.tolist()):
        rows.append(reference_ray(position, direction))
    return torch.tensor(rows, dtype=torch.float64)


def test_trace_matches_the_50_digit_reference(random_rays):
    result = traced(random_rays)

    assert torch.allclose(result, reference(random_rays), rtol=0, atol=1e-12)
