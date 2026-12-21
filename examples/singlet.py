import matplotlib.pyplot as plt
import seaborn as sns
import torch

from ibnsahl.analysis import (
    mean_square_spot_radius,
    rms_spot_radius,
    transmitted_fraction,
)
from ibnsahl.geometry import Sphere
from ibnsahl.materials import AIR, Constant
from ibnsahl.sources import collimated_beam
from ibnsahl.tracer import Surface, trace

glass = Constant(1.5)
focal_length = 100.0  # thin lens, stays fixed while bending
thickness = 5.0
semi_diameter = 12.5
beam = collimated_beam(radius=10.0, rays_per_radius=11, wavelength=0.55, z=-20.0)


def singlet(shape_factor, image_distance):
    # q = (c1 + c2) / (c1 - c2): -1 is plane side first, +1 curved side first.
    # The back vertex sits at z = 0.
    c = 1 / (focal_length * (glass.nindex - 1))
    c1 = c * (shape_factor + 1) / 2
    c2 = c * (shape_factor - 1) / 2
    return [
        Surface(Sphere(z_vertex=-thickness, curvature=c1), glass, semi_diameter),
        Surface(Sphere(z_vertex=0.0, curvature=c2), AIR, semi_diameter),
        Surface(Sphere(z_vertex=image_distance, curvature=0.0), AIR),
    ]


def sag(curvature, h):
    return curvature * h**2 / (1 + torch.sqrt(1 - (curvature * h) ** 2))


def optimise(*parameters):
    optimiser = torch.optim.LBFGS(parameters, line_search_fn="strong_wolfe")

    def closure():
        optimiser.zero_grad()
        # the mean square is smooth at the optimum, the RMS radius has a kink
        rays = trace(beam, singlet(shape_factor, image_distance))[-1]
        loss = mean_square_spot_radius(rays)
        loss.backward()
        return loss

    optimiser.step(closure)


def report(label):
    rays = trace(beam, singlet(shape_factor, image_distance))[-1]
    print(
        f"{label:<15} q = {shape_factor.item():6.3f}, "
        f"image distance {image_distance.item():6.2f} mm, "
        f"RMS spot radius {1e3 * rms_spot_radius(rays).item():5.1f} µm, "
        f"transmitted {100 * transmitted_fraction(rays).item():5.1f} %"
    )


# start: plano-convex with the plane side first, image plane in the paraxial focus
shape_factor = torch.tensor(-1.0, dtype=torch.float64, requires_grad=True)
image_distance = torch.tensor(focal_length, dtype=torch.float64, requires_grad=True)
report("paraxial focus")

# 1. refocus
optimise(image_distance)
report("best focus")
plano_convex = singlet(shape_factor.detach().clone(), image_distance.detach().clone())

# 2. bend the lens and refocus
optimise(shape_factor, image_distance)
report("bent lens")
bent = singlet(shape_factor.detach().clone(), image_distance.detach().clone())

n = glass.nindex
print(f"third-order optimum q = {2 * (n**2 - 1) / (n + 2):.3f}")

# plot: rays and lens on top, spot diagrams below; optimised parts in red
dark, medium, light = sns.cubehelix_palette(n_colors=3, reverse=True)
h = torch.linspace(-semi_diameter, semi_diameter, 101, dtype=torch.float64)
_, axes = plt.subplots(2, 2, figsize=(11, 8), sharey="row", layout="constrained")
axes[1, 1].sharex(axes[1, 0])

for (ax_rays, ax_spot), lens, lens_bent in zip(
    axes.T, [plano_convex, bent], [False, True]
):
    bundles = trace(beam, lens)
    front, back, image_plane = (surface.form for surface in lens)

    # rays in the xz-plane
    in_plane = beam.position[:, 1] == 0
    z = torch.stack([rays.position[in_plane, 2] for rays in bundles])
    x = torch.stack([rays.position[in_plane, 0] for rays in bundles])
    ax_rays.plot(z, x, color=medium, linewidth=0.6)

    # lens outline from the sag of both surfaces
    z_front = front.z_vertex + sag(front.curvature, h)
    z_back = back.z_vertex + sag(back.curvature, h)
    ax_rays.fill(
        torch.cat([z_front, z_back.flip(0)]),
        torch.cat([h, h.flip(0)]),
        facecolor=light,
        edgecolor="tab:red" if lens_bent else dark,
        linestyle="--" if lens_bent else "-",
    )

    z_opt = image_plane.z_vertex.item()
    ax_rays.axvline(z_opt, color="tab:red", linestyle="--", linewidth=0.8)
    # extra tick below the numbers, so that it does not collide with them
    ax_rays.set_xticks([z_opt], labels=[r"$z_\mathrm{opt}$"], minor=True)
    ax_rays.tick_params(axis="x", which="minor", pad=14, labelcolor="tab:red")
    ax_rays.set(xlabel="z / mm", ylabel="x / mm")

    image = bundles[-1]
    spot = 1e3 * image.position[image.valid, :2]
    ax_spot.scatter(spot[:, 0], spot[:, 1], color=medium, s=4)
    ax_spot.set(xlabel="x / µm", ylabel="y / µm", aspect="equal")
    ax_spot.set_title(f"RMS spot radius {1e3 * rms_spot_radius(image):.1f} µm")

axes[0, 0].set_title("fixed bending, optimised image plane")
axes[0, 1].set_title("optimised bending and image plane")
plt.show()
