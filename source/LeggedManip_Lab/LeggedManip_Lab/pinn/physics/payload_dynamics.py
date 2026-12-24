"""Geometry-consistent payload sampling and rigid-body merge."""

from __future__ import annotations

import torch

from .inertia_constraints import inertia_to_pinocchio
from .spatial_inertia import inertia_about_point, rotate_inertia


def _uniform(low: float, high: float, shape: tuple[int, ...], device: torch.device, generator=None) -> torch.Tensor:
    return low + (high - low) * torch.rand(shape, device=device, generator=generator)


def _random_rotation(batch: int, device: torch.device, generator=None) -> torch.Tensor:
    """Sample Haar-uniform rotation matrices."""
    mat = torch.randn(batch, 3, 3, device=device, generator=generator)
    q, r = torch.linalg.qr(mat)
    sign = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1)).clamp(min=-1.0, max=1.0)
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    q = q * sign.unsqueeze(-2)
    det = torch.det(q)
    q[det < 0, :, 0] *= -1
    return q


def _box_inertia(mass: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    a, b, c = size.unbind(dim=-1)
    inertia = torch.zeros(mass.shape[0], 3, 3, device=mass.device, dtype=mass.dtype)
    inertia[:, 0, 0] = mass / 12.0 * (b * b + c * c)
    inertia[:, 1, 1] = mass / 12.0 * (a * a + c * c)
    inertia[:, 2, 2] = mass / 12.0 * (a * a + b * b)
    return inertia


def _cylinder_inertia(mass: torch.Tensor, radius: torch.Tensor, height: torch.Tensor) -> torch.Tensor:
    inertia = torch.zeros(mass.shape[0], 3, 3, device=mass.device, dtype=mass.dtype)
    inertia[:, 0, 0] = mass / 12.0 * (3.0 * radius * radius + height * height)
    inertia[:, 1, 1] = inertia[:, 0, 0]
    inertia[:, 2, 2] = 0.5 * mass * radius * radius
    return inertia


def _sphere_inertia(mass: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    inertia = torch.zeros(mass.shape[0], 3, 3, device=mass.device, dtype=mass.dtype)
    value = 0.4 * mass * radius * radius
    inertia[:, 0, 0] = value
    inertia[:, 1, 1] = value
    inertia[:, 2, 2] = value
    return inertia


def sample_payload_inertial_parameters(
    num_samples: int,
    device: torch.device | str = "cpu",
    mass_range: tuple[float, float] = (0.0, 2.0),
    com_range: tuple[float, float] = (-0.1, 0.1),
    empty_mass_threshold: float = 0.05,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Sample physically consistent payload mass, COM and COM inertia."""
    device = torch.device(device)
    mass = _uniform(mass_range[0], mass_range[1], (num_samples,), device, generator)
    empty = mass < empty_mass_threshold
    mass = torch.where(empty, torch.zeros_like(mass), mass)

    geom = torch.randint(0, 3, (num_samples,), device=device, generator=generator)
    size = _uniform(0.04, 0.16, (num_samples, 3), device, generator)
    radius = _uniform(0.02, 0.08, (num_samples,), device, generator)
    height = _uniform(0.04, 0.16, (num_samples,), device, generator)

    inertia = torch.zeros(num_samples, 3, 3, device=device)
    box_mask = geom == 0
    cyl_mask = geom == 1
    sph_mask = geom == 2
    if box_mask.any():
        inertia[box_mask] = _box_inertia(mass[box_mask], size[box_mask])
    if cyl_mask.any():
        inertia[cyl_mask] = _cylinder_inertia(mass[cyl_mask], radius[cyl_mask], height[cyl_mask])
    if sph_mask.any():
        inertia[sph_mask] = _sphere_inertia(mass[sph_mask], radius[sph_mask])

    rotation = _random_rotation(num_samples, device, generator)
    inertia = rotate_inertia(rotation, inertia)
    com = _uniform(com_range[0], com_range[1], (num_samples, 3), device, generator)

    mass = mass.unsqueeze(-1)
    com = torch.where(empty.unsqueeze(-1), torch.zeros_like(com), com)
    inertia = torch.where(empty[:, None, None], torch.zeros_like(inertia), inertia)
    params = inertia_to_pinocchio(mass, com, inertia)
    return {
        "mass": mass,
        "com": com,
        "inertia_com": inertia,
        "params": params,
        "empty": empty,
    }


def merge_inertial_parameters(
    mass_body: torch.Tensor,
    com_body: torch.Tensor,
    inertia_body: torch.Tensor,
    mass_payload: torch.Tensor,
    com_payload: torch.Tensor,
    inertia_payload: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merge a payload into an existing rigid body. All quantities are in the body frame.

    Inertia tensors are expressed about each body's own COM.
    """
    mass_body = mass_body.reshape(-1, 1)
    mass_payload = mass_payload.reshape(-1, 1)
    total_mass = mass_body + mass_payload
    safe_mass = total_mass.clamp_min(1.0e-8)
    merged_com = (mass_body * com_body + mass_payload * com_payload) / safe_mass

    body_shift = inertia_about_point(inertia_body, mass_body.squeeze(-1), com_body - merged_com)
    payload_shift = inertia_about_point(inertia_payload, mass_payload.squeeze(-1), com_payload - merged_com)
    merged_inertia = body_shift + payload_shift

    empty = mass_payload.squeeze(-1) <= 0.0
    merged_com = torch.where(empty.unsqueeze(-1), com_body, merged_com)
    merged_inertia = torch.where(empty[:, None, None], inertia_body, merged_inertia)
    total_mass = torch.where(empty.unsqueeze(-1), mass_body, total_mass)
    return total_mass.squeeze(-1), merged_com, merged_inertia


def sample_base_payload(count, device, cfg, cap, threshold=0.05):
    """Rigid equipment box with random mounting position and yaw in the base frame."""
    def vector(key):
        return torch.as_tensor(cfg[key], device=device, dtype=torch.float32)

    def xyz(prefix):
        lo, hi = vector(prefix + "_min"), vector(prefix + "_max")
        return lo + torch.rand(count, 3, device=device) * (hi - lo)

    low, high = cfg["mass_range"]
    high = min(high, cap)
    mass = _uniform(min(low, high), high, (count,), torch.device(device))
    empty = (mass < threshold) | (torch.rand_like(mass) < cfg["empty_probability"])
    mass = mass.masked_fill(empty, 0)
    com = xyz("com").masked_fill(empty[:, None], 0)
    angle = torch.rand_like(mass) * torch.pi
    c, s = angle.cos(), angle.sin()
    z = torch.zeros_like(c)
    rot = torch.stack([c, -s, z, s, c, z, z, z, torch.ones_like(z)], -1).reshape(-1, 3, 3)
    inertia = rotate_inertia(rot, _box_inertia(mass, xyz("size")))
    return dict(mass=mass[:, None], com=com, inertia_com=inertia, empty=empty,
                params=inertia_to_pinocchio(mass[:, None], com, inertia))


def shape_probe(payload, ids, start, is_base, mass):
    """Reserve alternating compact/extended boxes at fixed mass and COM for validation."""
    mask = ids >= start
    if mass <= 0:
        return
    xyz = payload["com"]
    sizes = ([[0.16, 0.12, 0.10], [0.46, 0.28, 0.26]] if is_base else
             [[0.05, 0.05, 0.05], [0.15, 0.15, 0.15]])
    group = ((ids[mask] - start) // (2 if is_base else 1)) % 2
    size = xyz.new_tensor(sizes)[group]
    m = xyz.new_full((size.shape[0], 1), mass)
    com = xyz.new_tensor([0., 0., 0.2] if is_base else [0.05, 0., 0.]).expand(size.shape[0], -1)
    inertia = _box_inertia(m[:, 0], size)
    payload["mass"][mask] = m
    payload["com"][mask] = com
    payload["inertia_com"][mask] = inertia
    payload["params"][mask] = inertia_to_pinocchio(m, com, inertia)
    payload["empty"][mask] = False
