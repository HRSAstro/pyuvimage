"""The primary beam in the forward model (`--pb-in-model`).

The PB is autoarray's (`aa.primary_beam_gaussian_from`), carried on the
dataset's sparse operator: the sparse inversion then builds F = M^T P W~ P M
and D = M^T P d~ (P per image pixel), so the mesh is the true sky, while
pyuvimage's images stay apparent through the beamed mapping P M.
"""
import numpy as np
import pytest

from pyuvimage import fitting, mock, primary_beam

SPEC = {"frequency_hz": 230e9, "dish_diameter_m": 150.0, "pb_factor": 1.13}   # PB FWHM ~2"


def _sparse_dataset(seed=5):
    uvd, _, geom, _ = mock.make_demo_dataset(n_vis=200, mesh_n=10, seed=seed)
    uv, d, n = uvd.flattened()
    ds = fitting.make_dataset(uv, d, n, geom, transformer="dft")
    return fitting.with_sparse_operator(ds, uv, n, geom), geom


@pytest.mark.parametrize("offset", [(0.0, 0.0), (0.3, -0.5)])
def test_the_pb_centre_follows_the_products_convention(offset):
    """The PB the operator carries, centred (-y0, -x0), is the PB `pb.fits`
    writes (`primary_beam_map`, whose orientation the WCS test pins down)."""
    from pyuvimage.api import _pb_prior_envelope

    ds, geom = _sparse_dataset()
    env = _pb_prior_envelope(None, geom, SPEC["frequency_hz"], SPEC["dish_diameter_m"],
                             SPEC["pb_factor"], offset)
    fitting.attach_primary_beam(ds, env["primary_beam"])
    got = fitting.primary_beam_slim_of(ds)
    want = primary_beam.primary_beam_map(geom.shape_native, geom.pixel_scale,
                                         SPEC["frequency_hz"], SPEC["dish_diameter_m"],
                                         SPEC["pb_factor"], offset)
    want_slim = want.ravel()[~np.asarray(ds.real_space_mask).ravel()]
    np.testing.assert_allclose(got, want_slim, rtol=1e-10, atol=1e-14)
    assert got.min() < 0.5


def test_it_is_the_pb_in_the_response():
    """F and D with the PB are those of the beamed mapping P M, and the
    model image the system forms is apparent: P M t."""
    ds, geom = _sparse_dataset()
    plain = fitting.build_linear_system(ds, geom.mesh_shape)
    ds2, _ = _sparse_dataset()
    fitting.attach_primary_beam(ds2, {**SPEC, "centre": (0.2, -0.1)})
    beamed = fitting.build_linear_system(ds2, geom.mesh_shape)
    pb = fitting.primary_beam_slim_of(ds2)
    M = fitting.mesh_mapping(plain.linear_obj)
    Mb = beamed.mapping_matrix
    np.testing.assert_allclose(Mb.toarray(), pb[:, None] * M.toarray(), rtol=1e-12, atol=0)
    # F = (P M)^T W~ (P M), with W~ applied by the operator itself
    Fp = np.asarray(plain.F)
    op = ds2.sparse_operator
    WMb = np.asarray(op.operated_matrix_slim_from(
        matrix_slim=Mb.toarray(),
        extent_index_for_masked_pixel=ds2.real_space_mask.extent_index_for_masked_pixel))
    np.testing.assert_allclose(np.asarray(beamed.F), Mb.toarray().T @ WMb, rtol=0,
                               atol=1e-9 * np.abs(np.asarray(beamed.F)).max())
    dirty = np.asarray(getattr(op.dirty_image, "slim", op.dirty_image))
    dirty = np.asarray(getattr(dirty, "array", dirty)).ravel()
    np.testing.assert_allclose(np.asarray(beamed.D), Mb.T @ dirty, rtol=1e-10,
                               atol=1e-12 * np.abs(np.asarray(beamed.D)).max())
    assert np.abs(np.asarray(beamed.F)).max() < np.abs(Fp).max()


def test_without_a_pb_nothing_changes():
    ds, geom = _sparse_dataset()
    assert fitting.primary_beam_slim_of(ds) is None
    fitting.attach_primary_beam(ds, None)
    assert fitting.primary_beam_slim_of(ds) is None
    reg = fitting.make_regularization("matern", 1.0, 0.3,
                                      envelope={"primary_beam": {**SPEC, "centre": (0, 0)}})
    assert type(reg) is type(fitting.make_regularization("matern", 1.0, 0.3))


def test_the_dense_inversion_refuses():
    uvd, _, geom, _ = mock.make_demo_dataset(n_vis=200, mesh_n=10, seed=5)
    uv, d, n = uvd.flattened()
    ds = fitting.make_dataset(uv, d, n, geom, transformer="dft")
    with pytest.raises(NotImplementedError, match="sparse"):
        fitting.attach_primary_beam(ds, {**SPEC, "centre": (0, 0)})


def test_run_with_the_pb_in_the_model():
    """End to end: the products keep their meaning (model apparent), and
    where the PB is high the apparent model is the one fitted without it."""
    from pyuvimage import api

    uvd, _, geom, _ = mock.make_demo_dataset(n_vis=400, mesh_n=12, seed=3)
    kw = dict(fov=3.0, mesh_shape=(12, 12), streaming=False, write=False,
              dish_diameter=SPEC["dish_diameter_m"], uncertainty="none", inversion="sparse")
    off = api.run(uvd, **kw)
    on = api.run(uvd, pb_in_model=True, **kw)
    assert on.parameters["primary_beam"]["in_model"]
    a, b = off.products[0].model_image, on.products[0].model_image
    pb = primary_beam.primary_beam_map(a.shape, 3.0 / a.shape[0], uvd.central_frequency,
                                       SPEC["dish_diameter_m"], SPEC["pb_factor"],
                                       uvd.meta.get("image_centre_offset_arcsec"))
    high = pb > 0.5
    assert np.corrcoef(a[high], b[high])[0, 1] > 0.99
    q0, q1 = off.parameters["fit_quality"], on.parameters["fit_quality"]
    assert q1["chi_squared"] < 1.05 * q0["chi_squared"]
