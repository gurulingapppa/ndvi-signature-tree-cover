"""Unit tests on synthetic NDVI curves (no Earth Engine access needed)."""
import numpy as np
import pytest

from sigtree.classify import classify_curves, is_tree_class, nearest_centroid
from sigtree.signatures import (build_signatures, class_name_from_file, load_centroid_file,
                                load_signature_dir, save_signatures)
from sigtree.timeseries import fill_clouds, not_barren_count, not_barren_median, resample_rows, znormalize
from sigtree.validate import all_pixel_metrics, metrics, stratified_metrics

T = 36
t = np.linspace(0, 2 * np.pi, T, endpoint=False)


def forest_curve(level=0.7, amp=0.08):
    """Evergreen-ish: high, flat, gentle peak after the monsoon."""
    return level + amp * np.sin(t - 1.0)


def crop_curve(level=0.35, amp=0.25):
    """Two-season cropland: kharif and rabi peaks."""
    return level + amp * np.sin(2 * t)


def noisy(curve, n, rng, sd=0.02):
    return curve[None, :] + rng.normal(0, sd, (n, T))


def test_fill_clouds_interpolates_and_extrapolates():
    x = np.array([[np.nan, 0.2, np.nan, 0.4, np.nan]])
    out = fill_clouds(x, sigma=0)
    np.testing.assert_allclose(out[0], [0.2, 0.2, 0.3, 0.4, 0.4], atol=1e-6)


def test_fill_clouds_all_nan_row_stays_nan_and_input_untouched():
    x = np.array([[np.nan] * 5, [0.1, np.nan, 0.3, 0.3, 0.3]], dtype=np.float32)
    before = x.copy()
    out = fill_clouds(x, sigma=1.0)
    assert np.isnan(out[0]).all() and not np.isnan(out[1]).any()
    np.testing.assert_array_equal(np.isnan(x), np.isnan(before))


def test_znormalize_rows_and_constant_curve():
    z = znormalize(np.array([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0]]))
    np.testing.assert_allclose(z[0].mean(), 0, atol=1e-6)
    np.testing.assert_allclose(z[0].std(), 1, atol=1e-6)
    np.testing.assert_allclose(z[1], 0)


def test_resample_rows_length_and_endpoints():
    r = resample_rows(np.array([[0.0, 1.0, 2.0]]), 5)
    np.testing.assert_allclose(r[0], [0, 0.5, 1, 1.5, 2])


def test_prefilters():
    curves = np.vstack([np.full(36, 0.05), np.full(36, 0.6), np.r_[np.full(20, 0.3), np.full(16, 0.1)]])
    np.testing.assert_array_equal(not_barren_median(curves, 0.22), [False, True, True])
    np.testing.assert_array_equal(not_barren_count(curves, 0.20, 20), [False, True, True])
    np.testing.assert_array_equal(not_barren_count(curves, 0.20, 21), [False, True, False])


def test_nearest_centroid_chunked_matches_unchunked():
    rng = np.random.default_rng(0)
    x, c = rng.normal(size=(1000, T)), rng.normal(size=(7, T))
    a, da = nearest_centroid(x, c, chunk_size=10_000)
    b, db = nearest_centroid(x, c, chunk_size=33)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(da, db, rtol=1e-6)


def test_nearest_centroid_resamples_time_axis():
    c = znormalize(np.vstack([forest_curve(), crop_curve()]))
    x = znormalize(resample_rows(c, 23))  # e.g. Landsat 16-day series vs 36-step signatures
    idx, _ = nearest_centroid(x, c)
    np.testing.assert_array_equal(idx, [0, 1])


def test_is_tree_class():
    assert is_tree_class("forest") and is_tree_class("plantation") and is_tree_class("Tree_cover")
    assert not is_tree_class("agri") and not is_tree_class("agriculture") and not is_tree_class("other")


def synthetic_scene(rng, n=400, cloud=0.25):
    ref = np.r_[np.full(n, 10), np.full(n, 40), np.full(n // 4, 60)]           # WorldCover codes
    curves = np.vstack([noisy(forest_curve(), n, rng), noisy(crop_curve(), n, rng),
                        noisy(np.full(T, 0.08), n // 4, rng, 0.01)])
    raw = curves.copy()
    raw[rng.random(raw.shape) < cloud] = np.nan
    return raw, curves, ref


@pytest.mark.parametrize("mode", ["per_class", "majority"])
def test_build_then_classify_recovers_classes(tmp_path, mode):
    rng = np.random.default_rng(1)
    raw, clean, ref = synthetic_scene(rng)
    sigs, report = build_signatures(znormalize(fill_clouds(raw)), ref, n_clusters=3, mode=mode,
                                    label_map={10: "forest", 40: "agriculture"})
    assert {"forest", "agriculture"} <= set(sigs)
    save_signatures(sigs, tmp_path)
    cents, cidx, names = load_signature_dir(tmp_path, classes=["agriculture", "forest"])
    assert names == ["agriculture", "forest"]
    out = classify_curves(raw, cents, cidx, names,
                          prefilter={"rule": "count", "min_ndvi": 0.20, "min_count": 20})
    truth = (ref == 10).astype(int)
    assert (out["tree"] == truth).mean() > 0.97
    assert (out["cls"][ref == 60] == -1).all()          # bare pixels removed by the pre-filter


def test_signature_dir_production_style_names(tmp_path):
    """Production library: '1.Agri_profiles.npy', '2.Plantation_profiles.npy',
    '3.Forest_profiles.npy' (the forest file was an object array)."""
    np.save(tmp_path / "1.Agri_profiles.npy", znormalize(crop_curve()[None]))
    np.save(tmp_path / "2.Plantation_profiles.npy", znormalize(forest_curve(amp=0.15)[None]))
    obj = np.empty(2, dtype=object)
    obj[0], obj[1] = znormalize(forest_curve()[None])[0], znormalize(resample_rows(forest_curve()[None], 24))[0]
    np.save(tmp_path / "3.Forest_profiles.npy", obj, allow_pickle=True)
    cents, cidx, names = load_signature_dir(tmp_path)
    assert names == ["agri", "plantation", "forest"]
    assert cents.shape == (4, T) and list(cidx) == [0, 1, 2, 2]
    rng = np.random.default_rng(3)
    raw = np.vstack([noisy(forest_curve(), 50, rng), noisy(crop_curve(), 50, rng)])
    out = classify_curves(raw, cents, cidx, names)
    assert out["tree"][:50].mean() > 0.95 and out["tree"][50:].mean() < 0.05


def test_class_name_from_file():
    assert class_name_from_file("x/2_forest.npy") == "forest"
    assert class_name_from_file("3.Forest_profiles.npy") == "forest"
    assert class_name_from_file("agri_master_final.npy") == "agri"


def test_load_centroid_file_1d(tmp_path):
    np.save(tmp_path / "a.npy", np.arange(36, dtype=float))
    assert load_centroid_file(tmp_path / "a.npy").shape == (1, 36)


def test_metrics_perfect_and_stratified():
    ref = np.r_[np.ones(500), np.zeros(1500)].astype(int)
    m = metrics(ref, ref)
    assert m["OA"] == 1 and m["kappa"] == 1 and m["tree_IoU"] == 1
    pred = ref.copy(); pred[:100] = 0
    s = stratified_metrics(ref, pred, n_per_class=150)
    assert s["n"] == 300 and s["tree_precision"] == 1.0
    a = all_pixel_metrics(ref, pred)
    assert a["tree_recall"] == pytest.approx(0.8)
