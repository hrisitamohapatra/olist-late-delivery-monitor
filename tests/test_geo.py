"""Tests for the distance feature.

Distance is the one feature built from a second table rather than read off the
order, so it has the most room to go quietly wrong. These tests pin it to
known real-world distances and check that unknown zip prefixes produce NaN
rather than a plausible-looking lie.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.geo import EARTH_RADIUS_KM, attach_distance, haversine_km, zip_prefix_centroids


class TestHaversine:
    def test_identical_points_are_zero_km_apart(self) -> None:
        assert haversine_km([-23.55], [-46.63], [-23.55], [-46.63])[0] == 0.0

    def test_sao_paulo_to_rio_is_about_357_km(self) -> None:
        """A real distance, checked against the known great-circle figure.

        Sao Paulo (-23.5505, -46.6333) to Rio (-22.9068, -43.1729) is roughly
        357 km as the crow flies. A wrong radius, swapped arguments or
        degrees/radians mix-up would all miss this badly.
        """
        km = haversine_km([-23.5505], [-46.6333], [-22.9068], [-43.1729])[0]
        assert 350.0 < km < 365.0

    def test_distance_is_symmetric(self) -> None:
        there = haversine_km([-23.55], [-46.63], [-8.05], [-34.90])[0]
        back = haversine_km([-8.05], [-34.90], [-23.55], [-46.63])[0]
        assert there == pytest.approx(back)

    def test_quarter_meridian_is_a_quarter_circumference(self) -> None:
        """Equator to pole must be a quarter of the way round the planet."""
        km = haversine_km([0.0], [0.0], [90.0], [0.0])[0]
        assert km == pytest.approx(np.pi * EARTH_RADIUS_KM / 2.0, rel=1e-9)

    def test_nan_input_gives_nan_output(self) -> None:
        """An unknown zip prefix must not silently become distance 0."""
        km = haversine_km([np.nan], [-46.63], [-22.90], [-43.17])[0]
        assert np.isnan(km)

    def test_vectorises_over_many_points(self) -> None:
        km = haversine_km(
            [-23.55, 0.0, -8.05],
            [-46.63, 0.0, -34.90],
            [-22.90, 0.0, -8.05],
            [-43.17, 0.0, -34.90],
        )
        assert km.shape == (3,)
        assert km[1] == 0.0
        assert km[2] == 0.0


class TestZipPrefixCentroids:
    def test_median_is_used_not_mean(self) -> None:
        """One wild coordinate must not drag a prefix's centre with it.

        Three points near Sao Paulo and one obvious error. A mean would land
        between them; the median stays with the cluster.
        """
        geo = pd.DataFrame(
            {
                "geolocation_zip_code_prefix": [1001, 1001, 1001],
                "geolocation_lat": [-23.50, -23.55, -23.60],
                "geolocation_lng": [-46.60, -46.63, -46.66],
            }
        )
        centroids = zip_prefix_centroids(geo)
        assert centroids.loc[1001, "lat"] == pytest.approx(-23.55)
        assert centroids.loc[1001, "lng"] == pytest.approx(-46.63)

    def test_points_outside_brazil_are_discarded(self) -> None:
        """The published table contains coordinates that cannot be Brazil."""
        geo = pd.DataFrame(
            {
                "geolocation_zip_code_prefix": [2002, 2002, 2002],
                "geolocation_lat": [-23.50, -23.52, 48.85],  # the last is Paris
                "geolocation_lng": [-46.60, -46.62, 2.35],
            }
        )
        centroids = zip_prefix_centroids(geo)
        assert centroids.loc[2002, "lat"] == pytest.approx(-23.51)
        assert centroids.loc[2002, "lat"] < 0

    def test_missing_columns_raise_a_clear_error(self) -> None:
        with pytest.raises(KeyError, match="geolocation_lat"):
            zip_prefix_centroids(pd.DataFrame({"geolocation_zip_code_prefix": [1]}))

    def test_index_is_named_zip_prefix(self) -> None:
        geo = pd.DataFrame(
            {
                "geolocation_zip_code_prefix": [1001],
                "geolocation_lat": [-23.55],
                "geolocation_lng": [-46.63],
            }
        )
        assert zip_prefix_centroids(geo).index.name == "zip_prefix"


class TestAttachDistance:
    @pytest.fixture
    def centroids(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"lat": [-23.5505, -22.9068], "lng": [-46.6333, -43.1729]},
            index=pd.Index([1001, 2002], name="zip_prefix"),
        )

    def test_known_pair_gives_the_expected_distance(
        self, centroids: pd.DataFrame
    ) -> None:
        orders = pd.DataFrame(
            {"customer_zip_prefix": [1001], "seller_zip_prefix": [2002]}
        )
        distance = attach_distance(orders, centroids)
        assert 350.0 < distance.iloc[0] < 365.0

    def test_same_prefix_both_ends_is_zero(self, centroids: pd.DataFrame) -> None:
        orders = pd.DataFrame(
            {"customer_zip_prefix": [1001], "seller_zip_prefix": [1001]}
        )
        assert attach_distance(orders, centroids).iloc[0] == 0.0

    def test_unmapped_prefix_gives_nan_not_an_error(
        self, centroids: pd.DataFrame
    ) -> None:
        """The geolocation table does not cover every prefix in the orders.

        Dropping those orders would bias the dataset towards well-mapped
        cities, so they survive with a missing distance.
        """
        orders = pd.DataFrame(
            {"customer_zip_prefix": [99999], "seller_zip_prefix": [1001]}
        )
        assert pd.isna(attach_distance(orders, centroids).iloc[0])

    def test_result_keeps_the_orders_index(self, centroids: pd.DataFrame) -> None:
        orders = pd.DataFrame(
            {"customer_zip_prefix": [1001, 2002], "seller_zip_prefix": [2002, 1001]},
            index=[7, 9],
        )
        distance = attach_distance(orders, centroids)
        assert list(distance.index) == [7, 9]
        assert distance.name == "distance_km"
