"""Turning zip-code prefixes into a seller-to-customer distance.

Olist gives us a `geolocation` table with roughly a million latitude/longitude
points, each tagged with a 5-digit Brazilian zip-code prefix. Orders, though,
only ever record the *prefix* for the customer and the seller - never a precise
address. So distance has to be estimated prefix-to-prefix.

Two steps:
  1. collapse the geolocation table to one representative point per prefix;
  2. measure the great-circle (haversine) distance between the two points.

Both are knowable at purchase time - a zip prefix is on the order the moment
it is placed - so the resulting distance is an allowed feature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EARTH_RADIUS_KM: float = 6371.0088
"""Mean Earth radius (IUGG). Haversine assumes a sphere, which is wrong by a
few tenths of a percent over Brazil - far smaller than the error from using a
zip-prefix centroid instead of a street address, so it is not worth modelling
the ellipsoid here."""


def zip_prefix_centroids(geolocation: pd.DataFrame) -> pd.DataFrame:
    """One representative lat/lng per zip-code prefix.

    Uses the **median**, not the mean. The geolocation table contains a number
    of clearly wrong points - coordinates that fall outside Brazil entirely -
    and a mean would drag a prefix's centre towards them. A median ignores
    them unless they are the majority, which they never are.

    Returns a frame indexed by `zip_prefix` with `lat` and `lng` columns.
    """
    required = {"geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"}
    missing = required - set(geolocation.columns)
    if missing:
        raise KeyError(f"geolocation table is missing columns: {sorted(missing)}")

    # Drop points outside Brazil's bounding box before averaging. Brazil spans
    # roughly 5.3N to 33.8S and 34.8W to 74.0W; a handful of rows in the
    # published table fall well outside it and are plainly data-entry errors.
    inside_brazil = (
        geolocation["geolocation_lat"].between(-34.0, 5.5)
        & geolocation["geolocation_lng"].between(-74.5, -34.0)
    )
    clean = geolocation.loc[inside_brazil]

    centroids = (
        clean.groupby("geolocation_zip_code_prefix")[
            ["geolocation_lat", "geolocation_lng"]
        ]
        .median()
        .rename(
            columns={"geolocation_lat": "lat", "geolocation_lng": "lng"},
        )
    )
    centroids.index.name = "zip_prefix"
    return centroids


def haversine_km(
    lat1: np.ndarray | pd.Series,
    lng1: np.ndarray | pd.Series,
    lat2: np.ndarray | pd.Series,
    lng2: np.ndarray | pd.Series,
) -> np.ndarray:
    """Great-circle distance in km between two arrays of points.

    Vectorised over numpy arrays - called once for ~100k orders, not in a
    loop. Any input NaN (an unknown zip prefix) propagates to a NaN result,
    which is what we want: LightGBM handles missing values natively, and
    inventing a distance would be worse than admitting we do not know it.
    """
    lat1_rad = np.radians(np.asarray(lat1, dtype="float64"))
    lng1_rad = np.radians(np.asarray(lng1, dtype="float64"))
    lat2_rad = np.radians(np.asarray(lat2, dtype="float64"))
    lng2_rad = np.radians(np.asarray(lng2, dtype="float64"))

    dlat = lat2_rad - lat1_rad
    dlng = lng2_rad - lng1_rad

    # The haversine formula proper. `np.clip` guards against a floating-point
    # value a hair above 1.0 inside arcsin, which would produce a NaN.
    inner = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlng / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(inner, 0.0, 1.0)))


def attach_distance(
    orders: pd.DataFrame,
    centroids: pd.DataFrame,
    customer_zip_col: str = "customer_zip_prefix",
    seller_zip_col: str = "seller_zip_prefix",
) -> pd.Series:
    """Look up both centroids and return the distance in km, as a Series.

    Unknown prefixes give NaN rather than an error: the geolocation table does
    not cover every prefix that appears in the orders, and dropping those
    orders would bias the dataset towards well-mapped cities.
    """
    cust = orders[customer_zip_col].map(centroids["lat"]).to_numpy(dtype="float64")
    cust_lng = orders[customer_zip_col].map(centroids["lng"]).to_numpy(dtype="float64")
    sell = orders[seller_zip_col].map(centroids["lat"]).to_numpy(dtype="float64")
    sell_lng = orders[seller_zip_col].map(centroids["lng"]).to_numpy(dtype="float64")

    return pd.Series(
        haversine_km(cust, cust_lng, sell, sell_lng),
        index=orders.index,
        name="distance_km",
    )
