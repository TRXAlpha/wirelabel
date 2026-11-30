"""WGS84 geodetic <-> ECEF <-> local ENU conversions (exact, no flat-earth approx)."""
import numpy as np

A = 6378137.0                 # WGS84 semi-major axis [m]
F = 1 / 298.257223563         # flattening
E2 = F * (2 - F)              # first eccentricity squared


def geodetic_to_ecef(lat_deg, lon_deg, h):
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    lon = np.radians(np.asarray(lon_deg, dtype=float))
    h = np.asarray(h, dtype=float)
    n = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    x = (n + h) * np.cos(lat) * np.cos(lon)
    y = (n + h) * np.cos(lat) * np.sin(lon)
    z = (n * (1 - E2) + h) * np.sin(lat)
    return np.stack([x, y, z], axis=-1)


def ecef_to_enu_matrix(lat0_deg, lon0_deg):
    lat, lon = np.radians(lat0_deg), np.radians(lon0_deg)
    sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    return np.array([[-so, co, 0.0],
                     [-sl * co, -sl * so, cl],
                     [cl * co, cl * so, sl]])


class LocalFrame:
    """East-North-Up frame anchored at a reference geodetic point."""

    def __init__(self, lat0, lon0, h0=0.0):
        self.lat0, self.lon0, self.h0 = lat0, lon0, h0
        self.origin = geodetic_to_ecef(lat0, lon0, h0)
        self.R = ecef_to_enu_matrix(lat0, lon0)

    def to_enu(self, lat, lon, h):
        ecef = geodetic_to_ecef(lat, lon, h)
        return (ecef - self.origin) @ self.R.T

    def from_enu(self, enu):
        """Inverse via ECEF -> geodetic (Bowring iteration, mm-accurate)."""
        ecef = np.asarray(enu) @ self.R + self.origin
        x, y, z = ecef[..., 0], ecef[..., 1], ecef[..., 2]
        lon = np.arctan2(y, x)
        p = np.hypot(x, y)
        lat = np.arctan2(z, p * (1 - E2))
        for _ in range(6):
            n = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
            h = p / np.cos(lat) - n
            lat = np.arctan2(z, p * (1 - E2 * n / (n + h)))
        n = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - n
        return np.degrees(lat), np.degrees(lon), h
