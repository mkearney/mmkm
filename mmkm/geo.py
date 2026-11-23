"""Venue / campus geocoding (US Census gazetteer, free) + great-circle travel distance."""
from __future__ import annotations

import io
import re
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from .paths import MODEL, RAW

GAZ = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2023_Gazetteer/2023_Gaz_place_national.zip"
MANUAL = {  # places outside the gazetteer (abroad, territories, unincorporated resort areas, ESPN spellings)
    ("nassau", ""): (25.06, -77.35), ("paradise island", ""): (25.08, -77.32), ("freeport", ""): (26.53, -78.70),
    ("cancun", ""): (21.16, -86.85), ("montego bay", ""): (18.47, -77.92), ("san juan", "pr"): (18.47, -66.11),
    ("carolina", "pr"): (18.38, -65.96), ("bayamon", "pr"): (18.40, -66.16), ("st. thomas", "vi"): (18.34, -64.93),
    ("saint thomas", "vi"): (18.34, -64.93), ("vancouver", "bc"): (49.28, -123.12), ("toronto", "on"): (43.65, -79.38),
    ("honolulu", "hi"): (21.31, -157.86), ("lahaina", "hi"): (20.88, -156.68), ("laie", "hi"): (21.65, -157.93),
    ("uncasville", "ct"): (41.43, -72.11), ("mashantucket", "ct"): (41.47, -71.97), ("estero", "fl"): (26.44, -81.81),
    ("lake buena vista", "fl"): (28.39, -81.53), ("brooklyn", "ny"): (40.68, -73.94), ("bronx", "ny"): (40.84, -73.86),
    ("queens", "ny"): (40.73, -73.79), ("jamaica", "ny"): (40.70, -73.80), ("staten island", "ny"): (40.58, -74.15),
    ("west point", "ny"): (41.39, -73.96), ("usaf academy", "co"): (38.99, -104.86), ("air force academy", "co"): (38.99, -104.86),
    ("paradise", "nv"): (36.10, -115.15), ("las vegas", "nv"): (36.17, -115.14), ("villanova", "pa"): (40.04, -75.35),
    ("chestnut hill", "ma"): (42.33, -71.17), ("university park", "pa"): (40.80, -77.86), ("storrs", "ct"): (41.81, -72.25),
    ("storrs mansfield", "ct"): (41.81, -72.25), ("hamden", "ct"): (41.40, -72.90), ("fairfield", "ct"): (41.14, -73.26),
    ("west hartford", "ct"): (41.76, -72.74), ("teaneck", "nj"): (40.89, -74.01), ("west long branch", "nj"): (40.29, -74.02),
    ("loudonville", "ny"): (42.71, -73.75), ("riverdale", "ny"): (40.89, -73.91), ("buies creek", "nc"): (35.41, -78.74),
    ("boiling springs", "nc"): (35.25, -81.67), ("cullowhee", "nc"): (35.31, -83.18), ("emmitsburg", "md"): (39.70, -77.33),
    ("princess anne", "md"): (38.20, -75.69), ("itta bena", "ms"): (33.50, -90.33), ("lorman", "ms"): (31.82, -91.05),
    ("prairie view", "tx"): (30.09, -95.99), ("moon township", "pa"): (40.52, -80.22), ("loretto", "pa"): (40.50, -78.63),
    ("amherst", "ma"): (42.37, -72.52), ("aguadilla", "puerto rico"): (18.43, -67.15), ("lexington", "ky"): (38.04, -84.50),
    ("piscataway", "nj"): (40.55, -74.46), ("nashville", "tn"): (36.16, -86.78), ("boise", "id"): (43.62, -116.20),
    ("athens", "ga"): (33.96, -83.38), ("northridge", "ca"): (34.24, -118.53), ("san juan", "puerto rico"): (18.47, -66.11),
    ("macon", "ga"): (32.84, -83.63), ("st. thomas", "virgin islands"): (18.34, -64.93), ("smithfield", "ri"): (41.92, -71.55),
    ("maui", "hi"): (20.89, -156.47), ("normal", "al"): (34.79, -86.57), ("shanghai", "china"): (31.23, 121.47),
    ("south orange", "nj"): (40.75, -74.26), ("pearl harbor", "hi"): (21.35, -157.97), ("ramstein", "germany"): (49.44, 7.60),
    ("george town", "cayman islands"): (19.29, -81.38), ("belfast", "northern ireland"): (54.60, -5.93),
    ("bimini", "bahamas"): (25.73, -79.28), ("north andover", "ma"): (42.70, -71.14), ("south easton", "ma"): (42.03, -71.10),
    ("dublin", "ireland"): (53.35, -6.26), ("london", "england"): (51.51, -0.13), ("laval", "pq"): (45.61, -73.71),
    ("moncton", "nb"): (46.09, -64.78), ("bayamon", "puerto rico"): (18.40, -66.16), ("lethbridge", "ab"): (49.69, -112.84),
    ("wilkes barre township", "pa"): (41.23, -75.85), ("louisville", "ky"): (38.25, -85.76), ("indianapolis", "in"): (39.77, -86.16),
    ("augusta", "ga"): (33.47, -81.97), ("honolulu", "hawaii"): (21.31, -157.86),
    ("rome", "italy"): (41.90, 12.50), ("charlotte amalie", "virgin islands"): (18.34, -64.93),
    ("st. bonaventure", "ny"): (42.08, -78.48), ("north chicago", "il"): (42.33, -87.84), ("annapolis", "md"): (38.98, -76.49),
}


def _norm(s: str) -> str:
    s = str(s or "").lower().strip()
    s = s.replace("saint ", "st. ").replace("ft. ", "fort ").replace("mt. ", "mount ")
    return re.sub(r"\s+", " ", s)


def gazetteer() -> dict:
    f = RAW / "geo" / "places.zip"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(GAZ, timeout=60) as r:
            f.write_bytes(r.read())
    z = zipfile.ZipFile(f)
    df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), sep="\t", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    df["city"] = df["NAME"].str.replace(r"\s+(city|town|village|CDP|borough|municipality|city and borough|"
                                        r"consolidated government.*|metro government.*|unified government.*|"
                                        r"urban county|metropolitan government.*)\s*(\(balance\))?$", "", regex=True)
    df["key"] = list(zip(df["city"].map(_norm), df["USPS"].str.lower()))
    df["lat"] = df["INTPTLAT"].astype(float)
    df["lon"] = df["INTPTLONG"].astype(float)
    # prefer larger places when a name repeats within a state
    df["ALAND"] = df["ALAND"].astype(float)
    df = df.sort_values("ALAND").drop_duplicates("key", keep="last")
    return dict(zip(df["key"], zip(df["lat"], df["lon"])))


def geocode(pairs: pd.DataFrame) -> pd.DataFrame:
    gz = gazetteer()
    out = []
    for c, s in pairs[["venue_city", "venue_state"]].drop_duplicates().itertuples(index=False):
        k = (_norm(c), str(s or "").lower())
        ll = MANUAL.get(k) or gz.get(k) or MANUAL.get((k[0], "")) or gz.get((k[0].replace("st. ", "saint "), k[1]))
        out.append(dict(venue_city=c, venue_state=s, lat=ll[0] if ll else np.nan, lon=ll[1] if ll else np.nan))
    return pd.DataFrame(out)


def haversine_mi(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def build_locations(games: pd.DataFrame):
    """Venue coordinates + each team's home location (most common city of its non-neutral home games)."""
    v = geocode(games)
    v.to_csv(MODEL / "venue_geo.csv", index=False)
    home = games[~games["neutral"]].groupby("home_id")[["venue_city", "venue_state"]] \
        .agg(lambda x: x.value_counts().index[0]).reset_index().rename(columns={"home_id": "team_id"})
    home = home.merge(v, on=["venue_city", "venue_state"], how="left")
    home.to_csv(MODEL / "team_home_geo.csv", index=False)
    return v, home


def travel(games: pd.DataFrame, venues: pd.DataFrame, home: pd.DataFrame) -> pd.DataFrame:
    """Miles from each team's campus to the game venue."""
    g = games.merge(venues, on=["venue_city", "venue_state"], how="left")
    h = home.set_index("team_id")[["lat", "lon"]]
    out = pd.DataFrame({"game_id": g["game_id"]})
    for side, col in (("home", "home_id"), ("away", "away_id")):
        hl = h.reindex(g[col])
        out[f"{side}_miles"] = haversine_mi(hl["lat"].to_numpy(), hl["lon"].to_numpy(), g["lat"].to_numpy(), g["lon"].to_numpy())
    return out
