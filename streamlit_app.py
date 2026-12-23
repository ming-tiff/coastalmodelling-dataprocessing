# NetCDF Wind & Wave Rose Explorer — Streamlit app
# ------------------------------------------------
# Workflow (follows the notebook):
#  1. Load NetCDF file(s): wind (u/v) and wave (Hs + direction). Same or separate files.
#  2. Inspect metadata, dimensions and variables.
#  3. Detect lat/lon and show the grid points on an interactive map.
#  4. Click the map (or type coordinates) to select one or more points → nearest grid cell.
#  5. Convert U/V into wind speed and direction (meteorological "coming FROM").
#  6. Interactive wind rose & wave rose + frequency tables.
#  Pages:
#   1. Data & point selection — square map (left) + file info / selected points (right)
#   2. Time series & roses    — time series (left) + wind/wave roses (right) + PNG/Excel export
#   3. Mapping                — report-style map: basemap, north arrow, scale bar, legends, POIs, text,
#                               lines, administrative boundaries + labels (all editable),
#                               rose plots overlaid on the selected points; PNG/PDF export
#
# Run:  streamlit run app.py

import hashlib
import io
import tempfile
from pathlib import Path

import folium
import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xarray as xr
from branca.element import MacroElement, Template
from plotly.colors import sample_colorscale
from streamlit_folium import st_folium

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

st.set_page_config(page_title="NetCDF Wind & Wave Rose Explorer", page_icon="🌊", layout="wide")

# ----------------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------------
POINT_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
                "#42d4f4", "#f032e6", "#9a6324", "#800000", "#000075"]
COMPASS16 = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
             "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
COMPASS8 = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

WIND_U_CANDIDATES = ["u10", "u10m", "uwnd", "u", "eastward_wind", "u_wind", "uas"]
WIND_V_CANDIDATES = ["v10", "v10m", "vwnd", "v", "northward_wind", "v_wind", "vas"]
WIND_SPD_CANDIDATES = ["wind_speed", "ws", "wspd", "si10", "ws10"]
WIND_DIR_CANDIDATES = ["wind_direction", "wd", "wdir", "wind_dir"]
WAVE_HS_CANDIDATES = ["swh", "hs", "vhm0", "hm0", "significant_wave_height", "wave_height", "shww"]
WAVE_TM_CANDIDATES = ["mwp", "mp2", "tm02", "vtm02", "vtm10", "t02", "tm01", "tm", "mean_wave_period",
                      "pp1d", "vtpk", "tpeak", "peak_wave_period", "wave_period"]
WAVE_DIR_CANDIDATES = ["mwd", "dir", "vmdr", "mean_wave_direction", "wave_direction", "dp", "mdww"]


# ----------------------------------------------------------------------------------
# NetCDF helpers
# ----------------------------------------------------------------------------------
def save_upload(uploaded) -> str:
    """Write an uploaded file to a temp path (xarray needs a real file)."""
    data = uploaded.getvalue()
    digest = hashlib.md5(data).hexdigest()[:12]
    path = Path(tempfile.gettempdir()) / f"st_nc_{digest}.nc"
    if not path.exists():
        path.write_bytes(data)
    return str(path)


@st.cache_resource(show_spinner="Opening NetCDF file…")
def open_nc(path: str) -> xr.Dataset:
    return xr.open_dataset(path, decode_times=True)


def find_coord(ds, candidates, standard_name):
    for pool in (ds.coords, ds.variables):
        for name in pool:
            if name.lower() in candidates or str(ds[name].attrs.get("standard_name", "")).lower() == standard_name:
                return name
    return None


def guess_var(ds, candidates):
    lower = {v.lower(): v for v in ds.data_vars}
    for c in candidates:
        if c in lower:
            return lower[c]
    for v in ds.data_vars:  # fall back on standard_name / long_name
        meta = (str(ds[v].attrs.get("standard_name", "")) + " " + str(ds[v].attrs.get("long_name", ""))).lower()
        if any(c.replace("_", " ") in meta for c in candidates if len(c) > 3):
            return v
    return None


@st.cache_data(show_spinner="Building the grid…")
def build_grid(path: str, lat_name: str, lon_name: str):
    ds = open_nc(path)
    lat_da, lon_da = ds[lat_name], ds[lon_name]
    lat_v, lon_v = np.asarray(lat_da.values, float), np.asarray(lon_da.values, float)
    if lat_v.ndim == 1 and lon_v.ndim == 1:
        LON2D, LAT2D = np.meshgrid(lon_v, lat_v)
        spatial_dims = (lat_da.dims[0], lon_da.dims[0])
    elif lat_v.ndim == 2 and lat_v.shape == lon_v.shape:
        LAT2D, LON2D = lat_v, lon_v
        spatial_dims = tuple(lat_da.dims)
    else:
        raise ValueError("Unsupported lat/lon layout. Expected both 1-D or matching 2-D arrays.")
    valid = np.isfinite(LAT2D) & np.isfinite(LON2D) & (np.abs(LAT2D) <= 90) & (LON2D >= -180) & (LON2D <= 360)
    jj, ii = np.indices(LAT2D.shape)
    pts = pd.DataFrame({
        "grid_j": jj[valid].astype(int),
        "grid_i": ii[valid].astype(int),
        "latitude": LAT2D[valid],
        "longitude": LON2D[valid],
    })
    pts["lon_map"] = ((pts["longitude"] + 180) % 360) - 180  # 0–360 → −180–180 for the map
    return pts, spatial_dims


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(((lon2 - lon1 + 180) % 360) - 180)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def nearest(points: pd.DataFrame, lat, lon):
    d = haversine_km(lat, lon, points["latitude"].values, points["longitude"].values)
    k = int(np.nanargmin(d))
    p = points.iloc[k]
    return {"grid_j": int(p.grid_j), "grid_i": int(p.grid_i), "lat": float(p.latitude),
            "lon": float(p.longitude), "dist_km": float(d[k])}


def time_dim_of(da):
    for d in da.dims:
        if d.lower() in {"time", "times", "datetime", "valid_time", "date"}:
            return d
        if d in da.coords and np.issubdtype(da[d].dtype, np.datetime64):
            return d
    return None


def extract_series(path, var, spatial_dims, j, i):
    """Extract one variable at grid cell (j, i) as a pandas Series indexed by time."""
    ds = open_nc(path)
    da = ds[var]
    if not all(d in da.dims for d in spatial_dims):
        raise ValueError(f"'{var}' does not contain spatial dims {spatial_dims}")
    da = da.isel({spatial_dims[0]: j, spatial_dims[1]: i})
    tdim = time_dim_of(da)
    extra = [d for d in da.dims if d != tdim]
    if extra:
        # e.g. ERA5 'expver' / 'number' / depth: average with skipna (merges ERA5/ERA5T expver)
        da = da.mean(dim=extra, skipna=True)
    da = da.load()
    if tdim is None:
        return pd.Series(np.atleast_1d(da.values).astype(float), name=var)
    return pd.Series(da.values.astype(float), index=pd.to_datetime(da[tdim].values), name=var)


# ----------------------------------------------------------------------------------
# Wind / wave maths
# ----------------------------------------------------------------------------------
def uv_to_speed_dir(u, v, out_convention="from"):
    """Speed = sqrt(u²+v²). Direction FROM (met.) = (atan2(u, v) + 180) mod 360."""
    speed = np.sqrt(u ** 2 + v ** 2)
    direction = (np.degrees(np.arctan2(u, v)) + 180.0) % 360.0
    if out_convention == "to":
        direction = (direction + 180.0) % 360.0
    return speed, direction


def to_from(direction, convention):
    d = np.asarray(direction, float) % 360
    return (d + 180) % 360 if convention == "to" else d


def sector_labels(n):
    if n == 16:
        return COMPASS16
    if n == 8:
        return COMPASS8
    return [f"{k * 360 / n:.0f}°" for k in range(n)]


def bin_labels(bins, unit):
    labels = [f"{bins[k]:g}–{bins[k + 1]:g}" for k in range(len(bins) - 1)]
    labels.append(f"≥{bins[-1]:g}")
    return [f"{lab} {unit}" for lab in labels]


def rose_table(direction, magnitude, bins, nsector, unit):
    """Percentage frequency table: rows = direction sectors, columns = magnitude classes."""
    df = pd.DataFrame({"dir": direction, "mag": magnitude}).dropna()
    df = df[(df["mag"] >= 0)]
    if df.empty:
        return None, 0
    width = 360.0 / nsector
    sec = np.floor(((df["dir"].values % 360) + width / 2) % 360 / width).astype(int) % nsector
    edges = list(bins) + [np.inf]
    cls = pd.cut(df["mag"], bins=edges, right=False, labels=bin_labels(bins, unit), include_lowest=True)
    tab = pd.crosstab(pd.Categorical(sec, categories=range(nsector)), cls, dropna=False)
    tab = tab.reindex(columns=bin_labels(bins, unit), fill_value=0)
    tab = tab / len(df) * 100.0
    tab.index = sector_labels(nsector)
    tab.index.name = "Direction (from)"
    tab["Total %"] = tab.sum(axis=1)
    return tab, len(df)


def plotly_rose(tab, title, colorscale):
    cols = [c for c in tab.columns if c != "Total %"]
    colors = sample_colorscale(colorscale, np.linspace(0.15, 1.0, len(cols)))
    n = len(tab)
    theta = np.arange(n) * 360.0 / n
    fig = go.Figure()
    for c, col in zip(cols, colors):
        fig.add_trace(go.Barpolar(
            r=tab[c].values, theta=theta, name=c, marker_color=col,
            marker_line_color="white", marker_line_width=0.6,
            customdata=np.stack([tab.index.values, tab["Total %"].values], axis=1),
            hovertemplate="<b>%{customdata[0]}</b> (%{theta:.1f}°)<br>" + c +
                          ": %{r:.2f}%<br>Sector total: %{customdata[1]:.2f}%<extra></extra>",
        ))
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        barmode="stack", bargap=0.05, height=560,
        legend=dict(title="Class", orientation="v", x=1.05, y=0.5),
        polar=dict(
            angularaxis=dict(rotation=90, direction="clockwise", tickmode="array",
                             tickvals=[0, 45, 90, 135, 180, 225, 270, 315],
                             ticktext=["N", "NE", "E", "SE", "S", "SW", "W", "NW"]),
            radialaxis=dict(ticksuffix="%", angle=90, tickangle=90),
        ),
        margin=dict(l=40, r=40, t=80, b=40),
    )
    return fig


def matplotlib_rose_png(tab, title, cmap_name):
    cols = [c for c in tab.columns if c != "Total %"]
    n = len(tab)
    theta = np.radians(np.arange(n) * 360.0 / n)
    width = 2 * np.pi / n * 0.9
    cmap = plt.get_cmap(cmap_name)
    colors = cmap(np.linspace(0.15, 1.0, len(cols)))
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    bottom = np.zeros(n)
    for c, col in zip(cols, colors):
        ax.bar(theta, tab[c].values, width=width, bottom=bottom, color=col, edgecolor="white", linewidth=0.6, label=c)
        bottom += tab[c].values
    ax.set_xticks(np.radians(np.arange(0, 360, 45)))
    ax.set_xticklabels(["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_title(title, pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(1.05, 0), fontsize=9, frameon=False)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# ----------------------------------------------------------------------------------
# Map helpers
# ----------------------------------------------------------------------------------
def legend_control(points):
    """Leaflet legend (script-only, so it also works inside st_folium) listing ONLY selected points."""
    rows = "".join(
        f"<div style='margin:2px 0'><span style='display:inline-block;width:12px;height:12px;"
        f"border-radius:50%;background:{p['color']};border:1.5px solid #333;margin-right:6px;"
        f"vertical-align:middle'></span><b>{fmt_coord(p['lat'], p['lon'])}</b></div>"
        for p in points
    ).replace("'", "\\'")
    html = (f"<div style=\\'background:white;padding:8px 10px;border-radius:6px;"
            f"box-shadow:0 1px 4px rgba(0,0,0,.35);font:12px sans-serif;line-height:1.3\\'>"
            f"<div style=\\'font-weight:600;margin-bottom:4px\\'>Selected points</div>{rows}</div>")
    tpl = Template(f"""
    {{% macro script(this, kwargs) %}}
    var legend_{{{{ this.get_name() }}}} = L.control({{position: 'bottomright'}});
    legend_{{{{ this.get_name() }}}}.onAdd = function (map) {{
        var div = L.DomUtil.create('div', 'selected-legend');
        div.innerHTML = '{html}';
        return div;
    }};
    legend_{{{{ this.get_name() }}}}.addTo({{{{ this._parent.get_name() }}}});
    {{% endmacro %}}
    """)
    el = MacroElement()
    el._template = tpl
    return el


def make_folium_map(grids, points, show_grid=True, max_pts=2000, center=None, zoom=None):
    all_lat = pd.concat([g["points"]["latitude"] for g in grids.values()])
    all_lon = pd.concat([g["points"]["lon_map"] for g in grids.values()])
    if center is None:
        center = [float(all_lat.mean()), float(all_lon.mean())]
    m = folium.Map(location=center, zoom_start=zoom or 6, tiles=None, control_scale=True)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery", name="Satellite").add_to(m)
    if show_grid:
        style = {"wind": ("#2878B5", "Wind grid"), "wave": ("#14a39a", "Wave grid")}
        for key, g in grids.items():
            pts = g["points"]
            if len(pts) > max_pts:
                pts = pts.sample(max_pts, random_state=42)
            color, label = style[key]
            fg = folium.FeatureGroup(name=f"{label} ({len(g['points']):,} cells)")
            for r in pts.itertuples(index=False):
                folium.CircleMarker(
                    location=(r.latitude, r.lon_map), radius=3 if key == "wind" else 4,
                    color=color, weight=1, fill=True, fill_color=color, fill_opacity=0.5,
                    tooltip=f"{label}: {r.latitude:.4f}, {r.longitude:.4f}",
                ).add_to(fg)
            fg.add_to(m)
    sel = folium.FeatureGroup(name="Selected points")
    for p in points:
        lat, lon = p["lat"], ((p["lon"] + 180) % 360) - 180
        folium.CircleMarker(location=(lat, lon), radius=10, color="#222", weight=2, fill=True,
                            fill_color=p["color"], fill_opacity=0.95,
                            tooltip=fmt_coord(lat, p['lon'])).add_to(sel)
        folium.Marker(location=(lat, lon), icon=folium.DivIcon(
            icon_size=(190, 18), icon_anchor=(-12, 22),
            html=f"<div style='font:600 12px sans-serif;color:#111;white-space:nowrap;text-shadow:0 0 3px #fff,0 0 3px #fff'>{fmt_coord(p['lat'], p['lon'])}</div>"
        )).add_to(sel)
    sel.add_to(m)
    if points:
        m.add_child(legend_control(points))
    folium.LayerControl(collapsed=True).add_to(m)
    return m



# ----------------------------------------------------------------------------------
# Excel export
# ----------------------------------------------------------------------------------
def build_excel(results, meta_rows):
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame(meta_rows).to_excel(xw, sheet_name="Points", index=False)
        for r in results:
            name = r["name"][:20]
            r["timeseries"].to_excel(xw, sheet_name=f"{name}_timeseries", index=True)
            for kind in ("wind", "wave"):
                tab = r.get(f"{kind}_table")
                if tab is None:
                    continue
                sheet = f"{name}_{kind}_rose"
                out = tab.copy()
                rose = r.get(f"{kind}_rose")
                if rose is not None and rose["calm"] is not None:
                    calm_row = pd.Series(np.nan, index=out.columns)
                    calm_row["Total %"] = rose["calm_pct"]
                    out.loc[f"Calm (< {rose['calm']:g})"] = calm_row
                out.loc["Total %"] = out.sum(axis=0)
                out.round(3).to_excel(xw, sheet_name=sheet, startrow=2)
                ws = xw.sheets[sheet]
                ws["A1"] = f"{kind.title()} rose frequency (%) — {r['name']}  |  N = {r[f'{kind}_n']:,} samples  |  direction = coming FROM"
                ws["A1"].font = Font(bold=True, size=12)
                png = r.get(f"{kind}_png")
                if png:
                    img = XLImage(io.BytesIO(png))
                    img.width, img.height = 520, 520
                    ws.add_image(img, f"{get_column_letter(out.shape[1] + 3)}3")
        head_fill = PatternFill("solid", fgColor="DDEBF7")
        for ws in xw.book.worksheets:
            for col in ws.columns:
                letter = get_column_letter(col[0].column)
                width = max((len(str(c.value)) for c in col[:200] if c.value is not None), default=8)
                ws.column_dimensions[letter].width = min(max(width + 2, 10), 45)
            hdr_row = 3 if ws.title.endswith("_rose") else 1
            for c in ws[hdr_row]:
                if c.value is not None:
                    c.font = Font(bold=True)
                    c.fill = head_fill
            ws.freeze_panes = ws.cell(row=hdr_row + 1, column=2)
    return buf.getvalue()



# ----------------------------------------------------------------------------------
# Static (export-quality) mapping: basemap, north arrow, scale bar, legend, rose overlay
# ----------------------------------------------------------------------------------
R_EARTH = 6378137.0
BASEMAPS = {
    # All sources below are free and need NO API key.
    "Esri Light Gray": ("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
                        "Basemap © Esri, HERE, Garmin, OpenStreetMap contributors"),
    "Esri Topographic": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
                         "Basemap © Esri, HERE, Garmin, OpenStreetMap contributors"),
    "OpenStreetMap": ("https://tile.openstreetmap.org/{z}/{x}/{y}.png", "© OpenStreetMap contributors"),
    "Esri Satellite": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                       "Imagery © Esri, Maxar, Earthstar Geographics"),
    "Esri Ocean": ("https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}",
                   "© Esri, GEBCO, NOAA, Garmin"),
    "None (plain)": (None, ""),
}


def merc(lat, lon):
    lat = np.clip(np.asarray(lat, float), -85.05, 85.05)
    return R_EARTH * np.radians(lon), R_EARTH * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def inv_merc(x, y):
    return np.degrees(2 * np.arctan(np.exp(np.asarray(y) / R_EARTH)) - np.pi / 2), np.degrees(np.asarray(x) / R_EARTH)


@st.cache_data(show_spinner=False, ttl=7 * 24 * 3600)
def fetch_tile(url):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "NetCDF-Wind-Wave-Rose-Explorer/1.0 (streamlit)"})
    with urllib.request.urlopen(req, timeout=6) as resp:
        return resp.read()


def basemap_mosaic(style, xmin, xmax, ymin, ymax, target_px=1600):
    """Download and stitch XYZ tiles covering the mercator box. Returns (image, extent, zoom) or None."""
    from PIL import Image
    url_tpl = BASEMAPS[style][0]
    if url_tpl is None:
        return None
    world = 2 * np.pi * R_EARTH
    z = int(np.clip(np.floor(np.log2(world / (xmax - xmin) * target_px / 256)), 1, 17))
    while True:
        n = 2 ** z
        tx0, tx1 = int(np.floor((xmin + world / 2) / world * n)), int(np.floor((xmax + world / 2) / world * n))
        ty0, ty1 = int(np.floor((world / 2 - ymax) / world * n)), int(np.floor((world / 2 - ymin) / world * n))
        if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) <= 64 or z <= 1:
            break
        z -= 1
    ty0, ty1 = max(ty0, 0), min(ty1, n - 1)
    img = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256), (235, 238, 242))
    ok = 0
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            try:
                data = fetch_tile(url_tpl.format(z=z, x=tx % n, y=ty))
                img.paste(Image.open(io.BytesIO(data)).convert("RGB"), ((tx - tx0) * 256, (ty - ty0) * 256))
                ok += 1
            except Exception:
                if ok == 0:  # first tile failed → no internet / server blocked: give up fast
                    return None
    if ok == 0:
        return None
    step = world / n
    extent = (-world / 2 + tx0 * step, -world / 2 + (tx1 + 1) * step,
              world / 2 - (ty1 + 1) * step, world / 2 - ty0 * step)
    return np.asarray(img), extent, z


def nice_length(km):
    if km <= 0:
        return 1
    p = 10 ** np.floor(np.log10(km))
    for m in (5, 2, 1):
        if m * p <= km:
            return m * p
    return p


def fetch_url(url, timeout=30):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "NetCDF-Wind-Wave-Rose-Explorer/1.0 (streamlit)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


# ---- Colours / classes --------------------------------------------------------------
REPORT_COLORS = ["#1565ff", "#00e5ff", "#2ee8a8", "#2fbf2f", "#ffff00", "#ff9900", "#ff1a1a", "#ff0090", "#9900cc"]
COLOR_SCHEMES = ["Report (blue → magenta)", "viridis", "plasma", "Blues", "YlGnBu", "turbo"]


def class_colors(scheme, n):
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    if scheme.startswith("Report"):
        if n <= len(REPORT_COLORS):
            return REPORT_COLORS[:n]
        cmap = LinearSegmentedColormap.from_list("rep", REPORT_COLORS)
        return [to_hex(c) for c in cmap(np.linspace(0, 1, n))]
    return [to_hex(c) for c in plt.get_cmap(scheme)(np.linspace(0.15, 1, n))]


def calm_rose(direction, mag, edges, nsector, use_calm):
    """Rose with an optional 'calm' centre. Percentages are of ALL valid samples (calm + classes = 100%)."""
    df = pd.DataFrame({"d": np.asarray(direction, float), "m": np.asarray(mag, float)}).dropna()
    df = df[df["m"] >= 0]
    N = len(df)
    if N == 0:
        return None
    edges = sorted(set(edges))
    if use_calm:
        calm = edges[0]
        calm_pct = float((df["m"] < calm).mean() * 100)
        d = df[df["m"] >= calm]
        cls_edges = edges
    else:
        calm, calm_pct, d = None, 0.0, df
        cls_edges = [0.0] + [e for e in edges if e > 0]
    labels = [f"{a:g} - {b:g}" for a, b in zip(cls_edges[:-1], cls_edges[1:])] + [f"Above {cls_edges[-1]:g}"]
    width = 360.0 / nsector
    sec = (np.floor(((d["d"].values % 360) + width / 2) % 360 / width).astype(int)) % nsector
    cls = np.clip(np.searchsorted(cls_edges, d["m"].values, side="right") - 1, 0, len(labels) - 1)
    tab = np.zeros((nsector, len(labels)))
    np.add.at(tab, (sec, cls), 1)
    return {"calm": calm, "calm_pct": calm_pct, "table": tab / N * 100, "labels": labels, "n": N}


# ---- Coordinate formatting ------------------------------------------------------------
def fmt_dms(v, pos, neg, seconds=True):
    h = pos if v >= 0 else neg
    a = abs(float(v))
    d = int(a)
    mf = (a - d) * 60
    m = int(mf)
    s = int(round((mf - m) * 60))
    if s == 60:
        s, m = 0, m + 1
    if m == 60:
        m, d = 0, d + 1
    return f"{d}°{m}'{s}\"{h}" if seconds else f"{d}°{m:02d}'{h}"


def fmt_coord(lat, lon, style="Decimal"):
    if style == "DMS":
        return f"{fmt_dms(lat, 'N', 'S')}, {fmt_dms(lon, 'E', 'W')}"
    return f"{abs(lat):.4f}°{'N' if lat >= 0 else 'S'}, {abs(lon):.4f}°{'E' if lon >= 0 else 'W'}"


def fmt_tick(v, pos, neg, style, dec):
    if style == "DMS":
        return fmt_dms(v, pos, neg)
    return f"{abs(v):.{dec}f}°{pos if v >= 0 else neg}"


# ---- Boundary files (GeoJSON / zipped shapefile / geoBoundaries online) ----------------
@st.cache_data(show_spinner="Downloading administrative boundaries…", ttl=7 * 24 * 3600)
def fetch_geoboundaries(iso3, level):
    import json
    meta = json.loads(fetch_url(f"https://www.geoboundaries.org/api/current/gbOpen/{iso3.upper()}/{level}/"))
    if isinstance(meta, list):
        meta = meta[0]
    url = meta.get("simplifiedGeometryGeoJSON") or meta.get("gjDownloadURL")
    return json.loads(fetch_url(url, timeout=60))


@st.cache_data(show_spinner="Reading boundary file…")
def read_boundary_upload(data: bytes, name: str):
    import json
    import zipfile
    if name.lower().endswith(".zip"):
        import shapefile  # pyshp
        z = zipfile.ZipFile(io.BytesIO(data))
        shp = next(n for n in z.namelist() if n.lower().endswith(".shp"))
        base = shp[:-4]
        get = lambda ext: io.BytesIO(z.read(next(n for n in z.namelist() if n.lower() == (base + ext).lower())))
        r = shapefile.Reader(shp=get(".shp"), dbf=get(".dbf"), shx=get(".shx"))
        gj = r.__geo_interface__
        return json.loads(json.dumps(gj))
    return json.loads(data.decode("utf-8"))


def boundary_features(gj):
    """→ list of (properties, list_of_rings[(lon, lat) arrays], label ring)."""
    feats = gj.get("features", [gj]) if isinstance(gj, dict) else []
    out = []
    for f in feats:
        g = f.get("geometry") or {}
        t, c = g.get("type"), g.get("coordinates")
        rings, polys = [], []
        if t == "Polygon":
            polys = [c]
        elif t == "MultiPolygon":
            polys = c
        elif t == "LineString":
            rings = [np.asarray(c, float)[:, :2]]
        elif t == "MultiLineString":
            rings = [np.asarray(x, float)[:, :2] for x in c]
        for poly in polys:
            for ring in poly:
                rings.append(np.asarray(ring, float)[:, :2])
        if not rings:
            continue
        ext = [np.asarray(p[0], float)[:, :2] for p in polys] or rings
        label_ring = max(ext, key=lambda r: abs(ring_area(r)))
        out.append((f.get("properties") or {}, rings, label_ring))
    return out


NE_COUNTRIES = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
                "ne_50m_admin_0_countries.geojson")


@st.cache_data(show_spinner="Loading world country outlines…", ttl=30 * 24 * 3600)
def country_index():
    """[(ISO3, lon_min, lon_max, lat_min, lat_max, rings)] from Natural Earth 1:50m countries."""
    import json
    gj = json.loads(fetch_url(NE_COUNTRIES, timeout=60))
    out = []
    for props, rings, _ in boundary_features(gj):
        iso = props.get("ISO_A3")
        if not iso or iso == "-99":
            iso = props.get("ADM0_A3") or props.get("SOV_A3")
        allp = np.vstack(rings)
        out.append((iso, allp[:, 0].min(), allp[:, 0].max(), allp[:, 1].min(), allp[:, 1].max(), rings))
    return out


def countries_in_extent(extent):
    lat0, lat1, lon0, lon1 = extent
    found = []
    for iso, x0, x1, y0, y1, rings in country_index():
        if x1 < lon0 or x0 > lon1 or y1 < lat0 or y0 > lat1:
            continue
        hit = any(((r[:, 0] >= lon0) & (r[:, 0] <= lon1) & (r[:, 1] >= lat0) & (r[:, 1] <= lat1)).any() for r in rings)
        if not hit:  # map area may lie completely inside a big country
            from matplotlib.path import Path as MplPath
            c = ((lon0 + lon1) / 2, (lat0 + lat1) / 2)
            hit = any(MplPath(r).contains_point(c) for r in rings if len(r) > 2)
        if hit and iso not in found:
            found.append(iso)
    return found


def _name_of(props):
    for k in ("name", "Name", "NAME", "title", "label", "Label", "shapeName", "NAMA", "nama"):
        if props.get(k) not in (None, ""):
            return str(props[k])
    return next((str(v) for v in props.values() if isinstance(v, str) and v), "")


@st.cache_data(show_spinner="Reading points…")
def read_poi_upload(data: bytes, name: str) -> pd.DataFrame:
    """Points from KML / KMZ / zipped shapefile / GeoJSON / CSV → DataFrame(Name, Lat, Lon)."""
    import json
    import xml.etree.ElementTree as ET
    import zipfile
    low = name.lower()
    rows = []
    if low.endswith((".kml", ".kmz")):
        if low.endswith(".kmz"):
            z = zipfile.ZipFile(io.BytesIO(data))
            data = z.read(next(n for n in z.namelist() if n.lower().endswith(".kml")))
        root = ET.fromstring(data)
        for pm in root.iter():
            if not pm.tag.endswith("Placemark"):
                continue
            nm = next((e.text for e in pm if e.tag.endswith("name")), "") or ""
            for pt in pm.iter():
                if pt.tag.endswith("Point"):
                    coords = next((e.text for e in pt.iter() if e.tag.endswith("coordinates")), None)
                    if coords:
                        lon, lat = [float(c) for c in coords.strip().split(",")[:2]]
                        rows.append({"Name": nm.strip(), "Lat": lat, "Lon": lon})
    elif low.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(data))
        cols = {c.lower().strip(): c for c in df.columns}
        la = next(cols[c] for c in ("lat", "latitude", "y") if c in cols)
        lo = next(cols[c] for c in ("lon", "lng", "long", "longitude", "x") if c in cols)
        nm = next((cols[c] for c in ("name", "label", "title", "id", "station") if c in cols), None)
        for _, r in df.iterrows():
            rows.append({"Name": str(r[nm]) if nm else "", "Lat": float(r[la]), "Lon": float(r[lo])})
    else:
        gj = read_boundary_upload(data, name)
        for f in gj.get("features", []):
            g = f.get("geometry") or {}
            pts = [g["coordinates"]] if g.get("type") == "Point" else (
                g["coordinates"] if g.get("type") == "MultiPoint" else [])
            for c in pts:
                rows.append({"Name": _name_of(f.get("properties") or {}), "Lat": float(c[1]), "Lon": float(c[0])})
    return pd.DataFrame(rows, columns=["Name", "Lat", "Lon"])


def ring_area(r):
    x, y = r[:, 0], r[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def ring_centroid(r):
    x, y = r[:, 0], r[:, 1]
    a = ring_area(r)
    if abs(a) < 1e-12:
        return float(y.mean()), float(x.mean())
    cr = x * np.roll(y, -1) - np.roll(x, -1) * y
    return float(np.sum((y + np.roll(y, -1)) * cr) / (6 * a)), float(np.sum((x + np.roll(x, -1)) * cr) / (6 * a))


# ---- Map extent --------------------------------------------------------------------
def auto_extent(points, pad_km):
    lats = np.array([p["lat"] for p in points])
    lons = np.array([((p["lon"] + 180) % 360) - 180 for p in points])
    dlat = pad_km / 111.0
    dlon = pad_km / (111.0 * max(np.cos(np.radians(lats.mean())), 0.05))
    return float(lats.min() - dlat), float(lats.max() + dlat), float(lons.min() - dlon), float(lons.max() + dlon)


# ---- Map furniture -----------------------------------------------------------------
def draw_north_arrow(ax, fig, corner, size=0.085):
    pos = {"upper left": (0.05, 0.86), "upper right": (0.95, 0.86),
           "lower left": (0.05, 0.10), "lower right": (0.95, 0.10)}[corner]
    bb = ax.get_position()
    ratio = (bb.height * fig.get_figheight()) / (bb.width * fig.get_figwidth())
    x, y = pos
    h = size
    w = h * 0.5 * ratio
    from matplotlib.patches import FancyBboxPatch, Polygon
    ax.add_patch(FancyBboxPatch((x - w * 0.95, y - h * 0.62), w * 1.9, h * 1.55, boxstyle="round,pad=0.004",
                                transform=ax.transAxes, facecolor="white", edgecolor="#666", lw=0.6, alpha=0.9, zorder=45))
    ax.add_patch(Polygon([(x, y + h / 2), (x - w / 2, y - h / 2), (x, y - h * 0.22)], closed=True,
                         transform=ax.transAxes, facecolor="black", edgecolor="black", lw=0.8, zorder=46))
    ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y - h / 2), (x, y - h * 0.22)], closed=True,
                         transform=ax.transAxes, facecolor="white", edgecolor="black", lw=0.8, zorder=46))
    ax.text(x, y + h / 2 + 0.006, "N", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=12, fontweight="bold", zorder=47)


def draw_scale_bar(ax, lat_c, xmin, xmax, y_frac=0.55, right=True, inside_box=False, ymin=None, ymax=None):
    """Alternating-block scale bar. Works in the axes whose x-axis is in mercator metres."""
    from matplotlib.patches import Rectangle
    width_km = (xmax - xmin) / 1000 * np.cos(np.radians(lat_c))
    L = nice_length(width_km * 0.2)
    L_m = L * 1000 / np.cos(np.radians(lat_c))
    x1 = xmax - 0.05 * (xmax - xmin) if right else xmin + 0.04 * (xmax - xmin) + L_m
    x0 = x1 - L_m
    y_lo, y_hi = (0, 1) if ymin is None else (ymin, ymax)
    span = y_hi - y_lo
    y = y_lo + y_frac * span
    h = 0.07 * span if ymin is None else 0.012 * span
    if inside_box:
        ax.add_patch(Rectangle((x0 - 0.02 * (xmax - xmin), y - 3.6 * h), L_m + 0.04 * (xmax - xmin), 6.4 * h,
                               facecolor="white", edgecolor="none", alpha=0.85, zorder=40))
    for k in range(4):
        for row in range(2):
            black = (k + row) % 2 == 0
            ax.add_patch(Rectangle((x0 + k * L_m / 4, y + (row - 1) * h), L_m / 4, h,
                                   facecolor="black" if black else "white", edgecolor="black", lw=0.6, zorder=41))
    for frac in (0, 0.5, 1):
        ax.text(x0 + frac * L_m, y + 1.3 * h, f"{L * frac:g}", ha="center", va="bottom", fontsize=9, zorder=42)
    ax.text(x1, y - 1.5 * h, "KM", ha="right", va="top", fontsize=8.5, zorder=42)


def halo(color="white", w=3):
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=w, foreground=color)]


def make_report_map(rose_items, opts, layers, boundary):
    """
    rose_items: list of dicts {lat, lon, color, label, label_pos, rose (calm_rose dict)}
    opts:       dict of layout / style options
    layers:     dict of DataFrames: poi, text, lines
    boundary:   None or dict {features, color, width, legend, labels(DataFrame), label_color, label_size, halo}
    """
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    lat0, lat1, lon0, lon1 = opts["extent"]
    xmin, ymin = merc(lat0, lon0)
    xmax, ymax = merc(lat1, lon1)
    xmin, xmax, ymin, ymax = float(xmin), float(xmax), float(ymin), float(ymax)
    lat_c = (lat0 + lat1) / 2
    ar = (ymax - ymin) / (xmax - xmin)

    fig_w = opts.get("fig_width", 12.0)
    map_w = fig_w - 1.6
    map_h = map_w * ar
    top_h = 0.75 + (0.45 if opts["title"] else 0)
    strip_h = 0.75 if opts["bottom_legend"] else 0
    bot_h = 0.45 + strip_h + (0.25 if strip_h else 0.3)
    fig_h = top_h + map_h + bot_h
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([0.8 / fig_w, bot_h / fig_h, map_w / fig_w, map_h / fig_h])

    # Basemap
    attribution = BASEMAPS[opts["basemap"]][1]
    bm = basemap_mosaic(opts["basemap"], xmin, xmax, ymin, ymax)
    if bm is not None:
        ax.imshow(bm[0], extent=bm[1], origin="upper", interpolation="bilinear", zorder=0)
    else:
        ax.set_facecolor("#dfe9f3")
        attribution = "" if BASEMAPS[opts["basemap"]][0] is None else "Basemap unavailable (no internet access)"
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    # Graticule labels on all four sides
    loc = matplotlib.ticker.MaxNLocator(opts.get("n_ticks", 4), steps=[1, 2, 2.5, 5, 10])
    if opts.get("tick_interval"):
        iv = opts["tick_interval"]
        lon_t = np.arange(np.ceil(lon0 / iv) * iv, lon1 + 1e-9, iv)
        lat_t = np.arange(np.ceil(lat0 / iv) * iv, lat1 + 1e-9, iv)
    else:
        lon_t = [v for v in loc.tick_values(lon0, lon1) if lon0 <= v <= lon1]
        lat_t = [v for v in loc.tick_values(lat0, lat1) if lat0 <= v <= lat1]
    step = np.diff(lon_t).min() if len(lon_t) > 1 else 1
    dec = max(0, int(-np.floor(np.log10(max(step, 1e-3)))))
    ax.set_xticks(merc(0, np.array(lon_t))[0])
    ax.set_xticklabels([fmt_tick(v, "E", "W", opts["tick_style"], dec) for v in lon_t])
    ax.set_yticks(merc(np.array(lat_t), 0)[1])
    ax.set_yticklabels([fmt_tick(v, "N", "S", opts["tick_style"], dec) for v in lat_t])
    ax.tick_params(top=True, right=True, labeltop=True, labelright=True, labelsize=8.5, length=4)
    for lab in ax.get_yticklabels():
        lab.set_rotation(90)
        lab.set_va("center")
    if opts["grid"]:
        ax.grid(color="#6d7b88", alpha=0.35, linewidth=0.6, linestyle="--")
    for s in ax.spines.values():
        s.set_linewidth(1.2)

    legend_handles = []

    # Administrative boundaries
    if boundary and boundary.get("features"):
        segs = []
        pad = 0.2 * max(lat1 - lat0, lon1 - lon0)
        for _, rings, _ in boundary["features"]:
            for r in rings:
                if (r[:, 0].max() < lon0 - pad or r[:, 0].min() > lon1 + pad or
                        r[:, 1].max() < lat0 - pad or r[:, 1].min() > lat1 + pad):
                    continue
                x, y = merc(r[:, 1], r[:, 0])
                segs.append(np.column_stack([x, y]))
        if segs:
            ax.add_collection(LineCollection(segs, colors=boundary["color"], linewidths=boundary["width"],
                                             zorder=5, capstyle="round", joinstyle="round"))
            if boundary.get("legend"):
                legend_handles.append(Line2D([0], [0], color=boundary["color"], lw=max(boundary["width"], 2),
                                             label=boundary["legend"]))
        lab_df = boundary.get("labels")
        if lab_df is not None and len(lab_df):
            for row in lab_df.itertuples(index=False):
                if not row.Show or pd.isna(row.Lat) or pd.isna(row.Lon):
                    continue
                x, y = merc(row.Lat, row.Lon)
                if xmin <= x <= xmax and ymin <= y <= ymax:
                    ax.text(float(x), float(y), str(row.Label), ha="center", va="center", zorder=18,
                            color=boundary["label_color"], fontsize=boundary["label_size"], fontweight="bold",
                            path_effects=halo(boundary["label_halo"], 3))

    # Lines (e.g. reach boundaries)
    lines = layers.get("lines")
    if lines is not None and len(lines):
        seen = set()
        for row in lines.dropna(subset=["Lat1", "Lon1", "Lat2", "Lon2"]).itertuples(index=False):
            x, y = merc(np.array([row.Lat1, row.Lat2]), np.array([row.Lon1, row.Lon2]))
            color = row.Color if isinstance(row.Color, str) and row.Color else "#33e6c8"
            width = float(row.Width) if pd.notna(row.Width) else 3
            ax.plot(x, y, color=color, lw=width, solid_capstyle="round", zorder=12)
            name = row.Legend if isinstance(row.Legend, str) else ""
            if name and (name, color) not in seen:
                seen.add((name, color))
                legend_handles.append(Line2D([0], [0], color=color, lw=width, label=name))

    # Points of interest
    markers = {"● circle": "o", "▲ triangle": "^", "■ square": "s", "★ star": "*", "◆ diamond": "D", "✚ plus": "P"}
    poi = layers.get("poi")
    if poi is not None and len(poi):
        seen = set()
        for row in poi.dropna(subset=["Lat", "Lon"]).itertuples(index=False):
            x, y = merc(row.Lat, row.Lon)
            mk = markers.get(row.Marker, "o")
            color = row.Color if isinstance(row.Color, str) and row.Color else "#d62728"
            size = float(row.Size) if pd.notna(row.Size) else 9
            ax.plot([x], [y], marker=mk, markersize=size, color=color, markeredgecolor="black",
                    markeredgewidth=0.8, linestyle="", zorder=15)
            if row.ShowLabel and isinstance(row.Name, str):
                ax.annotate(row.Name, (float(x), float(y)), xytext=(size * 0.6 + 2, size * 0.3), textcoords="offset points",
                            fontsize=opts["poi_font"], zorder=16, path_effects=halo())
            if row.InLegend and isinstance(row.Name, str) and row.Name not in seen:
                seen.add(row.Name)
                legend_handles.append(Line2D([0], [0], marker=mk, linestyle="", markersize=min(size, 11),
                                             color=color, markeredgecolor="black", label=row.Name))

    # Free text labels
    texts = layers.get("text")
    if texts is not None and len(texts):
        for row in texts.dropna(subset=["Lat", "Lon", "Text"]).itertuples(index=False):
            x, y = merc(row.Lat, row.Lon)
            ax.text(float(x), float(y), str(row.Text), ha="center", va="center", zorder=19,
                    color=row.Color if isinstance(row.Color, str) and row.Color else "black",
                    fontsize=float(row.Size) if pd.notna(row.Size) else 11,
                    fontweight="bold" if row.Bold else "normal",
                    fontstyle="italic" if row.Italic else "normal",
                    rotation=float(row.Rotation) if pd.notna(row.Rotation) else 0,
                    path_effects=halo() if row.Halo else None)

    # Roses
    fig.canvas.draw()
    to_fig = ax.transData + fig.transFigure.inverted()
    tabs = [it["rose"] for it in rose_items if it["rose"] is not None]
    rmax_common = max([t["table"].sum(axis=1).max() for t in tabs] or [1])
    labels_cls = tabs[0]["labels"] if tabs else []
    colors = class_colors(opts["scheme"], len(labels_cls)) if tabs else []
    s = opts["rose_size"]
    s_h = s * fig_w / fig_h
    hole = opts["calm_hole"]
    for it in rose_items:
        x, y = merc(it["lat"], ((it["lon"] + 180) % 360) - 180)
        fx, fy = to_fig.transform((float(x), float(y)))
        rose = it["rose"]
        if rose is not None:
            tab = rose["table"]
            rmax = rmax_common if opts["common_scale"] else tab.sum(axis=1).max()
            r0 = rmax * hole / (1 - hole) if rose["calm"] is not None or hole > 0 else 0
            n = tab.shape[0]
            theta = np.radians(np.arange(n) * 360.0 / n)
            rax = fig.add_axes([fx - s / 2, fy - s_h / 2, s, s_h], projection="polar")
            rax.set_theta_zero_location("N")
            rax.set_theta_direction(-1)
            bottom = np.full(n, r0)
            for k, col in enumerate(colors):
                rax.bar(theta, tab[:, k], width=2 * np.pi / n * opts["bar_width"], bottom=bottom, color=col,
                        edgecolor=opts["bar_edge"], linewidth=0.45, alpha=opts["opacity"], zorder=3)
                bottom = bottom + tab[:, k]
            rax.set_ylim(0, r0 + rmax)
            rax.set_axis_off()
            if r0 > 0:
                tt = np.linspace(0, 2 * np.pi, 120)
                rax.fill(tt, np.full_like(tt, r0), color="white", zorder=4)
                rax.plot(tt, np.full_like(tt, r0), color="#333", lw=0.8, zorder=5)
                if rose["calm"] is not None and opts["show_calm_text"]:
                    rax.text(0, 0, f"Calm\n{rose['calm_pct']:.2f}%", ha="center", va="center", zorder=6,
                             fontsize=opts["calm_font"], fontweight="bold", linespacing=1.1)
            if opts["rose_outline"]:
                tt = np.linspace(0, 2 * np.pi, 180)
                rax.plot(tt, np.full_like(tt, r0 + rmax), color=it["color"], lw=1.6, zorder=2)
        else:
            ax.plot([x], [y], "o", color=it["color"], markeredgecolor="black", markersize=9, zorder=20)
        # Point label (coordinates by default)
        pos = it.get("label_pos", "Right")
        if it.get("label") and pos != "Hidden":
            dx, dy = s / 2 * 0.82, s_h / 2 * 0.9
            spec = {"Right": (fx + dx, fy, "left", "center"), "Left": (fx - dx, fy, "right", "center"),
                    "Above": (fx, fy + dy, "center", "bottom"), "Below": (fx, fy - dy, "center", "top"),
                    "Upper right": (fx + dx * 0.75, fy + dy * 0.75, "left", "bottom"),
                    "Lower right": (fx + dx * 0.75, fy - dy * 0.75, "left", "top")}[pos]
            fig.text(spec[0], spec[1], it["label"], ha=spec[2], va=spec[3], zorder=50,
                     fontsize=opts["label_font"], fontweight="bold", color=opts["label_color"],
                     path_effects=halo() if opts["label_halo"] else None,
                     bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=it["color"], alpha=0.9)
                     if opts["label_box"] else None)

    # Class legend inside the map (e.g. "Wind speed (m/s)")
    if tabs and opts["class_legend"] != "Hidden":
        h = [Patch(facecolor=c, edgecolor="#333", lw=0.5, label=l) for c, l in zip(colors, labels_cls)][::-1]
        if tabs[0]["calm"] is not None:
            h.append(Patch(facecolor="white", edgecolor="#333", lw=0.5, label=f"Below {tabs[0]['calm']:g}"))
        leg = ax.legend(handles=h, title=opts["class_title"], loc=opts["class_legend"], fontsize=8.5,
                        title_fontsize=9, framealpha=0.92, edgecolor="#777", handlelength=1.6, borderpad=0.6)
        leg.set_zorder(60)
        ax.add_artist(leg)

    if opts["north"] != "Hidden":
        draw_north_arrow(ax, fig, opts["north"])
    if opts.get("scale_pos", "lower right") != "Hidden":
        sp = opts.get("scale_pos", "lower right")
        draw_scale_bar(ax, lat_c, xmin, xmax, y_frac=0.93 if sp.startswith("upper") else 0.075,
                       right=sp.endswith("right"), inside_box=True, ymin=ymin, ymax=ymax)

    # Bottom legend bar (map key + scale bar + credits), like a report layout
    if opts["bottom_legend"]:
        if opts["points_in_legend"]:
            for it in rose_items:
                legend_handles.append(Line2D([0], [0], marker="o", linestyle="", markersize=8, color=it["color"],
                                             markeredgecolor="black", label=it.get("label") or ""))
        strip = fig.add_axes([0.8 / fig_w, 0.25 / fig_h, map_w / fig_w, strip_h / fig_h])
        strip.set_xlim(xmin, xmax)
        strip.set_ylim(0, 1)
        strip.set_xticks([])
        strip.set_yticks([])
        for sp in strip.spines.values():
            sp.set_linewidth(1.2)
        strip.text(0.012, 0.5, "Legend", transform=strip.transAxes, fontsize=12, fontweight="bold", va="center")
        if legend_handles:
            strip.legend(handles=legend_handles, loc="center left", bbox_to_anchor=(0.085, 0.5),
                         ncol=min(len(legend_handles), opts.get("legend_cols", 4)), frameon=False, fontsize=10,
                         handlelength=2.2, columnspacing=1.6)
        if attribution:
            strip.text(0.995, 0.04, attribution, transform=strip.transAxes, ha="right", va="bottom",
                       fontsize=6.5, color="#444")
    else:
        if attribution:
            fig.text(0.8 / fig_w + map_w / fig_w, 0.1 / fig_h, attribution, ha="right", va="bottom", fontsize=7, color="#444")

    if opts["title"]:
        fig.text(0.5, 1 - 0.3 / fig_h, opts["title"], ha="center", va="top", fontsize=15, fontweight="bold")
    return fig


UNIT_TITLES = {"wind": "Wind speed (m/s)", "wave": "Significant wave height (m)"}


def rose_frame(rose, nsector):
    df = pd.DataFrame(rose["table"], index=sector_labels(nsector), columns=rose["labels"])
    df.index.name = "Direction (from)"
    df["Total %"] = df.sum(axis=1)
    return df


def legend_entries(rose, scheme):
    colors = class_colors(scheme, len(rose["labels"]))
    items = list(zip(rose["labels"], colors))[::-1]  # "Above …" at the top
    if rose["calm"] is not None:
        items.append((f"Below {rose['calm']:g} (calm)", "#ffffff"))
    return items, colors


def plotly_calm_rose(rose, title, scheme, unit_title, height=470):
    tab, labels = rose["table"], rose["labels"]
    _, colors = legend_entries(rose, scheme)
    n = tab.shape[0]
    theta = np.arange(n) * 360.0 / n
    names = sector_labels(n)
    fig = go.Figure()
    if rose["calm"] is not None:  # legend-only entry for calm (drawn first → listed last)
        fig.add_trace(go.Barpolar(r=[0], theta=[0], name=f"Below {rose['calm']:g} (calm)", marker_color="white",
                                  marker_line_color="#333", marker_line_width=1, hoverinfo="skip"))
    for k, (lab, col) in enumerate(zip(labels, colors)):
        fig.add_trace(go.Barpolar(
            r=tab[:, k], theta=theta, name=lab, marker_color=col, marker_line_color="#1f3b73", marker_line_width=0.6,
            customdata=np.stack([names, np.round(tab.sum(axis=1), 2)], axis=1),
            hovertemplate="<b>%{customdata[0]}</b><br>" + lab + ": %{r:.2f}%<br>Sector total: %{customdata[1]}%<extra></extra>"))
    hole = 0.3 if rose["calm"] is not None else 0.04
    fig.update_layout(
        title=dict(text=title, x=0.4, xanchor="center", font=dict(size=14)),
        barmode="stack", bargap=0.04, height=height, paper_bgcolor="white",
        legend=dict(title=dict(text=unit_title), x=0.83, y=0.5, yanchor="middle", traceorder="reversed",
                    font=dict(size=10)),
        polar=dict(hole=hole, domain=dict(x=[0, 0.8], y=[0, 1]), bgcolor="white",
                   angularaxis=dict(rotation=90, direction="clockwise", tickmode="array",
                                    tickvals=[0, 45, 90, 135, 180, 225, 270, 315],
                                    ticktext=["N", "NE", "E", "SE", "S", "SW", "W", "NW"], gridcolor="#ddd"),
                   radialaxis=dict(ticksuffix="%", angle=90, tickangle=90, gridcolor="#ddd", tickfont=dict(size=9))),
        margin=dict(l=30, r=20, t=60, b=40))
    if rose["calm"] is not None:
        fig.add_annotation(x=0.4, y=0.5, xref="paper", yref="paper", showarrow=False,
                           text=f"<b>Calm<br>{rose['calm_pct']:.2f}%</b>", font=dict(size=14, color="#111"))
    fig.add_annotation(x=0.4, y=-0.08, xref="paper", yref="paper", showarrow=False, font=dict(size=10, color="#555"),
                       text=f"N = {rose['n']:,} · direction coming FROM · {n} sectors")
    return fig


def mpl_calm_rose_png(rose, title, scheme, unit_title, nsector=16):
    from matplotlib.patches import Patch
    tab = rose["table"]
    items, colors = legend_entries(rose, scheme)
    n = tab.shape[0]
    theta = np.radians(np.arange(n) * 360.0 / n)
    rmax = max(tab.sum(axis=1).max(), 1e-6)
    hole = 0.3 if rose["calm"] is not None else 0.0
    r0 = rmax * hole / (1 - hole)
    fig = plt.figure(figsize=(9, 7.6))
    ax = fig.add_axes([0.04, 0.06, 0.66, 0.8], projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    bottom = np.full(n, r0)
    for k, col in enumerate(colors):
        ax.bar(theta, tab[:, k], width=2 * np.pi / n * 0.95, bottom=bottom, color=col, edgecolor="#1f3b73",
               linewidth=0.5, zorder=3)
        bottom = bottom + tab[:, k]
    ax.set_ylim(0, r0 + rmax * 1.05)
    step = nice_length(rmax / 4)
    ticks = np.arange(step, rmax * 1.05, step)
    ax.set_yticks(r0 + ticks)
    ax.set_yticklabels([f"{t:g}%" for t in ticks], fontsize=8, color="#444")
    ax.set_rlabel_position(22.5)
    ax.set_xticks(np.radians(np.arange(0, 360, 45)))
    ax.set_xticklabels(["N", "NE", "E", "SE", "S", "SW", "W", "NW"], fontsize=11)
    ax.grid(color="#ccc", linewidth=0.6)
    if r0 > 0:
        tt = np.linspace(0, 2 * np.pi, 200)
        ax.fill(tt, np.full_like(tt, r0), color="white", zorder=4)
        ax.plot(tt, np.full_like(tt, r0), color="#333", lw=1, zorder=5)
        ax.text(0, 0, f"Calm\n{rose['calm_pct']:.2f}%", ha="center", va="center", fontsize=13, fontweight="bold",
                zorder=6)
    handles = [Patch(facecolor=c, edgecolor="#333", lw=0.6, label=l) for l, c in items]
    fig.legend(handles=handles, title=unit_title, loc="center left", bbox_to_anchor=(0.73, 0.47), fontsize=10,
               title_fontsize=10.5, frameon=True, edgecolor="#888")
    fig.text(0.37, 0.95, title, ha="center", va="top", fontsize=13, fontweight="bold")
    fig.text(0.37, 0.015, f"N = {rose['n']:,} samples · direction coming FROM · {n} sectors", ha="center",
             fontsize=9, color="#555")
    return fig_to_png(fig, dpi=200)


def fig_to_png(fig, dpi=200):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def timeseries_png(ts, title, color):
    panels = [(c, lab, kind) for c, lab, kind in (
        ("wind_speed (m/s)", "Wind speed (m/s)", "line"),
        ("wind_dir_from (deg)", "Wind dir. from (°)", "dot"),
        ("wave_Hs (m)", "Hs (m)", "line"),
        ("wave_dir_from (deg)", "Wave dir. from (°)", "dot"),
        ("wave_Tm (s)", "Mean period Tm (s)", "line")) if c in ts]
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 2.3 * len(panels) + 0.6), sharex=True, squeeze=False)
    for ax, (c, lab, kind) in zip(axes[:, 0], panels):
        if kind == "line":
            ax.plot(ts.index, ts[c], color=color, linewidth=0.9)
        else:
            ax.scatter(ts.index, ts[c], s=2, color="#555")
            ax.set_ylim(0, 360)
            ax.set_yticks([0, 90, 180, 270, 360])
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axes[0, 0].set_title(title, fontsize=13, fontweight="bold")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig_to_png(fig, dpi=200)



# ----------------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("points", [])
ss.setdefault("last_click", None)


def add_point(lat, lon, grids, mode, target="Wind + wave"):
    if mode == "Single":
        ss.points = []
    if len(ss.points) >= len(POINT_COLORS):
        st.warning("Maximum of 10 points reached.")
        return
    used_names = {p["name"] for p in ss.points}
    used_colors = {p["color"] for p in ss.points}
    n = 1
    while f"P{n}" in used_names:
        n += 1
    color = next(c for c in POINT_COLORS if c not in used_colors)
    use = {"wind": target in ("Wind + wave", "Wind only"), "wave": target in ("Wind + wave", "Wave only")}
    p = {"name": f"P{n}", "click_lat": lat, "click_lon": lon, "color": color, "use": use}
    for key, g in grids.items():
        p[key] = nearest(g["points"], lat, lon)
    if not use["wind"] and "wave" in grids:
        p.pop("wind", None)
    if not use["wave"] and "wind" in grids and "wave" in grids:
        p.pop("wave", None)
    ref = p.get("wind") if use["wind"] else (p.get("wave") or p.get("wind"))
    p["lat"], p["lon"] = ref["lat"], ref["lon"]
    ss.points.append(p)


def uses(p, kind):
    return p.get("use", {"wind": True, "wave": True}).get(kind, True)


def set_point_use(p, use, grids):
    """Change which datasets (maps) a point belongs to, re-finding grid cells if needed."""
    p["use"] = dict(use)
    for key, g in grids.items():
        if key not in p:
            p[key] = nearest(g["points"], p["click_lat"], p["click_lon"])
    ref = cell_of(p, "wind") or cell_of(p, "wave")
    p["lat"], p["lon"] = ref["lat"], ref["lon"]
    for k in ("wind", "wave"):  # forget stale widget state so checkboxes show the new value
        ss.pop(f"use{'w' if k == 'wind' else 'v'}_{p['name']}", None)


def cell_of(p, kind):
    """Grid cell used for this point in the wind or wave dataset (None if not used)."""
    if not uses(p, kind):
        return None
    if kind == "wind":
        return p.get("wind")
    return p.get("wave") or p.get("wind")  # same-file case: one grid


# ----------------------------------------------------------------------------------
# UI — sidebar: data input
# ----------------------------------------------------------------------------------
st.title("🌊 NetCDF Wind & Wave Rose Explorer")
st.caption("Load NetCDF → pick point(s) on the map → U/V to speed & direction → time series & roses → map with rose overlay.")

with st.sidebar:
    st.header("1 · Insert NetCDF data")
    source = st.radio("Data source", ["Upload file(s)", "Local file path"], horizontal=True,
                      help="For files larger than the upload limit, use a local path (when running on your own PC).")
    same_file = st.checkbox("Wind and wave are in the same file", value=False)

    paths = {}
    if source == "Upload file(s)":
        if same_file:
            f = st.file_uploader("NetCDF file (wind + wave)", type=["nc", "nc4", "netcdf"])
            if f:
                paths["wind"] = paths["wave"] = save_upload(f)
        else:
            fw = st.file_uploader("Wind NetCDF (u10 / v10)", type=["nc", "nc4", "netcdf"])
            fv = st.file_uploader("Wave NetCDF (swh / mwd)", type=["nc", "nc4", "netcdf"])
            if fw:
                paths["wind"] = save_upload(fw)
            if fv:
                paths["wave"] = save_upload(fv)
    else:
        if same_file:
            p = st.text_input("Path to NetCDF file", placeholder=r"C:\data\era5_wind_wave.nc")
            if p:
                paths["wind"] = paths["wave"] = p.strip().strip('"')
        else:
            pw = st.text_input("Path to wind NetCDF", placeholder=r"C:\data\era5_wind.nc")
            pv = st.text_input("Path to wave NetCDF", placeholder=r"C:\data\era5_wave.nc")
            if pw:
                paths["wind"] = pw.strip().strip('"')
            if pv:
                paths["wave"] = pv.strip().strip('"')
        for k, v in list(paths.items()):
            if not Path(v).exists():
                st.error(f"{k.title()} file not found: {v}")
                paths.pop(k)

if not paths:
    st.info("👈 Start by inserting a wind and/or wave NetCDF file in the sidebar.")
    st.markdown(
        "**Typical variables**  \n"
        "- Wind: `u10`, `v10` (m/s) — converted to speed and direction  \n"
        "- Wave: `swh` (significant wave height, m) and `mwd` (mean wave direction, °)  \n"
        "ERA5, CMEMS (`VHM0`, `VMDR`) and most CF-compliant files are detected automatically."
    )
    st.stop()

datasets = {}
for key, path in paths.items():
    try:
        datasets[key] = open_nc(path)
    except Exception as e:
        st.error(f"Could not open {key} file: {e}")
        st.stop()

# ----------------------------------------------------------------------------------
# Sidebar: variable configuration
# ----------------------------------------------------------------------------------
NONE = "— none —"
cfg = {}
with st.sidebar:
    st.header("2 · Variables")
    if "wind" in datasets:
        ds = datasets["wind"]
        vars_ = [NONE] + list(ds.data_vars)
        st.subheader("💨 Wind")
        wind_mode = st.radio("Wind input", ["U / V components", "Speed + direction"], horizontal=True)
        if wind_mode == "U / V components":
            gu, gv = guess_var(ds, WIND_U_CANDIDATES), guess_var(ds, WIND_V_CANDIDATES)
            cfg["wind_u"] = st.selectbox("U (eastward)", vars_, index=vars_.index(gu) if gu else 0)
            cfg["wind_v"] = st.selectbox("V (northward)", vars_, index=vars_.index(gv) if gv else 0)
        else:
            gs, gd = guess_var(ds, WIND_SPD_CANDIDATES), guess_var(ds, WIND_DIR_CANDIDATES)
            cfg["wind_spd"] = st.selectbox("Wind speed", vars_, index=vars_.index(gs) if gs else 0)
            cfg["wind_dir"] = st.selectbox("Wind direction", vars_, index=vars_.index(gd) if gd else 0)
            cfg["wind_dir_conv"] = st.radio("Source direction convention", ["from", "to"], horizontal=True, key="wdc")
        cfg["wind_mode"] = wind_mode
    if "wave" in datasets:
        ds = datasets["wave"]
        vars_ = [NONE] + list(ds.data_vars)
        st.subheader("🌊 Wave")
        gh, gd = guess_var(ds, WAVE_HS_CANDIDATES), guess_var(ds, WAVE_DIR_CANDIDATES)
        cfg["wave_hs"] = st.selectbox("Significant wave height", vars_, index=vars_.index(gh) if gh else 0)
        cfg["wave_dir"] = st.selectbox("Wave direction", vars_, index=vars_.index(gd) if gd else 0)
        cfg["wave_dir_conv"] = st.radio("Source wave direction convention", ["from", "to"], horizontal=True,
                                        help="ERA5 'mwd' and CMEMS 'VMDR' are 'coming from'.")
        gt = guess_var(ds, WAVE_TM_CANDIDATES)
        cfg["wave_tm"] = st.selectbox("Mean wave period", vars_, index=vars_.index(gt) if gt else 0,
                                      help="ERA5: mwp (mean wave period). CMEMS: VTM02 / VTM10. "
                                           "Peak period (ERA5 pp1d, CMEMS VTPK) can also be chosen.")

    st.header("3 · Rose settings")
    nsector = st.select_slider("Direction sectors", options=[8, 12, 16, 24, 36], value=16)
    use_calm = st.checkbox("Calm centre (values below the first class)", True,
                           help="Shows 'Calm xx%' in a white circle in the middle of the rose.")
    wind_bins_txt = st.text_input("Wind speed classes (m/s) — first = calm limit", "2, 4, 6, 8, 10, 12, 14, 16")
    wave_bins_txt = st.text_input("Wave height classes (m) — first = calm limit", "0.25, 0.5, 1, 1.5, 2, 2.5, 3")
    wind_scale = st.selectbox("Wind colours", COLOR_SCHEMES, index=0)
    wave_scale = st.selectbox("Wave colours", COLOR_SCHEMES, index=0)


def parse_bins(txt):
    try:
        b = sorted({float(x) for x in txt.replace(";", ",").split(",") if x.strip()})
        return b if len(b) >= 1 else None
    except ValueError:
        return None


def mpl_cmap(name):
    return {"viridis": "viridis", "plasma": "plasma", "blues": "Blues", "ylgnbu": "YlGnBu", "turbo": "turbo"}[name.lower()]


wind_bins, wave_bins = parse_bins(wind_bins_txt), parse_bins(wave_bins_txt)
if wind_bins is None or wave_bins is None:
    st.sidebar.error("Bins must be comma-separated numbers.")
    st.stop()

# ----------------------------------------------------------------------------------
# Grids
# ----------------------------------------------------------------------------------
grids = {}
for key, ds in datasets.items():
    lat_name = find_coord(ds, {"lat", "latitude", "nav_lat", "y"}, "latitude")
    lon_name = find_coord(ds, {"lon", "longitude", "nav_lon", "x"}, "longitude")
    if lat_name is None or lon_name is None:
        st.error(f"Could not detect latitude/longitude in the {key} file.")
        st.stop()
    pts, sdims = build_grid(paths[key], lat_name, lon_name)
    grids[key] = {"points": pts, "spatial_dims": sdims, "lat": lat_name, "lon": lon_name}
if same_file and "wave" in grids:
    grids = {"wind": grids["wind"]}

page1, page2, page3 = st.tabs(["🗺️ Data & point selection", "📈 Time series & roses", "🧭 Mapping"])

# ==================================================================================
# PAGE 1 — map (left, square) + file info (right)
# ==================================================================================
with page1:
    left, right = st.columns([1, 1], gap="large")
    with left:
        c0, c1, c2, c3 = st.columns([1.5, 1.1, 0.8, 0.9])
        targets = (["Wind + wave", "Wind only", "Wave only"] if ("wind" in datasets and "wave" in datasets)
                   else (["Wind only"] if "wind" in datasets else ["Wave only"]))
        target = c0.selectbox("Click selects", targets,
                              help="Wind only → the point appears only on the wind map; "
                                   "Wave only → only on the wave map.")
        sel_mode = c1.radio("Click mode", ["Single", "Multiple"], horizontal=True,
                            help="Single replaces the point on each click; Multiple adds points (max 10).")
        show_grid = c2.checkbox("Show grid", True)
        if c3.button("🗑️ Clear", width="stretch"):
            ss.points = []
            st.rerun()
        m = make_folium_map(grids, ss.points, show_grid=show_grid, max_pts=2000)
        out = st_folium(m, height=620, use_container_width=True,
                        returned_objects=["last_clicked", "last_object_clicked"], key="selmap")
        click = None
        if out:
            click = out.get("last_clicked") or out.get("last_object_clicked")
        if click and click.get("lat") is not None:
            sig = (round(click["lat"], 7), round(click["lng"], 7))
            if sig != ss.last_click:
                ss.last_click = sig
                add_point(click["lat"], click["lng"], grids, sel_mode, target)
                st.rerun()
        st.caption("Click the map: the nearest NetCDF grid cell is selected. Wind grid = blue, wave grid = teal.")

    with right:
        st.subheader("📍 Selected points")
        if ss.points:
            both = "wind" in datasets and "wave" in datasets
            for idx, p in enumerate(list(ss.points)):
                cols = st.columns([0.25, 3.4, 0.75, 0.75, 0.6]) if both else st.columns([0.25, 4, 0.6])
                cols[0].markdown(f"<div style='width:16px;height:16px;border-radius:50%;background:{p['color']};"
                                 f"border:2px solid #333;margin-top:10px'></div>", unsafe_allow_html=True)
                tag = " + ".join(k.title() for k in ("wind", "wave") if uses(p, k) and k in datasets)
                lines = [f"**{p['name']}** · {tag} · clicked {p['click_lat']:.4f}, {p['click_lon']:.4f}"]
                for key, icon in (("wind", "💨"), ("wave", "🌊")):
                    q = cell_of(p, key) if key in datasets else None
                    if q:
                        lines.append(f"{icon} {q['lat']:.4f}, {q['lon']:.4f} · (j,i)=({q['grid_j']},{q['grid_i']}) · "
                                     f"{q['dist_km']:.2f} km")
                cols[1].markdown("  \n".join(lines))
                if both:
                    new_use = {"wind": cols[2].checkbox("💨 Wind", uses(p, "wind"), key=f"usew_{p['name']}",
                                                        help="Show this point on the wind map"),
                               "wave": cols[3].checkbox("🌊 Wave", uses(p, "wave"), key=f"usev_{p['name']}",
                                                        help="Show this point on the wave map")}
                    if new_use != {"wind": uses(p, "wind"), "wave": uses(p, "wave")}:
                        if not any(new_use.values()):
                            st.warning(f"{p['name']} must be on at least one map.")
                        else:
                            set_point_use(p, new_use, grids)
                            st.rerun()
                if cols[-1].button("✖", key=f"rm_{p['name']}", help=f"Remove {p['name']}"):
                    ss.points.pop(idx)
                    st.rerun()
        else:
            st.info("No point selected yet — click on the map.")
        with st.expander("➕ Add a point by coordinates"):
            ref_pts = grids["wind" if "wind" in grids else "wave"]["points"]
            a, b, c = st.columns([1, 1, 0.8])
            mlat = a.number_input("Latitude", -90.0, 90.0, float(ref_pts.latitude.mean()), format="%.5f")
            mlon = b.number_input("Longitude", -180.0, 360.0, float(ref_pts.longitude.mean()), format="%.5f")
            c.write("")
            if c.button("Add", width="stretch"):
                add_point(mlat, mlon, grids, sel_mode, target)
                st.rerun()

        st.subheader("📄 File info")
        for key, ds in datasets.items():
            if same_file and key == "wave":
                break
            g = grids.get(key) or next(iter(grids.values()))
            label = "Wind + wave" if same_file else key.title()
            with st.expander(f"{label} — {Path(paths[key]).name}", expanded=True):
                tdim = next((d for d in ds.dims if time_dim_of(ds[list(ds.data_vars)[0]]) == d), None)
                m1, m2, m3 = st.columns(3)
                m1.metric("Grid cells", f"{len(g['points']):,}")
                m2.metric("Time steps", f"{ds.sizes[tdim]:,}" if tdim else "—")
                m3.metric("Variables", len(ds.data_vars))
                info = {
                    "Latitude": f"{g['points'].latitude.min():.4f} → {g['points'].latitude.max():.4f}  ({g['lat']})",
                    "Longitude": f"{g['points'].longitude.min():.4f} → {g['points'].longitude.max():.4f}  ({g['lon']})",
                    "Dimensions": ", ".join(f"{k}={v}" for k, v in ds.sizes.items()),
                }
                if tdim:
                    tv = pd.to_datetime(ds[tdim].values)
                    info["Period"] = f"{tv.min():%Y-%m-%d %H:%M} → {tv.max():%Y-%m-%d %H:%M}"
                st.dataframe(pd.DataFrame({"": info}), width="stretch")
                st.dataframe(pd.DataFrame([{
                    "variable": n, "dims": ", ".join(da.dims), "units": da.attrs.get("units", ""),
                    "long_name": da.attrs.get("long_name", "")} for n, da in ds.data_vars.items()]),
                    width="stretch", hide_index=True)
                if ds.attrs:
                    with st.popover("Global attributes"):
                        st.json({k: str(v) for k, v in ds.attrs.items()})

if not ss.points:
    for t in (page2, page3):
        with t:
            st.info("Select at least one point on the **🗺️ Data & point selection** page first.")
    st.stop()


# ----------------------------------------------------------------------------------
# Extraction & calculations (cached per point)
# ----------------------------------------------------------------------------------
@st.cache_data(show_spinner="Extracting data at the selected point…")
def compute_point(wind_cfg, wave_cfg, path_wind, path_wave, wind_cell, wave_cell, sd_wind, sd_wave):
    frames = []
    if wind_cfg and wind_cell:
        j, i = wind_cell
        if wind_cfg["mode"] == "U / V components":
            u = extract_series(path_wind, wind_cfg["u"], sd_wind, j, i)
            v = extract_series(path_wind, wind_cfg["v"], sd_wind, j, i)
            spd, d = uv_to_speed_dir(u.values, v.values, "from")
            frames.append(pd.DataFrame({f"{wind_cfg['u']} (m/s)": u.values, f"{wind_cfg['v']} (m/s)": v.values,
                                        "wind_speed (m/s)": spd, "wind_dir_from (deg)": d}, index=u.index))
        else:
            s = extract_series(path_wind, wind_cfg["spd"], sd_wind, j, i)
            d = extract_series(path_wind, wind_cfg["dir"], sd_wind, j, i)
            frames.append(pd.DataFrame({"wind_speed (m/s)": s.values,
                                        "wind_dir_from (deg)": to_from(d.values, wind_cfg["conv"])}, index=s.index))
    if wave_cfg and wave_cell:
        j, i = wave_cell
        h = extract_series(path_wave, wave_cfg["hs"], sd_wave, j, i)
        d = extract_series(path_wave, wave_cfg["dir"], sd_wave, j, i)
        wf = pd.DataFrame({"wave_Hs (m)": h.values,
                           "wave_dir_from (deg)": to_from(d.values, wave_cfg["conv"])}, index=h.index)
        if wave_cfg.get("tm"):
            t = extract_series(path_wave, wave_cfg["tm"], sd_wave, j, i)
            wf["wave_Tm (s)"] = t.values if len(t) == len(wf) else t.reindex(wf.index).values
        frames.append(wf)
    if not frames:
        return None
    ts = pd.concat(frames, axis=1).sort_index()
    ts.index.name = "time"
    return ts


@st.cache_data(show_spinner=False)
def rose_png_cached(rose, title, scheme, unit_title, nsector):
    return mpl_calm_rose_png(rose, title, scheme, unit_title, nsector)


@st.cache_data(show_spinner=False)
def ts_png_cached(ts, title, color):
    return timeseries_png(ts, title, color)


wind_cfg = None
if "wind" in datasets:
    if cfg["wind_mode"] == "U / V components" and NONE not in (cfg["wind_u"], cfg["wind_v"]):
        wind_cfg = {"mode": cfg["wind_mode"], "u": cfg["wind_u"], "v": cfg["wind_v"]}
    elif cfg["wind_mode"] == "Speed + direction" and NONE not in (cfg["wind_spd"], cfg["wind_dir"]):
        wind_cfg = {"mode": cfg["wind_mode"], "spd": cfg["wind_spd"], "dir": cfg["wind_dir"], "conv": cfg["wind_dir_conv"]}
wave_cfg = None
if "wave" in datasets and NONE not in (cfg["wave_hs"], cfg["wave_dir"]):
    wave_cfg = {"hs": cfg["wave_hs"], "dir": cfg["wave_dir"], "conv": cfg["wave_dir_conv"],
                "tm": None if cfg.get("wave_tm", NONE) == NONE else cfg["wave_tm"]}

if wind_cfg is None and wave_cfg is None:
    st.warning("Choose the wind and/or wave variables in the sidebar.")
    st.stop()

wave_grid_key = "wave" if "wave" in grids else "wind"
results = []
for p in ss.points:
    cw, cv = cell_of(p, "wind"), cell_of(p, "wave")
    wcell = (cw["grid_j"], cw["grid_i"]) if cw and "wind" in datasets else None
    vcell = (cv["grid_j"], cv["grid_i"]) if cv and "wave" in datasets else None
    try:
        ts = compute_point(wind_cfg, wave_cfg, paths.get("wind"), paths.get("wave"), wcell, vcell,
                           grids["wind"]["spatial_dims"] if "wind" in grids else None,
                           grids[wave_grid_key]["spatial_dims"] if wave_cfg else None)
    except Exception as e:
        st.error(f"{p['name']}: extraction failed — {e}")
        continue
    r = {"name": p["name"], "point": p, "timeseries": ts}
    for kind, dcol, mcol, edges_k in (("wind", "wind_dir_from (deg)", "wind_speed (m/s)", wind_bins),
                                      ("wave", "wave_dir_from (deg)", "wave_Hs (m)", wave_bins)):
        if mcol in ts:
            rose = calm_rose(ts[dcol], ts[mcol], edges_k, nsector, use_calm)
            if rose is not None:
                r[f"{kind}_rose"] = rose
                r[f"{kind}_table"] = rose_frame(rose, nsector)
                r[f"{kind}_n"] = rose["n"]
    results.append(r)

if not results:
    st.stop()


def site_title(kind, p):
    return f"{kind} rose — {fmt_coord(p['lat'], p['lon'])}"


def point_meta():
    meta = []
    for p in ss.points:
        row = {"Point": p["name"], "Clicked lat": p["click_lat"], "Clicked lon": p["click_lon"]}
        for key in ("wind", "wave"):
            if key in p:
                q = p[key]
                row.update({f"{key} grid lat": q["lat"], f"{key} grid lon": q["lon"], f"{key} grid j": q["grid_j"],
                            f"{key} grid i": q["grid_i"], f"{key} distance (km)": round(q["dist_km"], 3)})
        row["Wind file"] = Path(paths["wind"]).name if "wind" in paths else ""
        row["Wave file"] = Path(paths["wave"]).name if "wave" in paths else ""
        meta.append(row)
    return meta


# ==================================================================================
# PAGE 2 — time series (left) + roses (right) + exports
# ==================================================================================
with page2:
    top = st.columns([1, 3])
    _lab = {x["name"]: fmt_coord(x["point"]["lat"], x["point"]["lon"]) for x in results}
    pick = top[0].selectbox("Point", [r["name"] for r in results], key="ts_pick", format_func=lambda n: _lab[n])
    r = next(x for x in results if x["name"] == pick)
    ts = r["timeseries"]
    top[1].markdown(f"<div style='padding-top:32px'>{len(ts):,} time steps · "
                    f"{ts.index.min():%Y-%m-%d %H:%M} → {ts.index.max():%Y-%m-%d %H:%M} · "
                    f"grid point {r['point']['lat']:.4f}°, {r['point']['lon']:.4f}°</div>", unsafe_allow_html=True)

    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.markdown("#### 📈 Time series")
        for col, label, dcol in (("wind_speed (m/s)", "Wind speed (m/s)", "wind_dir_from (deg)"),
                                 ("wave_Hs (m)", "Significant wave height Hs (m)", "wave_dir_from (deg)"),
                                 ("wave_Tm (s)", "Mean wave period Tm (s)", None)):
            if col not in ts:
                continue
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=ts.index, y=ts[col], name=label, line=dict(width=1, color=r["point"]["color"])))
            if dcol:
                fig.add_trace(go.Scatter(x=ts.index, y=ts[dcol], name="Direction from (°)", yaxis="y2", mode="markers",
                                         marker=dict(size=2, color="#888"), visible="legendonly"))
            fig.update_layout(height=300, hovermode="x unified", showlegend=True,
                              yaxis=dict(title=label),
                              yaxis2=dict(title="Direction (°)", overlaying="y", side="right", range=[0, 360], showgrid=False),
                              legend=dict(orientation="h", x=0, y=1.02, xanchor="left", yanchor="bottom"),
                              margin=dict(t=30, b=20, l=10, r=10))
            fig.update_xaxes(rangeslider_visible=True, rangeslider_thickness=0.08)
            st.plotly_chart(fig, width="stretch")
        st.markdown("**Statistics**")
        stats = ts.describe(percentiles=[.05, .5, .95]).drop("count")
        st.dataframe(stats.style.format("{:.2f}"), width="stretch")

    with right:
        st.markdown("#### 🌹 Roses")
        for kind, scale in (("wind", wind_scale), ("wave", wave_scale)):
            tab = r.get(f"{kind}_table")
            if tab is None:
                continue
            fig = plotly_calm_rose(r[f"{kind}_rose"], site_title(kind.title(), r["point"]), scale, UNIT_TITLES[kind])
            st.plotly_chart(fig, width="stretch")
            st.caption(f"N = {r[f'{kind}_n']:,} samples · direction coming FROM · {nsector} sectors")
            with st.expander(f"{kind.title()} frequency table (%)"):
                st.dataframe(tab.style.format("{:.2f}"), width="stretch")

    # ---- Exports ----------------------------------------------------------------
    st.divider()
    st.markdown("#### ⬇️ Export")
    tag = f"{r['name']}_{r['point']['lat']:.4f}_{r['point']['lon']:.4f}"
    with st.spinner("Preparing export files…"):
        for x in results:
            for kind, scale in (("wind", wind_scale), ("wave", wave_scale)):
                if x.get(f"{kind}_rose") is not None:
                    x[f"{kind}_png"] = rose_png_cached(x[f"{kind}_rose"], site_title(kind.title(), x["point"]), scale,
                                                       UNIT_TITLES[kind], nsector)
        ts_png = ts_png_cached(ts, f"Time series — {fmt_coord(r['point']['lat'], r['point']['lon'])}",
                               r["point"]["color"])
        xlsx = build_excel(results, point_meta())
    e1, e2, e3, e4, e5 = st.columns(5)
    if r.get("wind_png"):
        e1.download_button("🌬️ Wind rose PNG", r["wind_png"], f"wind_rose_{tag}.png", "image/png", width="stretch")
    if r.get("wave_png"):
        e2.download_button("🌊 Wave rose PNG", r["wave_png"], f"wave_rose_{tag}.png", "image/png", width="stretch")
    e3.download_button("📈 Time series PNG", ts_png, f"timeseries_{tag}.png", "image/png", width="stretch")
    e4.download_button("📊 Excel (all points)", xlsx, f"wind_wave_rose_{'_'.join(x['name'] for x in results)}.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary", width="stretch")
    e5.download_button("🧾 CSV time series", ts.to_csv().encode(), f"timeseries_{tag}.csv", "text/csv", width="stretch")
    st.caption("Excel sheets: Points · <P>_timeseries (U, V, speed, direction, Hs, wave direction, mean wave period) · "
               "<P>_wind_rose / <P>_wave_rose (frequency % + rose image), for every selected point.")
    with st.expander("Preview export images"):
        pc = st.columns(3)
        if r.get("wind_png"):
            pc[0].image(r["wind_png"], width="stretch")
        if r.get("wave_png"):
            pc[1].image(r["wave_png"], width="stretch")
        pc[2].image(ts_png, width="stretch")

# ==================================================================================
# PAGE 3 — Mapping (report-style map, everything editable)
# ==================================================================================
LAYER_COLUMNS = {
    "poi": {"Name": str, "Lat": float, "Lon": float, "Marker": str, "Color": str, "Size": float,
            "ShowLabel": bool, "InLegend": bool},
    "text": {"Text": str, "Lat": float, "Lon": float, "Color": str, "Size": float, "Bold": bool,
             "Italic": bool, "Halo": bool, "Rotation": float},
    "lines": {"Legend": str, "Lat1": float, "Lon1": float, "Lat2": float, "Lon2": float, "Color": str, "Width": float},
}


def empty_layer(kind):
    return pd.DataFrame({c: pd.Series(dtype="object" if t is str else ("bool" if t is bool else "float"))
                         for c, t in LAYER_COLUMNS[kind].items()})


for _k in LAYER_COLUMNS:
    ss.setdefault(f"layer_{_k}", empty_layer(_k))
ss.setdefault("layers_ver", 0)
ss.setdefault("layers_loaded", None)

with page3:
    ctrl, fig_col = st.columns([1, 2.4], gap="large")
    with ctrl:
        kinds = [k for k in ("wind", "wave") if any(x.get(f"{k}_rose") is not None for x in results)]
        map_layout = st.radio("Maps", ["Side by side (wind left, wave right)", "One above the other"]) \
            if len(kinds) == 2 else "single"

        # ---------------- Extent & layout ----------------
        with st.expander("🗺️ Extent, basemap & layout", expanded=True):
            style = st.selectbox("Basemap", list(BASEMAPS), index=0)
            ext_mode = st.radio("Map extent", ["Auto (around points)", "Manual"], horizontal=True)
            default_pad = 30.0
            if len(results) > 1:
                default_pad = float(np.clip(max(np.ptp([x["point"]["lat"] for x in results]),
                                                np.ptp([x["point"]["lon"] for x in results])) * 111 * 0.35, 10, 500))
            pad_km = st.slider("Margin around points (km)", 2.0, 500.0, float(round(default_pad)), step=1.0)
            drawn = [cell_of(x["point"], k) for x in results for k in kinds if x.get(f"{k}_rose") is not None]
            auto = auto_extent([c for c in drawn if c] or [x["point"] for x in results], pad_km)
            if ext_mode == "Manual":
                a, b = st.columns(2)
                lat0 = a.number_input("South (lat min)", -85.0, 85.0, round(auto[0], 3), format="%.3f")
                lat1 = b.number_input("North (lat max)", -85.0, 85.0, round(auto[1], 3), format="%.3f")
                lon0 = a.number_input("West (lon min)", -180.0, 180.0, round(auto[2], 3), format="%.3f")
                lon1 = b.number_input("East (lon max)", -180.0, 180.0, round(auto[3], 3), format="%.3f")
                extent = (min(lat0, lat1), max(lat0, lat1), min(lon0, lon1), max(lon0, lon1))
            else:
                extent = auto
            a, b = st.columns(2)
            titles = {"wind": a.text_input("Wind map title", "Wind Rose"),
                      "wave": b.text_input("Wave map title", "Wave Rose")}
            a, b = st.columns(2)
            tick_style = a.radio("Grid labels", ["DMS", "Decimal"], horizontal=True)
            tick_iv = b.number_input("Grid interval (°, 0 = auto)", 0.0, 10.0, 0.0, step=0.25)
            grid = st.checkbox("Show graticule lines", True)

        # ---------------- Roses ----------------
        with st.expander("🌹 Rose style"):
            st.caption("Classes, calm limit, sectors and colours come from the sidebar (same as the roses on page 2).")
            a, b = st.columns(2)
            rose_size = a.slider("Rose size", 0.06, 0.45, 0.22 if len(results) == 1 else 0.17, 0.01)
            calm_hole = b.slider("Calm circle size", 0.0, 0.5, 0.28 if use_calm else 0.0, 0.02)
            opacity = a.slider("Opacity", 0.3, 1.0, 0.95, 0.05)
            bar_width = b.slider("Bar width", 0.5, 1.0, 0.95, 0.05)
            bar_edge = st.selectbox("Bar outline", ["#1f3b73", "#333333", "white", "none"], index=0)
            common_scale = st.checkbox("Same radial scale for all roses", True)
            rose_outline = st.checkbox("Outer ring in point colour", False)
            show_calm_text = st.checkbox("Write 'Calm xx%' in the centre", True)
            calm_font = st.slider("Calm text size", 6, 14, 9)
            a, b = st.columns(2)
            class_titles = {"wind": a.text_input("Wind legend title", UNIT_TITLES["wind"]),
                            "wave": b.text_input("Wave legend title", UNIT_TITLES["wave"])}
            class_legend = st.selectbox("Class legend position",
                                        ["lower left", "lower right", "upper left", "upper right", "Hidden"], index=0)

        # ---------------- Point labels ----------------
        with st.expander("📍 Selected point labels"):
            label_fmt = st.radio("Default label", ["Coordinates (decimal)", "Coordinates (DMS)", "Point ID"],
                                 horizontal=True)
            def _default_label(x, k):
                c = cell_of(x["point"], k)
                if c is None or x.get(f"{k}_rose") is None:
                    return "—"
                if label_fmt == "Point ID":
                    return x["point"]["name"]
                return fmt_coord(c["lat"], c["lon"], "DMS" if "DMS" in label_fmt else "Decimal")
            base = pd.DataFrame([{
                "Point": x["point"]["name"],
                "Wind label": _default_label(x, "wind"),
                "Wave label": _default_label(x, "wave"),
                "Position": "Right"} for x in results])
            st.caption("Each map uses its own grid point, so wind and wave labels show their own coordinates. "
                       "'—' = point not on that map.")
            point_labels = st.data_editor(
                base, hide_index=True, width="stretch", key=f"plabels_{label_fmt}_{len(results)}",
                disabled=["Point"] + [f"{k.title()} label" for k in ("wind", "wave") if k not in kinds],
                column_config={"Position": st.column_config.SelectboxColumn(
                    options=["Right", "Left", "Above", "Below", "Upper right", "Lower right", "Hidden"])})
            a, b = st.columns(2)
            label_font = a.slider("Label size", 6, 18, 10)
            label_color = b.text_input("Label colour", "#111111")
            label_box = a.checkbox("White box", True)
            label_halo = b.checkbox("White halo", False)

        # ---------------- POIs, text, lines ----------------
        v = ss.layers_ver
        with st.expander("⭐ Points of interest"):
            st.caption("Add rows with the ➕ at the bottom of the table. Colour = hex code, e.g. #d62728.")
            poi = st.data_editor(ss.layer_poi, num_rows="dynamic", hide_index=True, width="stretch", key=f"poi_{v}",
                                 column_config={
                                     "Marker": st.column_config.SelectboxColumn(
                                         options=["● circle", "▲ triangle", "■ square", "★ star", "◆ diamond", "✚ plus"],
                                         default="● circle"),
                                     "Color": st.column_config.TextColumn(default="#d62728"),
                                     "Size": st.column_config.NumberColumn(default=9, min_value=2, max_value=30),
                                     "Lat": st.column_config.NumberColumn(format="%.5f"),
                                     "Lon": st.column_config.NumberColumn(format="%.5f"),
                                     "ShowLabel": st.column_config.CheckboxColumn("Label", default=True),
                                     "InLegend": st.column_config.CheckboxColumn("Legend", default=False)})
            poi_font = st.slider("POI label size", 6, 16, 9)
            pf = st.file_uploader("Drag & drop points: KML, KMZ, zipped SHP, GeoJSON or CSV",
                                  type=["kml", "kmz", "zip", "geojson", "json", "csv"], key=f"poi_up_{v}")
            if pf is not None:
                try:
                    new = read_poi_upload(pf.getvalue(), pf.name)
                except Exception as e:
                    new = None
                    st.error(f"Could not read {pf.name}: {e}")
                if new is not None and len(new):
                    new = new.assign(Marker="● circle", Color="#d62728", Size=9.0, ShowLabel=True, InLegend=False)
                    ss.layer_poi = pd.concat([poi, new], ignore_index=True)[list(LAYER_COLUMNS["poi"])]
                    ss.layers_ver += 1
                    st.rerun()
                elif new is not None:
                    st.warning("No point features found in that file (lines/polygons are skipped).")
            st.caption("Points are added to the table above, where you can edit name, marker, colour and legend. "
                       "SHP must be zipped together with .dbf and .shx; coordinates in WGS84 (lat/lon).")
        with st.expander("🔤 Text labels (state names, reach names, …)"):
            st.caption("E.g. 'Selangor' in yellow, size 12, bold + halo; 'Reach 7W' rotated −70°.")
            texts = st.data_editor(ss.layer_text, num_rows="dynamic", hide_index=True, width="stretch", key=f"text_{v}",
                                   column_config={
                                       "Color": st.column_config.TextColumn(default="#000000"),
                                       "Size": st.column_config.NumberColumn(default=11, min_value=5, max_value=40),
                                       "Bold": st.column_config.CheckboxColumn(default=True),
                                       "Italic": st.column_config.CheckboxColumn(default=False),
                                       "Halo": st.column_config.CheckboxColumn(default=True),
                                       "Rotation": st.column_config.NumberColumn(default=0, min_value=-180, max_value=180),
                                       "Lat": st.column_config.NumberColumn(format="%.5f"),
                                       "Lon": st.column_config.NumberColumn(format="%.5f")})
        with st.expander("➖ Lines (reach boundaries, transects, …)"):
            st.caption("One row per line from (Lat1, Lon1) to (Lat2, Lon2). Rows with the same Legend name share one legend entry.")
            lines = st.data_editor(ss.layer_lines, num_rows="dynamic", hide_index=True, width="stretch", key=f"lines_{v}",
                                   column_config={
                                       "Legend": st.column_config.TextColumn(default="Reach Boundary"),
                                       "Color": st.column_config.TextColumn(default="#33e6c8"),
                                       "Width": st.column_config.NumberColumn(default=3, min_value=0.5, max_value=12),
                                       **{c: st.column_config.NumberColumn(format="%.5f")
                                          for c in ("Lat1", "Lon1", "Lat2", "Lon2")}})

        # ---------------- Administrative boundaries ----------------
        with st.expander("🏛️ Administrative boundaries"):
            bsrc = st.radio("Source", ["None", "Auto (from map area)", "Online by country code", "Upload file"],
                            horizontal=True,
                            help="Auto: finds the countries inside the map area and downloads their boundaries "
                                 "from geoBoundaries.org (free, no key). Upload: GeoJSON or zipped shapefile (WGS84).")
            features = None
            if bsrc == "Auto (from map area)":
                level = st.selectbox("Level", ["ADM1", "ADM2", "ADM0"], index=0,
                                     format_func=lambda l: {"ADM0": "ADM0 — country", "ADM1": "ADM1 — state / province",
                                                            "ADM2": "ADM2 — district"}[l])
                try:
                    isos = countries_in_extent(extent)
                    if not isos:
                        st.info("No country found inside the map area (open sea).")
                    else:
                        st.caption("Countries in map area: " + ", ".join(isos))
                        features = []
                        for iso in isos:
                            try:
                                features += boundary_features(fetch_geoboundaries(iso, level))
                            except Exception as e:
                                st.warning(f"{iso}: boundaries unavailable ({e})")
                except Exception as e:
                    st.error(f"Could not detect countries ({e}). Use 'Online by country code' or upload a file.")
            elif bsrc == "Online by country code":
                a, b = st.columns(2)
                iso = a.text_input("Country ISO3 code(s)", "MYS", help="Comma-separated, e.g. MYS, IDN, SGP, THA")
                level = b.selectbox("Level", ["ADM1", "ADM2", "ADM0"], index=0)
                features = []
                for code in [c.strip() for c in iso.split(",") if c.strip()]:
                    try:
                        features += boundary_features(fetch_geoboundaries(code, level))
                    except Exception as e:
                        st.error(f"{code}: could not download boundaries ({e}).")
            elif bsrc == "Upload file":
                bf = st.file_uploader("Boundary file", type=["geojson", "json", "zip"])
                if bf:
                    try:
                        features = boundary_features(read_boundary_upload(bf.getvalue(), bf.name))
                    except Exception as e:
                        st.error(f"Could not read the boundary file: {e}")
            boundary = None
            if features:
                a, b = st.columns(2)
                b_color = a.text_input("Line colour", "#e0a82e")
                b_width = b.slider("Line width", 0.3, 5.0, 1.6, 0.1)
                b_legend = st.text_input("Legend name", "State Boundary")
                fields = sorted({k for p, _, _ in features for k in p})
                default_field = next((f for f in ("shapeName", "NAME_1", "name", "NAME", "ADM1_EN", "state")
                                      if f in fields), fields[0] if fields else None)
                show_blabels = st.checkbox("Label each area", True)
                lab_df = None
                if show_blabels and fields:
                    field = st.selectbox("Label field", fields, index=fields.index(default_field) if default_field else 0)
                    a, b, c = st.columns(3)
                    bl_color = a.text_input("Label colour", "#c9a400")
                    bl_size = b.slider("Size", 6, 20, 12)
                    bl_halo = c.text_input("Halo", "white")
                    rows = []
                    lat0_, lat1_, lon0_, lon1_ = extent
                    for props, _, ring in features:
                        clat, clon = ring_centroid(ring)
                        if lat0_ <= clat <= lat1_ and lon0_ <= clon <= lon1_:
                            rows.append({"Label": str(props.get(field, "")), "Show": True,
                                         "Lat": round(clat, 4), "Lon": round(clon, 4)})
                    st.caption("Edit the text, untick to hide, or change Lat/Lon to move a label.")
                    lab_df = st.data_editor(pd.DataFrame(rows, columns=["Label", "Show", "Lat", "Lon"]),
                                            hide_index=True, width="stretch",
                                            key=f"blabels_{bsrc}_{field}_{len(rows)}")
                else:
                    bl_color, bl_size, bl_halo = "#c9a400", 12, "white"
                boundary = {"features": features, "color": b_color, "width": b_width, "legend": b_legend,
                            "labels": lab_df, "label_color": bl_color, "label_size": bl_size, "label_halo": bl_halo}

        # ---------------- Legend / north arrow / scale ----------------
        with st.expander("🧭 Legend, north arrow & scale bar"):
            bottom_legend = st.checkbox("Bottom legend bar with scale bar (report style)", True)
            points_in_legend = st.checkbox("List selected points in the bottom legend", False)
            legend_cols = st.slider("Legend columns", 1, 6, 4)
            north = st.selectbox("North arrow", ["lower left", "lower right", "upper left", "upper right", "Hidden"],
                                 index=3)
            scale_pos = st.selectbox("Scale bar (inside map)", ["lower right", "lower left", "upper left",
                                                                 "upper right", "Hidden"], index=0)
            fig_width = st.slider("Figure width (inches)", 8.0, 16.0, 12.0, 0.5)
            dpi = st.select_slider("Export resolution (dpi)", [150, 200, 300, 400], value=300)

        # ---------------- Save / load layers ----------------
        with st.expander("💾 Save / load map layers"):
            import json
            layer_json = json.dumps({k: df.to_dict(orient="records") for k, df in
                                     (("poi", poi), ("text", texts), ("lines", lines))}, default=str, indent=1)
            st.download_button("Download layers (.json)", layer_json, "map_layers.json", "application/json",
                               width="stretch")
            up = st.file_uploader("Load layers (.json)", type=["json"], key="layers_up")
            if up is not None and ss.layers_loaded != (up.name, up.size):
                data = json.loads(up.getvalue())
                for k in LAYER_COLUMNS:
                    df = pd.DataFrame(data.get(k, []))
                    ss[f"layer_{k}"] = pd.concat([empty_layer(k), df], ignore_index=True)[list(LAYER_COLUMNS[k])]
                ss.layers_loaded = (up.name, up.size)
                ss.layers_ver += 1
                st.rerun()
            st.caption("Saves points of interest, text labels and lines so you can reuse them for the next map.")

    # ---------------- Build & show the figures (wind left, wave right) ----------------
    lbl = point_labels.set_index("Point")
    base_opts = dict(extent=extent, basemap=style, tick_style=tick_style,
                     tick_interval=tick_iv or None, grid=grid, rose_size=rose_size, calm_hole=calm_hole,
                     opacity=opacity, bar_width=bar_width, bar_edge=bar_edge, common_scale=common_scale,
                     rose_outline=rose_outline, show_calm_text=show_calm_text, calm_font=calm_font,
                     class_legend=class_legend, label_font=label_font, label_color=label_color,
                     label_box=label_box, label_halo=label_halo, poi_font=poi_font, bottom_legend=bottom_legend,
                     points_in_legend=points_in_legend, legend_cols=legend_cols, north=north, fig_width=fig_width,
                     scale_pos=scale_pos)
    layers = {"poi": poi, "text": texts, "lines": lines}
    schemes = {"wind": wind_scale, "wave": wave_scale}

    maps = {}
    with fig_col:
        with st.spinner("Drawing maps…"):
            for k in kinds:
                rose_items = []
                for x in results:
                    c = cell_of(x["point"], k)
                    if c is None or x.get(f"{k}_rose") is None:
                        continue  # this point is not part of this map
                    lab = lbl.loc[x["point"]["name"], f"{k.title()} label"]
                    rose_items.append({"lat": c["lat"], "lon": c["lon"], "color": x["point"]["color"],
                                       "label": "" if lab == "—" else lab,
                                       "label_pos": lbl.loc[x["point"]["name"], "Position"],
                                       "rose": x[f"{k}_rose"]})
                opts = dict(base_opts, title=titles[k], scheme=schemes[k], class_title=class_titles[k])
                try:
                    figm = make_report_map(rose_items, opts, layers, boundary)
                    pdf = io.BytesIO()
                    figm.savefig(pdf, format="pdf", bbox_inches="tight", facecolor="white")
                    maps[k] = (fig_to_png(figm, dpi=dpi), pdf.getvalue())
                except Exception as e:
                    st.error(f"Could not draw the {k} map: {e}")
        side = map_layout.startswith("Side") and len(maps) == 2
        cols = st.columns(2, gap="medium") if side else [st.container() for _ in maps]
        for col, (k, (png, pdfb)) in zip(cols, maps.items()):
            with col:
                st.markdown(f"##### {'🌬️ Wind' if k == 'wind' else '🌊 Wave'} map")
                st.image(png, width="stretch")
                on_map = [x["point"]["name"] for x in results
                          if cell_of(x["point"], k) is not None and x.get(f"{k}_rose") is not None]
                st.caption(f"Points on this map: {', '.join(on_map) or 'none'} — change with the 💨/🌊 boxes "
                           f"on the first page.")
                d1, d2 = st.columns(2)
                d1.download_button(f"🖼️ {k.title()} map PNG", png, f"{k}_rose_map.png", "image/png",
                                   type="primary", width="stretch", key=f"dlpng_{k}")
                d2.download_button(f"📄 {k.title()} map PDF", pdfb, f"{k}_rose_map.pdf", "application/pdf",
                                   width="stretch", key=f"dlpdf_{k}")
        export_map = make_folium_map(grids, ss.points, show_grid=False,
                                     center=[float(np.mean([p['lat'] for p in ss.points])),
                                             float(np.mean([((p['lon'] + 180) % 360) - 180 for p in ss.points]))], zoom=7)
        st.download_button("🌐 Interactive HTML map (selected points)", export_map.get_root().render().encode(),
                           "selected_points_map.html", "text/html")
        st.caption("Tip: every change in the left panel redraws both maps. Click the map on the first page to read "
                   "the coordinates of any spot.")
