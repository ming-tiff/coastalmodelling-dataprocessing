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
#   3. Mapping                — basemap, north arrow, scale bar, legend (selected points only),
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
        f"vertical-align:middle'></span><b>{p['name']}</b> "
        f"({p['lat']:.4f}, {p['lon']:.4f})</div>"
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
                            tooltip=f"{p['name']}: {lat:.4f}, {p['lon']:.4f}").add_to(sel)
        folium.Marker(location=(lat, lon), icon=folium.DivIcon(
            icon_size=(60, 18), icon_anchor=(-10, 22),
            html=f"<div style='font:600 12px sans-serif;color:#111;text-shadow:0 0 3px #fff,0 0 3px #fff'>{p['name']}</div>"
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


def add_scale_bar(ax, lat_c, xmin, xmax, ymin, ymax):
    width_km = (xmax - xmin) / 1000 * np.cos(np.radians(lat_c))
    L = nice_length(width_km * 0.25)
    L_m = L * 1000 / np.cos(np.radians(lat_c))  # mercator metres for L ground-km
    x0 = xmin + 0.04 * (xmax - xmin)
    y0 = ymin + 0.955 * (ymax - ymin)
    h = 0.012 * (ymax - ymin)
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((x0 - 0.015 * (xmax - xmin), y0 - 3.2 * h), L_m + 0.07 * (xmax - xmin), 5.2 * h,
                           facecolor="white", edgecolor="none", alpha=0.85, zorder=20))
    for k in range(4):
        ax.add_patch(Rectangle((x0 + k * L_m / 4, y0), L_m / 4, h, facecolor="black" if k % 2 == 0 else "white",
                               edgecolor="black", linewidth=0.8, zorder=21))
    fmt = (lambda v: f"{v:g}")
    for frac in (0, 0.5, 1):
        ax.text(x0 + frac * L_m, y0 - 0.6 * h, fmt(L * frac) + (" km" if frac == 1 else ""),
                ha="center", va="top", fontsize=9, zorder=22)


def add_north_arrow(ax):
    ax.annotate("N", xy=(0.95, 0.965), xytext=(0.95, 0.865), xycoords="axes fraction",
                ha="center", va="center", fontsize=15, fontweight="bold", zorder=25,
                arrowprops=dict(facecolor="black", edgecolor="black", width=7, headwidth=18, headlength=16),
                bbox=dict(boxstyle="circle,pad=0.25", facecolor="white", edgecolor="none", alpha=0.85))


def make_map_figure(results, grids, kind, style, rose_size, pad_km, title, cmap_name, show_grid, opacity):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    pts = [r["point"] for r in results]
    lats = np.array([p["lat"] for p in pts])
    lons = np.array([((p["lon"] + 180) % 360) - 180 for p in pts])
    X, Y = merc(lats, lons)
    lat_c = float(lats.mean())
    pad = pad_km * 1000 / np.cos(np.radians(lat_c))
    xmin, xmax, ymin, ymax = X.min() - pad, X.max() + pad, Y.min() - pad, Y.max() + pad
    w, h = xmax - xmin, ymax - ymin
    if w > h:
        ymin, ymax = ymin - (w - h) / 2, ymax + (w - h) / 2
    else:
        xmin, xmax = xmin - (h - w) / 2, xmax + (h - w) / 2

    fig = plt.figure(figsize=(10, 10.4))
    ax = fig.add_axes([0.1, 0.1, 0.8, 0.8 * 10 / 10.4])
    attribution = BASEMAPS[style][1]
    bm = basemap_mosaic(style, xmin, xmax, ymin, ymax) if style in BASEMAPS else None
    if bm is not None:
        ax.imshow(bm[0], extent=bm[1], origin="upper", interpolation="bilinear", zorder=0)
    else:
        ax.set_facecolor("#dfe9f3")
        attribution = "" if BASEMAPS.get(style, (None,))[0] is None else "Basemap unavailable (no internet access)"
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")

    # Degree ticks at round lon/lat values
    lat_lo, lon_lo = inv_merc(xmin, ymin)
    lat_hi, lon_hi = inv_merc(xmax, ymax)
    loc = matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 2.5, 5, 10])
    lon_t = [v for v in loc.tick_values(float(lon_lo), float(lon_hi)) if lon_lo <= v <= lon_hi]
    lat_t = [v for v in loc.tick_values(float(lat_lo), float(lat_hi)) if lat_lo <= v <= lat_hi]
    dec = max(0, int(-np.floor(np.log10(max(np.diff(lon_t).min() if len(lon_t) > 1 else 1, 1e-3)))))
    ax.set_xticks(merc(0, np.array(lon_t))[0])
    ax.set_xticklabels([f"{abs(v):.{dec}f}°{'E' if v >= 0 else 'W'}" for v in lon_t])
    ax.set_yticks(merc(np.array(lat_t), 0)[1])
    ax.set_yticklabels([f"{abs(v):.{dec}f}°{'N' if v >= 0 else 'S'}" for v in lat_t])
    ax.tick_params(labelsize=9)
    plt.setp(ax.get_yticklabels(), rotation=90, va="center")
    ax.grid(color="white" if style == "Esri Satellite" else "#7a8794", alpha=0.35, linewidth=0.6, linestyle="--")

    if show_grid:
        for key, g in grids.items():
            gx, gy = merc(g["points"]["latitude"].values, g["points"]["lon_map"].values)
            inside = (gx >= xmin) & (gx <= xmax) & (gy >= ymin) & (gy <= ymax)
            ax.scatter(gx[inside], gy[inside], s=6, color="#2878B5" if key == "wind" else "#14a39a",
                       alpha=0.45, linewidths=0, zorder=2)

    # Common radial scale so roses are comparable between points
    tabs = [r.get(f"{kind}_table") for r in results]
    rmax = max([t["Total %"].max() for t in tabs if t is not None] or [1])
    fig.canvas.draw()
    to_fig = ax.transData + fig.transFigure.inverted()
    classes = []
    for r, x, y in zip(results, X, Y):
        p = r["point"]
        fx, fy = to_fig.transform((x, y))
        tab = r.get(f"{kind}_table")
        if tab is not None:
            cols = [c for c in tab.columns if c != "Total %"]
            classes = cols
            colors = plt.get_cmap(cmap_name)(np.linspace(0.15, 1.0, len(cols)))
            n = len(tab)
            theta = np.radians(np.arange(n) * 360.0 / n)
            rax = fig.add_axes([fx - rose_size / 2, fy - rose_size / 2, rose_size, rose_size], projection="polar")
            rax.patch.set_alpha(0)
            rax.set_theta_zero_location("N")
            rax.set_theta_direction(-1)
            bottom = np.zeros(n)
            for c, col in zip(cols, colors):
                rax.bar(theta, tab[c].values, width=2 * np.pi / n * 0.9, bottom=bottom, color=col,
                        edgecolor="white", linewidth=0.3, alpha=opacity)
                bottom += tab[c].values
            rax.set_ylim(0, rmax)
            rax.set_xticks([])
            rax.set_yticks([])
            rax.spines["polar"].set_color(p["color"])
            rax.spines["polar"].set_linewidth(1.6)
            rax.plot(0, 0, "o", markersize=7, color=p["color"], markeredgecolor="black", zorder=10)
        else:
            ax.scatter([x], [y], s=70, color=p["color"], edgecolors="black", zorder=10)
        fig.text(fx + rose_size * 0.36, fy + rose_size * 0.40, p["name"], fontsize=11, fontweight="bold",
                 ha="left", va="bottom", zorder=30,
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=p["color"], alpha=0.9))

    # Legend 1: ONLY the selected points
    h_pts = [Line2D([0], [0], marker="o", linestyle="", markersize=9, markerfacecolor=p["color"],
                    markeredgecolor="black", label=f"{p['name']}  ({p['lat']:.4f}°, {p['lon']:.4f}°)") for p in pts]
    leg1 = ax.legend(handles=h_pts, title="Selected points", loc="lower left", fontsize=9, title_fontsize=10,
                     framealpha=0.92, edgecolor="#888")
    leg1.set_zorder(40)
    ax.add_artist(leg1)
    # Legend 2: rose classes
    if classes:
        colors = plt.get_cmap(cmap_name)(np.linspace(0.15, 1.0, len(classes)))
        unit_title = "Wind speed (m/s)" if kind == "wind" else "Sig. wave height Hs (m)"
        h_cls = [Patch(facecolor=c, edgecolor="white", label=lab.rsplit(" ", 1)[0]) for c, lab in zip(colors, classes)]
        leg2 = ax.legend(handles=h_cls, title=unit_title, loc="lower right", fontsize=8.5, title_fontsize=9.5,
                         framealpha=0.92, edgecolor="#888")
        leg2.set_zorder(40)
        leg2.get_texts()
        fig.text(0.1, 0.045, f"Rose: % occurrence, outer ring = {rmax:.1f}% · direction = coming FROM",
                 ha="left", fontsize=7.5, color="#333")

    add_north_arrow(ax)
    add_scale_bar(ax, lat_c, xmin, xmax, ymin, ymax)
    ax.set_title(title, fontsize=15, fontweight="bold", pad=12)
    if attribution:
        fig.text(0.9, 0.045, attribution, ha="right", fontsize=7.5, color="#555")
    return fig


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
        ("wave_dir_from (deg)", "Wave dir. from (°)", "dot")) if c in ts]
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


def add_point(lat, lon, grids, mode):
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
    p = {"name": f"P{n}", "click_lat": lat, "click_lon": lon, "color": color}
    for key, g in grids.items():
        p[key] = nearest(g["points"], lat, lon)
    ref = p.get("wind") or p.get("wave")  # marker sits on the wind cell if available
    p["lat"], p["lon"] = ref["lat"], ref["lon"]
    ss.points.append(p)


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

    st.header("3 · Rose settings")
    nsector = st.select_slider("Direction sectors", options=[8, 12, 16, 24, 36], value=16)
    wind_bins_txt = st.text_input("Wind speed bins (m/s)", "0, 2, 4, 6, 8, 10, 15, 20")
    wave_bins_txt = st.text_input("Wave height bins (m)", "0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5")
    wind_scale = st.selectbox("Wind colours", ["Viridis", "Plasma", "Blues", "YlGnBu", "Turbo"], index=0)
    wave_scale = st.selectbox("Wave colours", ["Blues", "YlGnBu", "Viridis", "Plasma", "Turbo"], index=0)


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
        c1, c2, c3 = st.columns([1.3, 1, 1])
        sel_mode = c1.radio("Click mode", ["Single", "Multiple"], horizontal=True,
                            help="Single replaces the point on each click; Multiple adds points (max 10).")
        show_grid = c2.checkbox("Show grid", True)
        if c3.button("🗑️ Clear points", width="stretch"):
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
                add_point(click["lat"], click["lng"], grids, sel_mode)
                st.rerun()
        st.caption("Click the map: the nearest NetCDF grid cell is selected. Wind grid = blue, wave grid = teal.")

    with right:
        st.subheader("📍 Selected points")
        if ss.points:
            for idx, p in enumerate(list(ss.points)):
                cols = st.columns([0.25, 4, 0.9])
                cols[0].markdown(f"<div style='width:16px;height:16px;border-radius:50%;background:{p['color']};"
                                 f"border:2px solid #333;margin-top:10px'></div>", unsafe_allow_html=True)
                lines = [f"**{p['name']}** — clicked {p['click_lat']:.4f}, {p['click_lon']:.4f}"]
                for key, icon in (("wind", "💨"), ("wave", "🌊")):
                    if key in p:
                        q = p[key]
                        lines.append(f"{icon} {q['lat']:.4f}, {q['lon']:.4f} · (j,i)=({q['grid_j']},{q['grid_i']}) · "
                                     f"{q['dist_km']:.2f} km")
                cols[1].markdown("  \n".join(lines))
                if cols[2].button("✖", key=f"rm_{p['name']}", help=f"Remove {p['name']}"):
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
                add_point(mlat, mlon, grids, sel_mode)
                st.rerun()

        st.subheader("📄 File info")
        for key, ds in datasets.items():
            if same_file and key == "wave":
                break
            g = grids.get(key, grids["wind"])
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
        frames.append(pd.DataFrame({"wave_Hs (m)": h.values,
                                    "wave_dir_from (deg)": to_from(d.values, wave_cfg["conv"])}, index=h.index))
    if not frames:
        return None
    ts = pd.concat(frames, axis=1).sort_index()
    ts.index.name = "time"
    return ts


@st.cache_data(show_spinner=False)
def rose_png_cached(tab, title, cmap):
    return matplotlib_rose_png(tab, title, cmap)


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
    wave_cfg = {"hs": cfg["wave_hs"], "dir": cfg["wave_dir"], "conv": cfg["wave_dir_conv"]}

if wind_cfg is None and wave_cfg is None:
    st.warning("Choose the wind and/or wave variables in the sidebar.")
    st.stop()

wave_grid_key = "wave" if "wave" in grids else "wind"
results = []
for p in ss.points:
    wcell = (p["wind"]["grid_j"], p["wind"]["grid_i"]) if "wind" in p and "wind" in datasets else None
    vcell = (p[wave_grid_key]["grid_j"], p[wave_grid_key]["grid_i"]) if wave_grid_key in p and "wave" in datasets else None
    try:
        ts = compute_point(wind_cfg, wave_cfg, paths.get("wind"), paths.get("wave"), wcell, vcell,
                           grids["wind"]["spatial_dims"] if "wind" in grids else None,
                           grids[wave_grid_key]["spatial_dims"] if wave_cfg else None)
    except Exception as e:
        st.error(f"{p['name']}: extraction failed — {e}")
        continue
    r = {"name": p["name"], "point": p, "timeseries": ts}
    if "wind_speed (m/s)" in ts:
        r["wind_table"], r["wind_n"] = rose_table(ts["wind_dir_from (deg)"], ts["wind_speed (m/s)"], wind_bins, nsector, "m/s")
    if "wave_Hs (m)" in ts:
        r["wave_table"], r["wave_n"] = rose_table(ts["wave_dir_from (deg)"], ts["wave_Hs (m)"], wave_bins, nsector, "m")
    results.append(r)

if not results:
    st.stop()


def site_title(kind, p):
    return f"{kind} rose — {p['name']} ({p['lat']:.4f}°, {p['lon']:.4f}°)"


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
    pick = top[0].selectbox("Point", [r["name"] for r in results], key="ts_pick")
    r = next(x for x in results if x["name"] == pick)
    ts = r["timeseries"]
    top[1].markdown(f"<div style='padding-top:32px'>{len(ts):,} time steps · "
                    f"{ts.index.min():%Y-%m-%d %H:%M} → {ts.index.max():%Y-%m-%d %H:%M} · "
                    f"grid point {r['point']['lat']:.4f}°, {r['point']['lon']:.4f}°</div>", unsafe_allow_html=True)

    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.markdown("#### 📈 Time series")
        for col, label, dcol in (("wind_speed (m/s)", "Wind speed (m/s)", "wind_dir_from (deg)"),
                                 ("wave_Hs (m)", "Significant wave height Hs (m)", "wave_dir_from (deg)")):
            if col not in ts:
                continue
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=ts.index, y=ts[col], name=label, line=dict(width=1, color=r["point"]["color"])))
            fig.add_trace(go.Scatter(x=ts.index, y=ts[dcol], name="Direction from (°)", yaxis="y2", mode="markers",
                                     marker=dict(size=2, color="#888"), visible="legendonly"))
            fig.update_layout(height=330, hovermode="x unified",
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
            fig = plotly_rose(tab, site_title(kind.title(), r["point"]), scale)
            fig.update_layout(height=430, margin=dict(l=30, r=30, t=60, b=30),
                              legend=dict(x=1.0, y=0.5, font=dict(size=10)))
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
                if x.get(f"{kind}_table") is not None:
                    x[f"{kind}_png"] = rose_png_cached(x[f"{kind}_table"], site_title(kind.title(), x["point"]), mpl_cmap(scale))
        ts_png = ts_png_cached(ts, f"Time series — {r['name']} ({r['point']['lat']:.4f}°, {r['point']['lon']:.4f}°)",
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
    st.caption("Excel sheets: Points · <P>_timeseries (U, V, speed, direction, Hs, wave direction) · "
               "<P>_wind_rose / <P>_wave_rose (frequency % + rose image), for every selected point.")
    with st.expander("Preview export images"):
        pc = st.columns(3)
        if r.get("wind_png"):
            pc[0].image(r["wind_png"], width="stretch")
        if r.get("wave_png"):
            pc[1].image(r["wave_png"], width="stretch")
        pc[2].image(ts_png, width="stretch")

# ==================================================================================
# PAGE 3 — Mapping: north arrow, legend (selected points only), scale bar, rose overlay
# ==================================================================================
with page3:
    ctrl, fig_col = st.columns([1, 2.6], gap="large")
    with ctrl:
        st.markdown("#### Map settings")
        kinds = [k for k in ("wind", "wave") if any(x.get(f"{k}_table") is not None for x in results)]
        kind = st.radio("Rose overlay", kinds, format_func=lambda k: f"{k.title()} rose", horizontal=True)
        style = st.selectbox("Basemap", list(BASEMAPS), index=0)
        default_pad = 30.0
        if len(results) > 1:
            lats = [x["point"]["lat"] for x in results]
            lons = [x["point"]["lon"] for x in results]
            default_pad = float(np.clip(max(np.ptp(lats), np.ptp(lons)) * 111 * 0.35, 10, 500))
        pad_km = st.slider("Margin around points (km)", 2.0, 500.0, round(default_pad), step=1.0)
        rose_size = st.slider("Rose size", 0.08, 0.40, 0.22 if len(results) == 1 else 0.16, step=0.01)
        opacity = st.slider("Rose opacity", 0.3, 1.0, 0.9, step=0.05)
        show_grid_m = st.checkbox("Show grid cells (not in legend)", False)
        title = st.text_input("Map title", f"{kind.title()} rose at selected location{'s' if len(results) > 1 else ''}")
        dpi = st.select_slider("Export resolution (dpi)", [150, 200, 300, 400], value=300)

    with fig_col:
        with st.spinner("Drawing map…"):
            figm = make_map_figure(results, grids, kind, style, rose_size, pad_km, title,
                                   mpl_cmap(wind_scale if kind == "wind" else wave_scale), show_grid_m, opacity)
            pdf = io.BytesIO()
            figm.savefig(pdf, format="pdf", bbox_inches="tight", facecolor="white")
            map_png = fig_to_png(figm, dpi=dpi)
        st.image(map_png, width="stretch")
        d1, d2, d3 = st.columns(3)
        d1.download_button("🖼️ Map PNG", map_png, f"{kind}_rose_map.png", "image/png", type="primary", width="stretch")
        d2.download_button("📄 Map PDF", pdf.getvalue(), f"{kind}_rose_map.pdf", "application/pdf", width="stretch")
        export_map = make_folium_map(grids, ss.points, show_grid=False,
                                     center=[float(np.mean([p['lat'] for p in ss.points])),
                                             float(np.mean([((p['lon'] + 180) % 360) - 180 for p in ss.points]))], zoom=7)
        d3.download_button("🌐 Interactive HTML map", export_map.get_root().render().encode(),
                           "selected_points_map.html", "text/html", width="stretch")
