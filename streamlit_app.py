"""
NetCDF Wind & Wave Rose Explorer — Streamlit app
------------------------------------------------
Workflow (follows the notebook):
 1. Load NetCDF file(s): wind (u/v) and wave (Hs + direction). Same or separate files.
 2. Inspect metadata, dimensions and variables.
 3. Detect lat/lon and show the grid points on an interactive map.
 4. Click the map (or type coordinates) to select one or more points → nearest grid cell.
 5. Convert U/V into wind speed and direction (meteorological "coming FROM").
 6. Interactive wind rose & wave rose + frequency tables.
 7. Location map whose legend lists ONLY the selected points.
 8. Download Excel (time series + rose tables + rose images), PNGs and an HTML map.

Run:  streamlit run app.py
"""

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


def plotly_location_map(points, grids, show_grid):
    fig = go.Figure()
    if show_grid:
        for key, g in grids.items():
            pts = g["points"]
            if len(pts) > 5000:
                pts = pts.sample(5000, random_state=1)
            fig.add_trace(go.Scattermap(
                lat=pts["latitude"], lon=pts["lon_map"], mode="markers",
                marker=dict(size=4, color="#2878B5" if key == "wind" else "#14a39a", opacity=0.35),
                hoverinfo="skip", showlegend=False))  # grid NOT in legend
    for p in points:
        fig.add_trace(go.Scattermap(
            lat=[p["lat"]], lon=[((p["lon"] + 180) % 360) - 180], mode="markers+text",
            marker=dict(size=16, color=p["color"]), text=[p["name"]], textposition="top right",
            textfont=dict(size=13, color="#111"),
            name=f"{p['name']} ({p['lat']:.4f}, {p['lon']:.4f})",
            hovertemplate=f"<b>{p['name']}</b><br>Lat %{{lat:.4f}}<br>Lon %{{lon:.4f}}<extra></extra>"))
    lats = [p["lat"] for p in points]
    lons = [((p["lon"] + 180) % 360) - 180 for p in points]
    center = dict(lat=float(np.mean(lats)), lon=float(np.mean(lons)))
    span = max(np.ptp(lats) if len(lats) > 1 else 0, np.ptp(lons) if len(lons) > 1 else 0)
    zoom = 7 if span == 0 else float(np.clip(8 - np.log2(span + 1e-6), 2, 11))
    fig.update_layout(
        map=dict(style="open-street-map", center=center, zoom=zoom),
        height=620, margin=dict(l=0, r=0, t=40, b=0),
        title="Location of selected points",
        legend=dict(title="Selected points", bgcolor="rgba(255,255,255,0.9)", x=0.01, y=0.01,
                    xanchor="left", yanchor="bottom", bordercolor="#999", borderwidth=1),
    )
    return fig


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
# Session state
# ----------------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("points", [])
ss.setdefault("last_click", None)
ss.setdefault("point_counter", 0)


def add_point(lat, lon, grids, mode):
    if mode == "Single point (replace)":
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
    # the map marker sits on the wind grid cell if available, else the wave cell
    ref = p.get("wind") or p.get("wave")
    p["lat"], p["lon"] = ref["lat"], ref["lon"]
    ss.points.append(p)


# ----------------------------------------------------------------------------------
# UI — sidebar: data input
# ----------------------------------------------------------------------------------
st.title("🌊 NetCDF Wind & Wave Rose Explorer")
st.caption("Load NetCDF → see grid points on the map → pick point(s) → U/V to speed & direction → "
           "wind/wave roses → Excel & map export.")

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
            cfg["wind_dir_conv"] = st.radio("Source direction convention", ["from", "to"], horizontal=True,
                                            key="wdc")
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
if same_file and "wave" in grids:  # one grid is enough when both come from the same file
    grids = {"wind": grids["wind"]}

# ----------------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------------
tab_info, tab_map, tab_series, tab_rose, tab_loc, tab_export = st.tabs(
    ["📄 File info", "🗺️ Select point", "📈 Time series", "🌹 Roses", "📍 Location map", "⬇️ Export"])

# ---- File info ----------------------------------------------------------------------
with tab_info:
    for key, ds in datasets.items():
        if same_file and key == "wave":
            break
        with st.expander(f"{'Wind + wave' if same_file else key.title()} file — {Path(paths[key]).name}", expanded=True):
            c1, c2 = st.columns(2)
            c1.markdown("**Dimensions**")
            c1.dataframe(pd.DataFrame({"size": dict(ds.sizes)}), width="stretch")
            g = grids.get(key, grids["wind"])
            c2.markdown("**Spatial coverage**")
            c2.dataframe(pd.DataFrame({
                "value": [g["lat"], g["lon"], f"{g['points'].latitude.min():.4f} → {g['points'].latitude.max():.4f}",
                          f"{g['points'].longitude.min():.4f} → {g['points'].longitude.max():.4f}",
                          f"{len(g['points']):,}"]},
                index=["lat name", "lon name", "lat range", "lon range", "grid cells"]), width="stretch")
            st.markdown("**Data variables**")
            st.dataframe(pd.DataFrame([{
                "variable": n, "dims": ", ".join(da.dims), "shape": str(da.shape),
                "units": da.attrs.get("units", ""), "long_name": da.attrs.get("long_name", "")}
                for n, da in ds.data_vars.items()]), width="stretch", hide_index=True)
            if ds.attrs:
                st.markdown("**Global attributes**")
                st.json({k: str(v) for k, v in ds.attrs.items()}, expanded=False)

# ---- Map selection ------------------------------------------------------------------
with tab_map:
    c1, c2, c3, c4 = st.columns([1.4, 1, 1, 1])
    sel_mode = c1.radio("Click mode", ["Single point (replace)", "Multiple points (add)"], horizontal=True)
    show_grid = c2.checkbox("Show grid points", True)
    max_pts = c3.number_input("Max grid points drawn", 200, 20000, 2000, step=500)
    if c4.button("🗑️ Clear all points", width="stretch"):
        ss.points = []
        st.rerun()

    m = make_folium_map(grids, ss.points, show_grid=show_grid, max_pts=int(max_pts))
    out = st_folium(m, height=560, use_container_width=True,
                    returned_objects=["last_clicked", "last_object_clicked"], key="selmap")

    click = None
    if out:
        click = out.get("last_clicked") or None
        obj = out.get("last_object_clicked")
        if obj and (click is None):
            click = obj
    if click and click.get("lat") is not None:
        sig = (round(click["lat"], 7), round(click["lng"], 7))
        if sig != ss.last_click:
            ss.last_click = sig
            add_point(click["lat"], click["lng"], grids, sel_mode)
            st.rerun()

    with st.expander("➕ Or add a point by coordinates"):
        a, b, c = st.columns([1, 1, 1])
        mlat = a.number_input("Latitude", -90.0, 90.0, float(grids["wind" if "wind" in grids else "wave"]["points"].latitude.mean()), format="%.5f")
        mlon = b.number_input("Longitude", -180.0, 360.0, float(grids["wind" if "wind" in grids else "wave"]["points"].longitude.mean()), format="%.5f")
        c.write("")
        if c.button("Add point", width="stretch"):
            add_point(mlat, mlon, grids, sel_mode)
            st.rerun()

    if ss.points:
        st.markdown("#### Selected points")
        for idx, p in enumerate(list(ss.points)):
            cols = st.columns([0.4, 3, 3, 0.8])
            cols[0].markdown(f"<div style='width:18px;height:18px;border-radius:50%;background:{p['color']};"
                             f"border:2px solid #333;margin-top:8px'></div>", unsafe_allow_html=True)
            w = p.get("wind")
            wv = p.get("wave")
            cols[1].markdown(f"**{p['name']}** · clicked {p['click_lat']:.4f}, {p['click_lon']:.4f}"
                             + (f"  \n💨 grid {w['lat']:.4f}, {w['lon']:.4f} · (j,i)=({w['grid_j']},{w['grid_i']}) · {w['dist_km']:.2f} km" if w else ""))
            cols[2].markdown(f"&nbsp;  \n🌊 grid {wv['lat']:.4f}, {wv['lon']:.4f} · (j,i)=({wv['grid_j']},{wv['grid_i']}) · {wv['dist_km']:.2f} km"
                             if wv else ("&nbsp;  \n🌊 same cell as wind" if same_file else ""))
            if cols[3].button("Remove", key=f"rm_{p['name']}"):
                ss.points.pop(idx)
                st.rerun()
    else:
        st.info("Click anywhere on the map: the nearest NetCDF grid cell will be selected.")

if not ss.points:
    for t in (tab_series, tab_rose, tab_loc, tab_export):
        with t:
            st.info("Select at least one point on the **🗺️ Select point** tab first.")
    st.stop()


# ----------------------------------------------------------------------------------
# Extraction & calculations (cached per point)
# ----------------------------------------------------------------------------------
@st.cache_data(show_spinner="Extracting data at the selected point…")
def compute_point(p_key, wind_cfg, wave_cfg, path_wind, path_wave, wind_cell, wave_cell, sd_wind, sd_wave):
    frames, notes = [], []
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
        ts = compute_point(
            p["name"] + str(p["click_lat"]) + str(p["click_lon"]), wind_cfg, wave_cfg,
            paths.get("wind"), paths.get("wave"), wcell, vcell,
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


# ---- Time series ------------------------------------------------------------------
with tab_series:
    names = [r["name"] for r in results]
    pick = st.selectbox("Point", names, key="ts_pick")
    r = next(x for x in results if x["name"] == pick)
    ts = r["timeseries"]
    st.caption(f"{len(ts):,} time steps · {ts.index.min()} → {ts.index.max()}")
    stats = ts.describe(percentiles=[.05, .25, .5, .75, .95]).T
    st.dataframe(stats.style.format("{:.3f}"), width="stretch")

    plots = [("wind_speed (m/s)", "Wind speed (m/s)", "wind_dir_from (deg)"),
             ("wave_Hs (m)", "Significant wave height (m)", "wave_dir_from (deg)")]
    for col, label, dcol in plots:
        if col not in ts:
            continue
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ts.index, y=ts[col], name=label, line=dict(width=1, color=r["point"]["color"])))
        fig.add_trace(go.Scatter(x=ts.index, y=ts[dcol], name="Direction from (°)", yaxis="y2", mode="markers",
                                 marker=dict(size=2, color="#888"), visible="legendonly"))
        fig.update_layout(title=f"{label} — {pick}", height=360, hovermode="x unified",
                          yaxis=dict(title=label), yaxis2=dict(title="Direction (°)", overlaying="y", side="right",
                                                               range=[0, 360], showgrid=False),
                          legend=dict(orientation="h", y=1.12), margin=dict(t=70, b=30))
        fig.update_xaxes(rangeslider_visible=True)
        st.plotly_chart(fig, width="stretch")
    with st.expander("Data table"):
        st.dataframe(ts, width="stretch")

# ---- Roses --------------------------------------------------------------------------
with tab_rose:
    pick = st.selectbox("Point", [r["name"] for r in results], key="rose_pick")
    r = next(x for x in results if x["name"] == pick)
    c1, c2 = st.columns(2)
    for col, kind, scale, cmap in ((c1, "wind", wind_scale, wind_scale), (c2, "wave", wave_scale, wave_scale)):
        tab = r.get(f"{kind}_table")
        with col:
            if tab is None:
                st.info(f"No {kind} data for this point.")
                continue
            st.plotly_chart(plotly_rose(tab, site_title(kind.title(), r["point"]), scale), width="stretch")
            st.caption(f"N = {r[f'{kind}_n']:,} valid samples · direction = coming FROM · {nsector} sectors")
            with st.expander(f"{kind.title()} frequency table (%)"):
                st.dataframe(tab.style.format("{:.2f}").background_gradient(cmap="Blues", subset=["Total %"]),
                             width="stretch")

# ---- Location map -------------------------------------------------------------------
with tab_loc:
    st.markdown("Interactive map whose legend lists **only the selected points**. "
                "Use the 📷 camera icon (top-right of the map) to save it as PNG.")
    show_grid_loc = st.checkbox("Show grid points in the background (not in legend)", False)
    fig_loc = plotly_location_map(ss.points, grids, show_grid_loc)
    st.plotly_chart(fig_loc, width="stretch",
                    config={"toImageButtonOptions": {"format": "png", "filename": "selected_points_map", "scale": 3}})
    loc_df = pd.DataFrame([{"Point": p["name"], "Latitude": round(p["lat"], 5), "Longitude": round(p["lon"], 5)} for p in ss.points])
    st.dataframe(loc_df, hide_index=True, width="stretch")

# ---- Export -------------------------------------------------------------------------
with tab_export:
    st.markdown("### Downloads")
    with st.spinner("Preparing files…"):
        for r in results:
            for kind, cmap in (("wind", wind_scale.lower() if wind_scale.lower() in plt.colormaps() else "viridis"),
                               ("wave", wave_scale.lower() if wave_scale.lower() in plt.colormaps() else "Blues")):
                if r.get(f"{kind}_table") is not None:
                    cm = {"blues": "Blues", "ylgnbu": "YlGnBu"}.get(cmap.lower(), cmap)
                    r[f"{kind}_png"] = matplotlib_rose_png(r[f"{kind}_table"], site_title(kind.title(), r["point"]), cm)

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
        xlsx = build_excel(results, meta)

    tag = "_".join(r["name"] for r in results)
    st.download_button("📊 Excel — time series, rose tables & rose images", xlsx,
                       file_name=f"wind_wave_rose_{tag}.xlsx", type="primary",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.caption("Sheets: Points · <P>_timeseries (U, V, speed, direction, Hs, wave direction) · "
               "<P>_wind_rose / <P>_wave_rose (frequency % with the rose image).")

    export_map = make_folium_map(grids, ss.points, show_grid=False,
                                 center=[float(np.mean([p['lat'] for p in ss.points])),
                                         float(np.mean([((p['lon'] + 180) % 360) - 180 for p in ss.points]))], zoom=7)
    st.download_button("🗺️ Interactive HTML map (selected points only)", export_map.get_root().render().encode(),
                       file_name="selected_points_map.html", mime="text/html")

    st.markdown("#### Rose images (PNG)")
    for r in results:
        cols = st.columns(2)
        for col, kind in zip(cols, ("wind", "wave")):
            png = r.get(f"{kind}_png")
            if png:
                col.image(png, caption=site_title(kind.title(), r["point"]), width="stretch")
                col.download_button(f"Download {kind} rose {r['name']}", png,
                                    file_name=f"{kind}_rose_{r['name']}_{r['point']['lat']:.4f}_{r['point']['lon']:.4f}.png",
                                    mime="image/png", key=f"dl_{kind}_{r['name']}")
        csv = r["timeseries"].to_csv().encode()
        st.download_button(f"CSV time series {r['name']}", csv, file_name=f"timeseries_{r['name']}.csv",
                           mime="text/csv", key=f"csv_{r['name']}")"""
NetCDF Wind & Wave Rose Explorer — Streamlit app
------------------------------------------------
Workflow (follows the notebook):
 1. Load NetCDF file(s): wind (u/v) and wave (Hs + direction). Same or separate files.
 2. Inspect metadata, dimensions and variables.
 3. Detect lat/lon and show the grid points on an interactive map.
 4. Click the map (or type coordinates) to select one or more points → nearest grid cell.
 5. Convert U/V into wind speed and direction (meteorological "coming FROM").
 6. Interactive wind rose & wave rose + frequency tables.
 7. Location map whose legend lists ONLY the selected points.
 8. Download Excel (time series + rose tables + rose images), PNGs and an HTML map.

Run:  streamlit run app.py
"""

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


def plotly_location_map(points, grids, show_grid):
    fig = go.Figure()
    if show_grid:
        for key, g in grids.items():
            pts = g["points"]
            if len(pts) > 5000:
                pts = pts.sample(5000, random_state=1)
            fig.add_trace(go.Scattermap(
                lat=pts["latitude"], lon=pts["lon_map"], mode="markers",
                marker=dict(size=4, color="#2878B5" if key == "wind" else "#14a39a", opacity=0.35),
                hoverinfo="skip", showlegend=False))  # grid NOT in legend
    for p in points:
        fig.add_trace(go.Scattermap(
            lat=[p["lat"]], lon=[((p["lon"] + 180) % 360) - 180], mode="markers+text",
            marker=dict(size=16, color=p["color"]), text=[p["name"]], textposition="top right",
            textfont=dict(size=13, color="#111"),
            name=f"{p['name']} ({p['lat']:.4f}, {p['lon']:.4f})",
            hovertemplate=f"<b>{p['name']}</b><br>Lat %{{lat:.4f}}<br>Lon %{{lon:.4f}}<extra></extra>"))
    lats = [p["lat"] for p in points]
    lons = [((p["lon"] + 180) % 360) - 180 for p in points]
    center = dict(lat=float(np.mean(lats)), lon=float(np.mean(lons)))
    span = max(np.ptp(lats) if len(lats) > 1 else 0, np.ptp(lons) if len(lons) > 1 else 0)
    zoom = 7 if span == 0 else float(np.clip(8 - np.log2(span + 1e-6), 2, 11))
    fig.update_layout(
        map=dict(style="open-street-map", center=center, zoom=zoom),
        height=620, margin=dict(l=0, r=0, t=40, b=0),
        title="Location of selected points",
        legend=dict(title="Selected points", bgcolor="rgba(255,255,255,0.9)", x=0.01, y=0.01,
                    xanchor="left", yanchor="bottom", bordercolor="#999", borderwidth=1),
    )
    return fig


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
# Session state
# ----------------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("points", [])
ss.setdefault("last_click", None)
ss.setdefault("point_counter", 0)


def add_point(lat, lon, grids, mode):
    if mode == "Single point (replace)":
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
    # the map marker sits on the wind grid cell if available, else the wave cell
    ref = p.get("wind") or p.get("wave")
    p["lat"], p["lon"] = ref["lat"], ref["lon"]
    ss.points.append(p)


# ----------------------------------------------------------------------------------
# UI — sidebar: data input
# ----------------------------------------------------------------------------------
st.title("🌊 NetCDF Wind & Wave Rose Explorer")
st.caption("Load NetCDF → see grid points on the map → pick point(s) → U/V to speed & direction → "
           "wind/wave roses → Excel & map export.")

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
            cfg["wind_dir_conv"] = st.radio("Source direction convention", ["from", "to"], horizontal=True,
                                            key="wdc")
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
if same_file and "wave" in grids:  # one grid is enough when both come from the same file
    grids = {"wind": grids["wind"]}

# ----------------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------------
tab_info, tab_map, tab_series, tab_rose, tab_loc, tab_export = st.tabs(
    ["📄 File info", "🗺️ Select point", "📈 Time series", "🌹 Roses", "📍 Location map", "⬇️ Export"])

# ---- File info ----------------------------------------------------------------------
with tab_info:
    for key, ds in datasets.items():
        if same_file and key == "wave":
            break
        with st.expander(f"{'Wind + wave' if same_file else key.title()} file — {Path(paths[key]).name}", expanded=True):
            c1, c2 = st.columns(2)
            c1.markdown("**Dimensions**")
            c1.dataframe(pd.DataFrame({"size": dict(ds.sizes)}), width="stretch")
            g = grids.get(key, grids["wind"])
            c2.markdown("**Spatial coverage**")
            c2.dataframe(pd.DataFrame({
                "value": [g["lat"], g["lon"], f"{g['points'].latitude.min():.4f} → {g['points'].latitude.max():.4f}",
                          f"{g['points'].longitude.min():.4f} → {g['points'].longitude.max():.4f}",
                          f"{len(g['points']):,}"]},
                index=["lat name", "lon name", "lat range", "lon range", "grid cells"]), width="stretch")
            st.markdown("**Data variables**")
            st.dataframe(pd.DataFrame([{
                "variable": n, "dims": ", ".join(da.dims), "shape": str(da.shape),
                "units": da.attrs.get("units", ""), "long_name": da.attrs.get("long_name", "")}
                for n, da in ds.data_vars.items()]), width="stretch", hide_index=True)
            if ds.attrs:
                st.markdown("**Global attributes**")
                st.json({k: str(v) for k, v in ds.attrs.items()}, expanded=False)

# ---- Map selection ------------------------------------------------------------------
with tab_map:
    c1, c2, c3, c4 = st.columns([1.4, 1, 1, 1])
    sel_mode = c1.radio("Click mode", ["Single point (replace)", "Multiple points (add)"], horizontal=True)
    show_grid = c2.checkbox("Show grid points", True)
    max_pts = c3.number_input("Max grid points drawn", 200, 20000, 2000, step=500)
    if c4.button("🗑️ Clear all points", width="stretch"):
        ss.points = []
        st.rerun()

    m = make_folium_map(grids, ss.points, show_grid=show_grid, max_pts=int(max_pts))
    out = st_folium(m, height=560, use_container_width=True,
                    returned_objects=["last_clicked", "last_object_clicked"], key="selmap")

    click = None
    if out:
        click = out.get("last_clicked") or None
        obj = out.get("last_object_clicked")
        if obj and (click is None):
            click = obj
    if click and click.get("lat") is not None:
        sig = (round(click["lat"], 7), round(click["lng"], 7))
        if sig != ss.last_click:
            ss.last_click = sig
            add_point(click["lat"], click["lng"], grids, sel_mode)
            st.rerun()

    with st.expander("➕ Or add a point by coordinates"):
        a, b, c = st.columns([1, 1, 1])
        mlat = a.number_input("Latitude", -90.0, 90.0, float(grids["wind" if "wind" in grids else "wave"]["points"].latitude.mean()), format="%.5f")
        mlon = b.number_input("Longitude", -180.0, 360.0, float(grids["wind" if "wind" in grids else "wave"]["points"].longitude.mean()), format="%.5f")
        c.write("")
        if c.button("Add point", width="stretch"):
            add_point(mlat, mlon, grids, sel_mode)
            st.rerun()

    if ss.points:
        st.markdown("#### Selected points")
        for idx, p in enumerate(list(ss.points)):
            cols = st.columns([0.4, 3, 3, 0.8])
            cols[0].markdown(f"<div style='width:18px;height:18px;border-radius:50%;background:{p['color']};"
                             f"border:2px solid #333;margin-top:8px'></div>", unsafe_allow_html=True)
            w = p.get("wind")
            wv = p.get("wave")
            cols[1].markdown(f"**{p['name']}** · clicked {p['click_lat']:.4f}, {p['click_lon']:.4f}"
                             + (f"  \n💨 grid {w['lat']:.4f}, {w['lon']:.4f} · (j,i)=({w['grid_j']},{w['grid_i']}) · {w['dist_km']:.2f} km" if w else ""))
            cols[2].markdown(f"&nbsp;  \n🌊 grid {wv['lat']:.4f}, {wv['lon']:.4f} · (j,i)=({wv['grid_j']},{wv['grid_i']}) · {wv['dist_km']:.2f} km"
                             if wv else ("&nbsp;  \n🌊 same cell as wind" if same_file else ""))
            if cols[3].button("Remove", key=f"rm_{p['name']}"):
                ss.points.pop(idx)
                st.rerun()
    else:
        st.info("Click anywhere on the map: the nearest NetCDF grid cell will be selected.")

if not ss.points:
    for t in (tab_series, tab_rose, tab_loc, tab_export):
        with t:
            st.info("Select at least one point on the **🗺️ Select point** tab first.")
    st.stop()


# ----------------------------------------------------------------------------------
# Extraction & calculations (cached per point)
# ----------------------------------------------------------------------------------
@st.cache_data(show_spinner="Extracting data at the selected point…")
def compute_point(p_key, wind_cfg, wave_cfg, path_wind, path_wave, wind_cell, wave_cell, sd_wind, sd_wave):
    frames, notes = [], []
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
        ts = compute_point(
            p["name"] + str(p["click_lat"]) + str(p["click_lon"]), wind_cfg, wave_cfg,
            paths.get("wind"), paths.get("wave"), wcell, vcell,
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


# ---- Time series ------------------------------------------------------------------
with tab_series:
    names = [r["name"] for r in results]
    pick = st.selectbox("Point", names, key="ts_pick")
    r = next(x for x in results if x["name"] == pick)
    ts = r["timeseries"]
    st.caption(f"{len(ts):,} time steps · {ts.index.min()} → {ts.index.max()}")
    stats = ts.describe(percentiles=[.05, .25, .5, .75, .95]).T
    st.dataframe(stats.style.format("{:.3f}"), width="stretch")

    plots = [("wind_speed (m/s)", "Wind speed (m/s)", "wind_dir_from (deg)"),
             ("wave_Hs (m)", "Significant wave height (m)", "wave_dir_from (deg)")]
    for col, label, dcol in plots:
        if col not in ts:
            continue
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ts.index, y=ts[col], name=label, line=dict(width=1, color=r["point"]["color"])))
        fig.add_trace(go.Scatter(x=ts.index, y=ts[dcol], name="Direction from (°)", yaxis="y2", mode="markers",
                                 marker=dict(size=2, color="#888"), visible="legendonly"))
        fig.update_layout(title=f"{label} — {pick}", height=360, hovermode="x unified",
                          yaxis=dict(title=label), yaxis2=dict(title="Direction (°)", overlaying="y", side="right",
                                                               range=[0, 360], showgrid=False),
                          legend=dict(orientation="h", y=1.12), margin=dict(t=70, b=30))
        fig.update_xaxes(rangeslider_visible=True)
        st.plotly_chart(fig, width="stretch")
    with st.expander("Data table"):
        st.dataframe(ts, width="stretch")

# ---- Roses --------------------------------------------------------------------------
with tab_rose:
    pick = st.selectbox("Point", [r["name"] for r in results], key="rose_pick")
    r = next(x for x in results if x["name"] == pick)
    c1, c2 = st.columns(2)
    for col, kind, scale, cmap in ((c1, "wind", wind_scale, wind_scale), (c2, "wave", wave_scale, wave_scale)):
        tab = r.get(f"{kind}_table")
        with col:
            if tab is None:
                st.info(f"No {kind} data for this point.")
                continue
            st.plotly_chart(plotly_rose(tab, site_title(kind.title(), r["point"]), scale), width="stretch")
            st.caption(f"N = {r[f'{kind}_n']:,} valid samples · direction = coming FROM · {nsector} sectors")
            with st.expander(f"{kind.title()} frequency table (%)"):
                st.dataframe(tab.style.format("{:.2f}").background_gradient(cmap="Blues", subset=["Total %"]),
                             width="stretch")

# ---- Location map -------------------------------------------------------------------
with tab_loc:
    st.markdown("Interactive map whose legend lists **only the selected points**. "
                "Use the 📷 camera icon (top-right of the map) to save it as PNG.")
    show_grid_loc = st.checkbox("Show grid points in the background (not in legend)", False)
    fig_loc = plotly_location_map(ss.points, grids, show_grid_loc)
    st.plotly_chart(fig_loc, width="stretch",
                    config={"toImageButtonOptions": {"format": "png", "filename": "selected_points_map", "scale": 3}})
    loc_df = pd.DataFrame([{"Point": p["name"], "Latitude": round(p["lat"], 5), "Longitude": round(p["lon"], 5)} for p in ss.points])
    st.dataframe(loc_df, hide_index=True, width="stretch")

# ---- Export -------------------------------------------------------------------------
with tab_export:
    st.markdown("### Downloads")
    with st.spinner("Preparing files…"):
        for r in results:
            for kind, cmap in (("wind", wind_scale.lower() if wind_scale.lower() in plt.colormaps() else "viridis"),
                               ("wave", wave_scale.lower() if wave_scale.lower() in plt.colormaps() else "Blues")):
                if r.get(f"{kind}_table") is not None:
                    cm = {"blues": "Blues", "ylgnbu": "YlGnBu"}.get(cmap.lower(), cmap)
                    r[f"{kind}_png"] = matplotlib_rose_png(r[f"{kind}_table"], site_title(kind.title(), r["point"]), cm)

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
        xlsx = build_excel(results, meta)

    tag = "_".join(r["name"] for r in results)
    st.download_button("📊 Excel — time series, rose tables & rose images", xlsx,
                       file_name=f"wind_wave_rose_{tag}.xlsx", type="primary",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.caption("Sheets: Points · <P>_timeseries (U, V, speed, direction, Hs, wave direction) · "
               "<P>_wind_rose / <P>_wave_rose (frequency % with the rose image).")

    export_map = make_folium_map(grids, ss.points, show_grid=False,
                                 center=[float(np.mean([p['lat'] for p in ss.points])),
                                         float(np.mean([((p['lon'] + 180) % 360) - 180 for p in ss.points]))], zoom=7)
    st.download_button("🗺️ Interactive HTML map (selected points only)", export_map.get_root().render().encode(),
                       file_name="selected_points_map.html", mime="text/html")

    st.markdown("#### Rose images (PNG)")
    for r in results:
        cols = st.columns(2)
        for col, kind in zip(cols, ("wind", "wave")):
            png = r.get(f"{kind}_png")
            if png:
                col.image(png, caption=site_title(kind.title(), r["point"]), width="stretch")
                col.download_button(f"Download {kind} rose {r['name']}", png,
                                    file_name=f"{kind}_rose_{r['name']}_{r['point']['lat']:.4f}_{r['point']['lon']:.4f}.png",
                                    mime="image/png", key=f"dl_{kind}_{r['name']}")
        csv = r["timeseries"].to_csv().encode()
        st.download_button(f"CSV time series {r['name']}", csv, file_name=f"timeseries_{r['name']}.csv",
                           mime="text/csv", key=f"csv_{r['name']}")
