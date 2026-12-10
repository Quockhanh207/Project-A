# -*- coding: utf-8 -*-
"""
HỒ SƠ NĂNG LỰC (CV) – một trang duy nhất, Mục lục và Bộ lọc dữ liệu nằm ở thanh bên trái

Dữ liệu gốc: profile.json, education.json, skills.csv, projects.csv, certifications.csv
(đặt cùng thư mục với file này; có thể nằm trong thư mục con "data/").

Hai dự án mới nằm trong chính dữ liệu gốc (projects.csv, skills.csv), nên xuất hiện ở mọi thống kê/biểu đồ:
    PRJ004  Bản đồ tương tác thời tiết Hà Nội   → mục "Chi tiết dự án" → tab Visualization (bản đồ chạy trực tiếp)
    PRJ005  Học máy dự đoán giá nhà             → mục "Chi tiết dự án" → tab Visualization (3 biểu đồ ML)
Kết quả ML được tính trước từ house_prices.csv và nằm sẵn trong code (biến ML_RESULTS) nên không cần file CSV nặng.

Chạy:
    pip install streamlit plotly pandas numpy matplotlib requests shapely
    streamlit run asm2.py

Bộ lọc dùng chung một bộ công cụ:
    - Chọn nhanh khoảng thời gian (nút bấm) + chọn ngày tùy ý
    - Danh sách nhiều lựa chọn có nút "Tất cả" / "Xóa" và bộ đếm đã chọn
    - Thẻ tóm tắt các bộ lọc đang áp dụng và nút "Đặt lại"
"""

import copy
import datetime as dt
import html
import json
import math
import re
import textwrap
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from plotly.subplots import make_subplots
from streamlit import config as _st_config

# Thư viện riêng của từng ứng dụng: thiếu thư viện nào thì chỉ ứng dụng đó báo lỗi, các ứng dụng khác vẫn chạy.
try:
    import requests
    from shapely.geometry import mapping, shape

    WEATHER_DEPS_OK = True
except ImportError:  # pragma: no cover
    WEATHER_DEPS_OK = False

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ML_DEPS_OK = True
except ImportError:  # pragma: no cover
    ML_DEPS_OK = False

# Chỉ được gọi st.set_page_config() một lần, ở lệnh Streamlit đầu tiên.
st.set_page_config(
    page_title="Hồ sơ năng lực",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================================================================== #
# BỘ CÔNG CỤ LỌC DÙNG CHUNG
# ================================================================== #
EXTRA_CSS = """
<style>
/* ---- Thẻ tóm tắt bộ lọc ---- */
.fchips { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0 4px; }
.fchip {
    background: #E6ECF4; color: #1F3A5F; border: 1px solid #C9D3E0; border-radius: 999px;
    padding: 2px 11px; font-size: 12.5px; line-height: 1.6;
}
.fchip b { font-weight: 600; }
.fchips-empty { color: #5B6B82; font-size: 12.5px; margin: 8px 0 4px; }
.fchips-title { color: #5B6B82; font-size: 12px; letter-spacing: .08em; text-transform: uppercase; margin-top: 6px; }
/* ---- Nút thao tác nhanh dưới ô chọn nhiều ---- */
div[class*="st-key-fa_"] button { min-height: 0; padding: 1px 6px; }
div[class*="st-key-fa_"] button p, div[class*="st-key-fa_"] [data-testid="stCaptionContainer"] { font-size: 12px; }
div[class*="st-key-fa_"] { margin-top: -10px; margin-bottom: 6px; }
/* ---- Thanh bên gọn hơn khi có nhiều khung lọc ---- */
section[data-testid="stSidebar"] div[data-testid="stExpander"] { background: #FFFFFF; }
</style>
"""
WIDE_CSS = "<style>.block-container { max-width: 1480px; }</style>"

# ---- Hiệu ứng chuyển động (tự tắt nếu hệ điều hành bật "giảm chuyển động") ----
ANIM_CSS = """
<style>
@keyframes fadeUp   { from { opacity: 0; transform: translateY(16px); } to { opacity: 1; transform: none; } }
@keyframes fadeDown { from { opacity: 0; transform: translateY(-14px); } to { opacity: 1; transform: none; } }
@keyframes slideIn  { from { opacity: 0; transform: translateX(-22px); } to { opacity: 1; transform: none; } }
@keyframes popIn    { from { opacity: 0; transform: scale(.88); } to { opacity: 1; transform: scale(1); } }
@keyframes growLine { from { background-size: 0% 2px; } to { background-size: 100% 2px; } }
@keyframes gradientShift { 0% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } 100% { background-position: 0% 50%; } }

/* Mỗi khối nội dung trượt nhẹ lên khi xuất hiện, lần lượt từng khối */
.stApp [data-testid="stMain"] [data-testid="stElementContainer"] { animation: fadeUp .6s cubic-bezier(.22,.61,.36,1) both; }
.stApp [data-testid="stMain"] [data-testid="stElementContainer"]:nth-child(2) { animation-delay: .05s; }
.stApp [data-testid="stMain"] [data-testid="stElementContainer"]:nth-child(3) { animation-delay: .10s; }
.stApp [data-testid="stMain"] [data-testid="stElementContainer"]:nth-child(4) { animation-delay: .15s; }
.stApp [data-testid="stMain"] [data-testid="stElementContainer"]:nth-child(5) { animation-delay: .20s; }
.stApp [data-testid="stMain"] [data-testid="stElementContainer"]:nth-child(n+6) { animation-delay: .25s; }
section[data-testid="stSidebar"] [data-testid="stElementContainer"] { animation: slideIn .5s ease both; }

/* Banner: gradient chuyển động + chữ trượt vào */
.cv-banner {
    background-size: 220% 220%; animation: fadeDown .7s ease both, gradientShift 14s ease infinite;
    box-shadow: 0 8px 24px rgba(20, 40, 75, .18);
}
.cv-banner-eyebrow { animation: slideIn .7s ease .15s both; }
.cv-banner-name    { animation: slideIn .7s ease .25s both; }
.cv-banner-title   { animation: slideIn .7s ease .35s both; }
.cv-banner-meta    { animation: slideIn .7s ease .45s both; }

/* Gạch chân tiêu đề mục chạy từ trái sang phải */
.stApp [data-testid="stHeading"] h2 {
    border-bottom: 2px solid #DDE3EC;
    background: linear-gradient(#1F3A5F, #1F3A5F) left bottom / 0% 2px no-repeat;
    background-origin: border-box; animation: growLine 1s ease .25s forwards;
}

/* Rê chuột: thẻ nổi lên, đổ bóng */
.kpi-card, div[data-testid="stMetric"], div[data-testid="stExpander"], div[data-testid="stVerticalBlockBorderWrapper"] {
    transition: transform .25s ease, box-shadow .25s ease, border-color .25s ease;
}
.kpi-card:hover, div[data-testid="stMetric"]:hover {
    transform: translateY(-4px); box-shadow: 0 10px 22px rgba(31, 58, 95, .16); border-color: #B7C4D6;
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"] .stButton):hover {
    box-shadow: 0 8px 20px rgba(31, 58, 95, .12);
}
div[data-testid="stExpander"]:hover { border-color: #1F3A5F; box-shadow: 0 4px 14px rgba(31, 58, 95, .10); }
.stButton > button, .stDownloadButton > button, .stLinkButton > a {
    transition: transform .18s ease, box-shadow .18s ease, background-color .2s ease, border-color .2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stLinkButton > a:hover {
    transform: translateY(-2px); box-shadow: 0 5px 12px rgba(31, 58, 95, .18);
}
.stButton > button:active { transform: translateY(0) scale(.98); }
.fchip { animation: popIn .35s ease both; }
button[role="tab"] { transition: color .2s ease, background .2s ease; }
button[role="tab"]:hover { background: #E6ECF4; }
[data-baseweb="tab-highlight"] { transition: all .3s ease; }
.js-plotly-plot, .stPlotlyChart { animation: fadeIn .8s ease both; }
@keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
div[role="dialog"] { animation: popIn .3s ease both; }

@media (prefers-reduced-motion: reduce) {
    .stApp *, .stApp *::before, .stApp *::after { animation: none !important; transition: none !important; }
}
</style>
"""


def reset_state(*keys, prefixes=()):
    """Đưa các widget lọc về giá trị mặc định (dùng làm callback cho nút 'Đặt lại')."""
    for k in list(st.session_state.keys()):
        if k in keys or (isinstance(k, str) and any(k.startswith(p) for p in prefixes)):
            del st.session_state[k]


def _set_state(key, value):
    st.session_state[key] = value


def pick_one(label, options, key, *, default=None, container=None, on_change=None, help=None):
    """Chọn một mục bằng các nút bấm (st.pills); tự chuyển sang radio nếu Streamlit quá cũ."""
    c = container if container is not None else st
    options = list(options)
    default = options[0] if default is None else default
    if hasattr(c, "pills"):
        return c.pills(label, options, selection_mode="single", default=default, key=key,
                       on_change=on_change, help=help, label_visibility="collapsed")
    return c.radio(label, options, index=options.index(default), key=key, horizontal=True,
                   on_change=on_change, help=help, label_visibility="collapsed")


def smart_multiselect(label, options, key, *, container=None, default=None, placeholder="Tất cả",
                      help=None, disabled=False, empty_note="Chưa chọn = lấy tất cả"):
    """Ô chọn nhiều có thanh thao tác nhanh: nút 'Tất cả', nút 'Xóa' và bộ đếm số mục đã chọn."""
    c = container if container is not None else st
    options = list(options)
    kw = {"default": default} if default is not None else {}
    sel = c.multiselect(label, options, key=key, placeholder=placeholder, help=help,
                        disabled=disabled, **kw)
    with c.container(key=f"fa_{key}"):
        b1, b2, b3 = st.columns([1, 1, 2])
        b1.button("Tất cả", key=f"{key}__all", on_click=_set_state, args=(key, options),
                  disabled=disabled or not options or len(sel) == len(options), width="stretch")
        b2.button("Xóa", key=f"{key}__none", on_click=_set_state, args=(key, []),
                  disabled=disabled or not sel, width="stretch")
        b3.caption(f"Đã chọn {len(sel)}/{len(options)}" if sel else empty_note)
    return sel


def date_range_filter(label, key, dmin, dmax, presets, *, container=None, help=None):
    """Bộ chọn khoảng ngày: hàng nút chọn nhanh (presets) + ô nhập ngày tùy ý.

    presets: dict {tên nút: (ngày bắt đầu, ngày kết thúc)}. Bấm nút sẽ cập nhật ô ngày;
    sửa tay ô ngày thì nút tự chuyển sang 'Tùy chọn'.
    """
    c = container if container is not None else st
    pk = f"{key}__preset"
    names = list(presets) + ["Tùy chọn"]

    def _apply():
        chosen = st.session_state.get(pk)
        if chosen in presets:
            st.session_state[key] = tuple(presets[chosen])

    def _manual():
        st.session_state[pk] = "Tùy chọn"

    c.caption("Chọn nhanh")
    pick_one(f"{label} (chọn nhanh)", names, pk, default=names[0], container=c, on_change=_apply)
    return c.date_input(label, value=(dmin, dmax), min_value=dmin, max_value=dmax, key=key,
                        format="DD/MM/YYYY", on_change=_manual, help=help)


def render_chips(items):
    """HTML các thẻ 'Nhãn: giá trị' tóm tắt bộ lọc đang áp dụng. items: [(nhãn, giá trị | danh sách)]."""
    parts = []
    for lab, val in items:
        if val is None or (not isinstance(val, (int, float)) and len(val) == 0):
            continue
        txt = ", ".join(map(str, val)) if isinstance(val, (list, tuple, set)) else str(val)
        txt = txt if len(txt) <= 70 else txt[:67] + "…"
        parts.append(f'<span class="fchip"><b>{html.escape(str(lab))}</b>: {html.escape(txt)}</span>')
    if not parts:
        return '<div class="fchips-empty">Chưa áp dụng bộ lọc nào, đang hiển thị toàn bộ dữ liệu.</div>'
    return '<div class="fchips-title">Bộ lọc đang áp dụng</div><div class="fchips">' + "".join(parts) + "</div>"


def narrowed(selected, options):
    """True nếu người dùng đã thu hẹp lựa chọn (có chọn và chưa chọn hết)."""
    return bool(selected) and len(selected) < len(list(options))


# ================================================================== #
# ỨNG DỤNG 1: HỒ SƠ NĂNG LỰC (CV)  –  từ cv_dashboard.py
# ================================================================== #
# ------------------------------------------------------------------ #
# CẤU HÌNH CHUNG
# ------------------------------------------------------------------ #
# Đặt theme sáng, tông xanh navy. Nếu chưa có .streamlit/config.toml, theme này có hiệu lực từ lần tải
# lại trang kế tiếp (F5). Dùng file config.toml đi kèm để áp dụng ngay và ổn định.
try:
    for _k, _v in {"theme.base": "light", "theme.primaryColor": "#1F3A5F", "theme.backgroundColor": "#FFFFFF",
                   "theme.secondaryBackgroundColor": "#F3F5F8", "theme.textColor": "#1B2A41"}.items():
        _st_config.set_option(_k, _v)
except Exception:
    pass


# ------------------------------------------------------------------ #
# GIAO DIỆN: BẢNG MÀU + TEMPLATE PLOTLY + CSS
# ------------------------------------------------------------------ #
NAVY, TEAL, GOLD, SLATE, BURGUNDY, GREEN = (
    "#1F3A5F", "#2A7F9E", "#B08D57", "#7A8CA5", "#8C4B4B", "#4F7F5F",
)
PALETTE = [NAVY, TEAL, GOLD, SLATE, BURGUNDY, GREEN]

_tpl = copy.deepcopy(pio.templates["plotly_white"])
_tpl.layout.colorway = PALETTE
_tpl.layout.font = dict(family="Inter, Segoe UI, Arial, sans-serif", size=13, color="#1B2A41")
pio.templates["cv"] = _tpl
pio.templates.default = "cv"

HOVER_STYLE = dict(bgcolor="white", bordercolor="#C9D3E0", font_color="#1B2A41",
                   font_size=13, align="left")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Source+Serif+4:wght@500;600;700&display=swap');
.block-container { max-width: 1180px; padding-top: 2rem; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    font-family: 'Source Serif 4', Georgia, 'Times New Roman', serif !important;
    color: #1F3A5F; font-weight: 600;
}
.stApp [data-testid="stHeading"] h2 {
    border-bottom: 2px solid #1F3A5F; padding-bottom: .4rem; margin-bottom: 1rem;
}
section[data-testid="stSidebar"] { background: #F3F5F8; border-right: 1px solid #DDE3EC; }
div[data-testid="stMetric"] {
    background: #FFFFFF; border: 1px solid #DDE3EC; border-left: 3px solid #1F3A5F;
    border-radius: 4px; padding: 10px 14px;
}
div[data-testid="stMetricLabel"] p { color: #5B6B82; font-size: .85rem; }
.stButton > button { border-radius: 4px; font-weight: 500; }
.cv-banner {
    background: linear-gradient(135deg, #14284B 0%, #1F3A5F 100%); color: #FFFFFF;
    padding: 28px 34px; border-radius: 6px; margin-bottom: 18px;
}
.cv-banner-eyebrow { letter-spacing: .16em; font-size: 12px; color: #C9D3E0; text-transform: uppercase; }
.cv-banner-name { font-family: 'Source Serif 4', Georgia, serif; font-size: 34px; font-weight: 700; margin: 6px 0 2px; }
.cv-banner-title { font-size: 17px; color: #D9BE8C; font-weight: 500; }
.cv-banner-meta { font-size: 14px; color: #C9D3E0; margin-top: 6px; }
.kpi-card {
    background: #FFFFFF; border: 1px solid #DDE3EC; border-radius: 6px;
    padding: 16px 18px; margin-bottom: 14px; min-height: 168px;
    box-shadow: 0 1px 2px rgba(16, 24, 40, .05);
}
.kpi-chip {
    display: inline-block; font-size: 11px; letter-spacing: .08em; text-transform: uppercase;
    padding: 2px 8px; border-radius: 3px; color: #FFFFFF; font-weight: 600;
}
.kpi-label { font-weight: 600; margin-top: 10px; color: #1B2A41; }
.kpi-value { font-family: 'Source Serif 4', Georgia, serif; font-size: 34px; font-weight: 700; line-height: 1.2; }
.kpi-desc { color: #5B6B82; font-size: 13px; margin-top: 2px; }
.kpi-note { color: #1B2A41; font-size: 12.5px; margin-top: 8px; padding-top: 8px; border-top: 1px dashed #DDE3EC; }
.stApp [data-testid="stMain"], .stApp [data-testid="stAppViewContainer"] { scroll-behavior: smooth; }
.stApp [data-testid="stHeading"] { scroll-margin-top: 1rem; }
/* ---- Phông chữ ---- */
.stApp, .stApp p, .stApp label, .stApp li, .stApp button, .stApp input, .stApp textarea {
    font-family: 'Inter', 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
}
footer { visibility: hidden; }

/* ---- Màu nhấn thống nhất (navy) cho các widget ---- */
.stApp a { color: #1F5F8B; }
span[data-baseweb="tag"] { background-color: #1F3A5F !important; color: #FFFFFF !important; }
span[data-baseweb="tag"] span { color: #FFFFFF !important; }
div[data-baseweb="slider"] div[role="slider"] { background-color: #1F3A5F !important; }
[data-baseweb="tab-highlight"] { background-color: #1F3A5F !important; }
button[role="tab"][aria-selected="true"] { color: #1F3A5F !important; font-weight: 600; }
button[kind="primary"], button[data-testid="stBaseButton-primary"] {
    background-color: #1F3A5F !important; border-color: #1F3A5F !important; color: #FFFFFF !important;
}
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover { background-color: #14284B !important; }
button[kind="secondary"], button[data-testid="stBaseButton-secondary"] { border-color: #C9D3E0; color: #1B2A41; }
button[kind="secondary"]:hover, button[data-testid="stBaseButton-secondary"]:hover {
    border-color: #1F3A5F; color: #1F3A5F;
}

/* ---- Khung nội dung ---- */
div[data-testid="stExpander"] { border: 1px solid #DDE3EC; border-radius: 6px; background: #FFFFFF; }
div[data-testid="stExpander"] summary { font-weight: 600; color: #1F3A5F; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 6px; }
div[data-testid="stTabs"] button[role="tab"] { padding: 8px 18px; }

/* ---- Thanh bên: thương hiệu + mục lục ---- */
section[data-testid="stSidebar"] > div:first-child { padding-top: .5rem; }
.nav-title {
    font-size: 11px; letter-spacing: .16em; font-weight: 600; color: #5B6B82; text-transform: uppercase;
    margin: 14px 2px 6px;
}
/* ---- Mục lục: đầu mục, nút nhảy nhanh, nhóm, đường dẫn dọc có số thứ tự ---- */
.toc-head { display: flex; align-items: center; justify-content: space-between; margin: 0 2px 8px; }
.toc-head .nav-title { margin: 0; }
.toc-count {
    font-size: 11px; font-weight: 600; color: #1F3A5F; background: #E6ECF4; border: 1px solid #C9D3E0;
    border-radius: 999px; padding: 1px 10px;
}
.toc-quick { display: flex; gap: 6px; margin: 2px 0 10px; }
.toc-quick a {
    flex: 1; text-align: center; font-size: 12.5px; font-weight: 600; padding: 6px 8px; border-radius: 8px;
    background: #FFFFFF; border: 1px solid #C9D3E0; color: #1F3A5F !important; text-decoration: none !important;
    transition: background .18s ease, color .18s ease, border-color .18s ease, transform .18s ease, box-shadow .18s ease;
}
.toc-quick a:hover {
    background: #1F3A5F; border-color: #1F3A5F; color: #FFFFFF !important;
    transform: translateY(-1px); box-shadow: 0 4px 10px rgba(31, 58, 95, .22);
}
.nav-list {
    background: #FFFFFF; border: 1px solid #DDE3EC; border-radius: 10px; padding: 2px 8px 8px;
    box-shadow: 0 1px 2px rgba(16, 24, 40, .05);
}
.toc-group {
    display: flex; align-items: center; gap: 8px; margin: 12px 4px 4px;
    font-size: 10.5px; font-weight: 600; letter-spacing: .14em; text-transform: uppercase; color: #7A8CA5;
}
.toc-group::after { content: ""; flex: 1; height: 1px; background: #E3E8EF; }
.toc-items { position: relative; }
.toc-items::before {
    content: ""; position: absolute; left: 19px; top: 14px; bottom: 14px; width: 2px;
    background: #E3E8EF; border-radius: 2px;
}
.nav-list a {
    display: flex; align-items: center; gap: 10px; padding: 6px 8px; margin: 1px 0; border-radius: 8px;
    color: #1B2A41 !important; text-decoration: none !important; font-size: 13.5px; line-height: 1.3;
    transition: background .18s ease, color .18s ease, transform .18s ease;
}
.nav-list a .nav-num {
    position: relative; z-index: 1; flex: 0 0 24px; height: 24px; border-radius: 50%;
    display: inline-flex; align-items: center; justify-content: center;
    background: #FFFFFF; border: 2px solid #C9D3E0; color: #5B6B82;
    font-size: 11px; font-weight: 600; font-variant-numeric: tabular-nums;
    transition: background .18s ease, border-color .18s ease, color .18s ease, transform .18s ease;
}
.nav-list a:hover { background: #EEF2F8; color: #1F3A5F !important; transform: translateX(2px); }
.nav-list a:hover .nav-num { background: #1F3A5F; border-color: #1F3A5F; color: #FFFFFF; transform: scale(1.08); }
/* Chế độ "Từng mục": thanh tiến độ + danh sách nút */
.toc-progress { height: 6px; background: #E3E8EF; border-radius: 999px; overflow: hidden; margin: 2px 2px 4px; }
.toc-progress-bar { height: 100%; background: linear-gradient(90deg, #1F3A5F, #2A7F9E); border-radius: 999px; transition: width .4s ease; }
.toc-progress-label { font-size: 11.5px; color: #5B6B82; margin: 0 2px 8px; }
.st-key-nav {
    background: #FFFFFF; border: 1px solid #DDE3EC; border-radius: 10px; padding: 2px 8px 8px; gap: .15rem;
    box-shadow: 0 1px 2px rgba(16, 24, 40, .05);
}
.st-key-nav button {
    justify-content: flex-start; text-align: left; border: none; border-left: 3px solid transparent;
    border-radius: 8px; background: transparent; box-shadow: none; padding: 6px 10px; min-height: 0;
}
.st-key-nav button p { text-align: left; width: 100%; font-size: 13.5px; }
.st-key-nav button[kind="secondary"], .st-key-nav button[data-testid="stBaseButton-secondary"] { background: transparent; }
.st-key-nav button[kind="secondary"]:hover, .st-key-nav button[data-testid="stBaseButton-secondary"]:hover {
    background: #EEF2F8; border-left-color: #1F3A5F; transform: translateX(2px) !important; box-shadow: none !important;
}
.st-key-nav button[kind="primary"], .st-key-nav button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #14284B 0%, #1F3A5F 100%) !important; color: #FFFFFF !important;
    border-left-color: #D9BE8C !important; box-shadow: 0 3px 8px rgba(31, 58, 95, .25) !important;
}
.st-key-nav button[kind="primary"] p, .st-key-nav button[data-testid="stBaseButton-primary"] p { font-weight: 600; }
/* Căn trái chữ trong nút (ép mọi lớp bọc bên trong, vì mỗi bản Streamlit bọc nút một kiểu) */
.st-key-nav button, .st-key-nav button > div, .st-key-nav button [data-testid="stMarkdownContainer"],
.st-key-nav button p { justify-content: flex-start !important; text-align: left !important; }
.st-key-nav button > div, .st-key-nav button [data-testid="stMarkdownContainer"] { width: 100%; }
/* Nhãn nhóm không bị nút bên dưới đè: bỏ lề âm mà Streamlit đặt cho khối markdown, giữ nhãn nằm trên cùng */
.st-key-nav [data-testid="stElementContainer"]:has(.toc-group),
.st-key-nav [data-testid="stMarkdown"], .st-key-nav [data-testid="stMarkdownContainer"],
.st-key-nav .stMarkdown { margin-bottom: 0 !important; padding-bottom: 0 !important; }
.st-key-nav .toc-group { position: relative; z-index: 2; margin: 14px 4px 6px; padding-bottom: 2px; line-height: 1.4; }
.st-key-nav [data-testid="stElementContainer"]:has(.toc-group) { z-index: 2; position: relative; }
.st-key-nav [data-testid="stElementContainer"]:has(button) { margin-top: 0 !important; }

/* ---- Thanh bên: ẩn danh sách trang, Mục lục là phần chính ngay đầu thanh ---- */
[data-testid="stSidebarNav"], [data-testid="stSidebarNavItems"], [data-testid="stSidebarNavSeparator"] { display: none !important; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 1.25rem; }

/* ---- Chân trang ---- */
.cv-footer {
    margin-top: 2.5rem; padding-top: 12px; border-top: 1px solid #DDE3EC;
    color: #5B6B82; font-size: 12.5px; text-align: center;
}
</style>
"""
st.markdown(CSS + EXTRA_CSS + ANIM_CSS, unsafe_allow_html=True)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" if (BASE_DIR / "data" / "skills.csv").exists() else BASE_DIR

DATA_FILES = ["skills.csv", "projects.csv", "certifications.csv", "profile.json", "education.json"]


def data_signature(folder: Path) -> tuple:
    """Thời điểm sửa của 5 file dữ liệu. Làm khóa cache: file đổi -> dữ liệu và KPI tự tính lại."""
    return tuple((n, (folder / n).stat().st_mtime_ns if (folder / n).exists() else 0) for n in DATA_FILES)


SIG = data_signature(DATA_DIR)

# Mô tả cho từng nhóm kỹ năng (khớp với cột skill_category trong skills.csv)
GROUP_META = {
    "Programming Language": {
        "desc": "Ngôn ngữ lập trình dùng để thu thập, xử lý và tự động hóa các tác vụ dữ liệu.",
    },
    "Database & Query": {
        "desc": "Truy vấn, tổng hợp và quản lý dữ liệu trong cơ sở dữ liệu quan hệ.",
    },
    "Data Processing": {
        "desc": "Làm sạch, biến đổi và chuẩn hóa dữ liệu thô thành dữ liệu sẵn sàng phân tích.",
    },
    "Data Analysis": {
        "desc": "Khám phá dữ liệu, phân tích thống kê và tìm ra insight phục vụ ra quyết định.",
    },
    "Data Visualization": {
        "desc": "Xây dựng biểu đồ, mô hình đo lường và dashboard trực quan hóa dữ liệu.",
    },
    "Machine Learning": {
        "desc": "Huấn luyện, đánh giá và trực quan hóa mô hình học máy để dự đoán và phân loại.",
    },
}
DEFAULT_META = {"desc": "Nhóm kỹ năng chuyên môn."}

# Ánh xạ kỹ năng -> môn học (education.json) để lấy "điểm học tập".
# Đây là cách gán thủ công, bạn có thể chỉnh lại cho phù hợp.
SKILL_SUBJECTS = {
    "Python": ["Lập trình Python", "Nhập môn lập trình"],
    "SQL": ["SQL Cơ bản", "SQL Nâng cao"],
    "Pandas": ["Phân tích dữ liệu với Pandas"],
    "NumPy": ["Phân tích dữ liệu với NumPy"],
    "Power BI": ["Trực quan dữ liệu cơ bản", "Trực quan dữ liệu nâng cao"],
    "DAX": ["Trực quan dữ liệu nâng cao"],
    "Data Cleaning": ["Phân tích dữ liệu cơ bản", "Phân tích dữ liệu với Pandas"],
    "Statistical Analysis": ["Xác suất và thống kê", "Phân tích dữ liệu nâng cao"],
    "Exploratory Data Analysis (EDA)": ["Phân tích dữ liệu cơ bản", "Phân tích dữ liệu nâng cao"],
    "Dashboard Design": ["Trực quan dữ liệu nâng cao", "Câu chuyện dữ liệu"],
    "Streamlit": ["Trực quan dữ liệu với Python"],
}

# Môn chuyên ngành (in đậm khi hiển thị). Gồm các môn gắn với kỹ năng ở trên, các môn dự án/xử lý dữ liệu,
# và mọi môn có tên chứa từ khóa bên dưới. Có thể bổ sung tên môn vào MAJOR_SUBJECTS nếu cần.
MAJOR_SUBJECTS = {s for subs in SKILL_SUBJECTS.values() for s in subs} | {
    "Nhập môn xử lý dữ liệu", "Trực quan dữ liệu với Python", "Dự án mẫu (XLDL)", "Dự án 1 (XLDL)",
}
MAJOR_KEYWORDS = ("dữ liệu", "sql", "python", "pandas", "numpy", "thống kê", "xldl", "machine learning",
                  "học máy", "power bi", "tableau")


def is_major(name) -> bool:
    n = str(name).strip()
    return n in MAJOR_SUBJECTS or any(k in n.lower() for k in MAJOR_KEYWORDS)


def bold_html(name) -> str:
    """Tên môn dùng trong tooltip / nhãn trục Plotly: môn chuyên ngành được in đậm."""
    return f"<b>{name}</b>" if is_major(name) else str(name)


def bold_md(name) -> str:
    """Tên môn dùng trong Markdown của Streamlit."""
    return f"**{name}**" if is_major(name) else str(name)


def md_table(headers, rows) -> str:
    """Bảng Markdown (hỗ trợ in đậm, điều mà st.dataframe không làm được)."""
    esc = lambda x: str(x).replace("|", "\\|")
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines += ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


DATASETS = ["Tổng hợp", "Kinh nghiệm thực hành", "Điểm học tập (GPA)", "Mức độ dùng trong dự án"]
COLORS = {
    "Tổng hợp": "#1F3A5F",
    "Kinh nghiệm thực hành": "#2A7F9E",
    "Điểm học tập (GPA)": "#B08D57",
    "Mức độ dùng trong dự án": "#7A8CA5",
}


# Mục lục: (khóa, tên hiển thị, mô tả hiện khi rê chuột vào dấu "?" cạnh ô chọn)
SECTIONS = [
    ("intro", "1. Giới thiệu cá nhân",
     "Thông tin liên hệ, giới thiệu bản thân, mục tiêu nghề nghiệp, học vấn và chứng chỉ."),
    ("kpi", "2. Chỉ số KPI cá nhân",
     "Thẻ KPI: số kỹ năng, dự án, chứng chỉ, GPA tích lũy, số tín chỉ, tỷ lệ hoàn thành mục tiêu."),
    ("academic", "3. Kết quả học tập",
     "Thống kê GPA theo học kỳ, môn đạt/chưa đạt, heatmap điểm và so sánh hai học kỳ."),
    ("overview", "4. Tổng quan năng lực",
     "Các nhóm kỹ năng dạng thẻ: mô tả, số lượng kỹ năng, bấm để mở cửa sổ chi tiết từng nhóm."),
    ("radar", "5. Biểu đồ Radar",
     "Radar năng lực 0–100: chọn nhóm kỹ năng và bật/tắt các bộ dữ liệu để so sánh."),
    ("skilldev", "6. Phát triển kỹ năng",
     "Số kỹ năng theo nhóm, mức độ thường xuyên sử dụng, diễn biến theo học kỳ/tháng, kỹ năng tiến bộ nhất."),
    ("competency", "7. Nhóm năng lực nổi bật",
     "Chấm điểm 6 nhóm năng lực theo tiêu chí, xếp hạng và nêu ba nhóm nổi bật nhất."),
    ("certproj", "8. Chứng chỉ và dự án",
     "Thống kê chứng chỉ (lĩnh vực, năm đạt) và dự án (lĩnh vực, công nghệ, trạng thái, thời gian)."),
    ("filter", "9. Lọc dự án theo công nghệ",
     "Lọc dự án theo ngôn ngữ, công cụ, phương pháp, loại dữ liệu; có đếm số dự án sau lọc."),
    ("detail", "10. Chi tiết dự án",
     "Xem chi tiết một dự án: bài toán, dataset, tiền xử lý, EDA, biểu đồ, kết quả, công cụ."),
    ("tooltip", "11. Tooltip biểu đồ",
     "Các biểu đồ minh họa tooltip: phân tích kỹ năng, điểm GPA theo môn, timeline dự án."),
]


# Nhóm các mục trong Mục lục: (tên nhóm, [khóa mục]) – mỗi khóa phải có trong SECTIONS.
SECTION_GROUPS = [
    ("Tổng quan", ["intro", "kpi"]),
    ("Học tập và năng lực", ["academic", "overview", "radar", "skilldev", "competency"]),
    ("Chứng chỉ và dự án", ["certproj", "filter", "detail", "tooltip"]),
]


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


# Mô tả ngắn của từng kỹ năng (dùng trong tooltip của biểu đồ)
SKILL_DESC = {
    "Python": "Ngôn ngữ lập trình dùng để thu thập, xử lý và tự động hóa phân tích dữ liệu.",
    "SQL": "Truy vấn, lọc, nối và tổng hợp dữ liệu trong cơ sở dữ liệu quan hệ.",
    "Pandas": "Thư viện Python để làm sạch, biến đổi và phân tích dữ liệu dạng bảng.",
    "NumPy": "Thư viện Python cho tính toán số học và xử lý mảng nhiều chiều.",
    "Power BI": "Công cụ BI để mô hình hóa dữ liệu và xây dựng báo cáo, dashboard tương tác.",
    "DAX": "Ngôn ngữ công thức trong Power BI để tạo measure và cột tính toán.",
    "Data Cleaning": "Xử lý giá trị thiếu, trùng lặp, sai định dạng để chuẩn hóa dữ liệu.",
    "Statistical Analysis": "Dùng thống kê mô tả và suy diễn để rút ra kết luận từ dữ liệu.",
    "Exploratory Data Analysis (EDA)": "Khám phá phân phối, xu hướng và quan hệ giữa các biến trước khi phân tích sâu.",
    "Dashboard Design": "Thiết kế bố cục, chỉ số và trải nghiệm tương tác của dashboard.",
    "Machine Learning": "Xây dựng mô hình phân loại/dự đoán từ dữ liệu và đánh giá bằng Confusion Matrix, Precision, Recall.",
    "Scikit-learn": "Thư viện Python để huấn luyện và đánh giá mô hình học máy (Logistic Regression, Decision Tree, Random Forest).",
    "Streamlit": "Framework Python để dựng ứng dụng dữ liệu tương tác (bộ lọc, bản đồ, biểu đồ) chạy trên web.",
}


def wrap_tip(text, width: int = 40) -> str:
    """Ngắt dòng bằng <br> để tooltip của Plotly không bị quá dài."""
    return "<br>".join(textwrap.wrap(str(text), width=width)) or "—"


# ------------------------------------------------------------------ #
# ĐỌC DỮ LIỆU
# ------------------------------------------------------------------ #
@st.cache_data
def load_data(data_dir: str, signature: tuple = ()):
    d = Path(data_dir)
    skills = pd.read_csv(d / "skills.csv", encoding="utf-8-sig")
    projects = pd.read_csv(d / "projects.csv", encoding="utf-8-sig")
    certs = pd.read_csv(d / "certifications.csv", encoding="utf-8-sig")
    with open(d / "profile.json", encoding="utf-8") as f:
        profile = json.load(f)
    with open(d / "education.json", encoding="utf-8") as f:
        education = json.load(f)

    projects["start_dt"] = pd.to_datetime(projects["start_date"], format="%d/%m/%Y", errors="coerce")
    projects["end_dt"] = pd.to_datetime(projects["end_date"], format="%d/%m/%Y", errors="coerce")
    certs["issue_dt"] = pd.to_datetime(certs["issue_date"], format="%d/%m/%Y", errors="coerce")

    skills["last_used_date"] = pd.to_datetime(
        skills["last_used_date"], format="%d/%m/%Y", errors="coerce"
    )
    skills["related_projects"] = skills["related_projects"].fillna("")
    skills["project_list"] = skills["related_projects"].apply(
        lambda s: [p.strip() for p in str(s).split(",") if p.strip()]
    )
    skills["project_count"] = skills["project_list"].apply(len)

    # GPA tốt nhất của từng môn (môn học lại lấy lần cao nhất, bỏ môn chưa có điểm)
    subject_gpa = {}
    for edu in education:
        for sub in edu.get("subjects", []):
            if sub.get("gpa") is not None:
                name = sub["subject_name"]
                subject_gpa[name] = max(subject_gpa.get(name, 0), sub["gpa"])

    return skills, projects, certs, profile, subject_gpa


@st.cache_data
def load_education(data_dir: str, signature: tuple = ()):
    with open(Path(data_dir) / "education.json", encoding="utf-8") as f:
        return json.load(f)


def build_scores(skills: pd.DataFrame, subject_gpa: dict, n_projects: int, months_for_100: int):
    """Tính điểm 0–100 cho từng kỹ năng theo 3 tiêu chí + điểm tổng hợp."""
    df = skills.copy()

    df["Kinh nghiệm thực hành"] = (df["experience_months"] / months_for_100 * 100).clip(upper=100)

    df["Mức độ dùng trong dự án"] = df["project_count"] / max(n_projects, 1) * 100

    def gpa_score(skill_name):
        vals = [subject_gpa[s] for s in SKILL_SUBJECTS.get(skill_name, []) if s in subject_gpa]
        return sum(vals) / len(vals) / 4 * 100 if vals else None

    df["Điểm học tập (GPA)"] = df["skill_name"].apply(gpa_score)

    base = ["Kinh nghiệm thực hành", "Điểm học tập (GPA)", "Mức độ dùng trong dự án"]
    df["Tổng hợp"] = df[base].mean(axis=1, skipna=True)
    df[DATASETS] = df[DATASETS].astype(float).round(1)
    return df




def render_cv():
    """Ứng dụng 1: hồ sơ năng lực cá nhân (CV) dạng dashboard."""
    # ------------------------------------------------------------------ #
    # TẢI DỮ LIỆU
    # ------------------------------------------------------------------ #
    try:
        skills_raw, projects, certs, profile, subject_gpa = load_data(str(DATA_DIR), SIG)
    except FileNotFoundError as e:
        st.error(f"Không tìm thấy file dữ liệu: {e.filename}. Hãy đặt 5 file CV cùng thư mục với app.")
        return

    # ------------------------------------------------------------------ #
    # THANH BÊN: MỤC LỤC + THIẾT LẬP
    # ------------------------------------------------------------------ #
    SECTION_KEYS = [k for k, _, _ in SECTIONS]
    SECTION_INFO = {k: (label, desc) for k, label, desc in SECTIONS}
    _grouped = {k for _, ks in SECTION_GROUPS for k in ks}
    _extra = [k for k in SECTION_KEYS if k not in _grouped]  # mục chưa xếp nhóm vẫn hiện, không bị mất
    TOC_GROUPS = SECTION_GROUPS + ([("Khác", _extra)] if _extra else [])
    st.session_state.setdefault("nav_section", SECTION_KEYS[0])


    def go_section(key: str):
        st.session_state["nav_section"] = key


    def split_label(label: str):
        m = re.match(r"^(\d+)\.\s*(.*)$", label)
        return (m.group(1), m.group(2)) if m else ("", label)


    with st.sidebar:
        st.markdown(
            '<div class="toc-head"><span class="nav-title">Mục lục</span>'
            f'<span class="toc-count">{len(SECTION_KEYS)} mục</span></div>',
            unsafe_allow_html=True,
        )
        _modes = ["Toàn bộ", "Từng mục"]
        _mode_help = ("Toàn bộ: hiển thị mọi mục trên một trang, bấm tên mục để cuộn tới đó. "
                      "Từng mục: mỗi lần chỉ hiển thị một mục được chọn.")
        if hasattr(st, "segmented_control"):
            view_mode = st.segmented_control("Chế độ xem", _modes, default=_modes[0], key="view_mode",
                                             label_visibility="collapsed", help=_mode_help) or _modes[0]
        else:
            view_mode = st.radio("Chế độ xem", _modes, horizontal=True, key="view_mode",
                                 label_visibility="collapsed", help=_mode_help)

        if view_mode == "Từng mục":
            if st.session_state["nav_section"] not in SECTION_KEYS:
                st.session_state["nav_section"] = SECTION_KEYS[0]
            active = {k: (k == st.session_state["nav_section"]) for k in SECTION_KEYS}
            _pos = SECTION_KEYS.index(st.session_state["nav_section"]) + 1
            st.markdown(
                f'<div class="toc-progress"><div class="toc-progress-bar" '
                f'style="width:{round(_pos / len(SECTION_KEYS) * 100)}%"></div></div>'
                f'<div class="toc-progress-label">Đang xem mục {_pos}/{len(SECTION_KEYS)}</div>',
                unsafe_allow_html=True,
            )
            with st.container(key="nav"):
                for _gname, _keys in TOC_GROUPS:
                    st.markdown(f'<div class="toc-group">{html.escape(_gname)}</div>', unsafe_allow_html=True)
                    for k in _keys:
                        label, desc = SECTION_INFO[k]
                        st.button(label, key=f"nav_{k}", on_click=go_section, args=(k,), width="stretch",
                                  type="primary" if active[k] else "secondary", help=desc)
            st.caption("Bộ lọc dữ liệu bên dưới áp dụng cho mọi mục.")
        else:
            active = {k: True for k in SECTION_KEYS}
            quick = ('<div class="toc-quick">'
                     '<a href="#top" target="_self" title="Về đầu trang">Về đầu trang</a></div>')
            blocks = []
            for _gname, _keys in TOC_GROUPS:
                links = []
                for k in _keys:
                    label, desc = SECTION_INFO[k]
                    num, text = split_label(label)
                    links.append(f'<a href="#sec-{k}" target="_self" title="{html.escape(desc)}">'
                                 f'<span class="nav-num">{num}</span><span>{html.escape(text)}</span></a>')
                blocks.append(f'<div class="toc-group">{html.escape(_gname)}</div>'
                              f'<div class="toc-items">{"".join(links)}</div>')
            st.markdown(quick + '<nav class="nav-list">' + "".join(blocks) + "</nav>", unsafe_allow_html=True)

        st.markdown('<div class="nav-title">Bộ lọc dữ liệu</div>', unsafe_allow_html=True)
        filter_box = st.container()  # nội dung được điền sau khi dữ liệu đã đọc xong

        st.markdown('<div class="nav-title">Thiết lập</div>', unsafe_allow_html=True)
        with st.expander("Cách tính điểm 0–100"):
            months_for_100 = st.slider("Số tháng kinh nghiệm tương ứng 100 điểm", 6, 36, 12, step=3)
            st.caption(
                "- **Kinh nghiệm**: `experience_months / số tháng chuẩn × 100`\n"
                "- **GPA**: điểm trung bình các môn liên quan `/ 4 × 100`\n"
                "- **Dự án**: `số dự án dùng kỹ năng / tổng số dự án × 100`\n"
                "- **Tổng hợp**: trung bình 3 tiêu chí trên"
            )
        with st.expander("Thiết lập đánh giá"):
            st.caption("Các giá trị mặc định là giả định của ứng dụng, hãy chỉnh theo quy chế của trường.")
            pass_th = st.number_input("Ngưỡng điểm đạt môn (thang 4)", 0.0, 4.0, 2.0, 0.25,
                                      help="Môn có điểm từ ngưỡng này trở lên được tính là Đạt.")
            good_th = st.number_input("Ngưỡng kết quả tốt (thang 4)", 0.0, 4.0, 3.2, 0.05,
                                      help="Môn có điểm từ ngưỡng này trở lên được tính là kết quả tốt.")
            default_credits = st.number_input("Số tín chỉ mặc định mỗi môn", 0, 10, 0, 1,
                                              help="Dữ liệu chưa có số tín chỉ. Nhập số > 0 để áp dụng cho mọi môn "
                                                   "chưa khai báo riêng; để 0 nếu chưa biết.")
            target_gpa = st.slider("Mục tiêu GPA", 2.0, 4.0, 3.5, 0.05)
            target_skill = st.slider("Mục tiêu điểm kỹ năng (0–100)", 20, 100, 60, 5,
                                     help="Kỹ năng đạt mục tiêu khi điểm tổng hợp từ mức này trở lên.")
        st.button("Tải lại dữ liệu từ file", on_click=st.cache_data.clear, width="stretch",
                  help="Xóa bộ nhớ đệm và đọc lại 5 file dữ liệu để cập nhật mọi chỉ số.")

    # ------------------------------------------------------------------ #
    # TIÊU ĐỀ
    # ------------------------------------------------------------------ #
    _edu0 = (load_education(str(DATA_DIR), SIG) or [{}])[0]
    _meta = " · ".join(x for x in (_edu0.get("school"), _edu0.get("major")) if x)
    _contact = " · ".join(str(x) for x in (profile.get("email"), profile.get("github_url")) if x)
    st.markdown('<div id="top"></div>', unsafe_allow_html=True)

    # Thanh tìm kiếm: ô nhập đặt ở đây, kết quả được điền vào khung bên dưới sau khi dữ liệu đã sẵn sàng.
    search_box = st.container()
    search_results = st.container()
    with search_box:
        search_q = st.text_input(
            "Tìm kiếm", key="cv_search", label_visibility="collapsed",
            placeholder="Tìm kiếm môn học, kỹ năng, dự án, chứng chỉ, công nghệ… (không cần gõ dấu)",
        )


    # ================================================================== #
    # BỘ LỌC DỮ LIỆU TOÀN CỤC (áp dụng cho KPI và các biểu đồ liên quan)
    # ================================================================== #
    SEASON_ORDER = {"Spring": 0, "Summer": 1, "Fall": 2}
    # Giả định thời gian học kỳ: Spring T1–T4, Summer T5–T8, Fall T9–T12
    SEMESTER_MONTHS = {"Spring": (1, 4), "Summer": (5, 8), "Fall": (9, 12)}


    def semester_range(sem: str):
        season, year = sem.split()
        m0, m1 = SEMESTER_MONTHS[season]
        return pd.Timestamp(int(year), m0, 1), pd.Timestamp(int(year), m1, 1) + pd.offsets.MonthEnd(0)


    def sem_sort_key(sem: str):
        season, year = sem.split()
        return int(year), SEASON_ORDER[season]


    def split_techs(value) -> list:
        return [t.strip() for t in str(value).split(",") if t.strip()]


    projects_all, certs_all = projects, certs  # từ đây `projects`, `certs` là bản đã lọc

    _edu_raw = load_education(str(DATA_DIR), SIG)
    all_sems = sorted({sub["semester"] for e in _edu_raw for sub in e["subjects"]}, key=sem_sort_key)
    all_years = sorted({int(x.split()[1]) for x in all_sems})
    all_pcats = sorted(projects_all["project_category"].dropna().unique().tolist())
    all_techs = sorted({t for v in projects_all["technologies"] for t in split_techs(v)}, key=str.lower)
    all_groups = list(dict.fromkeys(skills_raw["skill_category"]))
    all_ccats = sorted(certs_all["cert_category"].dropna().unique().tolist())

    _bounds = [semester_range(all_sems[0])[0], semester_range(all_sems[-1])[1]]
    _bounds += projects_all["start_dt"].dropna().tolist() + projects_all["end_dt"].dropna().tolist()
    _bounds += certs_all["issue_dt"].dropna().tolist()
    dmin, dmax = min(_bounds).date(), max(_bounds).date()

    FILTER_KEYS = ["f_dates", "f_dates__preset", "ac_scope", "ac_sem", "ac_year",
                   "f_pcat", "f_tech", "f_group", "f_ccat"]


    def reset_filters():
        reset_state(*FILTER_KEYS)


    # Các nút chọn nhanh khoảng thời gian: toàn bộ, đến hôm nay và từng năm có dữ liệu
    _today_d = min(max(dt.date.today(), dmin), dmax)
    TIME_PRESETS = {"Toàn bộ": (dmin, dmax), "Đến hôm nay": (dmin, _today_d)}
    for _y in all_years:
        TIME_PRESETS[f"Năm {_y}"] = (max(dmin, dt.date(_y, 1, 1)), min(dmax, dt.date(_y, 12, 31)))

    with filter_box:  # bộ lọc nằm ở thanh bên trái, bố cục dọc
        st.caption("Áp dụng cho KPI, thống kê học tập, biểu đồ kỹ năng, chứng chỉ và dự án. "
                   "Bấm nút để chọn nhanh, hoặc chỉnh chi tiết ở từng ô.")

        with st.container():
            dates = date_range_filter(
                "Khoảng thời gian", "f_dates", dmin, dmax, TIME_PRESETS,
                help="Áp dụng cho học kỳ, dự án (giao với khoảng thời gian), chứng chỉ (ngày cấp) "
                     "và các mốc diễn biến kỹ năng.")
        with st.container():
            st.caption("Phạm vi học kỳ")
            scope = pick_one("Học kỳ / năm học", ["Tất cả", "Theo học kỳ", "Theo năm"], "ac_scope")
            if scope == "Theo học kỳ":
                sel_sems = smart_multiselect("Chọn học kỳ", all_sems, "ac_sem", default=all_sems,
                                             placeholder="Chọn học kỳ", empty_note="Chưa chọn = không có học kỳ nào")
            elif scope == "Theo năm":
                _years = smart_multiselect("Chọn năm", all_years, "ac_year", default=all_years,
                                           placeholder="Chọn năm", empty_note="Chưa chọn = không có năm nào")
                sel_sems = [x for x in all_sems if int(x.split()[1]) in _years]
            else:
                sel_sems = list(all_sems)
                st.caption("Đang dùng tất cả học kỳ.")

        f_pcat = smart_multiselect("Lĩnh vực dự án", all_pcats, "f_pcat")
        f_tech = smart_multiselect("Công nghệ dự án", all_techs, "f_tech")
        f_group = smart_multiselect("Nhóm kỹ năng", all_groups, "f_group")
        f_ccat = smart_multiselect("Lĩnh vực chứng chỉ", all_ccats, "f_ccat")

        _chips = []
        if isinstance(dates, (list, tuple)) and len(dates) == 2 and (dates[0], dates[1]) != (dmin, dmax):
            _chips.append(("Thời gian", f"{dates[0]:%d/%m/%Y} – {dates[1]:%d/%m/%Y}"))
        if scope == "Theo học kỳ" and narrowed(sel_sems, all_sems):
            _chips.append(("Học kỳ", sel_sems))
        elif scope == "Theo năm" and narrowed(_years, all_years):
            _chips.append(("Năm", _years))
        for _lab, _val, _opts in (("Lĩnh vực dự án", f_pcat, all_pcats), ("Công nghệ", f_tech, all_techs),
                                  ("Nhóm kỹ năng", f_group, all_groups), ("Lĩnh vực chứng chỉ", f_ccat, all_ccats)):
            if narrowed(_val, _opts):
                _chips.append((_lab, _val))
        st.markdown(render_chips(_chips), unsafe_allow_html=True)

        st.button("↺ Đặt lại tất cả bộ lọc", on_click=reset_filters, width="stretch")
        summary_slot = st.empty()

    # ---- Áp dụng bộ lọc ----
    if isinstance(dates, (list, tuple)) and len(dates) == 2:
        range_start, range_end = pd.Timestamp(dates[0]), pd.Timestamp(dates[1])
    elif isinstance(dates, (list, tuple)) and len(dates) == 1:
        range_start, range_end = pd.Timestamp(dates[0]), pd.Timestamp(dmax)
    else:
        range_start, range_end = pd.Timestamp(dmin), pd.Timestamp(dmax)

    sel_semesters = [x for x in sel_sems
                     if semester_range(x)[0] <= range_end and semester_range(x)[1] >= range_start]

    _mask_p = (projects_all["start_dt"] <= range_end) & (projects_all["end_dt"] >= range_start)
    if f_pcat:
        _mask_p &= projects_all["project_category"].isin(f_pcat)
    if f_tech:
        _mask_p &= projects_all["technologies"].apply(lambda v: bool(set(split_techs(v)) & set(f_tech)))
    projects = projects_all[_mask_p].reset_index(drop=True)

    _mask_c = certs_all["issue_dt"].between(range_start, range_end)
    if f_ccat:
        _mask_c &= certs_all["cert_category"].isin(f_ccat)
    certs = certs_all[_mask_c].reset_index(drop=True)

    sel_groups = f_group or all_groups

    RECENCY_WINDOW_DAYS = 180


    def add_frequency(df: pd.DataFrame, ref_date: pd.Timestamp) -> pd.DataFrame:
        """Điểm 0–100 cho mức độ thường xuyên sử dụng = trung bình của 3 thành phần."""
        out = df.copy()
        days = (ref_date - out["last_used_date"]).dt.days.clip(lower=0)
        out["Độ gần đây"] = (100 - days / RECENCY_WINDOW_DAYS * 100).clip(lower=0).round(1)
        comps = ["Độ gần đây", "Mức độ dùng trong dự án", "Kinh nghiệm thực hành"]
        out["Tần suất sử dụng"] = out[comps].mean(axis=1).round(1)
        return out


    skills_all = build_scores(skills_raw, subject_gpa, len(projects_all), months_for_100)
    ref_date = skills_all["last_used_date"].max()  # mốc tham chiếu: lần dùng kỹ năng gần nhất trong dữ liệu
    skills_all = add_frequency(skills_all, ref_date)
    skills = skills_all[skills_all["skill_category"].isin(sel_groups)].reset_index(drop=True)
    project_names = dict(zip(projects_all["project_id"], projects_all["project_name"]))
    groups = list(dict.fromkeys(skills["skill_category"]))  # giữ thứ tự xuất hiện

    # ------------------------------------------------------------------ #
    # DỮ LIỆU HỌC TẬP + HÀM TÍNH KPI
    # ------------------------------------------------------------------ #

    # education.json không có số tín chỉ. Có thể khai báo tại đây, ví dụ {"Lập trình Python": 3},
    # hoặc thêm khóa "credits" cho từng môn trong education.json.
    SUBJECT_CREDITS: dict = {}

    STATUS_COLORS = {"Đạt": NAVY, "Chưa đạt": BURGUNDY, "Đang học": "#9AA5B5"}


    def build_academic(edu_list, pass_th, good_th, default_credits) -> pd.DataFrame:
        rows = []
        for e in edu_list:
            for sub in e["subjects"]:
                season, year = sub["semester"].split()
                gpa = sub["gpa"]
                credits = sub.get("credits") or SUBJECT_CREDITS.get(sub["subject_name"]) or (default_credits or None)
                if gpa is None:
                    status = "Đang học"
                elif gpa >= pass_th:
                    status = "Đạt"
                else:
                    status = "Chưa đạt"
                rows.append({
                    "subject": sub["subject_name"], "semester": sub["semester"], "year": int(year),
                    "sem_key": int(year) * 3 + SEASON_ORDER[season], "gpa": gpa,
                    "credits": credits, "status": status,
                    "good": gpa is not None and gpa >= good_th,
                })
        df = pd.DataFrame(rows)
        df["gpa"] = pd.to_numeric(df["gpa"])
        df["credits"] = pd.to_numeric(df["credits"])
        return df.sort_values("sem_key", kind="stable").reset_index(drop=True)


    def best_attempts(df: pd.DataFrame) -> pd.DataFrame:
        """Mỗi môn lấy lần có điểm cao nhất (môn học lại không bị tính trùng)."""
        g = df[df["gpa"].notna()]
        return g.sort_values("gpa").groupby("subject", as_index=False).tail(1)


    def gpa_overall(df: pd.DataFrame):
        b = best_attempts(df)
        if b.empty:
            return None
        if b["credits"].notna().all() and b["credits"].sum() > 0:  # đủ dữ liệu tín chỉ -> trọng số tín chỉ
            return float((b["gpa"] * b["credits"]).sum() / b["credits"].sum())
        return float(b["gpa"].mean())


    def credits_completed(df: pd.DataFrame):
        b = best_attempts(df)
        b = b[b["status"] == "Đạt"]
        if b.empty:
            return 0
        if b["credits"].isna().any():
            return None  # thiếu dữ liệu tín chỉ
        return int(b["credits"].sum())


    def semester_stats(df: pd.DataFrame) -> dict:
        g = df[df["gpa"].notna()]
        return {
            "n_subjects": len(df), "n_graded": len(g),
            "gpa": float(g["gpa"].mean()) if len(g) else None,
            "n_pass": int((df["status"] == "Đạt").sum()),
            "n_fail": int((df["status"] == "Chưa đạt").sum()),
            "n_ongoing": int((df["status"] == "Đang học").sum()),
            "good_rate": float(g["good"].sum() / len(g)) if len(g) else None,
            "credits": credits_completed(df),
        }


    def subject_lines(df: pd.DataFrame) -> str:
        """Danh sách 'môn: điểm' dùng trong tooltip."""
        return "<br>".join(
            f"{bold_html(r.subject)}: <b>{r.gpa:.2f}</b>" if pd.notna(r.gpa) else f"{bold_html(r.subject)}: đang học"
            for r in df.itertuples()
        )


    def fmt_num(x, spec: str = ".2f", unit: str = "") -> str:
        return "—" if x is None or (isinstance(x, float) and pd.isna(x)) else f"{x:{spec}}{unit}"


    acad_all = build_academic(load_education(str(DATA_DIR), SIG), pass_th, good_th, default_credits)
    acad = acad_all[acad_all["semester"].isin(sel_semesters)].reset_index(drop=True)  # theo bộ lọc
    sem_order = acad.drop_duplicates("semester")["semester"].tolist()  # đã sắp theo thời gian

    summary_slot.caption(
        f"Đang áp dụng: {len(sel_semesters)}/{len(all_sems)} học kỳ · {len(projects)}/{len(projects_all)} dự án · "
        f"{len(certs)}/{len(certs_all)} chứng chỉ · {len(skills)}/{len(skills_all)} kỹ năng · "
        f"{range_start:%d/%m/%Y} – {range_end:%d/%m/%Y}"
    )

    # ---- Kết quả tìm kiếm (tìm trên toàn bộ dữ liệu, không phụ thuộc bộ lọc) ----
    _q_terms = no_accent(search_q or "").split()
    if _q_terms:
        def _hit(*vals):
            blob = no_accent(" ".join(str(v) for v in vals if v is not None and not (isinstance(v, float) and pd.isna(v))))
            return all(t in blob for t in _q_terms)

        res_sub = [r for r in acad_all.itertuples() if _hit(r.subject, r.semester, r.status)]
        res_skill = skills_all[skills_all.apply(lambda r: _hit(r["skill_name"], r["skill_category"], r["related_projects"]), axis=1)]
        res_proj = projects_all[projects_all.apply(
            lambda r: _hit(r["project_id"], r["project_name"], r["project_category"], r["technologies"]), axis=1)]
        res_cert = certs_all[certs_all.apply(
            lambda r: _hit(r["cert_name"], r["issuing_organization"], r["cert_category"]), axis=1)]
        n_total = len(res_sub) + len(res_skill) + len(res_proj) + len(res_cert)

        with search_results:
            with st.container(border=True):
                st.markdown("**Kết quả tìm kiếm**")
                st.caption(f"Từ khóa: {search_q.strip()} · {n_total} kết quả · tìm trên toàn bộ dữ liệu, không phụ thuộc bộ lọc.")
                if n_total == 0:
                    st.info("Không tìm thấy kết quả phù hợp. Thử từ khóa ngắn hơn, ví dụ “python”, “sql”, “power bi”.")
                else:
                    t_sub, t_skill, t_proj, t_cert = st.tabs([
                        f"Môn học ({len(res_sub)})", f"Kỹ năng ({len(res_skill)})",
                        f"Dự án ({len(res_proj)})", f"Chứng chỉ ({len(res_cert)})"])
                    with t_sub:
                        if res_sub:
                            st.markdown(md_table(
                                ["Môn học", "Học kỳ", "Điểm", "Trạng thái"],
                                [(bold_md(r.subject), r.semester, fmt_num(r.gpa), r.status) for r in res_sub]))
                        else:
                            st.caption("Không có môn học phù hợp.")
                    with t_skill:
                        if len(res_skill):
                            st.dataframe(
                                res_skill[["skill_name", "skill_category", "experience_months", "Tổng hợp"]]
                                .rename(columns={"skill_name": "Kỹ năng", "skill_category": "Nhóm",
                                                 "experience_months": "Kinh nghiệm (tháng)", "Tổng hợp": "Điểm tổng hợp"}),
                                hide_index=True, width="stretch")
                        else:
                            st.caption("Không có kỹ năng phù hợp.")
                    with t_proj:
                        if len(res_proj):
                            st.dataframe(
                                res_proj[["project_id", "project_name", "project_category", "technologies"]]
                                .rename(columns={"project_id": "Mã", "project_name": "Tên dự án",
                                                 "project_category": "Lĩnh vực", "technologies": "Công nghệ"}),
                                hide_index=True, width="stretch")
                        else:
                            st.caption("Không có dự án phù hợp.")
                    with t_cert:
                        if len(res_cert):
                            st.dataframe(
                                res_cert[["cert_name", "issuing_organization", "cert_category", "issue_date"]]
                                .rename(columns={"cert_name": "Chứng chỉ", "issuing_organization": "Đơn vị cấp",
                                                 "cert_category": "Lĩnh vực", "issue_date": "Ngày cấp"}),
                                hide_index=True, width="stretch")
                        else:
                            st.caption("Không có chứng chỉ phù hợp.")


    # ================================================================== #
    # MỤC 1: GIỚI THIỆU CÁ NHÂN
    # ================================================================== #
    def fmt_date(value, fmt_in: str = "%Y-%m-%d") -> str:
        try:
            return pd.to_datetime(value, format=fmt_in).strftime("%d/%m/%Y")
        except (ValueError, TypeError):
            return str(value or "")


    def find_avatar():
        """Ưu tiên file avatar.png/jpg cạnh app; nếu không có thì dùng avatar_url (Google Drive)."""
        for folder in (BASE_DIR, DATA_DIR, BASE_DIR / "images", DATA_DIR / "images"):
            for ext in ("png", "jpg", "jpeg", "webp"):
                f = folder / f"avatar.{ext}"
                if f.exists():
                    return str(f)
        url = profile.get("avatar_url") or ""
        m = re.search(r"/d/([\w-]+)", url) or re.search(r"[?&]id=([\w-]+)", url)
        if m:  # link Drive dạng thumbnail để nhúng được (file cần chia sẻ công khai)
            return f"https://drive.google.com/thumbnail?id={m.group(1)}&sz=w600"
        return url or None


    if active["intro"]:
        st.write("")
        st.header("1. Giới thiệu cá nhân", anchor="sec-intro")
        st.markdown(
            '<div class="cv-banner">'
            '<div class="cv-banner-eyebrow">Hồ sơ năng lực · Phân tích dữ liệu</div>'
            f'<div class="cv-banner-name">{html.escape(str(profile.get("full_name", "")))}</div>'
            f'<div class="cv-banner-title">{html.escape(str(profile.get("job_title", "")))}</div>'
            f'<div class="cv-banner-meta">{html.escape(_meta)}</div>'
            "</div>",
            unsafe_allow_html=True,
        )

        col_img, col_info = st.columns([1, 3])
        with col_img:
            avatar = find_avatar()
            if avatar:
                st.image(avatar, width=220)
            else:
                parts = str(profile.get("full_name", "?")).split()
                initials = "".join(w[0] for w in parts[-2:]).upper()
                st.markdown(
                    "<div style='width:160px;height:160px;border-radius:50%;background:#636EFA;color:white;"
                    f"display:flex;align-items:center;justify-content:center;font-size:56px;'>{initials}</div>",
                    unsafe_allow_html=True,
                )

        with col_info:
            dob = profile.get("date_of_birth") or profile.get("data_of_birth")  # file gốc ghi "data_of_birth"
            info = []
            if dob:
                birth_year = pd.to_datetime(dob, errors="coerce")
                info.append(f"**Năm sinh:** {birth_year.year if pd.notna(birth_year) else dob}")
            if profile.get("email"):
                info.append(f"**Email:** [{profile['email']}](mailto:{profile['email']})")
            if profile.get("phone"):
                info.append(f"**Điện thoại:** {profile['phone']}")
            info.append("**Địa chỉ:** Đông Anh, Hà Nội")
            st.markdown("  \n".join(info))

            links = [("GitHub", profile.get("github_url")), ("LinkedIn", profile.get("linkedin_url")),
                     ("Portfolio", profile.get("portfolio_url"))]
            links = [(n, u) for n, u in links if u]
            if links:
                for c, (n, u) in zip(st.columns(len(links)), links):
                    c.link_button(n, u, width="stretch")

        a1, a2 = st.columns(2)
        with a1:
            with st.container(border=True):
                st.markdown("#### Giới thiệu bản thân")
                st.write(profile.get("about_me", ""))
        with a2:
            with st.container(border=True):
                st.markdown("#### Mục tiêu nghề nghiệp")
                st.write(profile.get("career_objective", ""))

        # Học vấn
        st.markdown("#### Học vấn")
        for e in load_education(str(DATA_DIR), SIG):
            n_graded = sum(1 for sub in e["subjects"] if sub["gpa"] is not None)
            st.markdown(
                f"**{e['school']}** · {e['major']} ({e['degree']})  \n"
                f"{fmt_date(e['start_date'])} – {fmt_date(e['end_date'])} · "
                f"{n_graded} lượt môn đã có điểm"
            )

        with st.expander(f"Chứng chỉ ({len(certs_all)})"):
            cdf = certs_all.copy()
            cdf["issue_dt"] = pd.to_datetime(cdf["issue_date"], format="%d/%m/%Y", errors="coerce")
            cdf = cdf.sort_values("issue_dt", ascending=False)
            st.dataframe(
                cdf[["cert_name", "issuing_organization", "cert_category", "issue_dt", "credential_url"]]
                .rename(columns={"cert_name": "Chứng chỉ", "issuing_organization": "Đơn vị cấp",
                                 "cert_category": "Lĩnh vực", "issue_dt": "Ngày cấp",
                                 "credential_url": "Liên kết"}),
                hide_index=True, width="stretch",
                column_config={
                    "Ngày cấp": st.column_config.DateColumn("Ngày cấp", format="DD/MM/YYYY"),
                    "Liên kết": st.column_config.LinkColumn("Liên kết", display_text="Xem"),
                },
            )
        st.markdown("[Về đầu trang](#top)")


    # ================================================================== #
    # MỤC 2: CHỈ SỐ KPI CÁ NHÂN
    # ================================================================== #
    def kpi_html(group, color, label, value, desc, note=""):
        note_html = f'<div class="kpi-note">{html.escape(note)}</div>' if note else ""
        return (
            f'<div class="kpi-card" style="border-top:4px solid {color}">'
            f'<span class="kpi-chip" style="background:{color}">{html.escape(group)}</span>'
            f'<div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-value" style="color:{color}">{html.escape(str(value))}</div>'
            f'<div class="kpi-desc">{html.escape(desc)}</div>{note_html}</div>'
        )


    if active["kpi"]:
        st.write("")
        st.header("2. Chỉ số KPI cá nhân", anchor="sec-kpi")
        st.caption("Các chỉ số tự tính lại khi dữ liệu trong 5 file, bộ lọc dữ liệu hoặc phần thiết lập ở thanh bên thay đổi.")

        gpa_all = gpa_overall(acad)
        credits_done = credits_completed(acad)
        n_skill_ok = int((skills["Tổng hợp"] >= target_skill).sum())
        skill_prog = n_skill_ok / len(skills) if len(skills) else 0.0
        gpa_prog = min(gpa_all / target_gpa, 1.0) if gpa_all else 0.0
        goal_rate = (gpa_prog + skill_prog) / 2

        cards = [
            kpi_html("Kỹ năng", NAVY, "Tổng số kỹ năng", len(skills),
                     "Số lượng kỹ năng đã học và tích lũy.",
                     f"{skills['skill_category'].nunique()} nhóm kỹ năng"),
            kpi_html("Dự án", TEAL, "Tổng số dự án", len(projects),
                     "Số dự án đã tham gia hoặc hoàn thành.",
                     (f"Quy mô nhóm từ {projects['team_size'].min()} đến {projects['team_size'].max()} thành viên"
                      if len(projects) else "Không có dự án trong bộ lọc")),
            kpi_html("Chứng chỉ", GOLD, "Tổng số chứng chỉ", len(certs),
                     "Số chứng chỉ đã đạt được.",
                     f"{certs['cert_category'].nunique()} lĩnh vực"),
            kpi_html("Học tập", BURGUNDY, "GPA tích lũy", f"{fmt_num(gpa_all)} / 4.00",
                     "Điểm trung bình tích lũy trên thang 4.",
                     f"Tính trên {len(best_attempts(acad))} môn đã có điểm"),
            kpi_html("Học tập", SLATE, "Số tín chỉ hoàn thành",
                     credits_done if credits_done is not None else "Chưa có dữ liệu",
                     "Tổng số tín chỉ của các môn đã đạt.",
                     "" if credits_done is not None
                     else "Khai báo tín chỉ trong education.json hoặc nhập số tín chỉ mặc định ở thanh bên."),
            kpi_html("Mục tiêu", GREEN, "Tỷ lệ hoàn thành mục tiêu", f"{goal_rate:.0%}",
                     "Tỷ lệ mục tiêu học tập và kỹ năng đã đạt.",
                     f"Học tập {gpa_prog:.0%} · Kỹ năng {skill_prog:.0%} ({n_skill_ok}/{len(skills)} đạt)"),
        ]
        for row in (cards[:3], cards[3:]):
            for col, card in zip(st.columns(3), row):
                col.markdown(card, unsafe_allow_html=True)

        with st.expander("Cách tính các chỉ số"):
            st.markdown(
                f"- **GPA tích lũy**: trung bình điểm các môn đã có điểm; môn học lại lấy lần cao nhất. "
                f"Nếu mọi môn đều có số tín chỉ thì tính trọng số theo tín chỉ.\n"
                f"- **Số tín chỉ**: tổng tín chỉ của các môn đạt (điểm ≥ {pass_th:.2f}).\n"
                f"- **Mục tiêu học tập**: `GPA tích lũy / mục tiêu GPA ({target_gpa:.2f})`, tối đa 100%.\n"
                f"- **Mục tiêu kỹ năng**: tỷ lệ kỹ năng có điểm tổng hợp ≥ {target_skill}.\n"
                f"- **Tỷ lệ hoàn thành mục tiêu**: trung bình của hai tỷ lệ trên."
            )
        st.markdown("[Về đầu trang](#top)")


    # ================================================================== #
    # MỤC 3: THỐNG KÊ VÀ ĐÁNH GIÁ KẾT QUẢ HỌC TẬP
    # ================================================================== #
    if active["academic"]:
        st.write("")
        st.header("3. Thống kê và đánh giá kết quả học tập", anchor="sec-academic")

        st.caption("Phạm vi thống kê lấy theo Bộ lọc dữ liệu ở thanh bên (khoảng thời gian, học kỳ / năm học).")
        view = acad

        if view.empty:
            st.info("Chưa có dữ liệu cho phạm vi đã chọn. Hãy mở rộng khoảng thời gian hoặc chọn thêm học kỳ trong Bộ lọc dữ liệu.")
        else:
            stats = semester_stats(view)
            view_sems = [x for x in sem_order if x in set(view["semester"])]

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("GPA trung bình", fmt_num(stats["gpa"]), help="Trung bình điểm các môn có điểm trong phạm vi chọn.")
            k2.metric("Tín chỉ hoàn thành", fmt_num(stats["credits"], "d") if stats["credits"] is not None else "—",
                      help="Cần khai báo số tín chỉ (xem mục 2).")
            k3.metric("Môn đạt", stats["n_pass"])
            k4.metric("Môn chưa đạt", stats["n_fail"], help=f"Điểm dưới {pass_th:.2f}.")
            k5.metric("Tỷ lệ môn kết quả tốt", fmt_num(stats["good_rate"] * 100 if stats["good_rate"] is not None else None, ".1f", "%"),
                      help=f"Tỷ lệ môn có điểm từ {good_th:.2f} trong số môn đã có điểm.")
            if stats["n_ongoing"]:
                st.caption(f"{stats['n_ongoing']} môn đang học, chưa có điểm, không tính vào GPA.")

            # ---- Thống kê theo học kỳ ----
            sem_rows = []
            for sem in view_sems:
                part = view[view["semester"] == sem]
                st_ = semester_stats(part)
                cum = gpa_overall(acad_all[acad_all["sem_key"] <= part["sem_key"].iloc[0]])
                sem_rows.append({"semester": sem, "gpa": st_["gpa"], "cum": cum, "n_graded": st_["n_graded"],
                                 "n_subjects": st_["n_subjects"], "lines": subject_lines(part)})
            sem_df = pd.DataFrame(sem_rows)

            # Biểu đồ cột: GPA từng học kỳ
            best_idx = sem_df["gpa"].idxmax() if sem_df["gpa"].notna().any() else None
            bar_colors = [GOLD if i == best_idx else NAVY for i in sem_df.index]
            fig_bar = go.Figure(go.Bar(
                x=sem_df["semester"], y=sem_df["gpa"], marker_color=bar_colors,
                text=sem_df["gpa"].map(lambda v: fmt_num(v)), textposition="outside",
                customdata=sem_df[["n_graded", "n_subjects", "lines"]].values,
                hovertemplate="<b>%{x}</b><br>GPA trung bình: <b>%{y:.2f}</b><br>"
                              "Số môn có điểm: %{customdata[0]} / %{customdata[1]}<br>"
                              "──────────<br>%{customdata[2]}<extra></extra>",
            ))
            fig_bar.update_layout(title=dict(text="So sánh GPA giữa các học kỳ", x=0), height=380,
                                  yaxis=dict(range=[0, 4.4], title="GPA (thang 4)"),
                                  xaxis=dict(categoryorder="array", categoryarray=view_sems),
                                  hoverlabel=HOVER_STYLE, margin=dict(l=10, r=10, t=50, b=10))

            # Biểu đồ đường: xu hướng GPA
            fig_line = go.Figure()
            fig_line.add_trace(go.Scatter(
                x=sem_df["semester"], y=sem_df["gpa"], mode="lines+markers", name="GPA học kỳ",
                line=dict(color=NAVY, width=3), marker=dict(size=9),
                customdata=sem_df[["lines"]].values,
                hovertemplate="<b>%{x}</b><br>GPA học kỳ: <b>%{y:.2f}</b><br>──────────<br>"
                              "%{customdata[0]}<extra></extra>"))
            fig_line.add_trace(go.Scatter(
                x=sem_df["semester"], y=sem_df["cum"], mode="lines+markers", name="GPA tích lũy",
                line=dict(color=GOLD, width=2, dash="dash"), marker=dict(size=7),
                hovertemplate="<b>%{x}</b><br>GPA tích lũy: <b>%{y:.2f}</b><extra></extra>"))
            fig_line.update_layout(title=dict(text="Xu hướng GPA theo thời gian", x=0), height=380,
                                   yaxis=dict(range=[0, 4.4], title="GPA (thang 4)"),
                                   xaxis=dict(categoryorder="array", categoryarray=view_sems),
                                   legend=dict(orientation="h", y=-0.2), hoverlabel=HOVER_STYLE,
                                   margin=dict(l=10, r=10, t=50, b=10))

            c1, c2 = st.columns(2)
            c1.plotly_chart(fig_bar, width="stretch", theme=None)
            c2.plotly_chart(fig_line, width="stretch", theme=None)

            # Biểu đồ donut: tỷ lệ môn đạt / chưa đạt
            counts = view["status"].value_counts()
            labels_d = [x for x in ("Đạt", "Chưa đạt", "Đang học") if x in counts.index]

            def _names(status):
                names = view.loc[view["status"] == status, "subject"].tolist()
                return "<br>".join(names[:6]) + ("<br>…" if len(names) > 6 else "")

            fig_donut = go.Figure(go.Pie(
                labels=labels_d, values=[int(counts[x]) for x in labels_d], hole=0.58, sort=False,
                marker=dict(colors=[STATUS_COLORS[x] for x in labels_d], line=dict(color="white", width=2)),
                customdata=[_names(x) for x in labels_d], textinfo="label+percent",
                hovertemplate="<b>%{label}</b>: %{value} môn (%{percent})<br>──────────<br>"
                              "%{customdata}<extra></extra>"))
            fig_donut.update_layout(title=dict(text="Tỷ lệ môn đạt và chưa đạt", x=0), height=400,
                                    showlegend=False, hoverlabel=HOVER_STYLE,
                                    margin=dict(l=10, r=10, t=50, b=10),
                                    annotations=[dict(text=f"{len(view)}<br>môn", showarrow=False, font_size=18)])

            # Heatmap: điểm theo môn học và học kỳ
            piv = view.pivot_table(index="subject", columns="semester", values="gpa",
                                   aggfunc="mean", dropna=False)
            piv = piv[[x for x in view_sems if x in piv.columns]]
            order = view.sort_values("sem_key", kind="stable").drop_duplicates("subject")["subject"].tolist()
            piv = piv.reindex(order)
            fig_heat = go.Figure(go.Heatmap(
                z=piv.values, x=piv.columns.tolist(), y=piv.index.tolist(), zmin=0, zmax=4,
                colorscale=[[0, "#F1E4E4"], [0.5, "#A9BCD3"], [1, NAVY]], xgap=2, ygap=2,
                texttemplate="%{z:.2f}", hoverongaps=False,
                colorbar=dict(title="GPA", thickness=12),
                hovertemplate="<b>%{y}</b><br>Học kỳ: %{x}<br>Điểm: <b>%{z:.2f}</b><extra></extra>"))
            fig_heat.update_layout(title=dict(text="Điểm số theo môn học và học kỳ", x=0),
                                   height=max(400, 30 * len(piv) + 120), hoverlabel=HOVER_STYLE,
                                   yaxis=dict(autorange="reversed", tickmode="array", tickvals=piv.index.tolist(),
                                              ticktext=[bold_html(x) for x in piv.index]),
                                   margin=dict(l=10, r=10, t=50, b=10))

            c3, c4 = st.columns([2, 3])
            c3.plotly_chart(fig_donut, width="stretch", theme=None)
            c4.plotly_chart(fig_heat, width="stretch", theme=None)


        # ---- So sánh hai học kỳ (dùng toàn bộ dữ liệu) ----
        st.markdown("#### So sánh kết quả giữa hai học kỳ")
        if len(sem_order) < 2:
            st.info("Cần ít nhất hai học kỳ để so sánh.")
        else:
            sa, sb = st.columns(2)
            sem_a = sa.selectbox("Học kỳ A (mốc so sánh)", sem_order, index=max(len(sem_order) - 2, 0), key="cmp_a")
            sem_b = sb.selectbox("Học kỳ B", sem_order, index=len(sem_order) - 1, key="cmp_b")
            da, db = acad[acad["semester"] == sem_a], acad[acad["semester"] == sem_b]
            ta, tb = semester_stats(da), semester_stats(db)

            def _delta(x, y, spec="+.2f", scale=1.0, unit=""):
                if x is None or y is None:
                    return None
                return f"{(y - x) * scale:{spec}}{unit}"

            ma, mb = st.columns(2)
            with ma:
                st.markdown(f"**{sem_a}**")
                st.metric("GPA trung bình", fmt_num(ta["gpa"]))
                st.metric("Số môn có điểm", ta["n_graded"])
                st.metric("Số môn đạt", ta["n_pass"])
                st.metric("Tỷ lệ môn kết quả tốt", fmt_num(ta["good_rate"] * 100 if ta["good_rate"] is not None else None, ".1f", "%"))
                st.markdown(md_table(["Môn học", "Điểm"], [(bold_md(r.subject), fmt_num(r.gpa)) for r in da.itertuples()]))
            with mb:
                st.markdown(f"**{sem_b}** (chênh lệch so với {sem_a})")
                st.metric("GPA trung bình", fmt_num(tb["gpa"]), delta=_delta(ta["gpa"], tb["gpa"]))
                st.metric("Số môn có điểm", tb["n_graded"], delta=f"{tb['n_graded'] - ta['n_graded']:+d}")
                st.metric("Số môn đạt", tb["n_pass"], delta=f"{tb['n_pass'] - ta['n_pass']:+d}")
                st.metric("Tỷ lệ môn kết quả tốt", fmt_num(tb["good_rate"] * 100 if tb["good_rate"] is not None else None, ".1f", "%"),
                          delta=_delta(ta["good_rate"], tb["good_rate"], "+.1f", 100, "%"))
                st.markdown(md_table(["Môn học", "Điểm"], [(bold_md(r.subject), fmt_num(r.gpa)) for r in db.itertuples()]))
        st.markdown("[Về đầu trang](#top)")


    # ================================================================== #
    # MỤC 4: KHU VỰC TỔNG QUAN – CARD CÁC NHÓM KỸ NĂNG
    # ================================================================== #
    if active["overview"]:
        st.write("")
        st.header("4. Tổng quan năng lực xử lý dữ liệu", anchor="sec-overview")

        @st.dialog("Chi tiết nhóm kỹ năng", width="large")
        def group_dialog(group: str):
            """Cửa sổ nổi: bấm thẻ là hiện ngay, không phải cuộn xuống."""
            g_df = skills[skills["skill_category"] == group]
            st.subheader(group)
            st.write(GROUP_META.get(group, DEFAULT_META)["desc"])
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Số kỹ năng", len(g_df))
            m2.metric("Kinh nghiệm TB (tháng)", f"{g_df['experience_months'].mean():.1f}")
            m3.metric("Điểm tổng hợp TB", f"{g_df['Tổng hợp'].mean():.1f} / 100")
            _lu = g_df["last_used_date"].max()
            m4.metric("Lần dùng gần nhất", _lu.strftime("%d/%m/%Y") if pd.notna(_lu) else "—")

            st.dataframe(
                pd.DataFrame({
                    "Kỹ năng": g_df["skill_name"],
                    "Kinh nghiệm (tháng)": g_df["experience_months"],
                    "Dùng gần nhất": g_df["last_used_date"].dt.strftime("%d/%m/%Y"),
                    "Dự án liên quan": g_df["project_list"].apply(lambda l: ", ".join(l) if l else "—"),
                    "Điểm tổng hợp": g_df["Tổng hợp"],
                }),
                hide_index=True, width="stretch",
                column_config={"Điểm tổng hợp": st.column_config.ProgressColumn(
                    "Điểm tổng hợp", min_value=0, max_value=100, format="%.1f")},
            )

            related_ids = sorted({p for lst in g_df["project_list"] for p in lst})
            if related_ids:
                st.markdown(f"**Các dự án sử dụng nhóm kỹ năng này ({len(related_ids)})**")
                for pid in related_ids:
                    st.markdown(f"- **{pid}** – {project_names.get(pid, 'Không rõ')}")

        st.caption("Bấm “Xem chi tiết” trên từng thẻ để mở cửa sổ thông tin ngay tại chỗ.")
        CARDS_PER_ROW = 3
        for row_start in range(0, len(groups), CARDS_PER_ROW):
            cols = st.columns(CARDS_PER_ROW)
            for col, group in zip(cols, groups[row_start : row_start + CARDS_PER_ROW]):
                meta = GROUP_META.get(group, DEFAULT_META)
                g_skills = skills[skills["skill_category"] == group]
                with col:
                    with st.container(border=True):
                        st.markdown(f"#### {group}")
                        st.metric("Số kỹ năng", len(g_skills))
                        st.write(meta["desc"])
                        st.markdown(" ".join(f"`{n}`" for n in g_skills["skill_name"]))
                        if st.button("Xem chi tiết", key=f"btn_{group}", width="stretch"):
                            group_dialog(group)
        st.markdown("[Về đầu trang](#top)")



    # ================================================================== #
    # MỤC 5: BIỂU ĐỒ RADAR
    # ================================================================== #
    if active["radar"]:
        st.write("")
        st.header("5. Biểu đồ Radar năng lực chuyên môn", anchor="sec-radar")

        c1, c2 = st.columns(2)
        with c1:
            chosen_groups = st.multiselect(
                "Chọn nhóm kỹ năng hiển thị", groups, default=groups, key="radar_groups"
            )
        with c2:
            chosen_sets = st.multiselect(
                "Bật/tắt bộ dữ liệu để so sánh",
                DATASETS,
                default=["Tổng hợp", "Kinh nghiệm thực hành", "Điểm học tập (GPA)"],
                key="radar_sets",
            )

        radar_df = skills[skills["skill_category"].isin(chosen_groups)]

        if radar_df.empty or not chosen_sets:
            st.info("Hãy chọn ít nhất một nhóm kỹ năng và một bộ dữ liệu.")
        else:
            if len(radar_df) < 3:
                st.warning("Biểu đồ Radar cần ít nhất 3 kỹ năng (3 trục) để hiển thị rõ ràng. "
                           "Hãy chọn thêm nhóm kỹ năng.")

            theta = radar_df["skill_name"].tolist()
            fig = go.Figure()
            for name in chosen_sets:
                fig.add_trace(
                    go.Scatterpolar(
                        r=radar_df[name].fillna(0).tolist(),
                        theta=theta,
                        fill="toself",
                        name=name,
                        fillcolor=hex_to_rgba(COLORS[name], 0.25),
                        line=dict(color=COLORS[name]),
                        customdata=radar_df.assign(
                            desc=radar_df["skill_name"].map(lambda n: wrap_tip(SKILL_DESC.get(n, "—")))
                        )[["skill_category", "desc", "experience_months"]].values,
                        hovertemplate="<b>%{theta}</b> · %{customdata[0]}<br>"
                                      + name + ": <b>%{r:.1f}</b> / 100<br>"
                                      "Kinh nghiệm: %{customdata[2]} tháng<br>"
                                      "<i>%{customdata[1]}</i><extra></extra>",
                    )
                )

            # Tùy chỉnh dữ liệu / hiển thị của các trace
            fig.update_traces(mode="lines+markers", marker=dict(size=7), line=dict(width=2))

            # Tùy chỉnh giao diện
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 100], tickvals=[0, 20, 40, 60, 80, 100],
                                    gridcolor="rgba(128,128,128,0.3)"),
                    angularaxis=dict(tickfont=dict(size=12)),
                    bgcolor="rgba(0,0,0,0)",
                ),
                showlegend=True,  # bấm vào legend cũng bật/tắt được từng bộ dữ liệu
                legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
                margin=dict(l=80, r=80, t=40, b=60),
                height=600,
                paper_bgcolor="rgba(0,0,0,0)",
                hoverlabel=dict(bgcolor="white", font_color="black", font_size=13, align="left"),
            )
            st.plotly_chart(fig, width="stretch", theme=None)

            with st.expander("Xem bảng điểm chi tiết"):
                st.dataframe(
                    radar_df[["skill_name", "skill_category"] + DATASETS].rename(
                        columns={"skill_name": "Kỹ năng", "skill_category": "Nhóm"}
                    ),
                    hide_index=True,
                    width="stretch",
                )
        st.markdown("[Về đầu trang](#top)")


    # ================================================================== #
    # MỤC 6: PHÂN TÍCH MỨC ĐỘ PHÁT TRIỂN KỸ NĂNG
    # ================================================================== #
    LINE_COLORS = PALETTE + ["#C77C48", "#5E548E", "#3D9970", "#B5838D"]
    SKILL_COMPONENTS = ["Kinh nghiệm thực hành", "Điểm học tập (GPA)", "Mức độ dùng trong dự án"]


    def timeline_points(gran: str):
        """Các mốc thời gian (nhãn, ngày) theo học kỳ hoặc theo tháng, nằm trong bộ lọc."""
        if gran == "Theo học kỳ":
            return [(x, semester_range(x)[1]) for x in sel_semesters]
        start = max(range_start, semester_range(all_sems[0])[0])
        end = min(range_end, semester_range(all_sems[-1])[1])
        if start > end:
            return []
        return [(p.strftime("%m/%Y"), p.end_time.normalize()) for p in pd.period_range(start, end, freq="M")]


    def build_skill_timeline(skills_df, points) -> pd.DataFrame:
        """Mức thành thạo ước tính của từng kỹ năng tại mỗi mốc thời gian.

        Dùng cùng công thức với điểm "Tổng hợp", nhưng chỉ tính bằng bằng chứng có được đến mốc đó:
        - kinh nghiệm tích lũy (từ ngày bắt đầu = lần dùng gần nhất trừ số tháng kinh nghiệm),
        - dự án đã kết thúc,
        - điểm các môn liên quan đã học xong.
        """
        sem_gpa = {}
        for r in acad_all[acad_all["gpa"].notna()].itertuples():
            sem_gpa.setdefault(r.subject, []).append((semester_range(r.semester)[1], r.gpa))
        proj_end = dict(zip(projects_all["project_id"], projects_all["end_dt"]))
        n_proj = max(len(projects_all), 1)

        rows = []
        for sk in skills_df.to_dict("records"):
            exp_total = float(sk["experience_months"])
            start = sk["last_used_date"] - pd.DateOffset(months=int(exp_total))
            for label, when in points:
                upper = min(when, sk["last_used_date"])
                exp_m = min(max((upper - start).days / 30.4375, 0.0), exp_total)
                parts = [
                    min(exp_m / months_for_100 * 100, 100.0),
                    sum(1 for p in sk["project_list"] if p in proj_end and proj_end[p] <= when) / n_proj * 100,
                ]
                vals = []
                for sub in SKILL_SUBJECTS.get(sk["skill_name"], []):
                    got = [g for e, g in sem_gpa.get(sub, []) if e <= when]
                    if got:
                        vals.append(max(got))
                if vals:
                    parts.append(sum(vals) / len(vals) / 4 * 100)
                rows.append({"label": label, "skill_name": sk["skill_name"],
                             "skill_category": sk["skill_category"], "score": sum(parts) / len(parts)})
        return pd.DataFrame(rows)


    if active["skilldev"]:
        st.write("")
        st.header("6. Phân tích mức độ phát triển kỹ năng", anchor="sec-skilldev")
        st.caption("Theo dõi sự phát triển kỹ năng chuyên môn theo thời gian. Dữ liệu lấy theo Bộ lọc dữ liệu ở thanh bên.")

        if skills.empty:
            st.info("Không có kỹ năng nào trong bộ lọc hiện tại.")
        else:
            # ---- 6.1 Số lượng kỹ năng theo nhóm + radar so sánh các nhóm ----
            grp = (skills.groupby("skill_category", sort=False)
                   .agg(n=("skill_name", "size"), freq=("Tần suất sử dụng", "mean"), prof=("Tổng hợp", "mean"),
                        names=("skill_name", lambda x: "<br>".join(x)))
                   .reset_index())

            radar_sets = st.multiselect(
                "Chỉ số hiển thị trên radar so sánh các nhóm",
                ["Mức độ thường xuyên sử dụng", "Mức thành thạo tổng hợp"],
                default=["Mức độ thường xuyên sử dụng", "Mức thành thạo tổng hợp"], key="sd_radar",
            )
            r1, r2 = st.columns(2)

            fig_cnt = go.Figure(go.Bar(
                x=grp["skill_category"], y=grp["n"], marker_color=NAVY, text=grp["n"], textposition="outside",
                customdata=grp[["names", "freq"]].values,
                hovertemplate="<b>%{x}</b><br>Số kỹ năng: <b>%{y}</b><br>"
                              "Tần suất sử dụng TB: %{customdata[1]:.1f} / 100<br>"
                              "──────────<br>%{customdata[0]}<extra></extra>",
            ))
            fig_cnt.update_layout(title=dict(text="Số lượng kỹ năng theo nhóm", x=0), height=420,
                                  yaxis=dict(title="Số kỹ năng", dtick=1, range=[0, int(grp["n"].max()) + 1]),
                                  hoverlabel=HOVER_STYLE, margin=dict(l=10, r=10, t=50, b=10))
            r1.plotly_chart(fig_cnt, width="stretch", theme=None)

            fig_grp = go.Figure()
            for name, col, color in (("Mức độ thường xuyên sử dụng", "freq", NAVY),
                                     ("Mức thành thạo tổng hợp", "prof", GOLD)):
                if name in radar_sets:
                    fig_grp.add_trace(go.Scatterpolar(
                        r=grp[col].round(1).tolist(), theta=grp["skill_category"].tolist(), name=name,
                        fill="toself", fillcolor=hex_to_rgba(color, 0.22), line=dict(color=color, width=2),
                        customdata=grp[["names"]].values,
                        hovertemplate="<b>%{theta}</b><br>" + name + ": <b>%{r:.1f}</b> / 100<br>"
                                      "──────────<br>%{customdata[0]}<extra></extra>",
                    ))
            fig_grp.update_traces(mode="lines+markers", marker=dict(size=7))
            fig_grp.update_layout(
                title=dict(text="So sánh giữa các nhóm kỹ năng", x=0), height=420,
                polar=dict(radialaxis=dict(range=[0, 100], tickvals=[0, 25, 50, 75, 100]), bgcolor="rgba(0,0,0,0)"),
                legend=dict(orientation="h", y=-0.12), hoverlabel=HOVER_STYLE, margin=dict(l=60, r=60, t=60, b=40),
            )
            if len(grp) < 3:
                r2.warning("Radar cần ít nhất 3 nhóm kỹ năng. Hãy mở rộng bộ lọc Nhóm kỹ năng.")
            r2.plotly_chart(fig_grp, width="stretch", theme=None)

            # ---- 6.2 Mức độ thường xuyên sử dụng của từng kỹ năng ----
            fq = skills.assign(**{"Dùng gần nhất": skills["last_used_date"].dt.strftime("%d/%m/%Y")}) \
                       .sort_values("Tần suất sử dụng")
            fig_fq = px.bar(
                fq, x="Tần suất sử dụng", y="skill_name", color="skill_category", orientation="h",
                hover_name="skill_name", range_x=[0, 100], text="Tần suất sử dụng",
                hover_data={"skill_category": True, "Tần suất sử dụng": ":.1f", "Độ gần đây": ":.1f",
                            "Mức độ dùng trong dự án": ":.1f", "Kinh nghiệm thực hành": ":.1f",
                            "Dùng gần nhất": True, "skill_name": False},
                category_orders={"skill_name": fq["skill_name"].tolist()},
                labels={"skill_category": "Nhóm", "skill_name": "Kỹ năng", "Tần suất sử dụng": "Tần suất sử dụng (0–100)"},
            )
            fig_fq.update_layout(title=dict(text="Mức độ thường xuyên sử dụng của từng kỹ năng (thang 0–100)", x=0),
                                 height=max(360, 38 * len(fq) + 120), legend_title_text="Nhóm kỹ năng",
                                 yaxis_title="", hoverlabel=HOVER_STYLE, margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig_fq, width="stretch", theme=None)
            st.caption(
                f"Tần suất sử dụng = trung bình của: độ gần đây (100 điểm nếu dùng vào ngày {ref_date:%d/%m/%Y}, "
                f"giảm dần về 0 sau {RECENCY_WINDOW_DAYS} ngày không dùng), mức độ dùng trong dự án và kinh nghiệm thực hành."
            )

            # ---- 6.3 Diễn biến mức độ thành thạo theo thời gian ----
            st.markdown("#### Diễn biến mức độ thành thạo theo thời gian")
            t1, t2 = st.columns(2)
            gran = t1.radio("Mốc thời gian", ["Theo học kỳ", "Theo tháng"], horizontal=True, key="sd_gran")
            target = t2.radio("Đối tượng", ["Theo nhóm kỹ năng", "Từng kỹ năng"], horizontal=True, key="sd_target")

            points = timeline_points(gran)
            if not points:
                st.info("Khoảng thời gian hoặc học kỳ đã chọn không có mốc nào để hiển thị.")
            else:
                tl_df = build_skill_timeline(skills, points)
                order = [p[0] for p in points]
                if target == "Theo nhóm kỹ năng":
                    plot_df = (tl_df.groupby(["label", "skill_category"], sort=False)["score"].mean()
                               .reset_index().rename(columns={"skill_category": "series"}))
                else:
                    plot_df = tl_df.rename(columns={"skill_name": "series"})

                fig_line = go.Figure()
                for i, (name, g) in enumerate(plot_df.groupby("series", sort=False)):
                    g = g.set_index("label").reindex(order).reset_index()
                    fig_line.add_trace(go.Scatter(
                        x=g["label"], y=g["score"], mode="lines+markers", name=name,
                        line=dict(color=LINE_COLORS[i % len(LINE_COLORS)], width=2.5), marker=dict(size=7),
                        hovertemplate="<b>" + name + "</b><br>%{x}<br>Mức thành thạo: <b>%{y:.1f}</b> / 100<extra></extra>",
                    ))
                fig_line.update_layout(
                    title=dict(text="Mức thành thạo ước tính theo thời gian", x=0), height=440,
                    yaxis=dict(range=[0, 100], title="Điểm (0–100)"),
                    xaxis=dict(categoryorder="array", categoryarray=order, title=""),
                    legend=dict(orientation="h", y=-0.18), hoverlabel=HOVER_STYLE, margin=dict(l=10, r=10, t=50, b=10),
                )
                st.plotly_chart(fig_line, width="stretch", theme=None)
                st.caption(
                    "Mức thành thạo tại mỗi mốc được ước tính từ kinh nghiệm đã tích lũy, dự án đã kết thúc và điểm các môn "
                    "liên quan đã học xong. Ngày bắt đầu của kỹ năng được suy ra: lần dùng gần nhất trừ đi số tháng kinh nghiệm."
                )

                # ---- 6.4 Kỹ năng tiến bộ nhiều nhất / sử dụng ít nhất ----
                st.markdown("#### Kỹ năng tiến bộ nhiều nhất và kỹ năng sử dụng ít nhất")
                if len(points) < 2:
                    st.info("Cần ít nhất hai mốc thời gian để xác định mức tiến bộ. Hãy mở rộng bộ lọc.")
                else:
                    first = tl_df[tl_df["label"] == order[0]].set_index("skill_name")["score"]
                    last = tl_df[tl_df["label"] == order[-1]].set_index("skill_name")["score"]
                    prog = pd.DataFrame({"first": first, "last": last})
                    prog["delta"] = prog["last"] - prog["first"]
                    prog = prog.join(skills.set_index("skill_name")[
                        ["skill_category", "Tần suất sử dụng", "Độ gần đây", "last_used_date"] + SKILL_COMPONENTS])

                    best = prog["delta"].idxmax()
                    least_used = prog.sort_values(["Tần suất sử dụng", "last_used_date"]).head(3)
                    m1, m2 = st.columns(2)
                    m1.metric(f"Tiến bộ nhiều nhất ({order[0]} → {order[-1]})", best,
                              delta=f"{prog.loc[best, 'delta']:+.1f} điểm")
                    m2.metric("Sử dụng ít nhất (tần suất sử dụng thấp nhất)", least_used.index[0],
                              delta=f"{least_used['Tần suất sử dụng'].iloc[0]:.1f} / 100", delta_color="off")

                    p1, p2 = st.columns(2)
                    pd_sorted = prog.sort_values("delta")
                    fig_delta = go.Figure(go.Bar(
                        x=pd_sorted["delta"], y=pd_sorted.index, orientation="h",
                        marker_color=[NAVY if v >= 0 else BURGUNDY for v in pd_sorted["delta"]],
                        customdata=pd_sorted[["first", "last", "skill_category"]].values,
                        hovertemplate="<b>%{y}</b> · %{customdata[2]}<br>Đầu kỳ: %{customdata[0]:.1f}<br>"
                                      "Cuối kỳ: %{customdata[1]:.1f}<br>Thay đổi: <b>%{x:+.1f}</b> điểm<extra></extra>",
                    ))
                    fig_delta.update_layout(title=dict(text="Mức thay đổi điểm theo kỹ năng", x=0),
                                            height=max(320, 34 * len(pd_sorted) + 100), xaxis_title="Điểm thay đổi",
                                            hoverlabel=HOVER_STYLE, margin=dict(l=10, r=10, t=50, b=10))
                    p1.plotly_chart(fig_delta, width="stretch", theme=None)

                    least_tbl = least_used.copy()
                    _freq_parts = ["Độ gần đây", "Mức độ dùng trong dự án", "Kinh nghiệm thực hành"]
                    least_tbl["Thành phần thấp nhất"] = least_tbl[_freq_parts].astype(float).idxmin(axis=1)
                    least_tbl["Dùng gần nhất"] = least_tbl["last_used_date"].dt.strftime("%d/%m/%Y")
                    p2.markdown("**Ba kỹ năng có tần suất sử dụng thấp nhất**")
                    p2.dataframe(
                        least_tbl.reset_index().rename(columns={"skill_name": "Kỹ năng", "skill_category": "Nhóm"})
                        [["Kỹ năng", "Nhóm", "Tần suất sử dụng", "Dùng gần nhất", "Thành phần thấp nhất"]],
                        hide_index=True, width="stretch",
                        column_config={"Tần suất sử dụng": st.column_config.ProgressColumn(
                            "Tần suất sử dụng", min_value=0, max_value=100, format="%.1f")},
                    )
                    p2.caption("Tần suất sử dụng = trung bình của độ gần đây, mức dùng trong dự án và kinh nghiệm thực hành.")
        st.markdown("[Về đầu trang](#top)")


    # ================================================================== #
    # MỤC 7: THỐNG KÊ VÀ PHÂN TÍCH CÁC NHÓM NĂNG LỰC NỔI BẬT (BONUS)
    # ================================================================== #
    CERT_TARGET = 3      # số chứng chỉ liên quan để đạt 100 điểm tiêu chí chứng chỉ
    PROJECT_TARGET = 3   # số dự án để đạt 100 điểm tiêu chí số dự án
    TEAM_TARGET = 4      # quy mô nhóm trung bình tương ứng 100 điểm

    # Mỗi nhóm năng lực được chấm trên các tiêu chí lấy từ dữ liệu CV. Có thể chỉnh danh sách bên dưới.
    COMPETENCIES = [
        {"name": "Năng lực lập trình và xử lý dữ liệu",
         "criteria": ["skills", "gpa", "projects", "certs"],
         "skill_categories": ["Programming Language", "Data Processing", "Database & Query"],
         "subjects": ["Nhập môn lập trình", "Lập trình Python", "SQL Cơ bản", "SQL Nâng cao",
                      "Phân tích dữ liệu với Pandas", "Phân tích dữ liệu với NumPy"],
         "cert_categories": ["Python", "Data Warehouse", "Excel"]},
        {"name": "Năng lực phân tích và khai phá dữ liệu",
         "criteria": ["skills", "gpa", "projects", "certs"],
         "skill_categories": ["Data Analysis"],
         "subjects": ["Phân tích dữ liệu cơ bản", "Phân tích dữ liệu nâng cao", "Xác suất và thống kê",
                      "Nhập môn xử lý dữ liệu"],
         "cert_categories": ["Data Analysis", "Statistics"]},
        {"name": "Năng lực trực quan hóa dữ liệu",
         "criteria": ["skills", "gpa", "projects", "certs"],
         "skill_categories": ["Data Visualization"],
         "subjects": ["Trực quan dữ liệu cơ bản", "Trực quan dữ liệu nâng cao", "Câu chuyện dữ liệu",
                      "Trực quan dữ liệu với Python"],
         "cert_categories": ["Data Visualization", "Power BI"]},
        {"name": "Năng lực xây dựng mô hình Machine Learning",
         "criteria": ["skills", "gpa", "projects", "certs"],
         "skill_categories": ["Machine Learning"],
         "subjects": [],
         "cert_categories": ["Machine Learning"]},
        {"name": "Năng lực nghiên cứu và giải quyết vấn đề",
         "criteria": ["gpa", "project_count", "certs"],
         "skill_categories": [],
         "subjects": ["Dự án mẫu (XLDL)", "Dự án 1 (XLDL)", "Khởi sự doanh nghiệp", "Câu chuyện dữ liệu"],
         "cert_categories": ["Business"]},
        {"name": "Năng lực làm việc nhóm và quản lý dự án",
         "criteria": ["gpa", "team_share", "team_size"],
         "skill_categories": [],
         "subjects": ["Dự án mẫu (XLDL)", "Dự án 1 (XLDL)", "Khởi sự doanh nghiệp"],
         "cert_categories": []},
    ]
    CRITERIA_LABELS = {
        "skills": "Kỹ năng chuyên môn", "gpa": "Kết quả học tập", "projects": "Thực hành dự án",
        "certs": "Chứng chỉ", "project_count": "Số dự án thực hiện",
        "team_share": "Dự án làm việc nhóm", "team_size": "Quy mô nhóm",
    }
    CRITERIA_DESC = {
        "skills": "Điểm tổng hợp trung bình của các kỹ năng thuộc nhóm.",
        "gpa": "GPA trung bình (thang 4 quy về 100) của các môn liên quan, lấy lần học cao nhất.",
        "projects": "Tỷ lệ dự án có sử dụng ít nhất một kỹ năng thuộc nhóm.",
        "certs": f"Số chứng chỉ thuộc lĩnh vực liên quan so với mức chuẩn {CERT_TARGET} chứng chỉ.",
        "project_count": f"Số dự án đã thực hiện so với mức chuẩn {PROJECT_TARGET} dự án.",
        "team_share": "Tỷ lệ dự án có từ 2 thành viên trở lên.",
        "team_size": f"Quy mô nhóm trung bình so với mức chuẩn {TEAM_TARGET} thành viên.",
    }


    def mean_or_none(vals):
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None


    def competency_table(skills_df, acad_df, projects_df, certs_df) -> pd.DataFrame:
        best = best_attempts(acad_df)
        gpa_map = dict(zip(best["subject"], best["gpa"]))
        proj_ids = set(projects_df["project_id"])
        rows = []
        for c in COMPETENCIES:
            sk = skills_df[skills_df["skill_category"].isin(c["skill_categories"])]
            crit = {}
            for key in c["criteria"]:
                val = None
                if key == "skills":
                    val = float(sk["Tổng hợp"].mean()) if len(sk) else None
                elif key == "gpa":
                    got = [gpa_map[x] for x in c["subjects"] if x in gpa_map]
                    val = mean_or_none(got) / 4 * 100 if got else None
                elif key == "projects":
                    used = set().union(*sk["project_list"]) & proj_ids if len(sk) else set()
                    val = len(used) / len(proj_ids) * 100 if proj_ids and len(sk) else None
                elif key == "certs":
                    n = int(certs_df["cert_category"].isin(c["cert_categories"]).sum())
                    val = min(n / CERT_TARGET, 1.0) * 100
                elif key == "project_count":
                    val = min(len(proj_ids) / PROJECT_TARGET, 1.0) * 100 if proj_ids else None
                elif key == "team_share":
                    val = float((projects_df["team_size"] >= 2).mean() * 100) if len(projects_df) else None
                elif key == "team_size":
                    val = min(float(projects_df["team_size"].mean()) / TEAM_TARGET, 1.0) * 100 if len(projects_df) else None
                crit[key] = val
            # Chứng chỉ bằng 0 không phải là bằng chứng: nếu chỉ có tiêu chí chứng chỉ thì coi như chưa có dữ liệu
            evidence = [v for k, v in crit.items() if v is not None and not (k == "certs" and v == 0)]
            total = mean_or_none([v for v in crit.values() if v is not None]) if evidence else None
            rows.append({"name": c["name"], "crit": crit, "total": total})
        return pd.DataFrame(rows)


    if active["competency"]:
        st.write("")
        st.header("7. Thống kê và phân tích các nhóm năng lực nổi bật", anchor="sec-competency")
        st.caption("Mỗi nhóm năng lực được chấm theo các tiêu chí lấy từ dữ liệu CV (kỹ năng, học tập, dự án, chứng chỉ). "
                   "Điểm tổng hợp là trung bình cộng các tiêu chí có dữ liệu. Tính trên dữ liệu đang lọc.")

        comp = competency_table(skills, acad, projects, certs)
        ranked = comp[comp["total"].notna()].sort_values("total", ascending=False).reset_index(drop=True)
        unranked = comp[comp["total"].isna()]

        if ranked.empty:
            st.info("Chưa đủ dữ liệu để đánh giá. Hãy mở rộng Bộ lọc dữ liệu.")
        else:
            def best_crit(crit: dict) -> str:
                valid = {k: v for k, v in crit.items() if v is not None}
                k = max(valid, key=valid.get)
                return f"Cao nhất ở: {CRITERIA_LABELS[k]} ({valid[k]:.0f}/100)"

            st.markdown("#### Ba nhóm năng lực nổi bật nhất")
            rank_colors = [GOLD, SLATE, "#8C6A4B"]
            top = ranked.head(3)
            for col, (i, r) in zip(st.columns(3), top.iterrows()):
                col.markdown(
                    kpi_html(f"Hạng {i + 1}", rank_colors[i], r["name"], f"{r['total']:.1f} / 100",
                             "Điểm đánh giá tổng hợp của nhóm năng lực.", best_crit(r["crit"])),
                    unsafe_allow_html=True,
                )

            st.markdown("#### Xếp hạng các nhóm năng lực")

            def crit_lines(crit: dict) -> str:
                return "<br>".join(f"{CRITERIA_LABELS[k]}: <b>{v:.0f}</b>" for k, v in crit.items() if v is not None)

            rk = ranked.sort_values("total")
            fig_rank = go.Figure(go.Bar(
                x=rk["total"], y=rk["name"], orientation="h",
                marker_color=[GOLD if n in set(top["name"]) else NAVY for n in rk["name"]],
                text=rk["total"].map(lambda v: f"{v:.1f}"), textposition="outside",
                customdata=[crit_lines(c) for c in rk["crit"]],
                hovertemplate="<b>%{y}</b><br>Điểm tổng hợp: <b>%{x:.1f}</b> / 100<br>──────────<br>"
                              "%{customdata}<extra></extra>",
            ))
            fig_rank.update_layout(height=max(320, 56 * len(rk) + 100), xaxis=dict(range=[0, 110], title="Điểm (0–100)"),
                                   yaxis_title="", hoverlabel=HOVER_STYLE, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_rank, width="stretch", theme=None)

            tbl = pd.DataFrame({
                "Hạng": range(1, len(ranked) + 1),
                "Nhóm năng lực": ranked["name"],
                **{CRITERIA_LABELS[k]: [c.get(k) for c in ranked["crit"]] for k in CRITERIA_LABELS
                   if any(c.get(k) is not None for c in ranked["crit"])},
                "Điểm tổng hợp": ranked["total"].round(1),
            })
            crit_cols = {col: st.column_config.NumberColumn(col, format="%.0f")
                         for col in tbl.columns if col not in ("Hạng", "Nhóm năng lực", "Điểm tổng hợp")}
            st.dataframe(
                tbl, hide_index=True, width="stretch",
                column_config={**crit_cols, "Điểm tổng hợp": st.column_config.ProgressColumn(
                    "Điểm tổng hợp", min_value=0, max_value=100, format="%.1f")},
            )
            if len(unranked):
                st.caption("Chưa có dữ liệu để đánh giá: " + "; ".join(unranked["name"]) +
                           ". Các nhóm này không được xếp hạng.")

        with st.expander("Tiêu chí đánh giá"):
            st.markdown("\n".join(f"- **{CRITERIA_LABELS[k]}**: {v}" for k, v in CRITERIA_DESC.items()))
            st.markdown("Việc gán kỹ năng, môn học và lĩnh vực chứng chỉ cho từng nhóm nằm trong danh sách "
                        "`COMPETENCIES` của mã nguồn, có thể chỉnh lại.")
        st.markdown("[Về đầu trang](#top)")


    # ================================================================== #
    # MỤC 8: THỐNG KÊ CHỨNG CHỈ VÀ DỰ ÁN CÁ NHÂN
    # ================================================================== #
    def donut(labels, values, details, title, colors=None, height=360):
        fig = go.Figure(go.Pie(
            labels=labels, values=values, hole=0.55, sort=False, customdata=details, textinfo="label+percent",
            marker=dict(colors=colors or (PALETTE * 4)[:len(labels)], line=dict(color="white", width=2)),
            hovertemplate="<b>%{label}</b>: %{value} (%{percent})<br>──────────<br>%{customdata}<extra></extra>",
        ))
        fig.update_layout(title=dict(text=title, x=0), height=height, showlegend=False,
                          hoverlabel=HOVER_STYLE, margin=dict(l=10, r=10, t=50, b=10))
        return fig


    def name_list(names, limit: int = 6) -> str:
        names = list(names)
        return "<br>".join(wrap_tip(n, 48) for n in names[:limit]) + ("<br>…" if len(names) > limit else "")


    PROJECT_STATUS_COLORS = {"Hoàn thành": NAVY, "Đang thực hiện": TEAL, "Chưa bắt đầu": "#9AA5B5"}

    if active["certproj"]:
        st.write("")
        st.header("8. Thống kê chứng chỉ và dự án cá nhân", anchor="sec-certproj")
        tab_c, tab_p = st.tabs(["Chứng chỉ", "Dự án"])

        # ---------------------------- CHỨNG CHỈ ---------------------------- #
        with tab_c:
            if certs.empty:
                st.info("Không có chứng chỉ nào trong bộ lọc hiện tại.")
            else:
                cc = certs.assign(year=certs["issue_dt"].dt.year)
                by_cat = cc.groupby("cert_category").agg(n=("cert_id", "size"), names=("cert_name", list)) \
                           .sort_values("n", ascending=False).reset_index()
                by_year = cc.groupby("year").agg(n=("cert_id", "size"), names=("cert_name", list)).reset_index()

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Tổng số chứng chỉ đã đạt", len(cc))
                m2.metric("Số lĩnh vực", cc["cert_category"].nunique())
                m3.metric("Số đơn vị cấp", cc["issuing_organization"].nunique())
                m4.metric("Năm đạt nhiều nhất", int(by_year.sort_values("n", ascending=False)["year"].iloc[0]))

                # Cơ cấu chứng chỉ theo lĩnh vực: biểu đồ donut + bảng chi tiết từng lĩnh vực
                c1, c2 = st.columns([3, 2])
                fig_cat = donut(by_cat["cert_category"], by_cat["n"], [name_list(x) for x in by_cat["names"]],
                                "Cơ cấu chứng chỉ theo lĩnh vực", height=420)
                fig_cat.update_traces(textinfo="value+percent", textposition="inside", insidetextorientation="horizontal")
                fig_cat.update_layout(
                    showlegend=True, legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"),
                    annotations=[dict(text=f"{len(cc)}<br>chứng chỉ", showarrow=False, font_size=18)])
                c1.plotly_chart(fig_cat, width="stretch", theme=None)

                c2.markdown("**Chi tiết theo lĩnh vực**")
                c2.dataframe(
                    pd.DataFrame({
                        "Lĩnh vực": by_cat["cert_category"],
                        "Số chứng chỉ": by_cat["n"],
                        "Tỷ lệ": [f"{v / len(cc) * 100:.1f}%" for v in by_cat["n"]],
                        "Chứng chỉ": [", ".join(x) for x in by_cat["names"]],
                    }),
                    hide_index=True, width="stretch", height=420,
                    column_config={"Số chứng chỉ": st.column_config.ProgressColumn(
                        "Số chứng chỉ", min_value=0, max_value=int(by_cat["n"].max()), format="%d")},
                )

                fig_year = go.Figure(go.Bar(
                    x=by_year["year"].astype(int).astype(str), y=by_year["n"], marker_color=NAVY,
                    text=by_year["n"], textposition="outside",
                    customdata=[name_list(x) for x in by_year["names"]],
                    hovertemplate="<b>Năm %{x}</b><br>Số chứng chỉ: <b>%{y}</b><br>──────────<br>%{customdata}<extra></extra>",
                ))
                fig_year.update_layout(title=dict(text="Số chứng chỉ theo năm đạt được", x=0), height=340,
                                       yaxis=dict(title="Số chứng chỉ", dtick=1, range=[0, int(by_year["n"].max()) + 2]),
                                       hoverlabel=HOVER_STYLE, margin=dict(l=10, r=10, t=50, b=10))
                st.plotly_chart(fig_year, width="stretch", theme=None)

                with st.expander("Danh sách chứng chỉ đã đạt"):
                    st.dataframe(
                        cc.sort_values("issue_dt", ascending=False)[
                            ["cert_name", "issuing_organization", "cert_category", "issue_dt", "credential_url"]]
                        .rename(columns={"cert_name": "Chứng chỉ", "issuing_organization": "Đơn vị cấp",
                                         "cert_category": "Lĩnh vực", "issue_dt": "Ngày cấp",
                                         "credential_url": "Liên kết"}),
                        hide_index=True, width="stretch",
                        column_config={
                            "Ngày cấp": st.column_config.DateColumn("Ngày cấp", format="DD/MM/YYYY"),
                            "Liên kết": st.column_config.LinkColumn("Liên kết", display_text="Xem"),
                        },
                    )

        # ------------------------------ DỰ ÁN ------------------------------ #
        with tab_p:
            if projects.empty:
                st.info("Không có dự án nào trong bộ lọc hiện tại.")
            else:
                pj = projects.copy()
                pj["category"] = pj["project_category"].fillna("Khác")
                pj["days"] = (pj["end_dt"] - pj["start_dt"]).dt.days + 1
                _today = pd.Timestamp.today().normalize()
                pj["status"] = pj.apply(
                    lambda r: "Hoàn thành" if r["end_dt"] <= _today
                    else ("Đang thực hiện" if r["start_dt"] <= _today else "Chưa bắt đầu"), axis=1)
                pj["techs"] = pj["technologies"].apply(split_techs)
                pj["name_w"] = pj["project_name"].apply(lambda t: wrap_tip(t, 45))
                pj["tech_w"] = pj["techs"].apply(lambda l: wrap_tip(", ".join(l), 40))

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Tổng số dự án", len(pj))
                m2.metric("Số lĩnh vực", pj["category"].nunique())
                m3.metric("Số công nghệ", len({t for l in pj["techs"] for t in l}))
                m4.metric("Thời gian TB (ngày)", f"{pj['days'].mean():.0f}")
                m5.metric("Đã hoàn thành", f"{int((pj['status'] == 'Hoàn thành').sum())}/{len(pj)}",
                          help="Trạng thái được suy ra từ ngày kết thúc so với hôm nay (dữ liệu không có cột trạng thái).")

                p1, p2 = st.columns(2)
                by_pcat = pj.groupby("category").agg(n=("project_id", "size"), names=("project_name", list)).reset_index()
                p1.plotly_chart(
                    donut(by_pcat["category"], by_pcat["n"], [name_list(x) for x in by_pcat["names"]],
                          "Phân loại dự án theo lĩnh vực"),
                    width="stretch", theme=None)
                by_stat = pj.groupby("status").agg(n=("project_id", "size"), names=("project_name", list)).reset_index()
                p2.plotly_chart(
                    donut(by_stat["status"], by_stat["n"], [name_list(x) for x in by_stat["names"]],
                          "Dự án theo trạng thái hoàn thành",
                          colors=[PROJECT_STATUS_COLORS[x] for x in by_stat["status"]]),
                    width="stretch", theme=None)

                p3, p4 = st.columns(2)
                tech_rows = [(t, r.project_id) for r in pj.itertuples() for t in r.techs]
                tech_df = (pd.DataFrame(tech_rows, columns=["tech", "pid"]).groupby("tech")
                           .agg(n=("pid", "size"), ids=("pid", lambda x: "<br>".join(x))).sort_values("n").reset_index())
                fig_tech = go.Figure(go.Bar(
                    x=tech_df["n"], y=tech_df["tech"], orientation="h", marker_color=NAVY,
                    text=tech_df["n"], textposition="outside", customdata=tech_df["ids"],
                    hovertemplate="<b>%{y}</b><br>Số dự án sử dụng: <b>%{x}</b><br>──────────<br>%{customdata}<extra></extra>",
                ))
                fig_tech.update_layout(title=dict(text="Số lượng dự án theo công nghệ", x=0),
                                       height=max(340, 32 * len(tech_df) + 100),
                                       xaxis=dict(dtick=1, range=[0, int(tech_df["n"].max()) + 1]), yaxis_title="",
                                       hoverlabel=HOVER_STYLE, margin=dict(l=10, r=10, t=50, b=10))
                p3.plotly_chart(fig_tech, width="stretch", theme=None)

                dur = pj.sort_values("days")
                fig_dur = go.Figure(go.Bar(
                    x=dur["days"], y=dur["project_id"], orientation="h", marker_color=TEAL,
                    text=dur["days"], textposition="outside",
                    customdata=dur[["name_w", "start_dt", "end_dt", "team_size"]].assign(
                        start_dt=dur["start_dt"].dt.strftime("%d/%m/%Y"), end_dt=dur["end_dt"].dt.strftime("%d/%m/%Y")).values,
                    hovertemplate="<b>%{y}</b><br>%{customdata[0]}<br>──────────<br>"
                                  "Thời gian thực hiện: <b>%{x}</b> ngày<br>%{customdata[1]} → %{customdata[2]}<br>"
                                  "Nhóm: %{customdata[3]} người<extra></extra>",
                ))
                fig_dur.update_layout(title=dict(text="Thời gian thực hiện của từng dự án (ngày)", x=0),
                                      height=max(340, 32 * len(dur) + 100), yaxis_title="", xaxis_title="Số ngày",
                                      hoverlabel=HOVER_STYLE, margin=dict(l=10, r=10, t=50, b=10))
                p4.plotly_chart(fig_dur, width="stretch", theme=None)

                fig_gantt = px.timeline(
                    pj, x_start="start_dt", x_end="end_dt", y="project_id", color="status",
                    color_discrete_map=PROJECT_STATUS_COLORS,
                    custom_data=["name_w", "tech_w", "days", "team_size", "status"],
                )
                fig_gantt.update_traces(hovertemplate=(
                    "<b>%{y}</b> · %{customdata[4]}<br>%{customdata[0]}<br>──────────<br>"
                    "Công nghệ: %{customdata[1]}<br>Thời gian: <b>%{customdata[2]}</b> ngày<br>"
                    "Nhóm: <b>%{customdata[3]}</b> người<extra></extra>"))
                fig_gantt.update_layout(title=dict(text="Quá trình tham gia và hoàn thành dự án", x=0), height=300,
                                        yaxis=dict(title="", autorange="reversed"), xaxis_title="Thời gian",
                                        legend_title_text="Trạng thái", hoverlabel=HOVER_STYLE,
                                        margin=dict(l=10, r=10, t=50, b=10))
                st.plotly_chart(fig_gantt, width="stretch", theme=None)

                cat_sum = pj.groupby("category")["days"].sum()
                cats = cat_sum.index.tolist()
                fig_tree = go.Figure(go.Treemap(
                    labels=["Dự án"] + cats + pj["project_id"].tolist(),
                    parents=[""] + ["Dự án"] * len(cats) + pj["category"].tolist(),
                    values=[int(pj["days"].sum())] + [int(cat_sum[c]) for c in cats] + pj["days"].astype(int).tolist(),
                    customdata=[""] + [""] * len(cats) + (pj["name_w"] + "<br>Công nghệ: " + pj["tech_w"]).tolist(),
                    branchvalues="total", textinfo="label+value",
                    marker=dict(colors=[NAVY] + [TEAL] * len(cats) + [SLATE] * len(pj)),
                    hovertemplate="<b>%{label}</b><br>%{value} ngày<br>%{customdata}<extra></extra>",
                ))
                fig_tree.update_layout(title=dict(text="Phân bố dự án theo lĩnh vực (kích thước theo số ngày thực hiện)", x=0),
                                       height=380, hoverlabel=HOVER_STYLE, margin=dict(l=10, r=10, t=50, b=10))
                st.plotly_chart(fig_tree, width="stretch", theme=None)
        st.markdown("[Về đầu trang](#top)")


    # ================================================================== #
    # MỤC 9: LỌC DỰ ÁN XỬ LÝ DỮ LIỆU THEO CÔNG NGHỆ
    # ================================================================== #

    # Các lựa chọn lọc theo đề bài
    LANGUAGE_OPTIONS = ["Python", "R", "SQL"]
    TOOL_OPTIONS = ["Pandas", "NumPy", "Excel", "Power BI", "Tableau", "Streamlit", "Scikit-learn"]
    METHOD_OPTIONS = ["Data Cleaning", "EDA", "Statistical Analysis", "Machine Learning"]
    DATATYPE_OPTIONS = ["Structured Data", "Text Data", "Time Series", "Image Data"]

    # Tên kỹ năng trong skills.csv -> tên phương pháp
    SKILL_TO_METHOD = {
        "Data Cleaning": "Data Cleaning",
        "Exploratory Data Analysis (EDA)": "EDA",
        "Statistical Analysis": "Statistical Analysis",
        "Machine Learning": "Machine Learning",
    }
    # Từ khóa trong cột technologies -> tên phương pháp
    TECH_TO_METHOD = {"Statistics": "Statistical Analysis", "Machine Learning": "Machine Learning"}

    # ------------------------------------------------------------------ #
    # THÔNG TIN BỔ SUNG CHO TỪNG DỰ ÁN
    # 5 file CV không có các cột: nguồn dữ liệu, số bản ghi/thuộc tính, kết quả,
    # loại dữ liệu, hình minh họa -> khai báo thêm ở đây. Mục nào để None thì app
    # hiển thị "Chưa cập nhật". Các giá trị dưới đây được suy ra từ cột description,
    # bạn hãy kiểm tra và chỉnh lại cho đúng thực tế.
    #
    #   dataset_source : nguồn dữ liệu
    #   dataset_file   : đường dẫn file dữ liệu (tương đối với thư mục app). Nếu có,
    #                    app tự đếm số bản ghi + số thuộc tính
    #   n_records / n_attributes : nhập tay nếu không có dataset_file
    #   data_types     : danh sách trong DATATYPE_OPTIONS
    #   results        : kết quả đạt được
    #   image          : đường dẫn ảnh minh họa; nếu bỏ trống, app tự tìm images/<project_id>.png|jpg
    # ------------------------------------------------------------------ #
    PROJECT_EXTRA = {
        "PRJ001": {
            "dataset_source": "Kaggle – dữ liệu bán hàng chuỗi siêu thị Walmart 2021–2024",
            "dataset_file": None,
            "n_records": None,
            "n_attributes": None,
            "data_types": ["Structured Data", "Time Series"],
            "results": "Báo cáo Dashboard Power BI phân tích cơ hội tăng trưởng và chiến thuật vận hành "
                       "của chuỗi Walmart tại các bang ở Hoa Kỳ.",
            "image": None,
        },
        "PRJ002": {
            "dataset_source": None,
            "dataset_file": None,
            "n_records": None,
            "n_attributes": None,
            "data_types": ["Structured Data", "Time Series"],
            "results": "Báo cáo Power BI phân tích bán hàng & vận hành của doanh nghiệp phân phối "
                       "thực phẩm bổ sung (2020 – quý I/2025).",
            "image": None,
        },
        "PRJ003": {
            "dataset_source": "OpenF1 API (thu thập bằng Python qua HTTP Request), giải đua F1 2023–2026",
            "dataset_file": None,
            "n_records": None,
            "n_attributes": None,
            "data_types": ["Structured Data", "Time Series"],
            "results": "Báo cáo Power BI phân tích chiến thuật thi đấu và hiệu suất vận hành của các đội đua.",
            "image": None,
        },
        "PRJ004": {
            "dataset_source": "Open-Meteo API (thời tiết hằng ngày từ 01/01/2026) và GitHub vietnamese-provinces-database "
                              "(ranh giới xã/phường sau 01/07/2025)",
            "dataset_file": None,
            "n_records": None,
            "n_attributes": None,
            "data_types": ["Structured Data", "Time Series"],
            "results": "Ứng dụng Streamlit bản đồ choropleth thời tiết theo xã/phường của Hà Nội, có biểu đồ theo ngày "
                       "và bảng xếp hạng theo nhiệt độ, lượng mưa, sức gió.",
            "image": None,
            "demo": "weather",
        },
        "PRJ005": {
            "dataset_source": "Kaggle – House Price (juhibhojani/house-price)",
            "dataset_file": None,
            "n_records": 187531,
            "n_attributes": 21,
            "data_types": ["Structured Data"],
            "results": "Random Forest tốt nhất: Accuracy 94,4%, Precision 95,7%, Recall 93,0%, F1 94,4% "
                       "(Decision Tree: 92,6%; Logistic Regression: 85,7% Accuracy) trên 12.000 mẫu kiểm tra.",
            "image": None,
            "demo": "ml",
        },
    }
    NA_TEXT = "_Chưa cập nhật_"


    @st.cache_data
    def count_dataset(path: str):
        """Đếm số bản ghi và số thuộc tính của file dữ liệu (CSV/Excel)."""
        p = Path(path)
        df = pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_excel(p)
        return len(df), df.shape[1]


    def find_image(pid: str, custom=None):
        if custom and (BASE_DIR / custom).exists():
            return str(BASE_DIR / custom)
        # Ảnh minh họa chủ đề dự án: images/<project_id>_cover.png (ưu tiên), hoặc images/<project_id>.png
        for stem in (f"{pid}_cover", pid):
            for folder in (BASE_DIR / "images", DATA_DIR / "images"):
                for ext in ("png", "jpg", "jpeg", "webp"):
                    f = folder / f"{stem}.{ext}"
                    if f.exists():
                        return str(f)
        return None


    def build_project_table(projects_df: pd.DataFrame, skills_df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for _, p in projects_df.iterrows():
            pid = p["project_id"]
            extra = PROJECT_EXTRA.get(pid, {})
            techs = [t.strip() for t in str(p["technologies"]).split(",") if t.strip()]

            # Kỹ năng được gán cho dự án qua cột related_projects của skills.csv
            linked = skills_df[skills_df["project_list"].apply(lambda l, pid=pid: pid in l)]
            names = {n.lower() for n in techs} | {n.lower() for n in linked["skill_name"]}

            languages = [x for x in LANGUAGE_OPTIONS if x.lower() in names]
            tools = [x for x in TOOL_OPTIONS if x.lower() in names]

            methods = {SKILL_TO_METHOD[n] for n in linked["skill_name"] if n in SKILL_TO_METHOD}
            methods |= {TECH_TO_METHOD[t] for t in techs if t in TECH_TO_METHOD}
            methods = [m for m in METHOD_OPTIONS if m in methods]

            n_rec, n_attr = extra.get("n_records"), extra.get("n_attributes")
            if extra.get("dataset_file") and (BASE_DIR / extra["dataset_file"]).exists():
                n_rec, n_attr = count_dataset(str(BASE_DIR / extra["dataset_file"]))

            rows.append(
                {
                    "project_id": pid,
                    "name": p["project_name"],
                    "description": p["description"],
                    "start": p["start_date"],
                    "end": p["end_date"],
                    "team_size": p["team_size"],
                    "technologies": techs,
                    "languages": languages,
                    "tools": tools,
                    "methods": methods,
                    "data_types": extra.get("data_types", []),
                    "dataset_source": extra.get("dataset_source"),
                    "n_records": n_rec,
                    "n_attributes": n_attr,
                    "results": extra.get("results"),
                    "image": find_image(pid, extra.get("image")),
                    "github_url": p["github_url"] if pd.notna(p["github_url"]) else None,
                    "demo_url": p["demo_url"] if pd.notna(p["demo_url"]) else None,
                }
            )
        cols = ["project_id", "name", "description", "start", "end", "team_size", "technologies", "languages",
                "tools", "methods", "data_types", "dataset_source", "n_records", "n_attributes", "results",
                "image", "github_url", "demo_url"]
        return pd.DataFrame(rows, columns=cols)


    proj_df = build_project_table(projects, skills_raw)
    proj_df = proj_df.astype(object).where(proj_df.notna(), None)  # NaN -> None để kiểm tra `if value` đúng

    if active["filter"]:
        st.write("")
        st.header("9. Lọc dự án xử lý dữ liệu theo công nghệ", anchor="sec-filter")
        if proj_df.empty:
            st.info("Không có dự án nào khớp Bộ lọc dữ liệu ở thanh bên.")
        else:
            # ---------------------------- BỘ LỌC ------------------------------- #
            top1, top2 = st.columns([1, 2])
            with top1:
                show_all = st.checkbox("Hiển thị tất cả dự án", value=False, key="flt_all",
                                       help="Bỏ qua mọi điều kiện lọc bên dưới.")
            with top2:
                match_mode = st.radio(
                    "Khi chọn nhiều giá trị trong cùng một bộ lọc",
                    ["Có bất kỳ (OR)", "Có tất cả (AND)"],
                    horizontal=True,
                    key="flt_mode",
                    disabled=show_all,
                    help="Giữa các bộ lọc khác nhau, điều kiện luôn được kết hợp bằng AND.",
                )

            f1, f2, f3, f4 = st.columns(4)
            sel_lang = smart_multiselect("Ngôn ngữ", LANGUAGE_OPTIONS, "flt_lang", container=f1, disabled=show_all)
            sel_tool = smart_multiselect("Công cụ", TOOL_OPTIONS, "flt_tool", container=f2, disabled=show_all)
            sel_method = smart_multiselect("Phương pháp", METHOD_OPTIONS, "flt_method", container=f3, disabled=show_all)
            sel_dtype = smart_multiselect("Loại dữ liệu", DATATYPE_OPTIONS, "flt_dtype", container=f4, disabled=show_all)
            if not show_all:
                st.markdown(render_chips([("Ngôn ngữ", sel_lang), ("Công cụ", sel_tool),
                                          ("Phương pháp", sel_method), ("Loại dữ liệu", sel_dtype)]),
                            unsafe_allow_html=True)
            st.button("↺ Đặt lại bộ lọc công nghệ", key="flt_reset", on_click=reset_state,
                      args=("flt_all", "flt_mode", "flt_lang", "flt_tool", "flt_method", "flt_dtype"))


            def matches(selected, values) -> bool:
                if not selected:  # không chọn gì = không lọc theo nhóm này
                    return True
                if match_mode.startswith("Có bất kỳ"):
                    return bool(set(selected) & set(values))
                return set(selected) <= set(values)


            if show_all:
                filtered = proj_df
            else:
                mask = proj_df.apply(
                    lambda r: matches(sel_lang, r["languages"])
                    and matches(sel_tool, r["tools"])
                    and matches(sel_method, r["methods"])
                    and matches(sel_dtype, r["data_types"]),
                    axis=1,
                )
                filtered = proj_df[mask]

            st.success(f"Hiển thị **{len(filtered)} / {len(proj_df)}** dự án sau khi lọc")

            # ------------------------- DANH SÁCH DỰ ÁN ------------------------- #
            if filtered.empty:
                st.info("Không có dự án nào khớp các điều kiện lọc. Hãy bỏ bớt điều kiện hoặc bật "
                        "“Hiển thị tất cả dự án”.")

            def request_detail(pid: str):
                """Callback của nút 'Xem chi tiết': chọn dự án và mở modal ở mục 10."""
                st.session_state["detail_pid"] = pid
                st.session_state["open_detail"] = pid
                st.session_state["nav_section"] = "detail"  # chế độ Từng mục: chuyển sang mục Chi tiết dự án


            for _, p in filtered.iterrows():
                with st.container(border=True):
                    st.subheader(f"{p['project_id']} · {p['name']}")
                    st.caption(f"{p['start']} → {p['end']} · {p['team_size']} thành viên")

                    left, right = st.columns([3, 2])
                    with left:
                        st.markdown("**Mô tả bài toán dữ liệu**")
                        st.write(p["description"])

                        st.markdown("**Nguồn dữ liệu (Dataset)**")
                        st.markdown(p["dataset_source"] or NA_TEXT)

                        st.markdown("**Số lượng bản ghi và thuộc tính**")
                        if p["n_records"] is not None and p["n_attributes"] is not None:
                            st.markdown(f"{int(p['n_records']):,} bản ghi · {int(p['n_attributes'])} thuộc tính")
                        else:
                            st.markdown(NA_TEXT)

                        st.markdown("**Công nghệ sử dụng**")
                        st.markdown(" ".join(f"`{t}`" for t in p["technologies"]) or NA_TEXT)

                        st.markdown("**Phương pháp xử lý và phân tích**")
                        st.markdown(" ".join(f"`{m}`" for m in p["methods"]) or NA_TEXT)

                        st.markdown("**Kết quả đạt được**")
                        st.markdown(p["results"] or NA_TEXT)

                        links = []
                        if p["github_url"]:
                            links.append(f"[GitHub]({p['github_url']})")
                        if p["demo_url"]:
                            links.append(f"[Demo]({p['demo_url']})")
                        if links:
                            st.markdown("" + " · ".join(links))
                        st.button("Xem chi tiết dự án", key=f"detail_btn_{p['project_id']}",
                                  on_click=request_detail, args=(p["project_id"],))

                    with right:
                        st.markdown("**Hình ảnh biểu đồ / báo cáo minh họa**")
                        if p["image"]:
                            st.image(p["image"], width="stretch")
                        else:
                            st.info(f"Chưa có hình minh họa. Thêm file `images/{p['project_id']}_cover.png` "
                                    "(hoặc khai báo trong PROJECT_EXTRA) để hiển thị ở đây.")
        st.markdown("[Về đầu trang](#top)")


    # ================================================================== #
    # MỤC 10: XEM CHI TIẾT TỪNG DỰ ÁN PHÂN TÍCH DỮ LIỆU
    # ================================================================== #

    # ------------------------------------------------------------------ #
    # NỘI DUNG CHI TIẾT BỔ SUNG CHO TỪNG DỰ ÁN
    # Các mục dưới đây chưa có trong 5 file CV nên khai báo thêm. Nội dung đã điền
    # được tóm tắt từ cột description; mục nào chưa có (danh sách rỗng / None) thì app
    # hiển thị "Chưa cập nhật" – bạn hãy bổ sung bằng kết quả thực tế của dự án.
    #
    #   objective      : mục tiêu và vấn đề cần giải quyết
    #   preprocessing  : các bước làm sạch / tiền xử lý
    #   eda            : các phát hiện từ quá trình khám phá dữ liệu
    #   visualizations : danh sách các biểu đồ sử dụng
    #   remarks        : nhận xét về kết quả
    #   notebook_url / colab_url : liên kết Notebook / Google Colab (nếu có)
    # Ảnh biểu đồ: đặt vào images/<project_id>.png hoặc images/<project_id>_1.png, _2.png...
    # ------------------------------------------------------------------ #
    PROJECT_DETAIL = {
        "PRJ001": {
            "objective": "Phân tích dữ liệu bán hàng của chuỗi siêu thị Walmart giai đoạn 2021–2024 để tìm "
                         "cơ hội tăng trưởng và chiến thuật vận hành tại các bang ở Hoa Kỳ.",
            "preprocessing": [
                "Thu thập dữ liệu bán hàng Walmart 2021–2024 từ Kaggle",
                "Làm sạch và chuẩn hoá dữ liệu bằng Power Query",
            ],
            "eda": [],
            "visualizations": ["Dashboard Power BI phân tích bán hàng và vận hành theo bang"],
            "remarks": None,
            "notebook_url": None,
            "colab_url": None,
        },
        "PRJ002": {
            "objective": "Phân tích hoạt động kinh doanh và vận hành của doanh nghiệp phân phối thực phẩm bổ "
                         "sung trên nhiều nền tảng và khu vực địa lý (2020 – quý I/2025).",
            "preprocessing": ["Làm sạch và biến đổi dữ liệu bằng Power Query"],
            "eda": [],
            "visualizations": ["Dashboard Power BI phân tích bán hàng và vận hành"],
            "remarks": None,
            "notebook_url": None,
            "colab_url": None,
        },
        "PRJ003": {
            "objective": "Phân tích chiến thuật thi đấu và hiệu suất vận hành của các đội đua Công thức 1 "
                         "giai đoạn 2023–2026.",
            "preprocessing": [
                "Thu thập dữ liệu từ OpenF1 API bằng Python (HTTP Request)",
                "Làm sạch và biến đổi dữ liệu bằng Power Query",
            ],
            "eda": [],
            "visualizations": ["Báo cáo Power BI phân tích chiến thuật và hiệu suất đội đua"],
            "remarks": None,
            "notebook_url": None,
            "colab_url": None,
        },
        "PRJ004": {
            "objective": "Quan sát thời tiết của Hà Nội đến từng xã/phường theo địa giới hành chính mới để so sánh "
                         "nhiệt độ, lượng mưa và sức gió giữa các khu vực và theo thời gian.",
            "preprocessing": [
                "Tải danh sách đơn vị hành chính và ranh giới GeoJSON xã/phường mới từ GitHub",
                "Gộp các xã/phường vào ô lưới 0,1° (~11 km) để giảm số lần gọi API",
                "Gọi Open-Meteo API theo lô để lấy dữ liệu thời tiết hằng ngày từ 01/01/2026",
                "Tổng hợp theo chỉ số (trung bình, lớn nhất, nhỏ nhất, tổng mưa, số ngày mưa) cho từng xã/phường",
            ],
            "eda": [],
            "visualizations": ["Bản đồ choropleth theo xã/phường", "Biểu đồ nhiệt độ, lượng mưa theo ngày",
                               "Bảng xếp hạng xã/phường theo chỉ số"],
            "remarks": "Dữ liệu thời tiết được lấy trực tiếp từ Internet nên cần kết nối mạng khi mở bản đồ.",
            "notebook_url": None,
            "colab_url": None,
        },
        "PRJ005": {
            "objective": "Phân loại căn nhà là giá cao hay giá thấp (so với giá trung vị) từ diện tích, số phòng tắm, "
                         "ban công, tầng, khu vực, nội thất và hình thức giao dịch; so sánh 3 mô hình học máy.",
            "preprocessing": [
                "Quy đổi giá (Lac/Cr) và diện tích sang số; bỏ dòng thiếu giá hoặc diện tích; lọc diện tích 100–10.000 sqft",
                "Giữ giao dịch Resale và New Property; gom khu vực ít gặp thành 'other' (giữ 15 khu vực nhiều nhất)",
                "Gán nhãn giá cao (1) nếu giá từ mức trung vị 80 Lac trở lên, ngược lại giá thấp (0)",
                "Điền giá trị thiếu (trung vị / giá trị phổ biến), chuẩn hoá số, mã hoá One-Hot; chia train/test 80/20",
            ],
            "eda": [
                "Còn 171.966 dòng sau làm sạch (từ 187.531); nhãn cân bằng: giá cao 50,5%, giá thấp 49,5%",
                "Ở cả 3 mô hình số nhà giá cao bị bỏ sót (FN) lớn hơn số nhà bị gán nhầm giá cao (FP)",
                "Chỉ dùng diện tích và số phòng tắm thì hai lớp không tách hẳn (độ chính xác 75,8% với SVM, 83,5% với cây)",
            ],
            "visualizations": ["Confusion Matrix (heatmap)", "Biểu đồ cột Accuracy / Precision / Recall",
                               "Decision Boundary: SVM tuyến tính và Decision Tree"],
            "remarks": "Random Forest cho kết quả tốt nhất, Logistic Regression thấp nhất do quan hệ giữa đặc trưng "
                       "và giá nhà không tuyến tính.",
            "notebook_url": None,
            "colab_url": None,
        },
    }


    def find_images(pid: str):
        """Tìm các ảnh biểu đồ: images/<pid>.png, images/<pid>_1.png, ..."""
        files = []
        for folder in (BASE_DIR / "images", DATA_DIR / "images"):
            if folder.exists():
                files += sorted(folder.glob(f"{pid}.*")) + sorted(folder.glob(f"{pid}_*.*"))
        imgs = [str(f) for f in files
                if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") and not f.stem.endswith("_cover")]
        return list(dict.fromkeys(imgs))


    @st.cache_data
    def load_sample(path: str):
        """Đọc dataset mẫu: 20 dòng đầu, kiểu dữ liệu từng cột, số dòng, số cột."""
        p = Path(path)
        df = pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_excel(p)
        return df.head(20), {c: str(t) for c, t in df.dtypes.items()}, len(df), df.shape[1]


    def show_list(items, hint: str):
        if items:
            st.markdown("\n".join(f"{i}. {t}" for i, t in enumerate(items, 1)))
        else:
            st.markdown(NA_TEXT)
            st.caption(hint)


    def render_project_detail(pid: str):
        p = proj_df[proj_df["project_id"] == pid].iloc[0]
        d = PROJECT_DETAIL.get(pid, {})
        extra = PROJECT_EXTRA.get(pid, {})

        st.markdown(f"### {p['name']}")
        st.caption(f"{pid} · {p['start']} → {p['end']} · {p['team_size']} thành viên")

        tabs = st.tabs(["Giới thiệu", "Dataset", "Preprocessing", "EDA",
                        "Visualization", "Results", "Tools"])

        # 1. Giới thiệu bài toán
        with tabs[0]:
            st.markdown("**Mục tiêu và vấn đề cần giải quyết**")
            st.write(d.get("objective") or p["description"])
            with st.expander("Mô tả đầy đủ"):
                st.write(p["description"])

        # 2. Dataset
        with tabs[1]:
            sample = None
            if extra.get("dataset_file") and (BASE_DIR / extra["dataset_file"]).exists():
                sample = load_sample(str(BASE_DIR / extra["dataset_file"]))

            st.markdown("**Nguồn dữ liệu**")
            st.markdown(p["dataset_source"] or NA_TEXT)

            m1, m2, m3 = st.columns(3)
            m1.metric("Số dòng", f"{int(p['n_records']):,}" if p["n_records"] is not None else "—")
            m2.metric("Số cột", f"{int(p['n_attributes'])}" if p["n_attributes"] is not None else "—")
            m3.metric("Kiểu dữ liệu", ", ".join(p["data_types"]) or "—")

            if sample:
                head, dtypes, _, _ = sample
                st.markdown("**Kiểu dữ liệu từng cột**")
                st.dataframe(
                    pd.DataFrame({"Cột": list(dtypes), "Kiểu": list(dtypes.values())}),
                    hide_index=True, width="stretch",
                )
                with st.expander("Xem dataset mẫu (20 dòng đầu)"):
                    st.dataframe(head, width="stretch")
            else:
                st.caption("Chưa có file dữ liệu. Khai báo `dataset_file` trong PROJECT_EXTRA "
                           "để xem dataset mẫu và kiểu dữ liệu từng cột.")

        # 3. Data Preprocessing
        with tabs[2]:
            st.markdown("**Các bước làm sạch và tiền xử lý dữ liệu**")
            show_list(d.get("preprocessing"), "Bổ sung danh sách `preprocessing` trong PROJECT_DETAIL.")

        # 4. EDA
        with tabs[3]:
            st.markdown("**Các phát hiện từ quá trình khám phá dữ liệu**")
            if p["methods"]:
                st.markdown("Phương pháp: " + " ".join(f"`{m}`" for m in p["methods"]))
            show_list(d.get("eda"), "Bổ sung các phát hiện EDA vào `eda` trong PROJECT_DETAIL.")

        # 5. Data Visualization
        with tabs[4]:
            st.markdown("**Các biểu đồ sử dụng để phân tích**")
            for v in d.get("visualizations", []):
                st.markdown(f"- {v}")
            imgs = find_images(pid)
            if imgs:
                for i in range(0, len(imgs), 2):
                    cols = st.columns(2)
                    for c, img in zip(cols, imgs[i : i + 2]):
                        c.image(img, width="stretch")
            elif not extra.get("demo"):
                st.info(f"Chưa có ảnh biểu đồ. Thêm file `images/{pid}.png` (hoặc `{pid}_1.png`, "
                        f"`{pid}_2.png`...) để hiển thị ở đây.")

            # Dự án có bản demo chạy trực tiếp ngay trong tab này
            if extra.get("demo") == "ml":
                st.divider()
                render_ml()
            elif extra.get("demo") == "weather":
                st.divider()
                if st.toggle("Mở bản đồ thời tiết tương tác (cần Internet)", key=f"demo_toggle_{pid}"):
                    render_weather()

        # 6. Results
        with tabs[5]:
            st.markdown("**Kết quả**")
            st.markdown(p["results"] or NA_TEXT)
            st.markdown("**Nhận xét**")
            st.markdown(d.get("remarks") or NA_TEXT)

        # 7. Tools & Technologies
        with tabs[6]:
            st.markdown("**Công cụ và thư viện đã sử dụng**")
            st.markdown(" ".join(f"`{t}`" for t in p["technologies"]) or NA_TEXT)
            st.markdown("**Liên kết**")
            links = [("GitHub", p["github_url"]), ("Demo", p["demo_url"]),
                     ("Notebook", d.get("notebook_url")), ("Google Colab", d.get("colab_url"))]
            links = [(n, u) for n, u in links if u]
            if links:
                for col, (n, u) in zip(st.columns(len(links)), links):
                    col.link_button(n, u, width="stretch")
            else:
                st.markdown(NA_TEXT)


    @st.dialog("Chi tiết dự án", width="large")
    def project_dialog(pid: str):
        render_project_detail(pid)


    def short_name(name: str, n: int = 75) -> str:
        return name if len(name) <= n else name[: n - 1] + "…"


    if active["detail"]:
        st.write("")
        st.header("10. Chi tiết từng dự án phân tích dữ liệu", anchor="sec-detail")
        if proj_df.empty:
            st.info("Không có dự án nào khớp Bộ lọc dữ liệu ở thanh bên.")
        else:
            view_mode = st.radio(
                "Cách hiển thị chi tiết",
                ["Modal (cửa sổ pop-up)", "Trang chi tiết (ngay trên trang)"],
                horizontal=True, key="detail_mode",
            )
            ids = proj_df["project_id"].tolist()
            labels = {r.project_id: f"{r.project_id} · {short_name(r.name)}" for r in proj_df.itertuples()}
            detail_pid = st.selectbox("Chọn dự án", ids, format_func=lambda x: labels[x], key="detail_pid")

            requested = st.session_state.pop("open_detail", None)  # từ nút "Xem chi tiết" ở mục 9
            if requested:
                project_dialog(requested)
            elif view_mode.startswith("Modal"):
                if st.button("Mở chi tiết dự án", key="open_modal_btn"):
                    project_dialog(detail_pid)
            else:
                with st.container(border=True):
                    render_project_detail(detail_pid)
        st.markdown("[Về đầu trang](#top)")


    # ================================================================== #
    # MỤC 11: TOOLTIP KHI TƯƠNG TÁC VỚI BIỂU ĐỒ
    # ================================================================== #
    if active["tooltip"]:
        st.write("")
        st.header("11. Tooltip khi tương tác với biểu đồ", anchor="sec-tooltip")
        st.caption("Rê chuột lên điểm / cột / thanh để xem tooltip. "
                   "Biểu đồ Radar (mục 5) cũng đã có tooltip: tên kỹ năng, điểm đánh giá, "
                   "mô tả kỹ năng, nhóm và số tháng kinh nghiệm.")


        # ---- 5.1 Biểu đồ phân tích dữ liệu (Plotly Express + hover_data) ---- #
        st.subheader("11.1 Biểu đồ phân tích dữ liệu")
        tab_a, tab_b = st.tabs(["Kỹ năng: kinh nghiệm vs điểm học tập", "Điểm GPA theo môn học"])

        with tab_a:
            sc = skills.copy()
            sc["Điểm học tập (GPA)"] = sc["Điểm học tập (GPA)"].fillna(0)
            sc["Dùng gần nhất"] = sc["last_used_date"].dt.strftime("%d/%m/%Y")
            sc["Số dự án"] = sc["project_count"]
            fig_sc = px.scatter(
                sc,
                x="experience_months",
                y="Điểm học tập (GPA)",
                size="Tổng hợp",
                color="skill_category",
                hover_name="skill_name",  # tiêu đề tooltip
                hover_data={                # các dòng thông tin kèm theo
                    "experience_months": True,
                    "Điểm học tập (GPA)": ":.1f",
                    "Tổng hợp": ":.1f",
                    "Số dự án": True,
                    "Dùng gần nhất": True,
                    "skill_category": False,  # đã thể hiện bằng màu
                },
                labels={"experience_months": "Kinh nghiệm (tháng)", "skill_category": "Nhóm kỹ năng",
                        "Tổng hợp": "Điểm tổng hợp"},
                size_max=40,
            )
            fig_sc.update_layout(hoverlabel=HOVER_STYLE, height=480,
                                 yaxis=dict(range=[0, 110]), legend_title_text="Nhóm kỹ năng")
            st.plotly_chart(fig_sc, width="stretch", theme=None)
            st.caption("Kích thước bong bóng = điểm tổng hợp của kỹ năng.")

        with tab_b:
            with open(DATA_DIR / "education.json", encoding="utf-8") as f:
                edu = json.load(f)
            season_order = {"Spring": 0, "Summer": 1, "Fall": 2}
            rows = []
            for e in edu:
                for sub in e["subjects"]:
                    if sub["gpa"] is not None and (not sel_semesters or sub["semester"] in sel_semesters):
                        season, year = sub["semester"].split()
                        rows.append({"Môn học": sub["subject_name"], "GPA": sub["gpa"],
                                     "Học kỳ": sub["semester"], "_k": (int(year), season_order[season])})
            gdf = pd.DataFrame(rows).sort_values("_k").reset_index(drop=True)
            avg_gpa = gdf["GPA"].mean()
            gdf["Chênh lệch so với TB"] = (gdf["GPA"] - avg_gpa).round(2)
            gdf["Nhãn"] = gdf["Môn học"] + " (" + gdf["Học kỳ"] + ")"
            fig_g = px.bar(
                gdf, x="GPA", y="Nhãn", color="Học kỳ", orientation="h",
                hover_name="Môn học",
                hover_data={"GPA": ":.2f", "Học kỳ": True, "Chênh lệch so với TB": ":+.2f", "Nhãn": False},
                category_orders={"Nhãn": gdf["Nhãn"].tolist()},
            )
            fig_g.add_vline(x=avg_gpa, line_dash="dash", annotation_text=f"TB = {avg_gpa:.2f}")
            fig_g.update_layout(hoverlabel=HOVER_STYLE, height=max(420, 26 * len(gdf)),
                                xaxis=dict(range=[0, 4.2], title="GPA (thang 4)"),
                                yaxis=dict(title="", autorange="reversed", tickmode="array",
                                           tickvals=gdf["Nhãn"].tolist(),
                                           ticktext=[bold_html(n) + f" ({h})" for n, h in zip(gdf["Môn học"], gdf["Học kỳ"])]))
            st.plotly_chart(fig_g, width="stretch", theme=None)

        # ---- 5.2 Biểu đồ dự án (customdata + hovertemplate) ---- #
        st.subheader("11.2 Biểu đồ dự án")
        if proj_df.empty:
            st.info("Không có dự án nào khớp Bộ lọc dữ liệu ở thanh bên.")
        else:
            tl = proj_df.copy()
            tl["start_dt"] = pd.to_datetime(tl["start"], format="%d/%m/%Y")
            tl["end_dt"] = pd.to_datetime(tl["end"], format="%d/%m/%Y")
            tl["days"] = (tl["end_dt"] - tl["start_dt"]).dt.days
            tl["name_wrapped"] = tl["name"].apply(lambda t: wrap_tip(t, 45))
            tl["tech_text"] = tl["technologies"].apply(lambda l: wrap_tip(", ".join(l), 40))
            tl["n_skills"] = tl["project_id"].apply(
                lambda pid: int(skills_raw["project_list"].apply(lambda l: pid in l).sum())
            )

            fig_tl = px.timeline(
                tl, x_start="start_dt", x_end="end_dt", y="project_id", color="project_id",
                custom_data=["name_wrapped", "tech_text", "days", "team_size", "n_skills"],
            )
            fig_tl.update_traces(
                hovertemplate=(
                    "<b>%{y}</b><br>%{customdata[0]}<br>"
                    "──────────<br>"
                    "Công nghệ: %{customdata[1]}<br>"
                    "Thời gian: <b>%{customdata[2]}</b> ngày<br>"
                    "Nhóm: <b>%{customdata[3]}</b> người<br>"
                    "Số kỹ năng liên quan: <b>%{customdata[4]}</b>"
                    "<extra></extra>"
                )
            )
            fig_tl.update_layout(hoverlabel=HOVER_STYLE, height=320, showlegend=False,
                                 yaxis=dict(title="", autorange="reversed"), xaxis_title="Thời gian thực hiện")
            st.plotly_chart(fig_tl, width="stretch", theme=None)
        st.markdown("[Về đầu trang](#top)")


    # ------------------------------------------------------------------ #
    # CHÂN TRANG
    # ------------------------------------------------------------------ #
    _last_update = dt.datetime.fromtimestamp(max(m for _, m in SIG) / 1e9) if any(m for _, m in SIG) else None
    st.markdown(
        '<div class="cv-footer">'
        f'Hồ sơ năng lực · {html.escape(str(profile.get("full_name", "")))}'
        + (f' · Dữ liệu cập nhật lần cuối: {_last_update:%d/%m/%Y %H:%M}' if _last_update else "")
        + "</div>",
        unsafe_allow_html=True,
    )



# ================================================================== #
# DỰ ÁN PRJ004: BẢN ĐỒ THỜI TIẾT  –  từ app.py (hiển thị trong chi tiết dự án)
# ================================================================== #
# --------------------------------------------------------------------------
# CẤU HÌNH
# --------------------------------------------------------------------------
RAW = "https://raw.githubusercontent.com/thanglequoc/vietnamese-provinces-database/master/json"
UNITS_URL = f"{RAW}/full_json_generated_data_vn_units.json"
GEOJSON_ROOT = f"{RAW}/geojson"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

DAILY_VARS = ["temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
              "precipitation_sum", "wind_speed_10m_max"]
TIMEZONE = "Asia/Bangkok"
START_DATE = date(2026, 1, 1)
BATCH_SIZE = 10
GRID = 10  # gộp các xã/phường vào ô lưới 0,1° (~11 km) để giảm số lần gọi API

DEFAULT_PROVINCE = "Hà Nội"
DEFAULT_COMMUNE = "Đông Anh"

METRICS = {
    "Nhiệt độ trung bình (°C)": dict(col="temperature_2m_mean", agg="mean", unit="°C", scale="RdYlBu_r"),
    "Nhiệt độ cao nhất (°C)": dict(col="temperature_2m_max", agg="max", unit="°C", scale="OrRd"),
    "Nhiệt độ thấp nhất (°C)": dict(col="temperature_2m_min", agg="min", unit="°C", scale="PuBu_r"),
    "Tổng lượng mưa (mm)": dict(col="precipitation_sum", agg="sum", unit="mm", scale="Blues"),
    "Số ngày mưa (≥ 1 mm)": dict(col="precipitation_sum", agg="rainy", unit="ngày", scale="PuBu"),
    "Gió mạnh nhất (km/h)": dict(col="wind_speed_10m_max", agg="max", unit="km/h", scale="YlGnBu"),
}



# --------------------------------------------------------------------------
# TIỆN ÍCH
# --------------------------------------------------------------------------
def no_accent(text):
    text = str(text).replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFD", text)
    return "".join(c for c in text if unicodedata.category(c) != "Mn").lower().strip()


def outline_lonlat(geom):
    """Đường viền polygon -> (lon, lat) có None ngăn cách các vòng."""
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    lons, lats = [], []
    for poly in polys:
        xs, ys = poly.exterior.xy
        lons += list(xs) + [None]
        lats += list(ys) + [None]
    return lons, lats


def main_extent(wards):
    """Khung bản đồ phần đất liền: bỏ đảo xa (vd. Bạch Long Vĩ) để không bị thu nhỏ."""
    near = wards[((wards["lon"] - wards["lon"].median()).abs() < 1.0)
                 & ((wards["lat"] - wards["lat"].median()).abs() < 1.0)]
    near = near if len(near) else wards
    return near["minx"].min(), near["miny"].min(), near["maxx"].max(), near["maxy"].max()


def center_zoom(wards):
    minx, miny, maxx, maxy = main_extent(wards)
    span = max(maxx - minx, maxy - miny) or 0.1
    return {"lat": (miny + maxy) / 2, "lon": (minx + maxx) / 2}, round(math.log2(421 / span) - 0.2, 1)


# --------------------------------------------------------------------------
# DỮ LIỆU ĐỊA GIỚI HÀNH CHÍNH (có cache)
# --------------------------------------------------------------------------
def _fetch(url, retries=3):
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return None


@st.cache_data(ttl=24 * 3600, show_spinner="Đang tải danh mục đơn vị hành chính ...")
def load_units():
    data = _fetch(UNITS_URL)
    if data is None:
        raise RuntimeError("Không tải được danh mục đơn vị hành chính từ GitHub.")
    # chỉ giữ trường cần dùng
    return [{"Code": p["Code"], "Name": p["Name"], "FullName": p["FullName"], "CodeName": p["CodeName"],
             "Wards": [{"Code": w["Code"], "Name": w["Name"], "FullName": w["FullName"],
                        "CodeName": w["CodeName"]} for w in p["Wards"]]} for p in data]


@st.cache_data(ttl=24 * 3600, show_spinner="Đang tải ranh giới xã/phường ...")
def load_boundaries(province_code, province_codename, ward_list):
    folder = f"{province_code}_{province_codename}"
    prov = _fetch(f"{GEOJSON_ROOT}/{folder}/{folder}.geojson")
    if prov is None:
        raise RuntimeError("Không tải được ranh giới tỉnh/thành.")
    prov_geom = shape(prov["features"][0]["geometry"]).simplify(0.001, preserve_topology=True)

    urls = [f"{GEOJSON_ROOT}/{folder}/wards/{c}_{n}.geojson" for c, n in ward_list]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_fetch, urls))

    rows = []
    for res in results:
        if res is None:
            continue
        feat = res["features"][0]
        props = feat["properties"]
        geom = shape(feat["geometry"])
        pt = geom.representative_point()
        minx, miny, maxx, maxy = geom.bounds
        rows.append({
            "code": str(props["code"]), "name": props["name"], "fullName": props["fullName"],
            "areaKm2": props.get("areaKm2"), "lat": pt.y, "lon": pt.x,
            "cell_lat": round(pt.y * GRID) / GRID, "cell_lon": round(pt.x * GRID) / GRID,
            "minx": minx, "miny": miny, "maxx": maxx, "maxy": maxy,
            "geometry": geom.simplify(0.0004, preserve_topology=True),
        })
    if not rows:
        raise RuntimeError("Không tải được ranh giới xã/phường nào.")
    return pd.DataFrame(rows), prov_geom


# --------------------------------------------------------------------------
# DỮ LIỆU THỜI TIẾT (Open-Meteo, có cache)
# --------------------------------------------------------------------------
def _get(url, params):
    for attempt in range(6):
        r = requests.get(url, params=params, timeout=90)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(10 * (attempt + 1))
            continue
        raise RuntimeError(f"Open-Meteo lỗi {r.status_code}: {r.text[:200]}")
    raise RuntimeError("Open-Meteo đang bận, hãy tải lại trang sau ít phút.")


def _to_frame(js, cells):
    if isinstance(js, dict):
        js = [js]
    frames = []
    for (lat, lon), item in zip(cells, js):
        df = pd.DataFrame(item["daily"])
        df["time"] = pd.to_datetime(df["time"])
        df.insert(0, "cell_lon", lon)
        df.insert(0, "cell_lat", lat)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


@st.cache_data(ttl=6 * 3600, show_spinner="Đang lấy dữ liệu thời tiết từ Open-Meteo (lần đầu có thể mất 1-2 phút) ...")
def load_weather(cells, start_iso, end_iso):
    start = date.fromisoformat(start_iso)
    today = date.today()
    end = min(date.fromisoformat(end_iso), today - timedelta(days=1))
    archive_end = min(end, today - timedelta(days=7))  # kho lưu trữ trễ vài ngày
    parts = []
    for i in range(0, len(cells), BATCH_SIZE):
        chunk = cells[i:i + BATCH_SIZE]
        common = {"latitude": ",".join(str(c[0]) for c in chunk),
                  "longitude": ",".join(str(c[1]) for c in chunk),
                  "daily": ",".join(DAILY_VARS), "timezone": TIMEZONE}
        frames = []
        if start <= archive_end:
            js = _get(ARCHIVE_URL, {**common, "start_date": start.isoformat(),
                                    "end_date": archive_end.isoformat()})
            frames.append(_to_frame(js, chunk))
        if end > archive_end:  # vài ngày gần nhất lấy từ API dự báo (past_days)
            past = min((today - archive_end).days + 1, 92)
            js = _get(FORECAST_URL, {**common, "past_days": past, "forecast_days": 1})
            f = _to_frame(js, chunk)
            frames.append(f[(f["time"].dt.date > archive_end) & (f["time"].dt.date <= end)])
        parts.append(pd.concat(frames, ignore_index=True))
        time.sleep(0.5)
    df = pd.concat(parts, ignore_index=True)
    return df.drop_duplicates(["cell_lat", "cell_lon", "time"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# TỔNG HỢP
# --------------------------------------------------------------------------
def aggregate(df, metric, by):
    g = df.groupby(by)[metric["col"]]
    if metric["agg"] == "rainy":
        s = g.agg(lambda x: int((x >= 1).sum()))
    elif metric["agg"] == "sum":
        s = g.sum(min_count=1)
    else:
        s = getattr(g, metric["agg"])()
    return s.rename("value").reset_index()


def summary_table(daily, wards):
    out = wards[["code", "fullName", "areaKm2"]].copy()
    for name, key in [("Nhiệt độ TB (°C)", "Nhiệt độ trung bình (°C)"),
                      ("Nhiệt độ cao nhất (°C)", "Nhiệt độ cao nhất (°C)"),
                      ("Nhiệt độ thấp nhất (°C)", "Nhiệt độ thấp nhất (°C)"),
                      ("Tổng mưa (mm)", "Tổng lượng mưa (mm)"),
                      ("Số ngày mưa", "Số ngày mưa (≥ 1 mm)"),
                      ("Gió mạnh nhất (km/h)", "Gió mạnh nhất (km/h)")]:
        a = aggregate(daily, METRICS[key], ["code"]).rename(columns={"value": name})
        out = out.merge(a, on="code", how="left")
    return out.round(2)


# --------------------------------------------------------------------------
# BẢN ĐỒ
# --------------------------------------------------------------------------
def _cls():
    if hasattr(go, "Choroplethmap"):
        return go.Choroplethmap, go.Scattermap, "map"
    return go.Choroplethmapbox, go.Scattermapbox, "mapbox"


def geojson_of(wards):
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "id": r.code, "properties": {"code": r.code},
         "geometry": json.loads(json.dumps(mapping(r.geometry)))} for r in wards.itertuples()]}


def make_map(wards, prov_geom, values, monthly, metric, label, home_code, opacity):
    Choro, Scatter, key = _cls()
    codes = wards["code"].tolist()
    names = wards.set_index("code")["fullName"]
    center, zoom = center_zoom(wards)
    unit = metric["unit"]

    if monthly is None:
        z = values.set_index("code")["value"].reindex(codes)
        zmin, zmax, months = float(z.min()), float(z.max()), []
    else:
        pivot = monthly.pivot(index="code", columns="month", values="value").reindex(codes)
        months = list(pivot.columns)
        z = pivot[months[0]]
        zmin, zmax = float(pivot.min().min()), float(pivot.max().max())

    fig = go.Figure(Choro(
        geojson=geojson_of(wards), locations=codes, featureidkey="id", z=z,
        text=[names[c] for c in codes], colorscale=metric["scale"], zmin=zmin, zmax=zmax,
        marker_opacity=opacity, marker_line_width=0.4, marker_line_color="white",
        colorbar_title=unit,
        hovertemplate="<b>%{text}</b><br>" + label + ": %{z:.1f} " + unit + "<extra></extra>"))

    lons, lats = outline_lonlat(prov_geom)
    fig.add_trace(Scatter(lon=lons, lat=lats, mode="lines", line=dict(color="#333", width=1.5),
                          name="Ranh giới tỉnh/thành", hoverinfo="skip", showlegend=False))
    if home_code in names.index:
        hg = wards.set_index("code").loc[home_code, "geometry"]
        lons, lats = outline_lonlat(hg)
        fig.add_trace(Scatter(lon=lons, lat=lats, mode="lines", line=dict(color="red", width=3),
                              name=f"Quê tôi: {names[home_code]}", hoverinfo="name"))

    layout = dict(height=680, margin=dict(l=0, r=0, t=10, b=0),
                  legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.8)"),
                  **{f"{key}_style": "carto-positron", f"{key}_center": center, f"{key}_zoom": zoom})
    if months:
        fig.frames = [go.Frame(data=[Choro(z=pivot[m])], traces=[0], name=m) for m in months]
        steps = [dict(method="animate", label=m,
                      args=[[m], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}])
                 for m in months]
        layout["sliders"] = [dict(active=0, steps=steps, currentvalue={"prefix": "Tháng: "}, pad={"t": 10})]
        layout["updatemenus"] = [dict(type="buttons", showactive=False, x=0.02, y=0.02, xanchor="left",
                                      buttons=[dict(label="▶ Chạy", method="animate",
                                                    args=[None, {"frame": {"duration": 900, "redraw": True},
                                                                 "fromcurrent": True}])])]
    fig.update_layout(**layout)
    return fig


def make_daily_chart(daily, home_code, home_name):
    prov = daily.groupby("time").agg(tb=("temperature_2m_mean", "mean"), mua=("precipitation_sum", "mean")).reset_index()
    h = daily[daily["code"] == home_code].sort_values("time")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09,
                        specs=[[{}], [{"secondary_y": True}]],
                        subplot_titles=("Nhiệt độ (°C)", "Lượng mưa (mm/ngày) và mưa tích lũy (mm)"))
    fig.add_trace(go.Scatter(x=h["time"], y=h["temperature_2m_max"], name="Cao nhất", line=dict(color="#d62728", width=1)), 1, 1)
    fig.add_trace(go.Scatter(x=h["time"], y=h["temperature_2m_min"], name="Thấp nhất", line=dict(color="#1f77b4", width=1),
                             fill="tonexty", fillcolor="rgba(150,150,150,0.2)"), 1, 1)
    fig.add_trace(go.Scatter(x=h["time"], y=h["temperature_2m_mean"], name=f"TB {home_name}", line=dict(color="red", width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=prov["time"], y=prov["tb"], name="TB toàn tỉnh/thành", line=dict(color="gray", width=1.5, dash="dot")), 1, 1)
    fig.add_trace(go.Bar(x=h["time"], y=h["precipitation_sum"], name=f"Mưa {home_name}", marker_color="#4c78a8"), 2, 1)
    fig.add_trace(go.Scatter(x=h["time"], y=h["precipitation_sum"].fillna(0).cumsum(), name="Mưa tích lũy",
                             line=dict(color="#1f3b73", width=2)), 2, 1, secondary_y=True)
    fig.update_layout(height=650, hovermode="x unified", margin=dict(l=0, r=0, t=40, b=0))
    return fig




def render_weather():
    """Dự án PRJ004: bản đồ thời tiết theo địa giới hành chính mới."""
    if not WEATHER_DEPS_OK:
        st.error("Ứng dụng này cần thêm thư viện. Cài bằng lệnh: `pip install requests shapely`")
        return

    st.subheader("Bản đồ thời tiết Hà Nội theo địa giới hành chính mới")
    st.caption("Ranh giới xã/phường sau 01/07/2025 (hai cấp: tỉnh/thành → xã/phường, không còn quận/huyện) "
               "kết hợp dữ liệu thời tiết từ 01/01/2026 đến hôm qua.")

    try:
        units = load_units()
    except Exception as e:  # noqa: BLE001
        st.error(f"Lỗi tải dữ liệu: {e}")
        return

    yesterday = date.today() - timedelta(days=1)

    # ---- Bộ lọc nằm ngay trong mục (không chiếm thanh bên): tạo trước các khung, điền nội dung sau ----
    with st.expander("Bộ lọc bản đồ thời tiết", expanded=True):
        _wa, _wb = st.columns(2)
        _wc, _wd = st.columns(2)
        box_region = _wa.container()
        box_region.markdown("**Khu vực**")
        box_time = _wb.container()
        box_time.markdown("**Thời gian**")
        box_metric = _wc.container()
        box_metric.markdown("**Chỉ số và hiển thị**")
        box_scope = _wd.container()
        box_scope.markdown("**Lọc xã/phường**")
        box_foot = st.container()

    names = sorted(p["Name"] for p in units)
    province_name = box_region.selectbox(
        "Tỉnh/thành phố", names, key="w_province",
        index=names.index(DEFAULT_PROVINCE) if DEFAULT_PROVINCE in names else 0,
        help="Bấm vào ô rồi gõ tên để tìm nhanh.")
    province = next(p for p in units if p["Name"] == province_name)

    try:
        wards, prov_geom = load_boundaries(province["Code"], province["CodeName"],
                                           tuple((w["Code"], w["CodeName"]) for w in province["Wards"]))
    except Exception as e:  # noqa: BLE001
        st.error(f"Lỗi tải ranh giới: {e}")
        return

    wards = wards.sort_values("fullName").reset_index(drop=True)
    wards["areaKm2"] = pd.to_numeric(wards["areaKm2"], errors="coerce")

    options = wards["fullName"].tolist()
    default_idx = next((i for i, n in enumerate(wards["name"])
                        if no_accent(n) == no_accent(DEFAULT_COMMUNE)), 0)
    home_full = box_region.selectbox("Xã/phường quê tôi (tô viền đỏ)", options, index=default_idx,
                                     key=f"w_commune_{province['Code']}",
                                     help="Gõ tên để tìm nhanh. Xã/phường này được tô viền đỏ trên bản đồ.")
    home_code = wards.loc[wards["fullName"] == home_full, "code"].iloc[0]

    # ---- Thời gian: nút chọn nhanh + chọn ngày tùy ý ----
    first_this = date.today().replace(day=1)
    last_prev = first_this - timedelta(days=1)
    presets = {"Toàn bộ": (START_DATE, yesterday)}
    for name, days in (("7 ngày qua", 7), ("30 ngày qua", 30), ("90 ngày qua", 90)):
        presets[name] = (max(START_DATE, yesterday - timedelta(days=days - 1)), yesterday)
    if max(START_DATE, last_prev.replace(day=1)) <= min(yesterday, last_prev):
        presets["Tháng trước"] = (max(START_DATE, last_prev.replace(day=1)), min(yesterday, last_prev))
    if START_DATE <= first_this <= yesterday:
        presets["Tháng này"] = (first_this, yesterday)
    rng = date_range_filter("Khoảng ngày", "wf_dates", START_DATE, yesterday, presets, container=box_time,
                            help="Dữ liệu từ 01/01/2026 đến hôm qua.")

    # ---- Chỉ số và hiển thị ----
    metric_label = box_metric.selectbox("Chỉ số hiển thị trên bản đồ", list(METRICS), key="wf_metric")
    mode = box_metric.radio("Kiểu bản đồ", ["Tổng hợp cả giai đoạn", "Theo từng tháng (thanh trượt)"],
                            key="wf_mode")
    opacity = box_metric.slider("Độ đậm màu", 0.2, 1.0, 0.8, 0.05, key="wf_opacity")

    # ---- Lọc xã/phường theo diện tích, hoặc chỉ giữ nhóm cao nhất / thấp nhất theo chỉ số ----
    with box_scope:
        a_lo = float(math.floor(wards["areaKm2"].min())) if wards["areaKm2"].notna().any() else 0.0
        a_hi = float(math.ceil(wards["areaKm2"].max())) if wards["areaKm2"].notna().any() else 0.0
        if a_hi > a_lo:
            area_rng = st.slider("Diện tích (km²)", a_lo, a_hi, (a_lo, a_hi), key=f"wf_area_{province['Code']}")
        else:
            area_rng = (a_lo, a_hi)
        top_mode = st.radio("Nhóm xã/phường hiển thị", ["Tất cả", "Top N cao nhất", "Top N thấp nhất"],
                            key="wf_top", help="Xếp hạng theo chỉ số đang chọn ở mục Chỉ số và hiển thị.")
        if len(wards) >= 5:
            top_n = st.slider("N (số xã/phường)", 3, min(50, len(wards)), min(10, len(wards)),
                              key="wf_topn", disabled=top_mode == "Tất cả")
        else:
            top_n = len(wards)
        keep_home = st.checkbox("Luôn giữ xã/phường quê tôi", value=True, key="wf_keep_home")

    with box_foot:
        st.button("↺ Đặt lại bộ lọc", key="wf_reset", on_click=reset_state, kwargs={"prefixes": ("wf_",)},
                  width="stretch")
        st.caption("Dữ liệu: ranh giới từ GitHub *vietnamese-provinces-database*; "
                   "thời tiết từ [Open-Meteo](https://open-meteo.com) (CC BY 4.0).")

    if not (isinstance(rng, (tuple, list)) and len(rng) == 2):
        st.info("Hãy chọn đủ ngày bắt đầu và ngày kết thúc.")
        return
    start, end = rng

    # ---- Thời tiết ----
    cells = tuple(sorted({(r.cell_lat, r.cell_lon) for r in wards.itertuples()}))
    try:
        cell_weather = load_weather(cells, START_DATE.isoformat(), yesterday.isoformat())
    except Exception as e:  # noqa: BLE001
        st.error(f"Không lấy được dữ liệu thời tiết: {e}")
        return

    daily = wards[["code", "cell_lat", "cell_lon"]].merge(cell_weather, on=["cell_lat", "cell_lon"])
    daily = daily[(daily["time"].dt.date >= start) & (daily["time"].dt.date <= end)]
    if daily.empty:
        st.warning("Không có dữ liệu trong khoảng ngày đã chọn.")
        return

    metric = METRICS[metric_label]
    summary = summary_table(daily, wards)
    me = summary[summary["code"] == home_code].iloc[0]

    # ---- Áp dụng bộ lọc xã/phường ----
    codes_ok = set(wards.loc[wards["areaKm2"].between(area_rng[0], area_rng[1]) | wards["areaKm2"].isna(), "code"])
    if top_mode != "Tất cả":
        agg_all = aggregate(daily, metric, ["code"]).set_index("code")["value"]
        ranked_codes = (agg_all[agg_all.index.isin(codes_ok)].dropna()
                        .sort_values(ascending=(top_mode == "Top N thấp nhất")).head(top_n))
        codes_ok = set(ranked_codes.index)
    if keep_home:
        codes_ok.add(home_code)
    wards_view = wards[wards["code"].isin(codes_ok)].reset_index(drop=True)
    if wards_view.empty:
        st.warning("Không có xã/phường nào thỏa bộ lọc. Hãy nới điều kiện ở mục Lọc xã/phường.")
        return
    daily_v = daily[daily["code"].isin(codes_ok)]
    summary_v = summary[summary["code"].isin(codes_ok)]

    chips = []
    if (start, end) != (START_DATE, yesterday):
        chips.append(("Khoảng ngày", f"{start:%d/%m/%Y} – {end:%d/%m/%Y}"))
    chips.append(("Chỉ số", metric_label))
    if (area_rng[0], area_rng[1]) != (a_lo, a_hi):
        chips.append(("Diện tích", f"{area_rng[0]:.0f} – {area_rng[1]:.0f} km²"))
    if top_mode != "Tất cả":
        chips.append(("Nhóm hiển thị", f"{top_mode.replace('N', str(top_n))}"))

    # ---- Chỉ số của xã/phường quê tôi ----
    st.subheader(f"{home_full}, {province['FullName']}")
    st.markdown(render_chips(chips), unsafe_allow_html=True)
    st.caption(f"Đang hiển thị {len(wards_view)}/{len(wards)} xã/phường.")
    rank = int((summary["Tổng mưa (mm)"] > me["Tổng mưa (mm)"]).sum()) + 1
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nhiệt độ trung bình", f"{me['Nhiệt độ TB (°C)']:.1f} °C")
    c2.metric("Tổng lượng mưa", f"{me['Tổng mưa (mm)']:.0f} mm")
    c3.metric("Số ngày mưa (≥ 1 mm)", f"{int(me['Số ngày mưa'])} ngày")
    c4.metric("Hạng mưa nhiều", f"{rank}/{len(summary)}")

    tab_map, tab_day, tab_rank, tab_info = st.tabs(["Bản đồ", "Theo ngày", "Bảng xếp hạng", "Giới thiệu"])

    with tab_map:
        if mode.startswith("Tổng hợp"):
            fig = make_map(wards_view, prov_geom, aggregate(daily_v, metric, ["code"]), None, metric,
                           metric_label.split(" (")[0], home_code, opacity)
        else:
            d = daily_v.copy()
            d["month"] = d["time"].dt.to_period("M").astype(str)
            fig = make_map(wards_view, prov_geom, None, aggregate(d, metric, ["code", "month"]), metric,
                           metric_label.split(" (")[0], home_code, opacity)
        st.plotly_chart(fig, config={"scrollZoom": True})
        st.caption("Rê chuột để xem số liệu từng xã/phường, cuộn chuột để phóng to/thu nhỏ, kéo để di chuyển.")

    with tab_day:
        st.plotly_chart(make_daily_chart(daily, home_code, home_full))

    with tab_rank:
        order = st.selectbox("Sắp xếp theo", [c for c in summary_v.columns if c not in ("code", "fullName", "areaKm2")],
                             index=3, key="wf_order")
        table = summary_v.sort_values(order, ascending=False).reset_index(drop=True)
        table.insert(0, "Hạng", table.index + 1)
        table = table.rename(columns={"fullName": "Xã/phường", "areaKm2": "Diện tích (km²)"}).drop(columns="code")
        st.dataframe(table, hide_index=True)
        st.download_button("Tải bảng số liệu (CSV)", table.to_csv(index=False).encode("utf-8-sig"),
                           file_name="thoi_tiet_xa_phuong.csv", mime="text/csv")

    with tab_info:
        st.markdown(f"""
**Đơn vị hành chính:** {province['FullName']} hiện có **{len(wards)} xã/phường/đặc khu** (mô hình hai cấp, hiệu lực từ 01/07/2025).

**Nguồn dữ liệu**
- Ranh giới: GitHub `thanglequoc/vietnamese-provinces-database` (GeoJSON, dựng từ trang `sapnhap.bando.com.vn` của Nhà xuất bản Tài nguyên Môi trường và Bản đồ Việt Nam).
- Thời tiết: [Open-Meteo](https://open-meteo.com) (dữ liệu tái phân tích theo lưới và dự báo), múi giờ Asia/Bangkok.

**Lưu ý**
- Thời tiết lấy theo ô lưới 0,1° (khoảng 11 km) tại điểm nằm trong từng xã/phường, nên các xã gần nhau có thể cùng số liệu. Đây không phải số đo trực tiếp của trạm khí tượng.
- Dữ liệu đến hết ngày hôm qua ({yesterday:%d/%m/%Y}); vài ngày gần nhất lấy từ API dự báo nên có thể được hiệu chỉnh lại sau.
- Ranh giới hành chính có thể thay đổi theo các nghị quyết mới, và đã được làm đơn giản hóa nhẹ để bản đồ tải nhanh.
""")


# ================================================================== #
# DỰ ÁN PRJ005: TRỰC QUAN HÓA MÔ HÌNH ML – GIÁ NHÀ  –  từ chart_lab_8.py (hiển thị trong chi tiết dự án)
# ================================================================== #
# Toàn bộ kết quả (ma trận nhầm lẫn, chỉ số, vùng quyết định) đã được TÍNH TRƯỚC bằng scikit-learn trên file
# house_prices.csv rồi đưa vào biến ML_RESULTS bên dưới, nên ứng dụng chạy tức thì, không cần file CSV
# và không cần huấn luyện lại.
#
# Bài toán: phân loại nhà Giá cao (1) / Giá thấp (0) theo giá trung vị. Làm sạch dữ liệu -> huấn luyện trên
# 60.000 mẫu ngẫu nhiên (random_state=42), chia 80/20 (stratify) -> đánh giá trên 12.000 mẫu kiểm tra.
ML_RESULTS = {'n_raw': 187531,
 'n_clean': 171966,
 'median_price': 8000000.0,
 'label_ratio': {'1': 0.5051, '0': 0.4949},
 'n_train': 48000,
 'n_test': 12000,
 'models': {'Logistic Regression': {'TN': 5206,
                                    'FP': 759,
                                    'FN': 957,
                                    'TP': 5078,
                                    'Accuracy': 0.857,
                                    'Precision': 0.87,
                                    'Recall': 0.8414,
                                    'F1': 0.8555},
            'Decision Tree': {'TN': 5699,
                              'FP': 266,
                              'FN': 621,
                              'TP': 5414,
                              'Accuracy': 0.9261,
                              'Precision': 0.9532,
                              'Recall': 0.8971,
                              'F1': 0.9243},
            'Random Forest': {'TN': 5713,
                              'FP': 252,
                              'FN': 420,
                              'TP': 5615,
                              'Accuracy': 0.944,
                              'Precision': 0.957,
                              'Recall': 0.9304,
                              'F1': 0.9435}},
 'boundary': {'x_area': [79.8, 84.7, 89.9, 95.4, 101.2, 107.5, 114.0, 121.0, 128.4, 136.3, 144.7,
                         153.5, 162.9, 172.9, 183.5, 194.7, 206.7, 219.3, 232.8, 247.0, 262.1,
                         278.2, 295.3, 313.3, 332.5, 352.9, 374.5, 397.5, 421.8, 447.7, 475.1,
                         504.2, 535.1, 567.9, 602.6, 639.6, 678.7, 720.3, 764.5, 811.3, 861.0,
                         913.7, 969.7, 1029.1, 1092.2, 1159.1, 1230.1, 1305.4, 1385.4, 1470.3,
                         1560.3, 1655.9, 1757.4, 1865.0, 1979.3, 2100.5, 2229.2, 2365.8, 2510.7,
                         2664.5, 2827.8, 3001.0, 3184.8, 3379.9, 3587.0, 3806.7, 4039.9, 4287.4,
                         4550.1, 4828.8, 5124.7, 5438.6, 5771.8, 6125.4, 6500.6, 6898.8, 7321.5,
                         7770.0, 8246.0, 8751.2],
              'y_bath': [0.519, 0.645, 0.771, 0.897, 1.023, 1.149, 1.275, 1.401, 1.527, 1.654, 1.78,
                         1.906, 2.032, 2.158, 2.284, 2.41, 2.536, 2.662, 2.789, 2.915, 3.041, 3.167,
                         3.293, 3.419, 3.545, 3.671, 3.797, 3.924, 4.05, 4.176, 4.302, 4.428, 4.554,
                         4.68, 4.806, 4.932, 5.059, 5.185, 5.311, 5.437, 5.563, 5.689, 5.815, 5.941,
                         6.068, 6.194, 6.32, 6.446, 6.572, 6.698, 6.824, 6.95, 7.076, 7.203, 7.329,
                         7.455, 7.581, 7.707, 7.833, 7.959, 8.085, 8.211, 8.338, 8.464, 8.59, 8.716,
                         8.842, 8.968, 9.094, 9.22, 9.346, 9.473, 9.599, 9.725, 9.851, 9.977,
                         10.103, 10.229, 10.355, 10.481],
              'points': {'area': [600.0, 1602.0, 1450.0, 1000.0, 420.0, 1760.0, 1600.0, 110.0,
                                  3600.0, 1017.0, 380.0, 1500.0, 1140.0, 2400.0, 1073.0, 770.0,
                                  1250.0, 500.0, 700.0, 650.0, 1400.0, 615.0, 562.0, 888.0, 1830.0,
                                  956.0, 1500.0, 1106.0, 1450.0, 1180.0, 1322.0, 1850.0, 1255.0,
                                  1300.0, 615.0, 1733.0, 1200.0, 1450.0, 950.0, 1200.0, 740.0,
                                  2358.0, 900.0, 175.0, 200.0, 1060.0, 1707.0, 1332.0, 1032.0,
                                  2115.0, 115.0, 960.0, 1850.0, 900.0, 905.0, 3100.0, 900.0, 1500.0,
                                  1450.0, 850.0, 900.0, 1755.0, 1400.0, 1250.0, 1400.0, 2525.0,
                                  565.0, 774.0, 800.0, 218.0, 1510.0, 805.0, 1332.0, 1349.0, 1700.0,
                                  2550.0, 1450.0, 1115.0, 1100.0, 890.0, 1435.0, 1435.0, 1760.0,
                                  1100.0, 1160.0, 540.0, 1600.0, 1332.0, 1000.0, 1300.0, 1165.0,
                                  500.0, 740.0, 600.0, 1550.0, 1750.0, 880.0, 1100.0, 2000.0,
                                  1000.0, 770.0, 1195.0, 2136.0, 2500.0, 950.0, 960.0, 140.0, 770.0,
                                  575.0, 1400.0, 1060.0, 3400.0, 1705.0, 880.0, 1416.0, 1065.0,
                                  1950.0, 2100.0, 1100.0, 180.0, 1020.0, 1300.0, 1366.0, 914.0,
                                  780.0, 1081.0, 1920.0, 1250.0, 1060.0, 1800.0, 925.0, 400.0,
                                  1323.0, 850.0, 750.0, 1700.0, 1950.0, 1140.0, 1435.0, 1180.0,
                                  700.0, 740.0, 558.0, 1950.0, 980.0, 1300.0, 1350.0, 900.0, 1081.0,
                                  500.0, 3200.0, 1590.0, 1831.0, 140.0, 1415.0, 1300.0, 1000.0,
                                  712.0, 1760.0, 500.0, 1920.0, 930.0, 1150.0, 675.0, 715.0, 1530.0,
                                  1332.0, 1000.0, 1450.0, 850.0, 1114.0, 1860.0, 6350.0, 1716.0,
                                  980.0, 875.0, 1435.0, 1720.0, 1350.0, 2050.0, 2600.0, 1087.0,
                                  1100.0, 1675.0, 490.0, 240.0, 1062.0, 780.0, 1450.0, 1950.0,
                                  900.0, 1925.0, 400.0, 140.0, 900.0, 980.0, 1300.0, 725.0, 1235.0,
                                  1471.0, 680.0, 475.0, 110.0, 1180.0, 2027.0, 1700.0, 1500.0,
                                  900.0, 700.0, 131.0, 133.0, 1600.0, 891.0, 400.0, 862.0, 700.0,
                                  1323.0, 2550.0, 673.0, 1136.0, 1190.0, 650.0, 700.0, 180.0, 950.0,
                                  800.0, 966.0, 140.0, 1551.0, 1350.0, 1000.0, 1400.0, 495.0,
                                  1000.0, 890.0, 700.0, 2895.0, 975.0, 1500.0, 1322.0, 1276.0,
                                  1400.0, 650.0, 410.0, 765.0, 900.0, 900.0, 900.0, 1140.0, 175.0,
                                  1525.0, 875.0, 129.0, 1285.0, 1435.0, 1400.0, 1173.0, 1887.0,
                                  1950.0, 1600.0, 500.0, 2050.0, 615.0, 1060.0, 475.0, 1332.0,
                                  1150.0, 915.0, 900.0, 1605.0, 400.0, 680.0, 615.0, 1100.0, 1400.0,
                                  180.0, 700.0, 1210.0, 718.0, 1390.0, 1675.0, 2700.0, 1500.0,
                                  1044.0, 760.0, 1400.0, 890.0, 1086.0, 1180.0, 240.0, 900.0,
                                  1081.0, 4734.0, 1790.0, 275.0, 500.0, 988.0, 1276.0, 1173.0,
                                  688.0, 2440.0, 1095.0, 370.0, 1349.0, 630.0, 600.0, 862.0, 1366.0,
                                  850.0, 1500.0, 1700.0, 1500.0, 950.0, 1058.0, 2027.0, 498.0,
                                  615.0, 1030.0, 1951.0, 1100.0, 850.0, 795.0, 850.0, 770.0, 1400.0,
                                  900.0, 960.0, 1173.0, 1300.0, 2232.0, 700.0, 1266.0, 1400.0,
                                  1300.0, 1000.0, 1000.0, 1500.0, 1700.0, 1100.0, 175.0, 1800.0,
                                  1850.0, 950.0, 1850.0, 4583.0, 1898.0, 975.0, 880.0, 150.0, 169.0,
                                  1950.0, 275.0, 680.0, 1332.0, 498.0, 1700.0, 3350.0, 1400.0,
                                  1710.0, 1000.0, 1330.0, 1000.0, 940.0, 2885.0, 1000.0, 1463.0,
                                  1525.0, 1790.0, 737.0, 880.0, 820.0, 275.0, 776.0, 2440.0, 1173.0,
                                  600.0, 1500.0, 900.0, 900.0, 1950.0, 750.0, 777.0, 1701.0, 1707.0,
                                  1500.0, 1570.0, 745.0, 862.0, 1300.0, 712.0, 3440.0, 800.0,
                                  1790.0, 1150.0, 1400.0, 1160.0, 1439.0, 1349.0, 1050.0, 2700.0],
                         'bathroom': [2.018, 2.938, 3.045, 2.056, 0.883, 3.922, 3.008, 1.981, 3.999,
                                      1.949, 1.053, 3.047, 2.004, 5.068, 2.028, 1.948, 2.022, 0.942,
                                      2.053, 0.997, 1.989, 1.959, 1.073, 2.991, 2.974, 1.979, 3.032,
                                      2.022, 3.025, 2.026, 2.128, 2.976, 1.969, 1.951, 1.037, 3.068,
                                      2.993, 2.95, 1.951, 2.039, 2.045, 4.033, 1.96, 3.014, 2.007,
                                      2.013, 4.052, 2.013, 2.041, 5.004, 2.017, 2.038, 2.913, 1.981,
                                      2.972, 3.962, 1.983, 2.09, 2.948, 2.058, 1.899, 2.98, 2.01,
                                      2.035, 2.043, 3.048, 1.979, 0.972, 2.051, 2.989, 2.923, 1.932,
                                      1.945, 3.03, 4.009, 3.041, 2.974, 2.01, 2.038, 1.981, 3.027,
                                      2.96, 3.978, 1.977, 1.928, 1.029, 2.972, 2.001, 3.029, 2.027,
                                      2.04, 0.994, 1.975, 1.995, 2.899, 2.913, 1.921, 1.94, 3.024,
                                      2.946, 1.977, 2.078, 4.979, 4.044, 1.944, 1.988, 1.943, 1.98,
                                      1.05, 2.896, 2.026, 10.014, 2.964, 1.913, 2.004, 1.968, 2.014,
                                      3.001, 2.096, 2.986, 1.939, 3.011, 2.013, 2.082, 1.05, 2.021,
                                      3.088, 1.929, 1.962, 1.944, 2.977, 0.917, 3.038, 1.987, 1.912,
                                      3.939, 3.019, 2.05, 2.12, 2.175, 1.025, 1.941, 1.872, 3.016,
                                      1.951, 1.975, 1.963, 1.992, 2.064, 1.009, 3.99, 2.938, 2.9,
                                      1.971, 2.997, 2.106, 2.008, 2.059, 3.97, 0.929, 2.942, 1.956,
                                      3.128, 1.951, 1.05, 1.946, 2.056, 3.023, 2.991, 1.998, 1.961,
                                      3.027, 4.973, 2.926, 2.923, 2.01, 3.095, 3.01, 1.993, 1.017,
                                      4.078, 2.013, 1.975, 3.066, 2.026, 3.092, 3.011, 1.927, 2.918,
                                      3.099, 2.103, 2.989, 0.977, 3.088, 1.934, 1.946, 3.039, 1.976,
                                      2.0, 2.99, 1.02, 1.084, 3.005, 2.039, 3.877, 2.997, 2.949,
                                      1.927, 1.947, 1.98, 3.055, 2.92, 2.002, 0.971, 1.98, 2.06,
                                      3.032, 3.08, 1.991, 2.958, 1.987, 2.015, 2.011, 2.935, 2.005,
                                      2.014, 2.151, 2.113, 1.949, 1.983, 1.912, 2.965, 2.019, 2.072,
                                      1.956, 1.961, 3.871, 1.99, 3.936, 1.968, 1.947, 1.994, 0.895,
                                      0.912, 2.128, 1.923, 1.934, 2.11, 2.174, 2.93, 3.978, 2.02,
                                      2.104, 1.941, 1.985, 2.047, 2.026, 2.977, 2.992, 1.918, 0.986,
                                      2.984, 1.014, 1.967, 1.028, 2.061, 2.009, 2.021, 2.003, 3.0,
                                      0.957, 2.019, 0.994, 3.126, 2.094, 3.023, 1.954, 1.933, 2.071,
                                      2.016, 3.029, 4.895, 4.056, 2.027, 1.933, 1.972, 2.016, 3.003,
                                      1.982, 2.994, 1.985, 2.009, 5.088, 2.846, 3.986, 2.011, 2.018,
                                      1.978, 1.895, 2.02, 4.104, 1.908, 1.052, 2.98, 0.996, 7.937,
                                      1.98, 2.078, 2.035, 4.104, 3.071, 2.026, 2.105, 3.026, 4.05,
                                      0.982, 1.004, 1.958, 3.059, 1.929, 2.047, 1.989, 2.07, 2.045,
                                      2.109, 2.044, 1.906, 1.996, 1.93, 3.969, 2.091, 3.038, 1.958,
                                      1.939, 2.002, 1.927, 2.96, 4.019, 2.069, 3.037, 2.863, 3.018,
                                      2.004, 3.025, 5.097, 2.876, 1.965, 2.035, 2.905, 2.089, 2.022,
                                      4.051, 0.966, 2.049, 1.064, 3.014, 4.014, 2.016, 2.948, 1.991,
                                      1.991, 3.023, 2.06, 3.936, 1.992, 2.089, 3.955, 2.951, 2.012,
                                      2.051, 2.001, 4.08, 2.051, 4.051, 2.033, 2.14, 1.988, 1.88,
                                      2.096, 2.973, 2.006, 2.079, 3.904, 3.925, 3.904, 2.952, 2.026,
                                      3.031, 3.017, 1.915, 4.861, 2.003, 2.972, 2.028, 2.042, 2.008,
                                      3.046, 3.014, 3.032, 4.958],
                         'label': [0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0,
                                   0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1,
                                   0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1,
                                   0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1,
                                   1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1,
                                   0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0,
                                   1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1,
                                   1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0,
                                   0, 1, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0,
                                   0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 1,
                                   0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0,
                                   0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0,
                                   0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1,
                                   0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1,
                                   0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1,
                                   0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1,
                                   0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1,
                                   0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0,
                                   0, 1, 0, 1]},
              'grids': {'SVM (linear kernel)': ['00000000000000000000000000000000000000000000000000000000000000000000000000000000',
                                                '00000000000000000000000000000000000000000000000000000000000000000000000000000000',
                                                '00000000000000000000000000000000000000000000000000000000000000000000000000000000',
                                                '00000000000000000000000000000000000000000000000000000000000000000000000000000000',
                                                '00000000000000000000000000000000000000000000000000000000000000000000000000000000',
                                                '00000000000000000000000000000000000000000000000000000000000000000000000000000000',
                                                '00000000000000000000000000000000000000000000000000000000000000000000000000000000',
                                                '00000000000000000000000000000000000000000000000000000000000000000000000000000000',
                                                '00000000000000000000000000000000000000000000000000000000000000000000000000000000',
                                                '00000000000000000000000000000000000000000000000000000000000000000000000000000000',
                                                '00000000000000000000000000000000000000000000000000000000000000000000000000000000',
                                                '00000000000000000000000000000000000000000000000000000000000000000000000000000000',
                                                '00000000000000000000000000000000000000000000000000000000000000000000000000000000',
                                                '00000000000000000000000000000000000000000000000000000000000000000000000000000000',
                                                '00000000000000000000000000000000000000000000000000000000000000000000000000000000',
                                                '00000000000000000000000000000000000000000000000000000000000000000000000000000000',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111',
                                                '11111111111111111111111111111111111111111111111111111111111111111111111111111111'],
                        'Decision Tree (max_depth=3)': ['00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111',
                                                        '00000000111111111111111100000000000000000000001110111111111111111111111111111111']},
              'train_acc': {'SVM (linear kernel)': 0.7575, 'Decision Tree (max_depth=3)': 0.835}},
 'head': [{'area': 500.0,
           'bathroom': 1.0,
           'balcony': 2.0,
           'floor_no': 10.0,
           'total_floors': 11.0,
           'location': 'thane',
           'Furnishing': 'Unfurnished',
           'Transaction': 'Resale',
           'price': 4200000.0,
           'expensive': 0},
          {'area': 473.0,
           'bathroom': 2.0,
           'balcony': None,
           'floor_no': 3.0,
           'total_floors': 22.0,
           'location': 'thane',
           'Furnishing': 'Semi-Furnished',
           'Transaction': 'Resale',
           'price': 9800000.0,
           'expensive': 1},
          {'area': 779.0,
           'bathroom': 2.0,
           'balcony': None,
           'floor_no': 10.0,
           'total_floors': 29.0,
           'location': 'thane',
           'Furnishing': 'Unfurnished',
           'Transaction': 'Resale',
           'price': 14000000.0,
           'expensive': 1},
          {'area': 530.0,
           'bathroom': 1.0,
           'balcony': 1.0,
           'floor_no': 1.0,
           'total_floors': 3.0,
           'location': 'thane',
           'Furnishing': 'Unfurnished',
           'Transaction': 'Resale',
           'price': 2500000.0,
           'expensive': 0},
          {'area': 635.0,
           'bathroom': 2.0,
           'balcony': None,
           'floor_no': 20.0,
           'total_floors': 42.0,
           'location': 'thane',
           'Furnishing': 'Unfurnished',
           'Transaction': 'Resale',
           'price': 16000000.0,
           'expensive': 1},
          {'area': 680.0,
           'bathroom': 1.0,
           'balcony': 1.0,
           'floor_no': 2.0,
           'total_floors': 7.0,
           'location': 'thane',
           'Furnishing': 'Unfurnished',
           'Transaction': 'Resale',
           'price': 4500000.0,
           'expensive': 0},
          {'area': 550.0,
           'bathroom': 1.0,
           'balcony': None,
           'floor_no': 4.0,
           'total_floors': 5.0,
           'location': 'thane',
           'Furnishing': 'Unfurnished',
           'Transaction': 'Resale',
           'price': 1650000.0,
           'expensive': 0},
          {'area': 575.0,
           'bathroom': 1.0,
           'balcony': None,
           'floor_no': 0.0,
           'total_floors': 7.0,
           'location': 'thane',
           'Furnishing': 'Furnished',
           'Transaction': 'Resale',
           'price': 6000000.0,
           'expensive': 0},
          {'area': 600.0,
           'bathroom': 1.0,
           'balcony': None,
           'floor_no': 0.0,
           'total_floors': 2.0,
           'location': 'thane',
           'Furnishing': 'Furnished',
           'Transaction': 'Resale',
           'price': 6000000.0,
           'expensive': 0},
          {'area': 900.0,
           'bathroom': 3.0,
           'balcony': 1.0,
           'floor_no': 3.0,
           'total_floors': 27.0,
           'location': 'thane',
           'Furnishing': 'Unfurnished',
           'Transaction': 'Resale',
           'price': 16000000.0,
           'expensive': 1},
          {'area': 950.0,
           'bathroom': 2.0,
           'balcony': None,
           'floor_no': 6.0,
           'total_floors': 20.0,
           'location': 'thane',
           'Furnishing': 'Semi-Furnished',
           'Transaction': 'Resale',
           'price': 14000000.0,
           'expensive': 1},
          {'area': 1165.0,
           'bathroom': 2.0,
           'balcony': None,
           'floor_no': 16.0,
           'total_floors': 24.0,
           'location': 'thane',
           'Furnishing': 'Semi-Furnished',
           'Transaction': 'Resale',
           'price': 13600000.0,
           'expensive': 1},
          {'area': 844.0,
           'bathroom': 2.0,
           'balcony': None,
           'floor_no': 8.0,
           'total_floors': 20.0,
           'location': 'thane',
           'Furnishing': 'Semi-Furnished',
           'Transaction': 'Resale',
           'price': 13500000.0,
           'expensive': 1},
          {'area': 1820.0,
           'bathroom': 4.0,
           'balcony': 1.0,
           'floor_no': 18.0,
           'total_floors': 27.0,
           'location': 'thane',
           'Furnishing': 'Semi-Furnished',
           'Transaction': 'Resale',
           'price': 42500000.0,
           'expensive': 1},
          {'area': 650.0,
           'bathroom': 1.0,
           'balcony': None,
           'floor_no': 2.0,
           'total_floors': 3.0,
           'location': 'thane',
           'Furnishing': 'Furnished',
           'Transaction': 'Resale',
           'price': 7500000.0,
           'expensive': 0},
          {'area': 675.0,
           'bathroom': 2.0,
           'balcony': 1.0,
           'floor_no': 10.0,
           'total_floors': 16.0,
           'location': 'thane',
           'Furnishing': 'Unfurnished',
           'Transaction': 'New Property',
           'price': 9000000.0,
           'expensive': 1},
          {'area': 647.0,
           'bathroom': 1.0,
           'balcony': 2.0,
           'floor_no': 5.0,
           'total_floors': 7.0,
           'location': 'thane',
           'Furnishing': 'Unfurnished',
           'Transaction': 'New Property',
           'price': 3700000.0,
           'expensive': 0},
          {'area': 540.0,
           'bathroom': 1.0,
           'balcony': None,
           'floor_no': 4.0,
           'total_floors': 5.0,
           'location': 'thane',
           'Furnishing': 'Unfurnished',
           'Transaction': 'Resale',
           'price': 3500000.0,
           'expensive': 0},
          {'area': 600.0,
           'bathroom': 2.0,
           'balcony': None,
           'floor_no': 20.0,
           'total_floors': 28.0,
           'location': 'thane',
           'Furnishing': 'Unfurnished',
           'Transaction': 'Resale',
           'price': 9000000.0,
           'expensive': 1},
          {'area': 520.0,
           'bathroom': 1.0,
           'balcony': 1.0,
           'floor_no': 3.0,
           'total_floors': 3.0,
           'location': 'thane',
           'Furnishing': 'Semi-Furnished',
           'Transaction': 'Resale',
           'price': 3500000.0,
           'expensive': 0}]}

ML_MODELS = list(ML_RESULTS["models"].keys())  # Logistic Regression, Decision Tree, Random Forest
ML_COLORS = {"Logistic Regression": "tab:blue", "Decision Tree": "tab:orange", "Random Forest": "tab:green"}


def ml_metrics(m):
    """Accuracy, Precision, Recall, F1 tính từ TP/TN/FP/FN theo công thức ở Slide 8 (mục 3.3)."""
    tp, tn, fp, fn = m["TP"], m["TN"], m["FP"], m["FN"]
    acc = (tp + tn) / (tp + tn + fp + fn)
    pre = tp / (tp + fp)
    rec = tp / (tp + fn)
    return acc, pre, rec, 2 * pre * rec / (pre + rec)


def render_ml():
    """Dự án PRJ005: trực quan hóa mô hình học máy trên dữ liệu giá nhà (kết quả đã tính trước)."""
    if not ML_DEPS_OK:
        st.error("Ứng dụng này cần thêm thư viện. Cài bằng lệnh: `pip install matplotlib`")
        return

    R = ML_RESULTS
    M = R["models"]

    st.subheader("Trực quan hóa mô hình học máy - Dữ liệu giá nhà")
    st.caption("Bài toán: phân loại căn nhà **Giá cao (1)** / **Giá thấp (0)** so với giá trung vị. "
               "Biểu đồ theo Slide 8: Confusion Matrix, Accuracy/Precision/Recall, Decision Boundary.")

    # ---- Chọn mô hình hiển thị (nằm ngay trong mục) ----
    with st.expander("Mô hình hiển thị", expanded=True):
        models_sel = smart_multiselect("Mô hình hiển thị", ML_MODELS, "ml_models", default=ML_MODELS,
                                       placeholder="Chọn mô hình",
                                       empty_note="Chưa chọn = không có mô hình nào")
        st.caption(
            f"Kết quả được tính trước từ `house_prices.csv`: {R['n_raw']:,} dòng ban đầu, "
            f"{R['n_clean']:,} dòng sau làm sạch. Huấn luyện {R['n_train']:,} mẫu, kiểm tra {R['n_test']:,} mẫu. "
            "Random Forest: 100 cây, max_depth = 16. Decision Tree: max_depth = 8.")

    if not models_sel:
        st.warning("Hãy chọn ít nhất một mô hình ở mục Mô hình hiển thị.")
        return
    models_sel = [m for m in ML_MODELS if m in models_sel]  # giữ đúng thứ tự gốc

    res = pd.DataFrame({n: dict(zip(["Accuracy", "Precision", "Recall", "F1"], ml_metrics(M[n])))
                        for n in models_sel}).T
    best = res["F1"].idxmax()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Số mẫu sau làm sạch", f"{R['n_clean']:,}", help=f"Từ {R['n_raw']:,} dòng ban đầu")
    c2.metric("Giá trung vị", f"{R['median_price'] / 1e5:.0f} Lac")
    c3.metric("Huấn luyện / Kiểm tra", f"{R['n_train']:,} / {R['n_test']:,}")
    c4.metric("Mô hình tốt nhất (F1)", best)

    tab0, tab1, tab2, tab3 = st.tabs(
        ["Dữ liệu", "1. Confusion Matrix", "2. Accuracy / Precision / Recall", "3. Decision Boundary"])

    # ---- Tab 0: dữ liệu ----
    with tab0:
        st.subheader("Dữ liệu sau khi làm sạch (20 dòng đầu)")
        st.dataframe(pd.DataFrame(R["head"]))
        lr = R["label_ratio"]
        st.write(f"Tỉ lệ nhãn: Giá cao (1) = **{lr['1']:.1%}**, Giá thấp (0) = **{lr['0']:.1%}** → "
                 "hai lớp cân bằng (vì nhãn được tạo theo giá trung vị), nên Accuracy là thước đo đáng tin cậy.")

    # ---- Tab 1: Confusion Matrix ----
    with tab1:
        st.subheader("Confusion Matrix - heatmap (imshow, cmap='Blues') như Slide 8")
        n_m = len(models_sel)
        fig, axes = plt.subplots(1, n_m, figsize=(5.4 * n_m, 4.8))
        for ax, name in zip(np.atleast_1d(axes), models_sel):
            m = M[name]
            cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])  # hàng = thực tế, cột = dự đoán
            im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
            ax.set_title(name)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["Dự đoán: Thấp", "Dự đoán: Cao"])
            ax.set_yticks([0, 1]); ax.set_yticklabels(["Thực tế: Thấp", "Thực tế: Cao"])
            thresh = cm.max() / 2.0
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=13,
                            color="white" if cm[i, j] > thresh else "black")
            ax.set_xlabel("Predicted label"); ax.set_ylabel("Actual label")
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.suptitle("Confusion Matrix - phân loại nhà giá cao / giá thấp", fontsize=14)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(pd.DataFrame({n: {k: M[n][k] for k in ("TP", "TN", "FP", "FN")} for n in models_sel}).T)
        rf, lg = M["Random Forest"], M["Logistic Regression"]
        st.markdown(f"""
**Nhận xét**
- **Random Forest** dự đoán đúng nhiều nhất: TP = {rf['TP']:,}, TN = {rf['TN']:,}; chỉ sai FP = {rf['FP']:,} và FN = {rf['FN']:,}.
- **Logistic Regression** sai nhiều nhất (FP = {lg['FP']:,}, FN = {lg['FN']:,}) vì quan hệ giữa đặc trưng và giá nhà không tuyến tính.
- Ở cả 3 mô hình **FN > FP**: mô hình bỏ sót nhà giá cao nhiều hơn là gán nhầm nhà giá thấp thành giá cao.
""")

    # ---- Tab 2: Accuracy / Precision / Recall ----
    with tab2:
        st.subheader("Performance Metrics - so sánh các mô hình (bar chart như Slide 8)")
        metrics = ["Accuracy", "Precision", "Recall"]
        n_m = len(res)
        x = np.arange(len(metrics)); w = 0.8 / n_m
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for k, name in enumerate(res.index):
            vals = res.loc[name, metrics].values
            bars = ax.bar(x + (k - (n_m - 1) / 2) * w, vals, w, label=name, color=ML_COLORS[name])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(metrics)
        ax.set_ylim(0, 1.05); ax.set_ylabel("Values"); ax.set_xlabel("Metrics")
        ax.set_title(f"Performance Metrics - so sánh {n_m} mô hình")
        ax.legend(loc="lower right")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(res.round(4))
        st.markdown("**Công thức (Slide 8):** `accuracy = (TP+TN)/(TP+TN+FP+FN)` · "
                    "`precision = TP/(TP+FP)` · `recall = TP/(TP+FN)`")
        st.info(f"**{best}**: Accuracy {res.loc[best, 'Accuracy']:.1%}, "
                f"Precision {res.loc[best, 'Precision']:.1%}, Recall {res.loc[best, 'Recall']:.1%}, "
                f"F1 {res.loc[best, 'F1']:.1%}.")
        st.markdown("""
**Nhận xét**
- Thứ tự chất lượng: **Random Forest > Decision Tree > Logistic Regression** ở mọi chỉ số.
- **Precision > Recall** ở cả 3 mô hình: khi mô hình báo "giá cao" thì thường đúng, nhưng vẫn bỏ sót một phần nhà giá cao thật.
- Random Forest cải thiện rõ nhất ở **Recall** so với một cây đơn lẻ (ít FN hơn) nhờ gộp nhiều cây.
""")

    # ---- Tab 3: Decision Boundary ----
    with tab3:
        st.subheader("Decision Boundary - SVM (linear) và Decision Tree (như Slide 8, mục 4.2 và 4.3)")
        B = R["boundary"]
        xx, yy = np.meshgrid(np.array(B["x_area"]), np.array(B["y_bath"]))
        P = B["points"]
        area, bath, lab = np.array(P["area"]), np.array(P["bathroom"]), np.array(P["label"])

        fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
        for ax, (name, rows) in zip(axes, B["grids"].items()):
            Z = np.array([[int(ch) for ch in r] for r in rows])
            ax.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5], alpha=0.4, cmap="coolwarm", vmin=0, vmax=1)
            ax.scatter(area, bath, c=lab, cmap="coolwarm", edgecolors="k", s=28)
            ax.set_xscale("log")
            ax.set_xlabel("Diện tích (sqft, thang log)")
            ax.set_title(f"Decision Boundary - {name}\n(độ chính xác trên 400 điểm: {B['train_acc'][name]:.1%})")
        axes[0].set_ylabel("Số phòng tắm")
        sm = plt.cm.ScalarMappable(cmap="coolwarm"); sm.set_array([0, 1])
        fig.colorbar(sm, ax=axes, label="Giá cao (1: Yes, 0: No)", fraction=0.025)
        st.pyplot(fig)
        plt.close(fig)

        st.markdown(f"""
**Nhận xét**
- **SVM (linear)** chỉ tạo **một đường thẳng**; ở đây đường này gần như nằm ngang (khoảng 2-3 phòng tắm): nhà từ 3 phòng tắm trở lên được xếp vào vùng "giá cao", ít hơn thì vào vùng "giá thấp". Độ chính xác chỉ {B['train_acc']['SVM (linear kernel)']:.1%}.
- **Decision Tree (max_depth=3)** chia bằng các **đường song song với trục**; ở đây các đường cắt gần như đều theo **diện tích** nên tạo thành các dải dọc xen kẽ, bám dữ liệu tốt hơn ({B['train_acc']['Decision Tree (max_depth=3)']:.1%}).
- Hai mô hình cho hai dạng ranh giới khác nhau (đường thẳng so với vùng chữ nhật) trên cùng một dữ liệu.
- Cả hai đều **không tách hẳn 2 lớp** vì chỉ dùng 2 đặc trưng; các mô hình ở tab trước dùng thêm vị trí, tình trạng nội thất... nên đạt Accuracy 86-94%.
- Số phòng tắm là biến nguyên nên điểm được cộng thêm nhiễu nhỏ (jitter) để dễ quan sát.
""")


# ================================================================== #
# CHẠY ỨNG DỤNG (một trang duy nhất: không có danh sách trang ở đầu thanh bên)
# ================================================================== #
def run_app():
    # position="hidden": vẫn là một trang nhưng không vẽ danh sách trang ở đầu thanh bên,
    # kể cả khi thư mục có sẵn "pages/" hoặc Streamlit tự dò trang.
    try:
        page = st.navigation([st.Page(render_cv, title="Hồ sơ năng lực", default=True)], position="hidden")
        page.run()
    except TypeError:  # Streamlit cũ chưa có tham số position: ẩn bằng CSS bên dưới
        render_cv()


run_app()
