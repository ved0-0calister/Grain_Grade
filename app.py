import csv
import hashlib
import io
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

from core.adulteration import detect_variety_mixing
from core.calibration import detect_coin_scale, resize_for_cpu
from core.database import (
    DB_PATH,
    get_all_profiles,
    init_db,
    log_batch,
    register_or_update_profile,
)
from core.features import classify_grains, extract_grain_features
from core.segment import segment_grains

st.set_page_config(
    page_title="GrainGrade Pocket-Sieve",
    page_icon="🌾",
    layout="wide",
)
init_db()


st.markdown("""
<style>
  /* =========================================================================
     GrainGrade Pocket-Sieve — Field-Ready Agri-Tech SaaS Stylesheet
     Offline-safe, high-contrast, mobile-responsive Streamlit theme.
     Drop directly inside st.markdown(..., unsafe_allow_html=True).
     ========================================================================= */

  /* --- 1. Design Tokens --- */
  :root {
    --gg-forest-950: #0c2619;
    --gg-forest-900: #123524;
    --gg-forest-800: #16472f;
    --gg-forest-700: #1b5e3a;
    --gg-forest-600: #237448;
    --gg-forest-100: #e8f1eb;
    --gg-forest-50:  #f2f7f3;

    --gg-gold-600: #a8760f;
    --gg-gold-500: #c48c17;
    --gg-gold-400: #e0a82e;
    --gg-gold-300: #ecc25d;
    --gg-gold-100: #fdf5df;

    --gg-bg:            #f6f8f5;
    --gg-surface:       #ffffff;
    --gg-surface-muted: #f0f4ef;
    --gg-border:        #e2e8e2;
    --gg-border-strong: #c6d3c7;

    --gg-text:        #1b2a22;
    --gg-text-muted:  #4a5d52;
    --gg-text-subtle: #62756a;
    --gg-text-inv:    #f4f8f5;
    --gg-text-inv-dim:#cfe0d4;

    /* Grain Category & Verdict Status Colors */
    --gg-whole:      #16a34a;
    --gg-whole-bg:   #ecfdf3;
    --gg-chalky:     #ca8a04;
    --gg-chalky-bg:  #fefce8;
    --gg-broken:     #ea580c;
    --gg-broken-bg:  #fff7ed;
    --gg-discolored: #dc2626;
    --gg-discolored-bg:#fef2f2;
    --gg-foreign:    #7c3aed;
    --gg-foreign-bg: #f5f3ff;

    /* Elevation & Radii */
    --gg-radius-sm: 8px;
    --gg-radius-md: 12px;
    --gg-radius-lg: 16px;
    --gg-radius-pill: 999px;

    --gg-shadow-xs: 0 1px 2px rgba(18, 53, 36, 0.05);
    --gg-shadow-sm: 0 2px 8px rgba(18, 53, 36, 0.06), 0 1px 2px rgba(18, 53, 36, 0.04);
    --gg-shadow-md: 0 6px 20px rgba(18, 53, 36, 0.09), 0 2px 6px rgba(18, 53, 36, 0.05);
    --gg-shadow-lg: 0 12px 32px rgba(18, 53, 36, 0.14);

    /* Offline-safe Modern Sans Stack */
    --gg-font-sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI",
                    Roboto, "Helvetica Neue", Arial, sans-serif;
    --gg-transition: 0.2s ease;
  }

  /* --- 2. Base App Shell & Typography --- */
  .stApp {
    background-color: var(--gg-bg);
    background-image:
      radial-gradient(circle at 100% 0%, rgba(224, 168, 46, 0.055), transparent 36%),
      radial-gradient(circle at 0% 100%, rgba(27, 94, 58, 0.05), transparent 40%);
    color: var(--gg-text);
    font-family: var(--gg-font-sans);
    line-height: 1.55;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
  }

  .stApp p,
  .stApp li,
  .stApp label,
  .stApp span,
  .stApp div[data-testid="stMarkdownContainer"] {
    font-family: var(--gg-font-sans);
  }

  .stApp h1,
  .stApp h2,
  .stApp h3,
  .stApp h4 {
    color: var(--gg-forest-900);
    font-family: var(--gg-font-sans);
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.25;
  }

  .stApp hr {
    border: none;
    border-top: 1px solid var(--gg-border);
    margin: 1.25rem 0;
  }

  .stApp a {
    color: var(--gg-forest-700);
    text-decoration-color: rgba(27, 94, 58, 0.35);
    transition: color var(--gg-transition), text-decoration-color var(--gg-transition);
  }

  .stApp a:hover {
    color: var(--gg-gold-600);
    text-decoration-color: var(--gg-gold-500);
  }

  /* Main content container */
  .block-container,
  [data-testid="stMainBlockContainer"] {
    max-width: 1180px;
    padding-top: 2.25rem;
    padding-bottom: 3rem;
    padding-left: 2rem;
    padding-right: 2rem;
    overflow-x: clip;
  }

  /* Accessible focus ring across main canvas */
  .stApp button:focus-visible,
  .stApp input:focus-visible,
  .stApp select:focus-visible,
  .stApp textarea:focus-visible,
  .stApp [tabindex]:focus-visible {
    outline: 2px solid var(--gg-gold-400);
    outline-offset: 2px;
  }

  /* --- 3. Clean Chrome (Keep Sidebar Toggle Accessible) --- */
  #MainMenu,
  footer,
  [data-testid="stFooter"],
  [data-testid="stDecoration"],
  [data-testid="stStatusWidget"] {
    visibility: hidden;
    height: 0;
    pointer-events: none;
  }

  header[data-testid="stHeader"] {
    background: transparent;
    box-shadow: none;
    pointer-events: none;
  }

  header[data-testid="stHeader"] button,
  header[data-testid="stHeader"] [data-testid="stSidebarCollapseButton"],
  header[data-testid="stHeader"] [data-testid="stExpandSidebarButton"],
  [data-testid="collapsedControl"] {
    pointer-events: auto;
    background: var(--gg-surface);
    color: var(--gg-forest-900);
    border: 1px solid var(--gg-border);
    border-radius: var(--gg-radius-sm);
    box-shadow: var(--gg-shadow-xs);
    transition:
      background-color var(--gg-transition),
      border-color var(--gg-transition),
      color var(--gg-transition),
      box-shadow var(--gg-transition);
  }

  header[data-testid="stHeader"] button:hover,
  [data-testid="collapsedControl"]:hover {
    background: var(--gg-forest-50);
    border-color: var(--gg-gold-400);
    color: var(--gg-forest-900);
    box-shadow: var(--gg-shadow-sm);
  }

  header[data-testid="stHeader"] svg,
  [data-testid="collapsedControl"] svg {
    fill: currentColor;
    stroke: currentColor;
  }

  /* --- 4. Hero Banner (.gg-hero) --- */
  .gg-hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, var(--gg-forest-900) 0%, var(--gg-forest-700) 100%);
    border: 1px solid rgba(224, 168, 46, 0.45);
    border-left: 5px solid var(--gg-gold-400);
    border-radius: var(--gg-radius-lg);
    padding: 1.85rem 2.1rem;
    margin-bottom: 1.5rem;
    box-shadow: var(--gg-shadow-md);
    color: var(--gg-text-inv);
  }

  .gg-hero::after {
    content: "";
    position: absolute;
    top: -45%;
    right: -10%;
    width: 300px;
    height: 300px;
    background: radial-gradient(circle, rgba(224, 168, 46, 0.22) 0%, rgba(224, 168, 46, 0) 70%);
    pointer-events: none;
  }

  .gg-hero h1 {
    position: relative;
    z-index: 1;
    margin: 0 0 0.45rem 0;
    padding: 0;
    font-size: clamp(1.55rem, 2.6vw, 2.2rem);
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 1.18;
    color: #ffffff;
  }

  .gg-hero p {
    position: relative;
    z-index: 1;
    margin: 0;
    max-width: 68ch;
    font-size: clamp(0.94rem, 1.25vw, 1.04rem);
    line-height: 1.55;
    color: #e6efe8;
    font-weight: 400;
  }

  /* --- 5. Sidebar (Deep Forest Green Gradient) --- */
  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--gg-forest-950) 0%, var(--gg-forest-900) 48%, var(--gg-forest-800) 100%);
    border-right: 1px solid rgba(224, 168, 46, 0.22);
    box-shadow: 2px 0 18px rgba(12, 38, 25, 0.14);
  }

  section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
  }

  section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button,
  section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] {
    background: rgba(255, 255, 255, 0.08);
    color: var(--gg-text-inv);
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: var(--gg-radius-sm);
    transition: background-color var(--gg-transition), border-color var(--gg-transition);
  }

  section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:hover,
  section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"]:hover {
    background: rgba(224, 168, 46, 0.22);
    border-color: var(--gg-gold-400);
    color: #ffffff;
  }

  section[data-testid="stSidebar"] h1,
  section[data-testid="stSidebar"] h2,
  section[data-testid="stSidebar"] h3,
  section[data-testid="stSidebar"] h4 {
    color: #ffffff;
    font-weight: 700;
  }

  section[data-testid="stSidebar"] p,
  section[data-testid="stSidebar"] li,
  section[data-testid="stSidebar"] label,
  section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
  section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] span,
  section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: var(--gg-text-inv);
  }

  section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
  section[data-testid="stSidebar"] small {
    color: var(--gg-text-inv-dim);
  }

  section[data-testid="stSidebar"] hr {
    border: none;
    border-top: 1px solid rgba(224, 168, 46, 0.28);
    margin: 1.1rem 0;
  }

  section[data-testid="stSidebar"] a {
    color: var(--gg-gold-300);
  }

  section[data-testid="stSidebar"] a:hover {
    color: #ffffff;
  }

  section[data-testid="stSidebar"] svg {
    fill: currentColor;
  }

  /* --- 6. Sidebar Color Legend Pills (.gg-pill) --- */
  .gg-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    padding: 0.34rem 0.72rem;
    margin: 0.2rem 0.25rem 0.2rem 0;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    line-height: 1.25;
    color: #ffffff;
    background: rgba(255, 255, 255, 0.11);
    border: 1px solid rgba(255, 255, 255, 0.22);
    border-radius: var(--gg-radius-pill);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.12);
    transition:
      background-color var(--gg-transition),
      border-color var(--gg-transition),
      transform var(--gg-transition),
      box-shadow var(--gg-transition);
  }

  .gg-pill:hover {
    background: rgba(255, 255, 255, 0.18);
    border-color: rgba(224, 168, 46, 0.65);
    transform: translateY(-1px);
    box-shadow: 0 4px 10px rgba(0, 0, 0, 0.18);
  }

  [data-testid="stMain"] .gg-pill,
  .block-container .gg-pill {
    color: var(--gg-forest-900);
    background: var(--gg-forest-50);
    border-color: var(--gg-border-strong);
    box-shadow: var(--gg-shadow-xs);
  }

  [data-testid="stMain"] .gg-pill:hover,
  .block-container .gg-pill:hover {
    background: var(--gg-gold-100);
    border-color: var(--gg-gold-400);
  }

  /* --- 7. Metric Cards (stMetric) --- */
  div[data-testid="stMetric"] {
    position: relative;
    background: var(--gg-surface);
    border: 1px solid var(--gg-border);
    border-top: 3.5px solid var(--gg-gold-400);
    border-radius: var(--gg-radius-md);
    padding: 1.05rem 1.2rem 1rem 1.2rem;
    box-shadow: var(--gg-shadow-sm);
    transition:
      transform var(--gg-transition),
      box-shadow var(--gg-transition),
      border-color var(--gg-transition);
  }

  div[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: var(--gg-shadow-md);
    border-color: var(--gg-border-strong);
    border-top-color: var(--gg-gold-500);
  }

  div[data-testid="stMetricLabel"] {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--gg-text-muted);
    margin-bottom: 0.35rem;
  }

  div[data-testid="stMetricLabel"] p,
  div[data-testid="stMetricLabel"] div {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--gg-text-muted);
  }

  div[data-testid="stMetricValue"] {
    font-size: clamp(1.45rem, 2.2vw, 1.9rem);
    font-weight: 800;
    line-height: 1.15;
    letter-spacing: -0.02em;
    color: var(--gg-forest-900);
    font-variant-numeric: tabular-nums;
  }

  div[data-testid="stMetricDelta"] {
    margin-top: 0.35rem;
    font-size: 0.82rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }

  div[data-testid="stMetricDelta"] > div {
    gap: 0.2rem;
  }

  section[data-testid="stSidebar"] div[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.08);
    border-color: rgba(255, 255, 255, 0.16);
    border-top-color: var(--gg-gold-400);
  }

  section[data-testid="stSidebar"] div[data-testid="stMetricLabel"] p,
  section[data-testid="stSidebar"] div[data-testid="stMetricLabel"] {
    color: var(--gg-text-inv-dim);
  }

  section[data-testid="stSidebar"] div[data-testid="stMetricValue"] {
    color: #ffffff;
  }

  /* --- 8. Navigation Tabs (Segmented Pill Control) --- */
  .stTabs [data-baseweb="tab-list"] {
    display: flex;
    gap: 0.35rem;
    background: var(--gg-surface-muted);
    border: 1px solid var(--gg-border);
    border-radius: var(--gg-radius-md);
    padding: 0.35rem;
    margin-bottom: 1.25rem;
    box-shadow: inset 0 1px 2px rgba(18, 53, 36, 0.04);
    overflow-x: auto;
    overflow-y: hidden;
    scrollbar-width: none;
  }

  .stTabs [data-baseweb="tab-list"]::-webkit-scrollbar {
    display: none;
  }

  .stTabs [data-baseweb="tab-border"],
  .stTabs [data-baseweb="tab-highlight"] {
    display: none;
  }

  .stTabs [data-baseweb="tab"] {
    flex: 1 0 auto;
    height: auto;
    min-height: 40px;
    padding: 0.55rem 1.05rem;
    border: 1px solid transparent;
    border-radius: var(--gg-radius-sm);
    background: transparent;
    color: var(--gg-text-muted);
    font-size: 0.9rem;
    font-weight: 600;
    white-space: nowrap;
    cursor: pointer;
    transition:
      background-color var(--gg-transition),
      color var(--gg-transition),
      border-color var(--gg-transition),
      box-shadow var(--gg-transition);
  }

  .stTabs [data-baseweb="tab"] p {
    margin: 0;
    font-weight: inherit;
    color: inherit;
  }

  .stTabs [data-baseweb="tab"]:hover {
    background: rgba(255, 255, 255, 0.72);
    color: var(--gg-forest-900);
  }

  .stTabs [data-baseweb="tab"][aria-selected="true"],
  .stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, var(--gg-forest-900) 0%, var(--gg-forest-700) 100%);
    color: #ffffff;
    border-color: var(--gg-forest-900);
    box-shadow: 0 2px 8px rgba(18, 53, 36, 0.22), inset 0 -2px 0 var(--gg-gold-400);
  }

  .stTabs [aria-selected="true"] p {
    color: #ffffff;
    font-weight: 700;
  }

  /* --- 9. Primary & Download Buttons --- */
  div.stButton > button,
  div.stDownloadButton > button {
    width: 100%;
    min-height: 44px;
    padding: 0.62rem 1.25rem;
    background: linear-gradient(135deg, var(--gg-forest-900) 0%, var(--gg-forest-700) 100%);
    color: #ffffff;
    border: 1px solid var(--gg-forest-800);
    border-radius: var(--gg-radius-sm);
    font-family: var(--gg-font-sans);
    font-size: 0.92rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    box-shadow: var(--gg-shadow-sm);
    cursor: pointer;
    transition:
      background var(--gg-transition),
      border-color var(--gg-transition),
      color var(--gg-transition),
      transform var(--gg-transition),
      box-shadow var(--gg-transition);
  }

  div.stButton > button p,
  div.stDownloadButton > button p {
    color: inherit;
    font-weight: 600;
    margin: 0;
  }

  div.stButton > button:hover,
  div.stDownloadButton > button:hover {
    background: linear-gradient(135deg, var(--gg-gold-500) 0%, var(--gg-gold-400) 100%);
    color: var(--gg-forest-950);
    border-color: var(--gg-gold-600);
    box-shadow: 0 6px 16px rgba(196, 140, 23, 0.28);
    transform: translateY(-1px);
  }

  div.stButton > button:active,
  div.stDownloadButton > button:active {
    transform: translateY(1px);
    box-shadow: var(--gg-shadow-xs);
  }

  div.stButton > button:disabled,
  div.stDownloadButton > button:disabled {
    background: #d8e1da;
    color: #5c6e63;
    border-color: #c6d3c7;
    box-shadow: none;
    transform: none;
    cursor: not-allowed;
  }

  section[data-testid="stSidebar"] div.stButton > button,
  section[data-testid="stSidebar"] div.stDownloadButton > button {
    background: linear-gradient(135deg, var(--gg-gold-500) 0%, var(--gg-gold-400) 100%);
    color: var(--gg-forest-950);
    border-color: var(--gg-gold-300);
  }

  section[data-testid="stSidebar"] div.stButton > button:hover,
  section[data-testid="stSidebar"] div.stDownloadButton > button:hover {
    background: linear-gradient(135deg, var(--gg-gold-400) 0%, var(--gg-gold-300) 100%);
    color: var(--gg-forest-950);
    border-color: #ffffff;
  }

  /* --- 10. File Uploader Dropzone --- */
  div[data-testid="stFileUploader"] {
    background: var(--gg-surface);
    border-radius: var(--gg-radius-md);
  }

  div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
    background: linear-gradient(180deg, var(--gg-forest-50) 0%, var(--gg-surface) 100%);
    border: 2px dashed var(--gg-forest-600);
    border-radius: var(--gg-radius-md);
    padding: 1.5rem 1.25rem;
    color: var(--gg-text);
    transition:
      background-color var(--gg-transition),
      border-color var(--gg-transition),
      box-shadow var(--gg-transition);
  }

  div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"]:hover {
    background: var(--gg-gold-100);
    border-color: var(--gg-gold-500);
    box-shadow: var(--gg-shadow-sm);
  }

  div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"],
  div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] span,
  div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] small {
    color: var(--gg-text-muted);
  }

  div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] button {
    background: var(--gg-forest-900);
    color: #ffffff;
    border: 1px solid var(--gg-forest-900);
    border-radius: var(--gg-radius-sm);
    font-weight: 600;
    padding: 0.45rem 1rem;
    transition: background-color var(--gg-transition), color var(--gg-transition), border-color var(--gg-transition);
  }

  div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] button:hover {
    background: var(--gg-gold-400);
    color: var(--gg-forest-950);
    border-color: var(--gg-gold-500);
  }

  div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {
    background: var(--gg-surface-muted);
    border: 1px solid var(--gg-border);
    border-radius: var(--gg-radius-sm);
    padding: 0.45rem 0.7rem;
    margin-top: 0.5rem;
    color: var(--gg-text);
  }

  /* --- 11. Camera Input Viewport --- */
  div[data-testid="stCameraInput"] {
    background: var(--gg-surface);
    border: 2px solid var(--gg-forest-800);
    border-radius: var(--gg-radius-md);
    padding: 0.6rem;
    box-shadow: var(--gg-shadow-sm);
    overflow: hidden;
  }

  div[data-testid="stCameraInput"] video,
  div[data-testid="stCameraInput"] img {
    border-radius: var(--gg-radius-sm);
    border: 1px solid var(--gg-border);
  }

  div[data-testid="stCameraInput"] button {
    margin-top: 0.55rem;
    min-height: 44px;
    background: linear-gradient(135deg, var(--gg-forest-900) 0%, var(--gg-forest-700) 100%);
    color: #ffffff;
    border: 1px solid var(--gg-forest-900);
    border-radius: var(--gg-radius-sm);
    font-weight: 600;
    transition: background var(--gg-transition), color var(--gg-transition), border-color var(--gg-transition);
  }

  div[data-testid="stCameraInput"] button:hover {
    background: linear-gradient(135deg, var(--gg-gold-500) 0%, var(--gg-gold-400) 100%);
    color: var(--gg-forest-950);
    border-color: var(--gg-gold-600);
  }

  /* --- 12. Inputs, Number Inputs & Selectboxes (Main Canvas) --- */
  div[data-testid="stWidgetLabel"] label,
  div[data-testid="stWidgetLabel"] p {
    font-size: 0.87rem;
    font-weight: 600;
    color: var(--gg-forest-900);
  }

  div[data-testid="stTextInput"] input,
  div[data-testid="stNumberInput"] input {
    background-color: var(--gg-surface);
    color: var(--gg-text);
    font-size: 0.94rem;
    font-variant-numeric: tabular-nums;
    border-radius: var(--gg-radius-sm);
  }

  div[data-testid="stTextInput"] input::placeholder,
  div[data-testid="stNumberInput"] input::placeholder {
    color: var(--gg-text-subtle);
    opacity: 1;
  }

  div[data-testid="stTextInput"] [data-baseweb="input"],
  div[data-testid="stNumberInput"] [data-baseweb="input"],
  div[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background-color: var(--gg-surface);
    color: var(--gg-text);
    border: 1px solid var(--gg-border-strong);
    border-radius: var(--gg-radius-sm);
    min-height: 42px;
    box-shadow: var(--gg-shadow-xs);
    transition: border-color var(--gg-transition), box-shadow var(--gg-transition);
  }

  div[data-testid="stTextInput"] [data-baseweb="input"]:focus-within,
  div[data-testid="stNumberInput"] [data-baseweb="input"]:focus-within,
  div[data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within,
  div[data-testid="stSelectbox"] [data-baseweb="select"] > div:hover {
    border-color: var(--gg-forest-700);
    box-shadow: 0 0 0 3px rgba(27, 94, 58, 0.14);
  }

  div[data-testid="stNumberInput"] button {
    background: var(--gg-surface-muted);
    color: var(--gg-forest-900);
    border-color: var(--gg-border);
    transition: background-color var(--gg-transition), color var(--gg-transition);
  }

  div[data-testid="stNumberInput"] button:hover {
    background: var(--gg-forest-100);
    color: var(--gg-forest-900);
  }

  div[data-testid="stSelectbox"] [data-baseweb="select"] span,
  div[data-testid="stSelectbox"] [data-baseweb="select"] input {
    color: var(--gg-text);
  }

  div[data-testid="stSelectbox"] [data-baseweb="select"] svg {
    fill: var(--gg-forest-800);
  }

  div[data-baseweb="popover"] {
    border-radius: var(--gg-radius-sm);
    box-shadow: var(--gg-shadow-lg);
    border: 1px solid var(--gg-border);
    overflow: hidden;
  }

  div[data-baseweb="popover"] ul[role="listbox"],
  div[data-baseweb="popover"] [data-baseweb="menu"] {
    background-color: var(--gg-surface);
    color: var(--gg-text);
    padding: 0.3rem;
  }

  div[data-baseweb="popover"] li[role="option"],
  div[data-baseweb="popover"] [data-baseweb="menu"] li {
    color: var(--gg-text);
    background-color: transparent;
    border-radius: 6px;
    font-size: 0.9rem;
    transition: background-color var(--gg-transition), color var(--gg-transition);
  }

  div[data-baseweb="popover"] li[role="option"]:hover,
  div[data-baseweb="popover"] li[role="option"][aria-selected="true"],
  div[data-baseweb="popover"] [data-baseweb="menu"] li:hover {
    background-color: var(--gg-forest-100);
    color: var(--gg-forest-900);
    font-weight: 600;
  }

  /* --- 13. Dark Sidebar Input, Selectbox, Radio & Checkbox Overrides --- */
  section[data-testid="stSidebar"] div[data-testid="stTextInput"] [data-baseweb="input"],
  section[data-testid="stSidebar"] div[data-testid="stNumberInput"] [data-baseweb="input"],
  section[data-testid="stSidebar"] div[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background-color: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.28);
    color: #ffffff;
    box-shadow: none;
  }

  section[data-testid="stSidebar"] div[data-testid="stTextInput"] [data-baseweb="input"]:focus-within,
  section[data-testid="stSidebar"] div[data-testid="stNumberInput"] [data-baseweb="input"]:focus-within,
  section[data-testid="stSidebar"] div[data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within {
    background-color: rgba(255, 255, 255, 0.17);
    border-color: var(--gg-gold-400);
    box-shadow: 0 0 0 3px rgba(224, 168, 46, 0.25);
  }

  section[data-testid="stSidebar"] div[data-testid="stTextInput"] input,
  section[data-testid="stSidebar"] div[data-testid="stNumberInput"] input,
  section[data-testid="stSidebar"] div[data-testid="stSelectbox"] [data-baseweb="select"] span,
  section[data-testid="stSidebar"] div[data-testid="stSelectbox"] [data-baseweb="select"] input,
  section[data-testid="stSidebar"] div[data-testid="stSelectbox"] [data-baseweb="select"] div {
    color: #ffffff;
    background-color: transparent;
  }

  section[data-testid="stSidebar"] div[data-testid="stTextInput"] input::placeholder,
  section[data-testid="stSidebar"] div[data-testid="stNumberInput"] input::placeholder {
    color: rgba(235, 244, 238, 0.68);
    opacity: 1;
  }

  section[data-testid="stSidebar"] div[data-testid="stSelectbox"] [data-baseweb="select"] svg {
    fill: var(--gg-gold-300);
  }

  section[data-testid="stSidebar"] div[data-testid="stNumberInput"] button {
    background: rgba(255, 255, 255, 0.12);
    color: #ffffff;
    border-color: rgba(255, 255, 255, 0.2);
  }

  section[data-testid="stSidebar"] div[data-testid="stNumberInput"] button:hover {
    background: rgba(224, 168, 46, 0.28);
    color: #ffffff;
  }

  div[data-testid="stRadio"] label p,
  div[data-testid="stCheckbox"] label p {
    color: var(--gg-text);
    font-weight: 500;
  }

  section[data-testid="stSidebar"] div[data-testid="stRadio"] label p,
  section[data-testid="stSidebar"] div[data-testid="stRadio"] label span,
  section[data-testid="stSidebar"] div[data-testid="stCheckbox"] label p,
  section[data-testid="stSidebar"] div[data-testid="stCheckbox"] label span {
    color: var(--gg-text-inv);
  }

  section[data-testid="stSidebar"] div[data-testid="stRadio"] [data-baseweb="radio"] > div:first-child {
    border-color: rgba(255, 255, 255, 0.65);
    background-color: transparent;
  }

  /* --- 14. Sliders (stSlider) --- */
  div[data-testid="stSlider"] {
    padding-top: 0.25rem;
    padding-bottom: 0.35rem;
  }

  div[data-testid="stSlider"] [data-baseweb="slider"] > div > div {
    background-color: var(--gg-border-strong);
    height: 5px;
    border-radius: var(--gg-radius-pill);
  }

  div[data-testid="stSlider"] [data-baseweb="slider"] > div > div > div {
    background: linear-gradient(90deg, var(--gg-forest-800), var(--gg-gold-400));
    border-radius: var(--gg-radius-pill);
  }

  div[data-testid="stSlider"] [role="slider"] {
    width: 18px;
    height: 18px;
    background-color: var(--gg-gold-400);
    border: 2.5px solid var(--gg-forest-900);
    box-shadow: 0 2px 6px rgba(18, 53, 36, 0.26);
    transition: transform var(--gg-transition), box-shadow var(--gg-transition);
  }

  div[data-testid="stSlider"] [role="slider"]:hover {
    transform: scale(1.12);
    box-shadow: 0 0 0 4px rgba(224, 168, 46, 0.25);
  }

  div[data-testid="stSlider"] [data-testid="stThumbValue"],
  div[data-testid="stSlider"] [data-testid="stTickBarMin"],
  div[data-testid="stSlider"] [data-testid="stTickBarMax"] {
    color: var(--gg-forest-900);
    font-size: 0.78rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }

  section[data-testid="stSidebar"] div[data-testid="stSlider"] [data-baseweb="slider"] > div > div {
    background-color: rgba(255, 255, 255, 0.24);
  }

  section[data-testid="stSidebar"] div[data-testid="stSlider"] [data-baseweb="slider"] > div > div > div {
    background: linear-gradient(90deg, var(--gg-gold-500), var(--gg-gold-300));
  }

  section[data-testid="stSidebar"] div[data-testid="stSlider"] [role="slider"] {
    background-color: var(--gg-gold-400);
    border-color: #ffffff;
  }

  section[data-testid="stSidebar"] div[data-testid="stSlider"] [data-testid="stThumbValue"],
  section[data-testid="stSidebar"] div[data-testid="stSlider"] [data-testid="stTickBarMin"],
  section[data-testid="stSidebar"] div[data-testid="stSlider"] [data-testid="stTickBarMax"] {
    color: #ffffff;
  }

  /* --- 15. Expanders (Reference Guide & Manual) --- */
  div[data-testid="stExpander"] {
    background: var(--gg-surface);
    border: 1px solid var(--gg-border);
    border-radius: var(--gg-radius-md);
    box-shadow: var(--gg-shadow-xs);
    overflow: hidden;
    margin-bottom: 0.85rem;
    transition: border-color var(--gg-transition), box-shadow var(--gg-transition);
  }

  div[data-testid="stExpander"]:hover {
    border-color: var(--gg-border-strong);
    box-shadow: var(--gg-shadow-sm);
  }

  div[data-testid="stExpander"] details {
    border: none;
  }

  div[data-testid="stExpander"] summary {
    padding: 0.85rem 1.15rem;
    background: var(--gg-surface);
    color: var(--gg-forest-900);
    font-weight: 600;
    font-size: 0.94rem;
    transition: background-color var(--gg-transition), color var(--gg-transition);
  }

  div[data-testid="stExpander"] summary:hover {
    background: var(--gg-forest-50);
    color: var(--gg-forest-900);
  }

  div[data-testid="stExpander"] details[open] > summary {
    background: var(--gg-forest-50);
    border-bottom: 1px solid var(--gg-border);
  }

  div[data-testid="stExpander"] summary p {
    font-weight: 600;
    color: var(--gg-forest-900);
    margin: 0;
  }

  div[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
    padding: 1rem 1.15rem;
    color: var(--gg-text);
  }

  section[data-testid="stSidebar"] div[data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.08);
    border-color: rgba(255, 255, 255, 0.2);
  }

  section[data-testid="stSidebar"] div[data-testid="stExpander"] summary,
  section[data-testid="stSidebar"] div[data-testid="stExpander"] details[open] > summary {
    background: rgba(255, 255, 255, 0.06);
    color: #ffffff;
    border-bottom-color: rgba(255, 255, 255, 0.14);
  }

  section[data-testid="stSidebar"] div[data-testid="stExpander"] summary p,
  section[data-testid="stSidebar"] div[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
    color: var(--gg-text-inv);
  }

  /* --- 16. Images & Captions --- */
  div[data-testid="stImage"] img {
    border-radius: var(--gg-radius-md);
    border: 1px solid var(--gg-border);
    box-shadow: var(--gg-shadow-sm);
    background: var(--gg-surface);
    padding: 0.2rem;
    transition: box-shadow var(--gg-transition), border-color var(--gg-transition);
  }

  div[data-testid="stImage"] img:hover {
    border-color: var(--gg-border-strong);
    box-shadow: var(--gg-shadow-md);
  }

  div[data-testid="stImageCaption"] {
    margin-top: 0.45rem;
    font-size: 0.82rem;
    color: var(--gg-text-muted);
    text-align: center;
  }

  /* --- 17. DataFrames & History Tables --- */
  div[data-testid="stDataFrame"] {
    background: var(--gg-surface);
    border: 1px solid var(--gg-border);
    border-radius: var(--gg-radius-md);
    box-shadow: var(--gg-shadow-sm);
    padding: 0.25rem;
    overflow: hidden;
    max-width: 100%;
    font-variant-numeric: tabular-nums;
  }

  div[data-testid="stDataFrame"] > div {
    border-radius: calc(var(--gg-radius-md) - 2px);
    overflow-x: auto;
  }

  /* --- 18. Alert Boxes (Status & Verdict Callouts) --- */
  div[data-testid="stAlert"] {
    border-radius: var(--gg-radius-md);
    border: 1px solid var(--gg-border);
    border-left: 4px solid var(--gg-forest-700);
    box-shadow: var(--gg-shadow-xs);
    padding: 0.85rem 1.05rem;
  }

  div[data-testid="stAlert"] [data-baseweb="notification"] {
    background: transparent;
    border: none;
    padding: 0;
  }

  div[data-testid="stAlert"] p {
    color: var(--gg-text);
    font-size: 0.92rem;
    line-height: 1.5;
    margin-bottom: 0;
  }

  div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {
    background-color: var(--gg-whole-bg);
    border-color: #bbf7d0;
    border-left-color: var(--gg-whole);
  }

  div[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {
    background-color: var(--gg-chalky-bg);
    border-color: #fde68a;
    border-left-color: var(--gg-chalky);
  }

  div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
    background-color: var(--gg-discolored-bg);
    border-color: #fecaca;
    border-left-color: var(--gg-discolored);
  }

  div[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {
    background-color: var(--gg-forest-50);
    border-color: var(--gg-border-strong);
    border-left-color: var(--gg-forest-700);
  }

  /* --- 19. Custom Scrollbar --- */
  ::-webkit-scrollbar {
    width: 8px;
    height: 8px;
  }

  ::-webkit-scrollbar-track {
    background: var(--gg-bg);
  }

  ::-webkit-scrollbar-thumb {
    background: var(--gg-border-strong);
    border-radius: var(--gg-radius-pill);
  }

  ::-webkit-scrollbar-thumb:hover {
    background: var(--gg-forest-700);
  }

  /* --- 20. Mobile Responsiveness (<= 768px) --- */
  @media (max-width: 768px) {
    .block-container,
    [data-testid="stMainBlockContainer"] {
      padding-top: 1.25rem;
      padding-bottom: 2rem;
      padding-left: 0.9rem;
      padding-right: 0.9rem;
    }

    .gg-hero {
      padding: 1.2rem 1.25rem;
      border-radius: var(--gg-radius-md);
      margin-bottom: 1rem;
    }

    .gg-hero h1 {
      font-size: 1.4rem;
    }

    .gg-hero p {
      font-size: 0.88rem;
    }

    div[data-testid="stMetric"] {
      padding: 0.85rem 0.95rem;
    }

    div[data-testid="stMetricValue"] {
      font-size: 1.35rem;
    }

    .stTabs [data-baseweb="tab"] {
      padding: 0.5rem 0.78rem;
      font-size: 0.82rem;
      min-height: 42px;
    }

    div.stButton > button,
    div.stDownloadButton > button {
      min-height: 46px;
      font-size: 0.9rem;
    }

    div[data-testid="stDataFrame"] {
      font-size: 0.82rem;
    }
  }
</style>""", unsafe_allow_html=True)
# ---------- Constants & Helpers ----------
CATEGORY_COLORS_BGR = {
    "whole": (74, 163, 22),       # #16a34a
    "chalky": (4, 138, 202),      # #ca8a04
    "broken": (12, 88, 234),      # #ea580c
    "discolored": (38, 38, 220),  # #dc2626
    "foreign": (237, 58, 124),    # #7c3aed
}

COIN_PRESETS = {
    "₹10 Coin (27.0 mm)": 27.0,
    "₹2 Coin (25.0 mm)": 25.0,
    "₹5 Coin (23.0 mm)": 23.0,
    "₹1 Coin (21.93 mm)": 21.93,
    "Custom diameter": None,
}


def load_json_profiles():
    """Loads optional JSON variety profiles from profiles.json."""
    for candidate in (Path("profiles.json"), Path("core/profiles.json")):
        if candidate.exists():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
    return {}


def annotate_image(image_bgr, coin_info, grains):
    """Draws the detected coin ring and color-coded bounding boxes per grain."""
    vis = image_bgr.copy()

    if coin_info:
        cx, cy = coin_info["center"]
        r = coin_info["radius"]
        cv2.circle(vis, (cx, cy), r, (46, 168, 224), 3)
        cv2.putText(
            vis,
            f"REF {coin_info['diameter_mm']:.1f}mm",
            (max(8, cx - r), max(24, cy - r - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (46, 168, 224),
            2,
            cv2.LINE_AA,
        )

    for g in grains:
        y1, x1, y2, x2 = g["bbox"]
        color = CATEGORY_COLORS_BGR.get(g["category"], (200, 200, 200))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def load_batch_history():
    """Fetches recent inspection logs from SQLite."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        SELECT id, created_at, grain_name, mode, total_grains,
               whole_pct, broken_pct, chalky_pct, discolored_pct,
               foreign_pct, adulterated, photo_hash
        FROM batch_logs
        ORDER BY id DESC
        LIMIT 200
    """)
    rows = c.fetchall()
    conn.close()
    return rows


def rows_to_csv_bytes(rows, headers):
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def run_pipeline(raw_bytes, coin_diameter_mm, watershed_thresh, min_area_mm2, profile=None):
    """Runs coin calibration -> watershed segmentation -> feature extraction -> classification."""
    pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    img_bgr = resize_for_cpu(img_bgr, max_side=1600)

    px_per_mm, coin_info, mask_no_coin = detect_coin_scale(
        img_bgr, coin_diameter_mm=coin_diameter_mm
    )
    labels = segment_grains(
        img_bgr,
        mask_no_coin,
        px_per_mm,
        watershed_thresh=watershed_thresh,
    )
    grains = extract_grain_features(
        img_bgr,
        labels,
        px_per_mm,
        min_area_mm2=min_area_mm2,
    )
    classified, stats = classify_grains(grains, profile=profile)
    mixing = detect_variety_mixing(classified)
    stats["adulterated"] = bool(mixing.get("adulterated", False))

    annotated_rgb = annotate_image(img_bgr, coin_info, classified)
    photo_hash = hashlib.sha256(raw_bytes).hexdigest()[:12]

    return {
        "annotated_rgb": annotated_rgb,
        "px_per_mm": px_per_mm,
        "coin_info": coin_info,
        "grains": classified,
        "stats": stats,
        "mixing": mixing,
        "photo_hash": photo_hash,
    }


def plot_size_scatter(mixing):
    """Plots 2D (Width vs Length) distribution colored by GMM cluster."""
    pts = mixing.get("points", [])
    cids = mixing.get("cluster_ids", [])
    if not pts:
        return None

    arr = np.array(pts)
    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=120)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f6f8f5")

    palette = ["#1b5e3a", "#c48c17"]
    unique_c = sorted(set(cids))
    for cid in unique_c:
        mask = np.array(cids) == cid
        label = f"Cluster {cid + 1}" if len(unique_c) > 1 else "Whole Grains"
        ax.scatter(
            arr[mask, 0],
            arr[mask, 1],
            s=36,
            alpha=0.82,
            color=palette[cid % len(palette)],
            edgecolors="#ffffff",
            linewidths=0.6,
            label=label,
        )

    means = mixing.get("cluster_means") or []
    for idx, m in enumerate(means):
        ax.scatter(
            m[0],
            m[1],
            s=130,
            marker="X",
            color="#dc2626" if idx == 1 else "#0c2619",
            edgecolors="#ffffff",
            linewidths=1.0,
            zorder=5,
        )

    ax.set_xlabel("Width (mm)", fontsize=9, fontweight="bold", color="#123524")
    ax.set_ylabel("Length (mm)", fontsize=9, fontweight="bold", color="#123524")
    ax.set_title("Whole Grain Morphology Cluster", fontsize=10.5, fontweight="bold", color="#123524")
    ax.grid(True, linestyle="--", alpha=0.35, color="#9ab0a0")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8e2", fontsize=8)
    fig.tight_layout()
    return fig


# ---------- Sidebar Controls ----------
json_profiles = load_json_profiles()
db_profiles = get_all_profiles()

with st.sidebar:
    st.markdown("## 🌾 GrainGrade")
    st.caption("Pocket-Sieve • Field-Ready Optical QC")
    st.markdown("---")

    coin_choice = st.selectbox(
        "Reference Coin",
        list(COIN_PRESETS.keys()),
        index=0,
    )
    if COIN_PRESETS[coin_choice] is None:
        coin_diameter_mm = st.number_input(
            "Custom Coin Diameter (mm)",
            min_value=10.0,
            max_value=50.0,
            value=27.0,
            step=0.1,
        )
    else:
        coin_diameter_mm = COIN_PRESETS[coin_choice]

    watershed_thresh = st.slider(
        "Watershed Split Sensitivity",
        min_value=0.25,
        max_value=0.75,
        value=0.50,
        step=0.05,
        help="Lower splits touching grains more aggressively; higher merges close centers.",
    )

    min_area_mm2 = st.slider(
        "Min Grain Area (mm²)",
        min_value=0.5,
        max_value=10.0,
        value=1.5,
        step=0.5,
    )

    st.markdown("---")
    st.markdown("**Legend**")
    st.markdown(
        """
        <span class="gg-pill">🟢 Whole</span>
        <span class="gg-pill">🟡 Chalky</span>
        <span class="gg-pill">🟠 Broken</span>
        <span class="gg-pill">🔴 Discolored</span>
        <span class="gg-pill">🟣 Foreign</span>
        """,
        unsafe_allow_html=True,
    )


# ---------- Hero Banner ----------
st.markdown(
    """
    <div class="gg-hero">
      <h1>GrainGrade Pocket-Sieve</h1>
      <p>
        Coin-calibrated optical grading, defect classification, and variety-mixing detection
        for rice, pulses, and field grains—designed for fast offline CPU inspection.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------- Main Navigation Tabs ----------
tab_inspect, tab_register, tab_history, tab_guide = st.tabs([
    "🔬 Inspect Batch",
    "🧪 Register Profile",
    "📋 Inspection History",
    "📘 Field Guide",
])


# --- Tab 1: Inspect Batch ---
with tab_inspect:
    col_cfg1, col_cfg2 = st.columns([1.2, 1])

    with col_cfg1:
        profile_options = ["Auto (Batch Baseline)"] + list(json_profiles.keys()) + [
            r[0] for r in db_profiles if r[0] not in json_profiles
        ]
        selected_profile_name = st.selectbox("Grain Profile", profile_options, index=0)

        active_profile = None
        if selected_profile_name in json_profiles:
            active_profile = json_profiles[selected_profile_name]

    with col_cfg2:
        input_mode = st.radio(
            "Image Source",
            ["Upload Photo", "Camera Capture"],
            horizontal=True,
        )

    if input_mode == "Upload Photo":
        uploaded = st.file_uploader(
            "Drop a flat-lay photo with a reference coin (₹2 / ₹10) placed next to the grains",
            type=["jpg", "jpeg", "png", "webp"],
        )
        img_file = uploaded
    else:
        img_file = st.camera_input("Capture grain sample with reference coin")

    if img_file is not None:
        raw_bytes = img_file.getvalue()
        if st.button("Run Grain Analysis", type="primary"):
            with st.spinner("Calibrating coin scale, segmenting grains, and checking variety purity..."):
                try:
                    result = run_pipeline(
                        raw_bytes=raw_bytes,
                        coin_diameter_mm=coin_diameter_mm,
                        watershed_thresh=watershed_thresh,
                        min_area_mm2=min_area_mm2,
                        profile=active_profile,
                    )
                    log_batch(
                        grain_name=selected_profile_name,
                        mode="profile" if active_profile else "auto",
                        stats=result["stats"],
                        photo_hash=result["photo_hash"],
                    )
                    st.session_state["last_result"] = result
                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")

    if "last_result" in st.session_state:
        res = st.session_state["last_result"]
        stats = res["stats"]
        mixing = res["mixing"]

        st.markdown("---")
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Total Grains", f"{stats['total']}")
        m2.metric("Whole", f"{stats['whole_pct']:.1f}%")
        m3.metric("Broken", f"{stats['broken_pct']:.1f}%")
        m4.metric("Chalky", f"{stats['chalky_pct']:.1f}%")
        m5.metric("Discolored", f"{stats['discolored_pct']:.1f}%")
        m6.metric("Foreign", f"{stats['foreign_pct']:.1f}%")

        if mixing.get("adulterated"):
            st.warning(f"⚠️ **Mixing Alert ({mixing['confidence']} confidence):** {mixing['message']}")
        else:
            st.success(f"✅ **Purity Check:** {mixing['message']}")

        c_img, c_plot = st.columns([1.35, 1])
        with c_img:
            st.image(
                res["annotated_rgb"],
                caption=f"Scale: {res['px_per_mm']:.2f} px/mm • Batch ID: {res['photo_hash']}",
                width="stretch",
            )
        with c_plot:
            fig = plot_size_scatter(mixing)
            if fig is not None:
                st.pyplot(fig, width="stretch")
                plt.close(fig)
            st.caption(
                f"Avg L: {stats['avg_length_mm']:.2f} mm • "
                f"Avg W: {stats['avg_width_mm']:.2f} mm • "
                f"Avg L/W: {stats['avg_lw_ratio']:.2f} • "
                f"Avg Area: {stats['avg_area_mm2']:.2f} mm²"
            )


# --- Tab 2: Register Profile ---
with tab_register:
    st.markdown("Register or incrementally update a pure grain variety profile using Welford's online stats.")
    prof_name = st.text_input("Variety Name (e.g., Basmati_1121, Sona_Masoori)")
    prof_file = st.file_uploader(
        "Upload pure sample photo (with reference coin)",
        type=["jpg", "jpeg", "png", "webp"],
        key="reg_uploader",
    )

    if prof_file is not None and prof_name.strip():
        if st.button("Extract & Save Profile"):
            with st.spinner("Extracting morphology & color baseline..."):
                try:
                    raw_bytes = prof_file.getvalue()
                    res = run_pipeline(
                        raw_bytes=raw_bytes,
                        coin_diameter_mm=coin_diameter_mm,
                        watershed_thresh=watershed_thresh,
                        min_area_mm2=min_area_mm2,
                        profile=None,
                    )
                    grains = res["grains"]
                    if not grains:
                        st.warning("No valid grains detected. Try adjusting Min Grain Area or lighting.")
                    else:
                        register_or_update_profile(
                            name=prof_name.strip(),
                            lengths=[g["length_mm"] for g in grains],
                            widths=[g["width_mm"] for g in grains],
                            areas=[g["area_mm2"] for g in grains],
                            lw_ratios=[g["lw_ratio"] for g in grains],
                            ls=[g["L"] for g in grains],
                            as_=[g["a"] for g in grains],
                            bs=[g["b"] for g in grains],
                        )
                        st.success(f"Saved **{len(grains)}** grains into profile **{prof_name.strip()}**.")
                        st.image(res["annotated_rgb"], width="stretch")
                except Exception as exc:
                    st.error(f"Could not register profile: {exc}")

    existing = get_all_profiles()
    if existing:
        st.markdown("### Saved SQLite Profiles")
        st.dataframe(
            [
                {
                    "Name": r[0],
                    "Samples": r[1],
                    "Avg Length (mm)": r[2],
                    "Avg Width (mm)": r[3],
                    "Avg Area (mm²)": r[4],
                    "Avg L/W": r[5],
                }
                for r in existing
            ],
            width="stretch",
            hide_index=True,
        )


# --- Tab 3: Inspection History ---
with tab_history:
    rows = load_batch_history()
    if not rows:
        st.info("No inspection batches logged yet. Run an analysis in the **Inspect Batch** tab.")
    else:
        headers = [
            "ID", "Timestamp", "Grain", "Mode", "Total",
            "Whole %", "Broken %", "Chalky %", "Discolored %",
            "Foreign %", "Adulterated", "Photo Hash",
        ]
        st.dataframe(
            [dict(zip(headers, r)) for r in rows],
            width="stretch",
            hide_index=True,
        )
        csv_bytes = rows_to_csv_bytes(rows, headers)
        st.download_button(
            "Download History CSV",
            data=csv_bytes,
            file_name=f"graingrade_history_{datetime.now(timezone.utc).strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )


# --- Tab 4: Field Guide ---
with tab_guide:
    with st.expander("1. Photo Setup & Coin Calibration", expanded=True):
        st.markdown(
            "- Place a **₹10 (27.0 mm)** or **₹2 (25.0 mm)** coin flat next to the grains.\n"
            "- Shoot **directly top-down** under even, shadow-free lighting.\n"
            "- Use a **plain matte dark mat** (for white rice) or **white paper** (for dark pulses/seeds)."
        )
    with st.expander("2. Tuning Watershed Split Sensitivity"):
        st.markdown(
            "- If touching grains are merged into one box, **lower** the slider toward `0.35`.\n"
            "- If single long grains are getting split in half, **raise** the slider toward `0.60`."
        )