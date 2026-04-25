"""
dicom_viewer.py - Tao HTML viewer tuong tac cho DICOM CT series
Chay: python dicom_viewer.py --dicom_dir /path/to/dicom [--report results/reports/0004.json]

Output: results/viewer_<patient_id>.html
  - Xem axial slices voi slider
  - Overlay nodule bounding boxes tu report JSON
  - Dieu chinh Window/Level (lung, soft tissue, bone presets)
  - Crosshair + toa do
"""

import os, sys, json, argparse, base64, io
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import pydicom
from PIL import Image

def load_dicom_volume(dicom_dir: Path):
    dicom_dir = Path(dicom_dir)
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(str(dicom_dir))
    if not series_ids:
        raise ValueError("Khong phat hien DICOM series")
    dicom_names = reader.GetGDCMSeriesFileNames(str(dicom_dir), series_ids[0])
    reader.SetFileNames(dicom_names)
    image = reader.Execute()
    volume = sitk.GetArrayFromImage(image).astype(np.float32)  # (Z, Y, X) HU
    spacing = image.GetSpacing()  # (X, Y, Z) mm

    ds = pydicom.dcmread(dicom_names[0])
    meta = {
        "PatientID" : getattr(ds, "PatientID", "Unknown"),
        "StudyDate" : getattr(ds, "StudyDate", "Unknown"),
        "Modality"  : getattr(ds, "Modality", "CT"),
        "slices"    : len(dicom_names),
        "spacing"   : list(spacing),
        "shape"     : list(volume.shape),
    }
    print(f"Loaded: {volume.shape}  spacing={[f'{s:.2f}' for s in spacing]} mm")
    return volume, spacing, meta

def apply_window(slice_hu, wc, ww):
    lo, hi = wc - ww/2, wc + ww/2
    arr = np.clip(slice_hu, lo, hi)
    arr = ((arr - lo) / (hi - lo) * 255).astype(np.uint8)
    return arr

def slice_to_b64(arr_2d: np.ndarray) -> str:
    img = Image.fromarray(arr_2d, mode='L')
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=80)
    return base64.b64encode(buf.getvalue()).decode()

def build_viewer(dicom_dir: str, report_path: str = None,
                 output_path: str = None, window_preset: str = "lung",
                 max_slices: int = 500):

    dicom_dir = Path(dicom_dir)
    volume, spacing, meta = load_dicom_volume(dicom_dir)
    Z, Y, X = volume.shape
    patient_id = meta["PatientID"]

    # Downsample neu qua nhieu slice
    step = max(1, Z // max_slices)
    indices = list(range(0, Z, step))
    print(f"Encoding {len(indices)} slices (step={step})...")

    # Window presets
    presets = {
        "lung"   : (-600, 1500),
        "soft"   : (40,   400),
        "bone"   : (400,  1800),
        "mediastinum": (50, 350),
    }
    wc, ww = presets.get(window_preset, (-600, 1500))

    # Encode slices -> base64
    slices_b64 = []
    for i, zi in enumerate(indices):
        sl = apply_window(volume[zi], wc, ww)
        slices_b64.append(slice_to_b64(sl))
        if (i+1) % 50 == 0:
            print(f"  {i+1}/{len(indices)}")

    # Load report (nodule detections)
    detections = []
    if report_path and Path(report_path).exists():
        with open(report_path) as f:
            report = json.load(f)
        detections = report.get("detections", [])
        print(f"Loaded {len(detections)} detections from report")

    # Map detection z coords den slice index (sau step)
    det_json = json.dumps(detections)
    indices_json = json.dumps(indices)
    meta_json = json.dumps(meta)
    spacing_json = json.dumps(list(spacing))

    # Output path
    if output_path is None:
        out_dir = Path("results")
        out_dir.mkdir(exist_ok=True)
        output_path = out_dir / f"viewer_{dicom_dir.name}.html"

    # Build HTML
    slices_js = "[\n" + ",\n".join(f'"{s}"' for s in slices_b64) + "\n]"

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CT Viewer — {patient_id}</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600&family=Sora:wght@300;400;600&display=swap');

  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

  :root {{
    --bg:       #0a0c0f;
    --surface:  #111418;
    --panel:    #161b22;
    --border:   #21262d;
    --accent:   #58a6ff;
    --green:    #3fb950;
    --yellow:   #d29922;
    --orange:   #f0883e;
    --red:      #f85149;
    --text:     #e6edf3;
    --muted:    #8b949e;
    --mono:     'JetBrains Mono', monospace;
    --sans:     'Sora', sans-serif;
  }}

  body {{
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 13px;
    height: 100vh;
    display: grid;
    grid-template-rows: 48px 1fr;
    grid-template-columns: 1fr 280px;
    overflow: hidden;
  }}

  /* Header */
  header {{
    grid-column: 1 / -1;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    padding: 0 20px;
    gap: 20px;
  }}
  .logo {{
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 3px;
    color: var(--accent);
    text-transform: uppercase;
  }}
  .patient-info {{
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
  }}
  .patient-info span {{ color: var(--text); margin-left: 4px; }}

  /* Main viewer */
  .viewer-wrap {{
    position: relative;
    background: #000;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
  }}

  #main-canvas {{
    display: block;
    max-width: 100%;
    max-height: 100%;
    cursor: crosshair;
    image-rendering: pixelated;
  }}

  /* HUD overlays */
  .hud {{
    position: absolute;
    font-family: var(--mono);
    font-size: 11px;
    color: #fff;
    text-shadow: 0 1px 3px #000;
    pointer-events: none;
  }}
  .hud-tl {{ top: 12px; left: 12px; line-height: 1.7; }}
  .hud-tr {{ top: 12px; right: 12px; text-align: right; line-height: 1.7; }}
  .hud-bl {{ bottom: 12px; left: 12px; }}
  .hud-br {{ bottom: 12px; right: 12px; text-align: right; }}
  .hud-accent {{ color: var(--accent); }}
  .hud-warn   {{ color: var(--orange); }}

  /* Crosshair */
  #crosshair-h, #crosshair-v {{
    position: absolute;
    background: rgba(88,166,255,0.35);
    pointer-events: none;
    display: none;
  }}
  #crosshair-h {{ height: 1px; left: 0; right: 0; }}
  #crosshair-v {{ width: 1px;  top: 0; bottom: 0; }}

  /* Sidebar */
  aside {{
    background: var(--panel);
    border-left: 1px solid var(--border);
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 0;
  }}
  .section {{
    border-bottom: 1px solid var(--border);
    padding: 14px 16px;
  }}
  .section-title {{
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 2px;
    color: var(--muted);
    text-transform: uppercase;
    margin-bottom: 12px;
  }}

  /* Slider */
  .slice-slider-wrap {{
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .slider-label {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: var(--mono);
    font-size: 11px;
  }}
  #slice-num {{ color: var(--accent); font-weight: 600; }}
  input[type=range] {{
    width: 100%;
    accent-color: var(--accent);
    cursor: pointer;
    height: 4px;
  }}

  /* Window controls */
  .control-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
  }}
  .control-row label {{
    font-family: var(--mono);
    font-size: 10px;
    color: var(--muted);
    width: 30px;
  }}
  .control-row input[type=range] {{
    flex: 1;
    margin: 0 8px;
  }}
  .control-row .val {{
    font-family: var(--mono);
    font-size: 10px;
    color: var(--text);
    width: 40px;
    text-align: right;
  }}

  /* Preset buttons */
  .btn-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
  }}
  .preset-btn {{
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--text);
    font-family: var(--mono);
    font-size: 10px;
    padding: 6px 8px;
    cursor: pointer;
    border-radius: 4px;
    transition: all 0.15s;
    letter-spacing: 0.5px;
  }}
  .preset-btn:hover {{ border-color: var(--accent); color: var(--accent); }}
  .preset-btn.active {{ background: var(--accent); color: #000; border-color: var(--accent); font-weight: 600; }}

  /* Nodule list */
  .nodule-item {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px 12px;
    margin-bottom: 8px;
    cursor: pointer;
    transition: all 0.15s;
    position: relative;
  }}
  .nodule-item:hover {{ border-color: var(--accent); }}
  .nodule-item.active {{ border-color: var(--accent); background: rgba(88,166,255,0.08); }}
  .nodule-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 4px;
  }}
  .nodule-id {{
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 600;
  }}
  .nodule-score {{
    font-family: var(--mono);
    font-size: 10px;
    padding: 2px 6px;
    border-radius: 3px;
    background: var(--border);
  }}
  .nodule-rads {{
    font-size: 10px;
    color: var(--muted);
    margin-bottom: 2px;
  }}
  .nodule-size {{
    font-family: var(--mono);
    font-size: 11px;
  }}
  .rads2 {{ color: #3fb950; }}
  .rads3 {{ color: #d29922; }}
  .rads4 {{ color: #f85149; }}

  .empty-state {{
    color: var(--muted);
    font-size: 11px;
    text-align: center;
    padding: 20px 0;
  }}

  /* Mini strip */
  #strip-canvas {{
    width: 100%;
    height: 40px;
    cursor: pointer;
    display: block;
    border-radius: 3px;
    overflow: hidden;
  }}

  /* Zoom indicator */
  .zoom-badge {{
    position: absolute;
    bottom: 12px;
    left: 50%;
    transform: translateX(-50%);
    background: rgba(0,0,0,0.6);
    border: 1px solid var(--border);
    color: var(--muted);
    font-family: var(--mono);
    font-size: 10px;
    padding: 3px 10px;
    border-radius: 20px;
    pointer-events: none;
    opacity: 0;
    transition: opacity 0.4s;
  }}
  .zoom-badge.show {{ opacity: 1; }}
</style>
</head>
<body>

<header>
  <div class="logo">CT·VIEWER</div>
  <div class="patient-info">
    BN:<span id="h-pid">—</span>
    &nbsp;|&nbsp;
    Ngày:<span id="h-date">—</span>
    &nbsp;|&nbsp;
    Slices:<span id="h-slices">—</span>
    &nbsp;|&nbsp;
    Spacing:<span id="h-spacing">—</span>
  </div>
</header>

<div class="viewer-wrap" id="viewer-wrap">
  <canvas id="main-canvas"></canvas>
  <div id="crosshair-h" class="hud"></div>
  <div id="crosshair-v" class="hud"></div>

  <div class="hud hud-tl">
    <div class="hud-accent" id="hud-wl">W/L</div>
    <div id="hud-cursor">—</div>
  </div>
  <div class="hud hud-tr">
    <div id="hud-slice">Slice —/—</div>
    <div id="hud-z">z = —</div>
    <div id="hud-hu" class="hud-accent">HU: —</div>
  </div>
  <div class="hud hud-bl" id="hud-orient">AXIAL</div>
  <div class="zoom-badge" id="zoom-badge">100%</div>
</div>

<aside>
  <!-- Slice navigation -->
  <div class="section">
    <div class="section-title">Navigation</div>
    <div class="slice-slider-wrap">
      <div class="slider-label">
        <span>Slice</span>
        <span><span id="slice-num">0</span> / <span id="slice-total">—</span></span>
      </div>
      <input type="range" id="slice-slider" min="0" max="100" value="0">
      <canvas id="strip-canvas"></canvas>
    </div>
  </div>

  <!-- Window/Level -->
  <div class="section">
    <div class="section-title">Window / Level</div>
    <div class="control-row">
      <label>WC</label>
      <input type="range" id="wc-slider" min="-1024" max="1000" value="-600">
      <span class="val" id="wc-val">-600</span>
    </div>
    <div class="control-row">
      <label>WW</label>
      <input type="range" id="ww-slider" min="1" max="3000" value="1500">
      <span class="val" id="ww-val">1500</span>
    </div>
    <div class="btn-grid" style="margin-top:10px">
      <button class="preset-btn active" onclick="applyPreset(-600,1500,this)">Phổi</button>
      <button class="preset-btn" onclick="applyPreset(40,400,this)">Soft</button>
      <button class="preset-btn" onclick="applyPreset(400,1800,this)">Xương</button>
      <button class="preset-btn" onclick="applyPreset(50,350,this)">Trung thất</button>
    </div>
  </div>

  <!-- Nodule list -->
  <div class="section" style="flex:1">
    <div class="section-title">Nodule Detections (<span id="det-count">0</span>)</div>
    <div id="nodule-list"></div>
  </div>
</aside>

<script>
// ── Data ─────────────────────────────────────────────────────
const SLICES   = {slices_js};
const INDICES  = {indices_json};
const META     = {meta_json};
const SPACING  = {spacing_json};  // (X, Y, Z) mm
const DETS     = {det_json};

// ── State ─────────────────────────────────────────────────────
let currentSlice = Math.floor(SLICES.length / 2);
let wc = -600, ww = 1500;
let zoom = 1.0, panX = 0, panY = 0;
let isDragging = false, lastX = 0, lastY = 0;
let isRightDrag = false;
let showCrosshair = true;
let activeNodule = null;
let offscreenImages = [];  // pre-decoded Image objects

// ── DOM ──────────────────────────────────────────────────────
const canvas    = document.getElementById('main-canvas');
const ctx       = canvas.getContext('2d');
const wrap      = document.getElementById('viewer-wrap');
const slider    = document.getElementById('slice-slider');
const strip     = document.getElementById('strip-canvas');
const stripCtx  = strip.getContext('2d');

// ── Init ─────────────────────────────────────────────────────
function init() {{
  // Header info
  document.getElementById('h-pid').textContent    = ' ' + META.PatientID;
  document.getElementById('h-date').textContent   = ' ' + META.StudyDate;
  document.getElementById('h-slices').textContent = ' ' + META.slices;
  document.getElementById('h-spacing').textContent = ' ' +
    SPACING.map(s => s.toFixed(2)).join('×') + ' mm';

  slider.max = SLICES.length - 1;
  slider.value = currentSlice;
  document.getElementById('slice-total').textContent = SLICES.length - 1;

  // Pre-decode images
  SLICES.forEach((b64, i) => {{
    const img = new window.Image();
    img.src = 'data:image/jpeg;base64,' + b64;
    offscreenImages[i] = img;
  }});

  buildNoduleList();
  drawStrip();
  requestAnimationFrame(render);
}}

// ── Canvas sizing ────────────────────────────────────────────
function resizeCanvas() {{
  const r = wrap.getBoundingClientRect();
  canvas.width  = r.width;
  canvas.height = r.height;
  render();
}}
window.addEventListener('resize', resizeCanvas);
resizeCanvas();

// ── Rendering ────────────────────────────────────────────────
function render() {{
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, W, H);

  const img = offscreenImages[currentSlice];
  if (!img || !img.complete) {{ requestAnimationFrame(render); return; }}

  const iw = img.naturalWidth  || 256;
  const ih = img.naturalHeight || 256;

  // Fit image in canvas
  const scale = Math.min(W / iw, H / ih) * zoom;
  const dx = (W - iw * scale) / 2 + panX;
  const dy = (H - ih * scale) / 2 + panY;

  ctx.save();
  ctx.imageSmoothingEnabled = zoom < 1.5;
  ctx.drawImage(img, dx, dy, iw * scale, ih * scale);

  // Draw nodule boxes
  // bbox_voxel = [x1,y1,z1, x2,y2,z2] voxel space:
  //   x = column (0..shape[2]=512), y = row (0..shape[1]=512), z = slice index
  DETS.forEach((d, i) => {{
    const [x1, y1, z1, x2, y2, z2] = d.bbox_voxel;
    const realZ = INDICES[currentSlice];

    // Chi ve khi slice nam trong range Z cua nodule
    const margin = 1;
    if (realZ < z1 - margin || realZ > z2 + margin) return;

    // Map voxel (x,y) -> canvas pixel
    // Anh slice = (Y x X) pixels: x -> horizontal, y -> vertical
    const shX = META.shape[2];  // 512
    const shY = META.shape[1];  // 512
    const bx1 = dx + (x1 / shX) * iw * scale;
    const by1 = dy + (y1 / shY) * ih * scale;
    const bx2 = dx + (x2 / shX) * iw * scale;
    const by2 = dy + (y2 / shY) * ih * scale;

    const col = radsColor(d.lung_rads);
    const isActive = activeNodule === i;
    const alpha = (realZ >= z1 && realZ <= z2) ? 1.0 : 0.4;

    ctx.globalAlpha = alpha;
    ctx.strokeStyle = col;
    ctx.lineWidth = isActive ? 2.5 : 1.5;
    ctx.setLineDash(isActive ? [] : [4, 3]);
    ctx.strokeRect(bx1, by1, bx2 - bx1, by2 - by1);
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;

    // Label
    ctx.font = 'bold 11px JetBrains Mono, monospace';
    ctx.fillStyle = col;
    const lbl = `#${{d.id}} ${{d.diameter_mm.toFixed(1)}}mm`;
    const tw = ctx.measureText(lbl).width;
    ctx.fillStyle = 'rgba(0,0,0,0.7)';
    ctx.fillRect(bx1, by1 - 16, tw + 6, 15);
    ctx.fillStyle = col;
    ctx.fillText(lbl, bx1 + 3, by1 - 4);
  }});

  ctx.restore();
  updateHUD(dx, dy, iw * scale, ih * scale, scale);
}}

function radsColor(rads) {{
  if (rads.includes('RADS 2')) return '#3fb950';
  if (rads.includes('RADS 3')) return '#d29922';
  if (rads.includes('RADS 4')) return '#f85149';
  return '#58a6ff';
}}

function updateHUD(dx, dy, iw, ih, scale) {{
  document.getElementById('hud-wl').textContent    = `WC:${{wc}} WW:${{ww}}`;
  document.getElementById('hud-slice').textContent = `Slice ${{currentSlice + 1}}/${{SLICES.length}}`;
  const realZ = INDICES[currentSlice];
  document.getElementById('hud-z').textContent = `z=${{realZ}}  (${{(realZ * SPACING[2]).toFixed(1)}}mm)`;
}}

// ── Nodule list ───────────────────────────────────────────────
function buildNoduleList() {{
  const list = document.getElementById('nodule-list');
  document.getElementById('det-count').textContent = DETS.length;

  if (DETS.length === 0) {{
    list.innerHTML = '<div class="empty-state">Khong phat hien nodule</div>';
    return;
  }}

  list.innerHTML = DETS.map((d, i) => {{
    const cls = d.lung_rads.includes('RADS 2') ? 'rads2'
              : d.lung_rads.includes('RADS 3') ? 'rads3' : 'rads4';
    const pct = Math.round(d.score * 100);
    const scoreBg = d.score > 0.5 ? '#f85149' : d.score > 0.2 ? '#d29922' : '#3fb950';
    return `<div class="nodule-item" id="ni-${{i}}" onclick="jumpToNodule(${{i}})">
      <div class="nodule-header">
        <span class="nodule-id ${{cls}}">#${{d.id}}</span>
        <span class="nodule-score" style="color:${{scoreBg}}">${{pct}}%</span>
      </div>
      <div class="nodule-rads ${{cls}}">${{d.lung_rads}}</div>
      <div class="nodule-size">${{d.diameter_mm.toFixed(1)}} mm</div>
    </div>`;
  }}).join('');
}}

function jumpToNodule(i) {{
  const d = DETS[i];
  const targetZ = Math.round(d.center_voxel[2]);
  // Tim slice index gan nhat
  let best = 0, bestDist = Infinity;
  INDICES.forEach((z, idx) => {{
    const dist = Math.abs(z - targetZ);
    if (dist < bestDist) {{ bestDist = dist; best = idx; }}
  }});
  currentSlice = best;
  slider.value = best;
  activeNodule = i;
  document.querySelectorAll('.nodule-item').forEach(el => el.classList.remove('active'));
  document.getElementById('ni-' + i)?.classList.add('active');
  render();
  updateSliceNum();
}}

// ── Slice strip ───────────────────────────────────────────────
function drawStrip() {{
  const sw = strip.width  = strip.clientWidth;
  const sh = strip.height = 40;
  if (sw === 0) return;

  const n = SLICES.length;
  const step = Math.max(1, Math.ceil(n / sw));

  for (let px = 0; px < sw; px++) {{
    const si = Math.round((px / sw) * n);
    const col = Math.round(px / sw * 200);
    stripCtx.fillStyle = `rgb(${{col}},${{col}},${{col}})`;
    stripCtx.fillRect(px, 0, 1, sh);
  }}

  // Nodule markers
  DETS.forEach(d => {{
    const z0 = d.bbox_voxel[2], z1 = d.bbox_voxel[5];
    const cx = Math.round((d.center_voxel[2] / META.shape[0]) * sw);
    const col = radsColor(d.lung_rads);
    stripCtx.fillStyle = col;
    stripCtx.fillRect(cx - 1, 0, 3, sh);
  }});

  drawStripCursor();
}}

function drawStripCursor() {{
  const sw = strip.width;
  drawStrip();
  const cx = Math.round((currentSlice / (SLICES.length - 1)) * sw);
  stripCtx.fillStyle = '#58a6ff';
  stripCtx.fillRect(cx - 1, 0, 2, 40);
}}

strip.addEventListener('click', e => {{
  const r = strip.getBoundingClientRect();
  const pct = (e.clientX - r.left) / r.width;
  currentSlice = Math.round(pct * (SLICES.length - 1));
  slider.value = currentSlice;
  updateSliceNum();
  render();
  drawStripCursor();
}});

// ── Controls ──────────────────────────────────────────────────
function updateSliceNum() {{
  document.getElementById('slice-num').textContent = currentSlice;
}}

slider.addEventListener('input', e => {{
  currentSlice = parseInt(e.target.value);
  updateSliceNum();
  render();
  drawStripCursor();
}});

document.getElementById('wc-slider').addEventListener('input', e => {{
  wc = parseInt(e.target.value);
  document.getElementById('wc-val').textContent = wc;
  render();
}});
document.getElementById('ww-slider').addEventListener('input', e => {{
  ww = parseInt(e.target.value);
  document.getElementById('ww-val').textContent = ww;
  render();
}});

function applyPreset(newWC, newWW, btn) {{
  wc = newWC; ww = newWW;
  document.getElementById('wc-slider').value = wc;
  document.getElementById('ww-slider').value = ww;
  document.getElementById('wc-val').textContent = wc;
  document.getElementById('ww-val').textContent = ww;
  document.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  render();
}}

// ── Mouse: scroll slices / zoom / pan ─────────────────────────
canvas.addEventListener('wheel', e => {{
  e.preventDefault();
  if (e.ctrlKey || e.metaKey) {{
    // Zoom
    const delta = e.deltaY > 0 ? 0.9 : 1.1;
    zoom = Math.max(0.5, Math.min(8, zoom * delta));
    showZoom();
  }} else {{
    // Scroll slices
    const dir = e.deltaY > 0 ? 1 : -1;
    currentSlice = Math.max(0, Math.min(SLICES.length - 1, currentSlice + dir));
    slider.value = currentSlice;
    updateSliceNum();
    drawStripCursor();
  }}
  render();
}}, {{ passive: false }});

canvas.addEventListener('mousedown', e => {{
  isDragging = true;
  isRightDrag = e.button === 2;
  lastX = e.clientX; lastY = e.clientY;
}});
canvas.addEventListener('contextmenu', e => e.preventDefault());
window.addEventListener('mousemove', e => {{
  if (!isDragging) {{
    // Update crosshair
    const r = canvas.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    document.getElementById('crosshair-h').style.top  = my + 'px';
    document.getElementById('crosshair-v').style.left = mx + 'px';
    return;
  }}
  const dx = e.clientX - lastX, dy = e.clientY - lastY;
  if (isRightDrag) {{
    // Right drag = adjust W/L
    wc = Math.max(-1024, Math.min(1000, wc + dx * 3));
    ww = Math.max(1, Math.min(3000, ww + dy * 5));
    document.getElementById('wc-slider').value = wc;
    document.getElementById('ww-slider').value = ww;
    document.getElementById('wc-val').textContent = wc;
    document.getElementById('ww-val').textContent = ww;
  }} else {{
    panX += dx; panY += dy;
  }}
  lastX = e.clientX; lastY = e.clientY;
  render();
}});
window.addEventListener('mouseup', () => isDragging = false);

// Crosshair toggle
canvas.addEventListener('mouseenter', () => {{
  document.getElementById('crosshair-h').style.display = 'block';
  document.getElementById('crosshair-v').style.display = 'block';
}});
canvas.addEventListener('mouseleave', () => {{
  document.getElementById('crosshair-h').style.display = 'none';
  document.getElementById('crosshair-v').style.display = 'none';
}});

// ── Keyboard shortcuts ────────────────────────────────────────
window.addEventListener('keydown', e => {{
  if (e.key === 'ArrowDown' || e.key === 'ArrowRight') {{
    currentSlice = Math.min(SLICES.length - 1, currentSlice + 1);
  }} else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') {{
    currentSlice = Math.max(0, currentSlice - 1);
  }} else if (e.key === 'r' || e.key === 'R') {{
    zoom = 1; panX = 0; panY = 0; showZoom();
  }} else if (e.key === '+' || e.key === '=') {{
    zoom = Math.min(8, zoom * 1.15); showZoom();
  }} else if (e.key === '-') {{
    zoom = Math.max(0.5, zoom * 0.87); showZoom();
  }}
  slider.value = currentSlice;
  updateSliceNum(); render(); drawStripCursor();
}});

function showZoom() {{
  const badge = document.getElementById('zoom-badge');
  badge.textContent = Math.round(zoom * 100) + '%';
  badge.classList.add('show');
  clearTimeout(badge._t);
  badge._t = setTimeout(() => badge.classList.remove('show'), 1200);
}}

// ── Start ─────────────────────────────────────────────────────
init();
</script>
</body>
</html>"""

    output_path = Path(output_path) if output_path else (Path("results") / f"viewer_{dicom_dir.name}.html")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")

    size_mb = output_path.stat().st_size / 1e6
    print(f"\nViewer saved: {output_path}  ({size_mb:.1f} MB)")
    print(f"Mo trong browser: firefox '{output_path}' &")
    return output_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="DICOM CT Interactive Viewer")
    ap.add_argument("--dicom_dir",  required=True,  help="Thu muc chua DICOM")
    ap.add_argument("--report",     default=None,   help="File JSON tu run_inference_v2.py (overlay nodule boxes)")
    ap.add_argument("--output",     default=None,   help="Output HTML path")
    ap.add_argument("--preset",     default="lung", choices=["lung","soft","bone","mediastinum"])
    ap.add_argument("--max_slices", type=int, default=350, help="So slice toi da encode (mac dinh 350)")
    a = ap.parse_args()
    build_viewer(a.dicom_dir, a.report, a.output, a.preset, a.max_slices)