import * as THREE from './vendor/three.module.js';
import { OrbitControls } from './vendor/OrbitControls.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';
import { installRegionDrag } from './region-drag.js';

const $ = (s) => document.querySelector(s);
const copy = (x) => JSON.parse(JSON.stringify(x));

// --- 3D Renderer & Studio Lighting ---
const canvas = $('#realCanvas');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.04;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(32, 1, 0.1, 1800);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.065;
controls.minDistance = 18;
controls.maxDistance = 650;

(() => {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const env = new THREE.Scene();
  env.background = new THREE.Color(0x0f1a26);
  const box = (c, i, s, p) => {
    const m = new THREE.Mesh(
      new THREE.PlaneGeometry(s[0], s[1]),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(c).multiplyScalar(i), side: THREE.DoubleSide })
    );
    m.position.set(...p);
    m.lookAt(0, 0, 0);
    env.add(m);
  };
  box(0xfff9f0, 3.0, [10, 7], [6, 8, -10]);
  box(0xaad8ff, 2.0, [8, 6], [-10, 5, -5]);
  box(0x7cc0ea, 1.7, [11, 5], [0, 6, 11]);
  box(0xffe1c2, 1.2, [9, 6], [2, -9, -4]);
  scene.environment = pmrem.fromScene(env, 0.03).texture;
  pmrem.dispose();
})();

scene.add(new THREE.HemisphereLight(0xf2f7ff, 0x2e2620, 0.78));
const keyLight = new THREE.DirectionalLight(0xfff7ec, 1.85);
keyLight.position.set(60, 90, -135);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.bias = -0.0004;
keyLight.shadow.normalBias = 0.04;
Object.assign(keyLight.shadow.camera, { left: -85, right: 85, top: 85, bottom: -85, near: 20, far: 320 });
scene.add(keyLight);
for (const [c, i, p] of [
  [0x8fd2f7, 1.15, [-115, 45, 85]],
  [0xdceaff, 0.72, [0, 75, 145]],
  [0xffdcb8, 0.48, [15, -75, -65]],
]) {
  const l = new THREE.DirectionalLight(c, i);
  l.position.set(...p);
  scene.add(l);
}

// --- State ---
const DEFAULT_MODULES = [
  { id: 'caries', code: '01', name: 'Sâu răng', short_name: 'Sâu', scope: 'Chọn răng → kiểm tra nghi sâu trên 3 lát cắt & 3D.', doctor_checklist: ['Soi mặt nhai, mặt gần/xa và vùng cổ răng.', 'Bật Xem tủy để đánh giá khoảng cách tới buồng tủy.'], model_loaded: false },
  { id: 'apical', code: '02', name: 'Tổn thương quanh chóp', short_name: 'Chóp', scope: 'Chọn vùng quanh chóp → kiểm tra thấu quang & lamina dura.', doctor_checklist: ['Kiểm tra chóp răng có bị cắt FOV hay đủ xương quanh chóp.', 'Đo kích thước tổn thương tham khảo bằng thước Đo mm.'], model_loaded: false },
  { id: 'boneloss', code: '03', name: 'Mất xương ổ răng', short_name: 'Xương', scope: 'Đánh giá khoảng cách mốc cổ răng (CEJ) → bờ xương ổ răng.', doctor_checklist: ['Đo khoảng cách CEJ → mào xương bằng thước Đo mm.', 'Đối chiếu tỷ lệ chiều dài chân răng.'], model_loaded: false },
  { id: 'resorption', code: '04', name: 'Tiêu chân răng', short_name: 'Tiêu', scope: 'Đánh dấu răng nghi khuyết mô chân răng ngoài/trong.', doctor_checklist: ['Cuộn lát Ngang từ cổ đến chóp răng.', 'So sánh răng đối xứng để loại trừ biến thể tự nhiên.'], model_loaded: false },
  { id: 'fracture', code: '05', name: 'Nứt / gãy chân răng', short_name: 'Nứt', scope: 'Đánh dấu vùng nghi đường gãy; cảnh báo nhiễu chốt/mão kim loại.', doctor_checklist: ['Dùng cửa sổ Tương phản cao (Sâu/Nứt).', 'Phân biệt đường gãy thật với vệt nhiễu kim loại.'], model_loaded: false },
];

const CT_WINDOWS = {
  standard: { width: 3600, level: 800 },
  caries: { width: 1650, level: 750 },
  apical: { width: 2200, level: 350 },
};

const planes = [
  { name: 'Ngang (Axial)', axis: 2, u: 0, v: 1, left: 'R', right: 'L', top: 'A', bottom: 'P', flip: true },
  { name: 'Đứng trước (Coronal)', axis: 1, u: 0, v: 2, left: 'R', right: 'L', top: 'S', bottom: 'I', flip: true },
  { name: 'Đứng bên (Sagittal)', axis: 0, u: 1, v: 2, left: 'P', right: 'A', top: 'S', bottom: 'I', flip: false },
];

let modules = copy(DEFAULT_MODULES);
let activeModuleId = 'caries';
let anatomy = null, meshes = [], teeth = [], meta = null, volume = null, labels = null;
let center = [0, 0, 0], cases = [], active = null, selected = null;
let loading = false, sequence = 0, ready = false;
let annotations = [], normalConfirmed = {}, summaryNote = '', reviewComplete = false, reviewHistory = [];
let undoStack = [], redoStack = [], dirty = false;
let addMode = false, dragMode = false, dragging = false, activeRegion = null, grips = [];
let ctWindowKey = 'standard', rulerMode = false, ruler = null, ruler3d = null; // ruler3d: { p1:Vector3, p2:Vector3|null, mm:number|null }
let selectedCtFiles = [], selectedZipFile = null, gpuStatus = null, activeGpuJobTimer = null, runningGpuCaseId = null;

const previewToRender = new THREE.Matrix4();
const renderToPreview = new THREE.Matrix4();
const overlay = new THREE.Group();
scene.add(overlay);
const ruler3dGroup = new THREE.Group();
scene.add(ruler3dGroup);
const cursor = new THREE.Mesh(
  new THREE.SphereGeometry(0.6, 16, 12),
  new THREE.MeshBasicMaterial({ color: 0x79f5e2, depthTest: false })
);
cursor.renderOrder = 9;
scene.add(cursor);

// --- Helpers ---
function toast(t) {
  const el = $('#toast');
  el.textContent = t;
  el.style.display = 'block';
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { el.style.display = 'none'; }, 3600);
}

function activeModule() {
  return modules.find((m) => m.id === activeModuleId) || modules[0];
}

function setLoading(value, text = 'Đang tải dữ liệu 3D & lát cắt…') {
  loading = value;
  $('#realCase').disabled = value;
  $('#loading').hidden = !value;
  $('#loading').textContent = text;
  for (const id of ['addRegion', 'directEdit', 'saveDraftBtn', 'finalizeBtn', 'exportReal', 'focusTooth', 'runAiBtn']) {
    const el = $('#' + id);
    if (el) el.disabled = value;
  }
  refreshButtons();
}

function dispose(root) {
  root?.traverse((o) => {
    o.geometry?.dispose();
    for (const m of Array.isArray(o.material) ? o.material : [o.material]) m?.dispose();
  });
  if (root) scene.remove(root);
}

function clearOverlay() {
  overlay.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); });
  overlay.clear();
  $('#grips').replaceChildren();
  grips = [];
}

function clearRuler3D() {
  ruler3dGroup.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); });
  ruler3dGroup.clear();
}

function renderRuler3D() {
  clearRuler3D();
  if (!ruler3d || !ruler3d.p1) return;
  const dotMat = new THREE.MeshBasicMaterial({ color: 0xffd166, depthTest: false });
  const m1 = new THREE.Mesh(new THREE.SphereGeometry(0.18, 12, 10), dotMat);
  m1.position.copy(ruler3d.p1);
  m1.renderOrder = 15;
  ruler3dGroup.add(m1);
  if (ruler3d.p2) {
    const m2 = new THREE.Mesh(new THREE.SphereGeometry(0.18, 12, 10), dotMat.clone());
    m2.position.copy(ruler3d.p2);
    m2.renderOrder = 15;
    ruler3dGroup.add(m2);
    const line = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([ruler3d.p1, ruler3d.p2]),
      new THREE.LineBasicMaterial({ color: 0xffd166, depthTest: false })
    );
    line.renderOrder = 15;
    ruler3dGroup.add(line);
  }
}

async function unzip(path) {
  const r = await fetch(path);
  if (!r.ok) throw Error('Không tải được ' + path);
  return new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}

const storageKey = () => `dental-real-cbct-review-v2:${active.id}`;
const legacyKey = () => `dental-real-cbct-review-v1:${active.id}`;

function snapshot() {
  return { annotations: copy(annotations), normalConfirmed: copy(normalConfirmed) };
}

function remember() {
  undoStack.push(snapshot());
  undoStack = undoStack.slice(-30);
  redoStack = [];
}

function changed(text = 'Có thay đổi chưa lưu.') {
  dirty = true;
  reviewComplete = false;
  $('#savedState').textContent = text;
  updateReviewBadge();
  renderModuleTabs();
  renderRegions();
  renderOverlay();
  refreshButtons();
}

function refreshButtons() {
  const hasTeeth = teeth.length > 0;
  $('#undo').disabled = loading || dragging || !undoStack.length;
  $('#redo').disabled = loading || dragging || !redoStack.length;
  $('#addRegion').disabled = loading || !hasTeeth;
  $('#directEdit').disabled = loading || !annotations.length;
  $('#directEdit').setAttribute('aria-pressed', String(dragMode));
  $('#directEdit').classList.toggle('active', dragMode);
  $('#addRegion').classList.toggle('active', addMode);
  $('#rulerToggle').setAttribute('aria-pressed', String(rulerMode));
  $('#rulerToggle').classList.toggle('active', rulerMode);
}

function historyStep(redo = false) {
  if (loading || dragging) return;
  const from = redo ? redoStack : undoStack;
  const to = redo ? undoStack : redoStack;
  if (!from.length) return;
  to.push(snapshot());
  const state = from.pop();
  annotations = state.annotations;
  normalConfirmed = state.normalConfirmed || {};
  activeRegion = annotations.at(-1)?.id || null;
  changed(redo ? 'Đã làm lại · chưa lưu.' : 'Đã hoàn tác · chưa lưu.');
}

function setDrag(value) {
  dragMode = value;
  window.dispatchEvent(new CustomEvent('dental-region-drag-mode', { detail: { enabled: value } }));
  renderOverlay();
  refreshButtons();
  $('#dragStatus').textContent = value
    ? 'Kéo nút xanh để dịch · nút vàng đổi cỡ · nút tím xoay · Esc để hủy.'
    : 'Chọn răng → bấm "+ Đánh dấu trên răng" để ghi nhận tổn thương.';
}

function updateReviewBadge() {
  const el = $('#reviewBadge');
  if (reviewComplete) {
    el.textContent = '✓ Đã chốt ca';
    el.className = 'review-badge done';
  } else if (annotations.length || Object.values(normalConfirmed).some(Boolean) || summaryNote.trim()) {
    el.textContent = dirty ? 'Nháp (chưa lưu)' : 'Đã lưu nháp';
    el.className = 'review-badge draft';
  } else {
    el.textContent = 'Chưa duyệt';
    el.className = 'review-badge';
  }
}

// --- 5-Module Tabs & AI Panel ---
function renderModuleTabs() {
  const wrap = $('#moduleTabs');
  wrap.replaceChildren();
  for (const mod of modules) {
    const count = annotations.filter((a) => (a.module || 'caries') === mod.id && a.status !== 'rejected').length;
    const isSel = mod.id === activeModuleId;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.role = 'tab';
    btn.id = `mod-tab-${mod.id}`;
    btn.setAttribute('aria-selected', String(isSel));
    btn.tabIndex = isSel ? 0 : -1;
    btn.title = `${mod.code} · ${mod.name}`;
    const label = document.createElement('span');
    label.textContent = `${mod.code} ${mod.short_name || mod.name}`;
    btn.append(label);
    if (count > 0 || normalConfirmed[mod.id]) {
      const badge = document.createElement('span');
      badge.className = 'tab-count' + (count > 0 ? ' has-items' : '');
      badge.textContent = count > 0 ? String(count) : '✓';
      btn.append(badge);
    }
    btn.onclick = () => selectModule(mod.id);
    btn.onkeydown = (e) => {
      const idx = modules.findIndex((m) => m.id === mod.id);
      if (e.key === 'ArrowRight') {
        e.preventDefault();
        const next = modules[(idx + 1) % modules.length];
        selectModule(next.id, true);
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        const prev = modules[(idx - 1 + modules.length) % modules.length];
        selectModule(prev.id, true);
      }
    };
    wrap.append(btn);
  }
}

function selectModule(modId, moveFocus = false) {
  activeModuleId = modId;
  renderModuleTabs();
  if (moveFocus) $(`#mod-tab-${modId}`)?.focus();
  const mod = activeModule();
  $('#activeModuleTitle').textContent = `${mod.code} · ${mod.name}`;
  $('#activeModuleScope').textContent = mod.scope;
  const pill = $('#aiModelPill');
  pill.textContent = mod.model_loaded ? `AI v${mod.model_version}` : 'Chờ train AI';
  pill.className = 'model-pill ' + (mod.model_loaded ? 'ready' : 'pending');
  const ul = $('#doctorChecklist');
  ul.replaceChildren();
  for (const tip of mod.doctor_checklist || []) {
    const li = document.createElement('li');
    li.textContent = tip;
    ul.append(li);
  }
  $('#aiFeedback').hidden = true;
  renderRegions();
  renderOverlay();
}

async function runAiAnalysis() {
  if (!ready || loading) return;
  const mod = activeModule();
  const scope = $('#analyzeScope').value;
  const toothId = scope === 'tooth' && selected ? selected.userData.fdi : null;
  if (scope === 'tooth' && !toothId && teeth.length > 0) {
    toast('Hãy bấm chọn 1 răng trên 3D (hoặc đổi phạm vi sang Toàn hàm).');
    return;
  }
  const fb = $('#aiFeedback');
  fb.hidden = false;
  fb.textContent = `Đang gửi yêu cầu phân tích ${mod.name}…`;
  try {
    const r = await fetch('/api/inference/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ case_id: active.id, module: mod.id, tooth_id: toothId, scope }),
    });
    const d = await r.json();
    if (r.ok && Array.isArray(d.findings) && d.findings.length) {
      remember();
      for (const f of d.findings) {
        annotations.push({
          id: f.id || crypto.randomUUID(),
          module: mod.id,
          tooth: f.tooth,
          anchor_local: f.anchor_local,
          normal_local: f.normal_local,
          offset: [0, 0, 0],
          size: f.size || 1,
          angle: f.angle || 0,
          severity: f.severity || 'treat',
          note: f.ai_explanation || '',
          origin: 'ai_suggestion',
          confidence: f.confidence ?? null,
          status: 'pending_review',
        });
      }
      fb.textContent = `AI trả về ${d.findings.length} gợi ý (${mod.name}) — bác sĩ hãy soi 3 lát cắt rồi Xác nhận / Sửa / Bác bỏ.`;
      changed(`Đã nhận ${d.findings.length} gợi ý AI · chờ bác sĩ duyệt.`);
    } else {
      fb.textContent = d.detail || `Module ${mod.name} chưa nạp weights AI (đang chờ huấn luyện). Bác sĩ vẫn có thể đánh dấu thủ công và lưu duyệt.`;
    }
  } catch (e) {
    fb.textContent = 'Không kết nối được backend FastAPI (/api/inference/analyze). Hãy chạy bằng run_local.py.';
  }
}

async function runExtractRois() {
  if (!ready || loading) return;
  const fb = $('#aiFeedback');
  fb.hidden = false;
  fb.textContent = 'Đang cắt ROI 3D từng răng giữ nguyên tọa độ mm cho Giai đoạn 2…';
  try {
    const r = await fetch('/api/pipeline/extract-rois', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ case_id: active.id, patient_id: active.id, margin_mm: 3.0 }),
    });
    const d = await r.json();
    if (!r.ok) {
      fb.textContent = d.detail || 'Không cắt được ROI (cần ca đã qua AI tách răng).';
      return;
    }
    fb.textContent = `✓ Đã cắt xong ${d.summary.roi_count} ROI răng 3D (patient_id=${d.summary.patient_id}) tại: ${d.summary.output_dir}`;
    toast(`Đã cắt ${d.summary.roi_count} ROI răng 3D`);
  } catch {
    fb.textContent = 'Lỗi kết nối backend khi gọi /api/pipeline/extract-rois.';
  }
}

// --- Persistence (SQLite WAL + localStorage fallback) ---
function buildReviewRecord(isFinal = false) {
  const isAI = Boolean(meta?.ai_inference);
  return {
    schema_version: 2,
    case_id: active.id,
    source: meta?.source || 'ToothFairy3 v02 Samples',
    label_source: meta?.preview_only
      ? 'uploaded_ct_threshold_preview'
      : isAI
        ? 'ai_pretrained_inference'
        : 'provided_expert_segmentation',
    ai_inference: isAI,
    pathology_ground_truth: false,
    review_complete: Boolean(isFinal),
    has_unresolved: annotations.some((a) => a.status === 'pending_review'),
    normal_confirmed_modules: copy(normalConfirmed),
    summary_note: summaryNote,
    coordinate_space: 'tooth_mesh_local_render_mm',
    voxel_to_render: meta.voxel_to_render,
    preview_voxel_to_render: meta.preview_voxel_to_render,
    annotations: copy(annotations),
    time: new Date().toISOString(),
    clinical_use: false,
  };
}

async function saveReview(isFinal = false) {
  if (!ready || loading || dragging) return;
  if (isFinal && annotations.some((a) => a.status === 'pending_review')) {
    return toast('Còn vùng chờ duyệt. Hãy duyệt hoặc bỏ trước khi chốt.');
  }
  summaryNote = $('#caseNotes').value;
  reviewComplete = isFinal;
  const rec = buildReviewRecord(isFinal);
  const savedCase = active.id;
  let localSaved = false;
  try { localStorage.setItem(storageKey(), JSON.stringify(rec)); localSaved = true; } catch {}
  try {
    const r = await fetch(`/api/cases/${encodeURIComponent(active.id)}/reviews`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ module: 'real_cbct', payload: rec }),
    });
    if (r.ok) {
      const d = await r.json();
      if (active.id !== savedCase) return;
      try { localStorage.setItem(storageKey(), JSON.stringify({ ...rec, server_version: d.version, synced: true })); } catch {}
      dirty = false;
      const tag = isFinal ? 'Đã chốt' : 'Nháp';
      $('#savedState').textContent = `${tag} · SQLite v${d.version} · ${new Date().toLocaleTimeString('vi-VN')}`;
      updateReviewBadge();
      toast(isFinal ? `Đã chốt bản duyệt ca ${active.title} (v${d.version})` : `Đã lưu nháp (v${d.version})`);
      await loadHistoryOnly();
      return;
    }
  } catch {}
  if (active.id !== savedCase) return;
  if (!localSaved) {
    dirty = true;
    reviewComplete = false;
    updateReviewBadge();
    return toast('Chưa lưu được: backend và bộ nhớ trình duyệt đều không khả dụng.');
  }
  dirty = false;
  $('#savedState').textContent = `${isFinal ? 'Đã chốt' : 'Nháp'} (trình duyệt) · ${new Date().toLocaleTimeString('vi-VN')}`;
  updateReviewBadge();
  toast('Đã lưu tại trình duyệt.');
}

async function loadHistoryOnly() {
  try {
    const r = await fetch(`/api/cases/${encodeURIComponent(active.id)}/reviews?module=real_cbct&limit=10`);
    if (r.ok) {
      const d = await r.json();
      reviewHistory = d.history || [];
      renderHistory();
    }
  } catch {}
}

function renderHistory() {
  const btn = $('#toggleHistoryBtn');
  const box = $('#historyBox');
  btn.hidden = reviewHistory.length === 0;
  btn.textContent = `Lịch sử (${reviewHistory.length})`;
  box.replaceChildren();
  for (const h of reviewHistory) {
    const row = document.createElement('div');
    row.className = 'history-item';
    const dt = (h.created_at || '').replace('T', ' ').slice(0, 19);
    row.innerHTML = `<span><b>v${h.version}</b> · ${h.review_complete ? '✓ Chốt' : 'Nháp'} · ${h.annotation_count} dấu</span><span>${dt}</span>`;
    box.append(row);
  }
}

async function restoreReview() {
  annotations = [];
  normalConfirmed = {};
  summaryNote = '';
  reviewComplete = false;
  reviewHistory = [];
  let loadedFrom = '';
  let serverTime = 0;
  try {
    const r = await fetch(`/api/cases/${encodeURIComponent(active.id)}/reviews?module=real_cbct&limit=10`);
    if (r.ok) {
      const d = await r.json();
      reviewHistory = d.history || [];
      const rec = d.latest?.payload;
      if (rec && rec.case_id === active.id) {
        annotations = (rec.annotations || [])
          .filter((f) => teeth.some((t) => t.userData.fdi === f.tooth) && f.anchor_local?.length === 3)
          .map((f) => ({ module: 'caries', severity: 'watch', status: 'confirmed', ...f }));
        normalConfirmed = rec.normal_confirmed_modules || {};
        summaryNote = rec.summary_note || '';
        reviewComplete = Boolean(rec.review_complete);
        loadedFrom = `SQLite v${d.latest.version}`;
        serverTime = Date.parse(rec.time || d.latest.created_at) || 0;
      }
    }
  } catch {}
  {
    for (const k of [storageKey(), legacyKey()]) {
      try {
        const rec = JSON.parse(localStorage.getItem(k) || 'null');
        if (rec && rec.case_id === active.id && (!loadedFrom || (!rec.synced && (Date.parse(rec.time) || 0) > serverTime))) {
          annotations = (rec.annotations || [])
            .filter((f) => teeth.some((t) => t.userData.fdi === f.tooth) && f.anchor_local?.length === 3)
            .map((f) => ({ module: 'caries', severity: 'watch', status: 'confirmed', ...f }));
          normalConfirmed = rec.normal_confirmed_modules || {};
          summaryNote = rec.summary_note || '';
          reviewComplete = Boolean(rec.review_complete);
          loadedFrom = 'trình duyệt · chưa đồng bộ';
          break;
        }
      } catch {}
    }
  }
  $('#caseNotes').value = summaryNote;
  $('#savedState').textContent = loadedFrom
    ? `Đã mở ${annotations.length} dấu (${loadedFrom}).`
    : 'Chưa có bản lưu cho ca này.';
  undoStack = [];
  redoStack = [];
  dirty = false;
  activeRegion = annotations.at(-1)?.id || null;
  updateReviewBadge();
  renderHistory();
  renderModuleTabs();
  renderRegions();
  renderOverlay();
  refreshButtons();
}

// --- 3D Mesh Loading & Shading ---
function shadeToothGeometry(geo, label) {
  geo.computeVertexNormals();
  geo.computeBoundingBox();
  const pos = geo.attributes.position;
  const nor = geo.attributes.normal;
  const bb = geo.boundingBox;
  const h = Math.max(bb.max.y - bb.min.y, 1e-3);
  const cx = (bb.min.x + bb.max.x) * 0.5;
  const cz = (bb.min.z + bb.max.z) * 0.5;
  const isUpper = (label >= 11 && label <= 28) || (label >= 60 && bb.min.y > 0);
  const cols = new Float32Array(pos.count * 3);
  const cCrown = new THREE.Color('#fbf7f0');
  const cCerv = new THREE.Color('#efe2cb');
  const cRoot = new THREE.Color('#d8c098');
  const tmp = new THREE.Color();
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    const t = isUpper ? (y - bb.min.y) / h : (bb.max.y - y) / h;
    if (t < 0.48) tmp.copy(cCrown).lerp(cCerv, Math.pow(t / 0.48, 1.5));
    else tmp.copy(cCerv).lerp(cRoot, Math.min(1, (t - 0.48) / 0.52));
    const dx = x - cx, dz = z - cz, len = Math.hypot(dx, dz) || 1;
    const out = (dx * nor.getX(i) + dz * nor.getZ(i)) / len;
    const ao = 0.86 + 0.14 * Math.max(0, Math.min(1, out * 0.65 + 0.45));
    tmp.multiplyScalar(ao);
    cols[i * 3] = tmp.r;
    cols[i * 3 + 1] = tmp.g;
    cols[i * 3 + 2] = tmp.b;
  }
  geo.setAttribute('color', new THREE.BufferAttribute(cols, 3));
}

async function loadCase(id) {
  if (loading) return;
  if (dirty && !confirm('Đổi ca và bỏ thay đổi chưa lưu?')) {
    $('#caseCurrent').textContent = active.title || active.id;
    return;
  }
  const ticket = ++sequence;
  setDrag(false);
  addMode = false;
  ruler = null;
  ruler3d = null;
  clearRuler3D();
  ready = false;
  active = cases.find((c) => c.id === id) || cases[0];
  if (!active) return;
  $('#caseCurrent').textContent = active.title || active.id;
  setLoading(true);
  clearOverlay();
  cursor.visible = false;
  $('#mpr').replaceChildren();
  $('#caseTitle').textContent = `${active.title} · đang tải`;

  try {
    const [m, buf, lab, gltf] = await Promise.all([
      fetch(active.path + '/meta.json').then((r) => { if (!r.ok) throw Error('metadata'); return r.json(); }),
      unzip(active.path + '/volume.i16.gz'),
      unzip(active.path + '/labels.u8.gz'),
      new GLTFLoader().loadAsync(active.path + '/anatomy.glb'),
    ]);
    if (ticket !== sequence) { dispose(gltf.scene); return; }
    const count = m.shape.reduce((a, b) => a * b, 1);
    if (buf.byteLength !== count * 2 || lab.byteLength !== count) throw Error('Ảnh/nhãn preview không khớp kích thước');

    dispose(anatomy);
    anatomy = gltf.scene;
    scene.add(anatomy);
    meta = m;
    volume = new Int16Array(buf);
    labels = new Uint8Array(lab);
    meshes = [];
    teeth = [];
    selected = null;

    anatomy.traverse((o) => {
      if (!o.isMesh) return;
      const info = meta.structures.find((s) => s.mesh_name === o.name);
      if (!info) return;
      if (info.kind === 'tooth') shadeToothGeometry(o.geometry, info.label);
      else o.geometry.computeVertexNormals();
      o.castShadow = info.kind === 'tooth' || info.kind === 'jaw';
      o.receiveShadow = info.kind === 'tooth' || info.kind === 'jaw' || info.kind === 'gum_illustrative';
      o.userData = { ...o.userData, label: info.label, kind: info.kind, fdi: info.kind === 'tooth' ? info.label : null };
      o.material = new THREE.MeshPhysicalMaterial({
        color: 0xffffff,
        vertexColors: info.kind === 'tooth',
        roughness: 0.22,
        metalness: 0,
        clearcoat: 0.72,
        clearcoatRoughness: 0.15,
        envMapIntensity: 0.95,
        sheen: 0.2,
        sheenRoughness: 0.4,
        sheenColor: new THREE.Color(0xfff7ea),
        side: THREE.DoubleSide,
      });
      meshes.push(o);
      if (info.kind === 'tooth') teeth.push(o);
    });
    teeth.sort((a, b) => a.userData.fdi - b.userData.fdi);

    previewToRender.set(...meta.preview_voxel_to_render.flat());
    renderToPreview.set(...meta.render_to_preview_voxel.flat());
    center = meta.tooth_center_render
      ? worldToVoxel(new THREE.Vector3(...meta.tooth_center_render))
      : meta.shape.map((s) => Math.floor(s / 2));

    const isAI = Boolean(meta.ai_inference);
    const isPrev = Boolean(meta.preview_only);
    const gumCheckbox = $('#gums');
    gumCheckbox.disabled = !isPrev && isAI && meta.illustrative_gingiva_requested === false;
    if (gumCheckbox.disabled) gumCheckbox.checked = false;
    const pill = $('#sourceInfo');
    pill.classList.toggle('is-preview', isPrev);
    $('#sourcePillText').textContent = isPrev
      ? 'CT mới · Preview 3D'
      : isAI
        ? 'AI 3D (TAPSeg+DS)'
        : 'Nhãn chuyên gia';
    $('.stage-badge').textContent = isPrev
      ? 'PREVIEW NGƯỠNG MÔ CỨNG · CHỜ GPU TÁCH RĂNG'
      : isAI
        ? 'TỪ AI INFERENCE · ĐÃ TỐI ƯU 3D'
        : 'TỪ NHÃN CHUYÊN GIA · CHƯA PHẢI AI';

    $('#realTooth').innerHTML = '<option value="">Toàn hàm</option>' +
      teeth.map((t) => `<option value="${t.userData.fdi}">Răng ${t.userData.fdi}</option>`).join('');
    $('#caseTitle').textContent = `${active.title}${teeth.length ? ` · ${teeth.length} răng` : ''}`;
    $('#caseSummary').textContent = `${meta.original_shape.join('×')} vox · ${meta.spacing_mm[0].toFixed(2)} mm · ${isPrev ? 'Upload 2D→3D' : isAI ? 'AI 3D (chưa kiểm định lâm sàng)' : 'ToothFairy3'}`;
    $('#selectionLabel').textContent = teeth.length ? 'Bấm một răng để đối chiếu 3 lát cắt' : 'Ca preview 3D — kéo xoay & soi 3 lát cắt CBCT';
    $('#stageTitle').textContent = active.title;
    $('#stageHint').textContent = teeth.length
      ? 'Kéo xoay · lăn phóng to · bấm răng để đồng bộ 3 lát cắt.'
      : 'Đã dựng ngay khối 3D mô cứng & 3 lát cắt CBCT.';
    $('#prepareKaggleBtn').hidden = !isPrev || runningGpuCaseId === active.id;

    // Default bone opacity higher for preview-only uploaded CT so user immediately sees the hard tissue clearly
    if (isPrev) $('#bone').value = '0.92';
    else if (Number($('#bone').value) > 0.85) $('#bone').value = '0.22';

    ready = true;
    buildSlices();
    updateMaterials();
    await restoreReview();
    fit('front');
    drawSlices();
    setLoading(false);
    const url = new URL(location.href);
    url.searchParams.set('case', active.id);
    window.history.replaceState(null, '', url);
  } catch (e) {
    console.error(e);
    setLoading(true, 'Không mở được ca: ' + e.message);
    loading = false;
    $('#realCase').disabled = false;
    toast('Lỗi mở ca. Có thể chọn ca khác.');
  }
}

function worldToVoxel(p) {
  const v = p.clone().applyMatrix4(renderToPreview);
  return [v.x, v.y, v.z].map((x, i) => Math.max(0, Math.min(meta.shape[i] - 1, Math.round(x))));
}
function voxelToWorld(v) {
  return new THREE.Vector3(...v).applyMatrix4(previewToRender);
}

function fit(mode = 'front') {
  if (!ready) return;
  const box = new THREE.Box3();
  const targets = teeth.length ? teeth : meshes;
  targets.forEach((t) => box.expandByObject(t));
  if (box.isEmpty()) return;
  const p = box.getCenter(new THREE.Vector3());
  const s = box.getSize(new THREE.Vector3());
  const side = mode==='side' || mode==='left';
  const w=side?s.z:s.x, h=mode==='top'?s.z:s.y, depth=side?s.x:mode==='top'?s.y:s.z;
  const field=Math.tan(THREE.MathUtils.degToRad(camera.fov/2));
  const d = meta?.preview_only ? depth/2+0.55*Math.max(h,w/Math.max(camera.aspect,0.1))/field : Math.max(s.x,s.y,s.z)*1.6;
  controls.maxDistance=Math.max(650,d*1.25);
  controls.target.copy(p);
  const offset =
    mode === 'side' ? new THREE.Vector3(d, 8, 0)
    : mode === 'left' ? new THREE.Vector3(-d, 8, 0)
    : mode === 'top' ? new THREE.Vector3(0, d, 0)
    : new THREE.Vector3(0, 5, -d);
  camera.position.copy(p).add(offset);
  controls.update();
}

function chooseTooth(num, point = null) {
  selected = teeth.find((t) => t.userData.fdi === +num) || null;
  $('#realTooth').value = selected ? selected.userData.fdi : '';
  const tag = meta?.ai_inference ? 'nhãn AI' : 'nhãn chuyên gia';
  if (selected) {
    const p = point || new THREE.Box3().setFromObject(selected).getCenter(new THREE.Vector3());
    center = worldToVoxel(p);
    $('#selectionLabel').textContent = `Răng ${num} · ${tag}`;
    $('#stageTitle').textContent = `Đang đối chiếu răng ${num}`;
    $('#stageHint').textContent = '3 lát cắt CBCT đã tự động nhảy đúng tâm răng này.';
  } else {
    $('#selectionLabel').textContent = `Toàn hàm · ${tag}`;
    $('#stageTitle').textContent = active.title;
  }
  updateMaterials();
  drawSlices();
}

function focusTooth() {
  if (!selected) return fit('front');
  const b = new THREE.Box3().setFromObject(selected);
  const p = b.getCenter(new THREE.Vector3());
  const s = b.getSize(new THREE.Vector3());
  const d = Math.max(34, s.y * 2.1);
  controls.target.copy(p);
  camera.position.copy(p).add(new THREE.Vector3(4, 5, -d));
  controls.update();
}

function colorFor(id) {
  const n = id >= 100 ? id - 100 : id;
  return new THREE.Color().setHSL((((n % 10) * 0.12 + Math.floor(n / 10) * 0.19) % 1), 0.4, 0.68);
}

function updateMaterials() {
  if (!ready) return;
  const showPulp = $('#pulp').checked;
  const boneAlpha = +$('#bone').value;
  const colorByTooth = $('#toothColors').checked;
  for (const o of meshes) {
    const k = o.userData.kind;
    const m = o.material;
    let alpha = 1, visible = true;
    if (k === 'tooth') {
      m.vertexColors = !colorByTooth;
      m.color.copy(colorByTooth ? colorFor(o.userData.label) : new THREE.Color('#ffffff'));
      m.needsUpdate = true;
      alpha = showPulp ? 0.2 : 1;
      m.roughness = showPulp ? 0.12 : 0.21;
      m.clearcoat = showPulp ? 0.9 : 0.74;
      m.clearcoatRoughness = 0.14;
      m.envMapIntensity = showPulp ? 1.1 : 0.96;
      m.emissive.set(selected === o ? 0x136a60 : 0);
      m.emissiveIntensity = selected === o ? 0.3 : 0;
    } else if (k === 'pulp') {
      m.color.set('#e05458');
      m.roughness = 0.28;
      m.clearcoat = 0.45;
      m.emissive.set('#4a0d12');
      m.emissiveIntensity = 0.42;
      visible = showPulp;
      alpha = 0.97;
    } else if (k === 'jaw') {
      m.color.set(meta?.preview_only ? '#e8dfd0' : '#d8c8ae');
      m.roughness = meta?.preview_only ? 0.38 : 0.52;
      m.clearcoat = meta?.preview_only ? 0.35 : 0.14;
      m.envMapIntensity = 0.6;
      m.emissive.set(0);
      alpha = boneAlpha;
      visible = alpha > 0.005;
    } else if (k === 'gum_illustrative') {
      m.color.set('#d97d87');
      m.roughness = 0.32;
      m.clearcoat = 0.52;
      m.clearcoatRoughness = 0.24;
      m.sheen = 0.35;
      m.sheenColor.set('#ffd2d7');
      m.envMapIntensity = 0.72;
      m.emissive.set(0);
      alpha = showPulp ? 0.26 : 1;
      visible = Boolean($('#gums')?.checked);
    } else if (k === 'canal') {
      m.color.set('#f6bc48');
      m.roughness = 0.26;
      m.clearcoat = 0.38;
      m.emissive.set('#4c2d00');
      m.emissiveIntensity = 0.4;
      visible = $('#others').checked;
      alpha = 0.96;
    } else if (k === 'restoration') {
      m.color.set('#c4d2d9');
      m.metalness = 0.6;
      m.roughness = 0.2;
      m.clearcoat = 0.65;
      visible = true;
    } else {
      m.color.set('#9ec2de');
      m.roughness = 0.5;
      m.clearcoat = 0.1;
      alpha = 0.12;
      visible = $('#others').checked;
    }
    o.visible = visible;
    m.opacity = alpha;
    m.transparent = alpha < 1;
    m.depthWrite = alpha === 1;
  }
}

// --- 3-Plane MPR + 2-Click mm Ruler ---
function buildSlices() {
  $('#mpr').innerHTML = planes.map((p, i) => `
    <div class="slice">
      <div class="slice-title"><b>${p.name}</b><span id="sliceCount${i}"></span></div>
      <canvas id="slice${i}" width="450" height="280" aria-label="Lát ${p.name}"></canvas>
      <div class="slice-slider">
        <span>Lát</span>
        <input id="sliceRange${i}" aria-label="Cuộn lát ${p.name}" type="range" min="0" max="${meta.shape[p.axis] - 1}">
      </div>
    </div>
  `).join('');

  planes.forEach((p, i) => {
    $('#sliceRange' + i).oninput = (e) => {
      center[p.axis] = +e.target.value;
      drawSlices();
    };
    $('#slice' + i).onclick = (e) => {
      const c = e.currentTarget;
      const r = c.getBoundingClientRect();
      const g = c.geom;
      const x = ((e.clientX - r.left) / r.width) * c.width;
      const y = ((e.clientY - r.top) / r.height) * c.height;
      if (!g || x < g.x || x > g.x + g.w || y < g.y || y > g.y + g.h) return;
      let uNorm = (x - g.x) / g.w;
      if (p.flip) uNorm = 1 - uNorm;
      const vNorm = 1 - (y - g.y) / g.h;
      const uVox = Math.max(0, Math.min(meta.shape[p.u] - 1, uNorm * meta.shape[p.u]));
      const vVox = Math.max(0, Math.min(meta.shape[p.v] - 1, vNorm * meta.shape[p.v]));

      if (rulerMode) {
        if (!ruler || ruler.planeIdx !== i || ruler.p2) {
          ruler = { planeIdx: i, sliceVal: center[p.axis], p1: [uVox, vVox], p2: null, mm: null };
          $('#rulerReadout').textContent = 'Bấm điểm thứ 2 trên cùng lát để đo mm…';
        } else {
          ruler.p2 = [uVox, vVox];
          const du = (ruler.p2[0] - ruler.p1[0]) * meta.preview_spacing_mm[p.u];
          const dv = (ruler.p2[1] - ruler.p1[1]) * meta.preview_spacing_mm[p.v];
          ruler.mm = Math.hypot(du, dv);
          $('#rulerReadout').textContent = `📏 ${ruler.mm.toFixed(1)} mm (tham khảo preview)`;
        }
        drawSlices();
        return;
      }

      center[p.u] = Math.floor(uVox);
      center[p.v] = Math.floor(vVox);
      drawSlices();
    };
  });
}

const idx3 = (x, y, z) => (x * meta.shape[1] + y) * meta.shape[2] + z;

function drawSlices() {
  if (!ready) return;
  const win = CT_WINDOWS[ctWindowKey] || CT_WINDOWS.standard;
  const lo = win.level - win.width / 2;

  planes.forEach((p, i) => {
    const cv = $('#slice' + i);
    const U = meta.shape[p.u], V = meta.shape[p.v];
    const temp = document.createElement('canvas');
    temp.width = U;
    temp.height = V;
    const ctx = temp.getContext('2d');
    const im = ctx.createImageData(U, V);
    const a = [...center];
    const showOverlay = $('#labelOverlay').checked;

    for (let y = 0; y < V; y++) {
      for (let x = 0; x < U; x++) {
        a[p.u] = p.flip ? U - 1 - x : x;
        a[p.v] = V - 1 - y;
        const at = idx3(a[0], a[1], a[2]);
        const value = Math.max(0, Math.min(255, ((volume[at] - lo) / win.width) * 255));
        const k = (y * U + x) * 4;
        im.data[k] = im.data[k + 1] = im.data[k + 2] = value;
        im.data[k + 3] = 255;
        const id = labels[at];
        if (showOverlay && id && (selected ? (id === selected.userData.fdi || id === selected.userData.fdi + 100) : ((id >= 11 && id <= 48) || id >= 111))) {
          const c = colorFor(id);
          im.data[k] = value * 0.7 + c.r * 255 * 0.3;
          im.data[k + 1] = value * 0.7 + c.g * 255 * 0.3;
          im.data[k + 2] = value * 0.7 + c.b * 255 * 0.3;
        }
      }
    }
    ctx.putImageData(im, 0, 0);

    const c = cv.getContext('2d');
    c.fillStyle = '#040a10';
    c.fillRect(0, 0, cv.width, cv.height);
    const scale = Math.min(cv.width / U, cv.height / V) * 0.92;
    const w = U * scale, h = V * scale;
    const ox = (cv.width - w) / 2, oy = (cv.height - h) / 2;
    cv.geom = { x: ox, y: oy, w, h };
    c.drawImage(temp, ox, oy, w, h);

    const toCanvas = (uVox, vVox) => {
      let u = uVox / Math.max(1, U - 1);
      if (p.flip) u = 1 - u;
      return [ox + u * w, oy + (1 - vVox / Math.max(1, V - 1)) * h];
    };

    // Crosshair
    const [xx, yy] = toCanvas(center[p.u], center[p.v]);
    c.strokeStyle = '#64d9d7a8';
    c.lineWidth = 1;
    c.beginPath();
    c.moveTo(xx, oy); c.lineTo(xx, oy + h);
    c.moveTo(ox, yy); c.lineTo(ox + w, yy);
    c.stroke();

    // Ruler overlay (pinpoint endpoints + open crosshair ticks so exact anatomy stays visible)
    if (ruler && ruler.planeIdx === i && ruler.sliceVal === center[p.axis]) {
      const drawPin = (px, py) => {
        c.fillStyle = '#ffd166';
        c.beginPath(); c.arc(px, py, 1.6, 0, Math.PI * 2); c.fill();
        c.strokeStyle = '#ffd166c8';
        c.lineWidth = 1;
        c.beginPath();
        c.moveTo(px - 5, py); c.lineTo(px - 2.5, py);
        c.moveTo(px + 2.5, py); c.lineTo(px + 5, py);
        c.moveTo(px, py - 5); c.lineTo(px, py - 2.5);
        c.moveTo(px, py + 2.5); c.lineTo(px, py + 5);
        c.stroke();
      };
      const [x1, y1] = toCanvas(ruler.p1[0], ruler.p1[1]);
      drawPin(x1, y1);
      if (ruler.p2) {
        const [x2, y2] = toCanvas(ruler.p2[0], ruler.p2[1]);
        c.strokeStyle = '#ffd166';
        c.lineWidth = 1.25;
        c.beginPath(); c.moveTo(x1, y1); c.lineTo(x2, y2); c.stroke();
        drawPin(x2, y2);
        c.fillStyle = '#08131ee0';
        c.fillRect((x1 + x2) / 2 - 28, (y1 + y2) / 2 - 18, 56, 17);
        c.fillStyle = '#ffe599';
        c.font = 'bold 12px Segoe UI';
        c.fillText(`${ruler.mm.toFixed(1)} mm`, (x1 + x2) / 2 - 23, (y1 + y2) / 2 - 5);
      }
    }

    c.fillStyle = '#a8e2d8';
    c.font = 'bold 13px Segoe UI';
    c.fillText(p.left, 8, cv.height / 2);
    c.fillText(p.right, cv.width - 20, cv.height / 2);
    c.fillText(p.top, cv.width / 2 - 4, 15);
    c.fillText(p.bottom, cv.width / 2 - 4, cv.height - 5);

    $('#sliceRange' + i).value = center[p.axis];
    $('#sliceCount' + i).textContent = `${center[p.axis] + 1}/${meta.shape[p.axis]}`;
  });

  cursor.position.copy(voxelToWorld(center));
  cursor.visible = true;
  $('#voxelPosition').textContent = `Tâm: ${center.join('·')} | ${meta.preview_spacing_mm[0].toFixed(1)}mm`;
}

// --- 3D Region Overlays & Doctor Review Cards ---
function anchor(f) {
  const t = teeth.find((t) => t.userData.fdi === f.tooth);
  if (!t) return null;
  t.updateWorldMatrix(true, false);
  return {
    point: new THREE.Vector3(...f.anchor_local).applyMatrix4(t.matrixWorld),
    normal: new THREE.Vector3(...f.normal_local).transformDirection(t.matrixWorld),
    radius: 1.9,
    ry: 1.7,
  };
}

function makeGrip(point, f, role) {
  const button = document.createElement('button');
  button.className = 'grip grip-' + role;
  button.dataset.findingId = f.id;
  button.dataset.dragRole = role;
  const title = role === 'move' ? 'Dịch' : role === 'resize' ? 'Đổi cỡ' : 'Xoay';
  button.setAttribute('aria-label', `${title} dấu răng ${f.tooth}`);
  button.title = title;
  button.textContent = role === 'move' ? '✥' : role === 'resize' ? '↔' : '↻';
  $('#grips').append(button);
  grips.push({ element: button, position: point.clone() });
}

function visibleFindings() {
  return $('#showAllModules').checked
    ? annotations
    : annotations.filter((f) => (f.module || 'caries') === activeModuleId);
}

function renderOverlay() {
  clearOverlay();
  if (!ready) return;
  for (const f of visibleFindings()) {
    if (f.status === 'rejected') continue;
    const a = anchor(f);
    if (!a) continue;
    const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), a.normal);
    const angle = (f.angle || 0) * Math.PI / 180;
    const rx = a.radius * (f.size || 1), ry = a.ry * (f.size || 1);
    const at = (v) => v.applyAxisAngle(new THREE.Vector3(0, 0, 1), angle).applyQuaternion(q).add(a.point);
    const pts = [];
    for (let i = 0; i <= 80; i++) {
      const t = (i / 80) * Math.PI * 2;
      pts.push(at(new THREE.Vector3(Math.cos(t) * rx, Math.sin(t) * ry, 0.13)));
    }
    const color = f.id === activeRegion ? 0xffcf8b : f.severity === 'urgent' ? 0xf08a8a : 0x76e2d1;
    const line = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineDashedMaterial({ color, dashSize: 0.4, gapSize: 0.22, depthTest: false })
    );
    line.computeLineDistances();
    line.renderOrder = 12;
    line.userData = { findingId: f.id, dragRole: 'move' };
    overlay.add(line);
    if (dragMode) {
      makeGrip(a.point.clone().addScaledVector(a.normal, 0.15), f, 'move');
      makeGrip(at(new THREE.Vector3(rx, 0, 0.15)), f, 'resize');
      makeGrip(at(new THREE.Vector3(0, ry + 0.9, 0.15)), f, 'rotate');
    }
  }
}

function renderRegions() {
  const wrap = $('#regions');
  wrap.replaceChildren();
  const list = visibleFindings();
  const mod = activeModule();
  const emptyBox = $('#emptyModuleBox');
  emptyBox.hidden = list.length > 0;
  if (!list.length) {
    const isNorm = Boolean(normalConfirmed[mod.id]);
    $('#emptyModuleText').textContent = isNorm
      ? `✓ Bác sĩ đã xác nhận không bất thường ở nhóm ${mod.name}.`
      : `Chưa có dấu tổn thương nào ở nhóm ${mod.name}.`;
    $('#confirmNormalBtn').textContent = isNorm ? '↺ Bỏ xác nhận bình thường' : `✓ Xác nhận không bất thường (${mod.short_name})`;
  }

  list.forEach((f, i) => {
    const modMeta = modules.find((m) => m.id === (f.module || 'caries')) || mod;
    const card = document.createElement('div');
    card.className = 'region-card' + (f.id === activeRegion ? ' is-active' : '') + (f.status === 'rejected' ? ' is-rejected' : '');

    const top = document.createElement('div');
    top.className = 'region-top';

    const jump = document.createElement('button');
    jump.type = 'button';
    jump.className = 'region-jump';
    jump.textContent = `${i + 1} · Răng ${f.tooth}`;
    const origin = document.createElement('span');
    origin.className = 'origin-tag';
    origin.textContent = f.origin === 'ai_suggestion' ? 'AI' : modMeta.short_name;
    jump.append(origin);
    jump.onclick = () => {
      activeRegion = f.id;
      const a = anchor(f);
      if (a) {
        chooseTooth(f.tooth, a.point);
        controls.target.copy(a.point);
        camera.position.copy(a.point).addScaledVector(a.normal, 36);
        controls.update();
      }
      renderRegions();
      renderOverlay();
    };

    const dec = document.createElement('div');
    dec.className = 'region-decisions';
    const btnOk = document.createElement('button');
    btnOk.type = 'button';
    btnOk.className = 'ok' + (f.status === 'confirmed' ? ' active' : '');
    btnOk.textContent = '✓ Duyệt';
    btnOk.onclick = () => { remember(); f.status = 'confirmed'; changed('Đã xác nhận dấu tổn thương.'); };

    const btnNo = document.createElement('button');
    btnNo.type = 'button';
    btnNo.className = 'no' + (f.status === 'rejected' ? ' active' : '');
    btnNo.textContent = '✕ Bỏ';
    btnNo.onclick = () => { remember(); f.status = f.status === 'rejected' ? 'confirmed' : 'rejected'; changed('Đã cập nhật trạng thái dấu.'); };

    const btnDel = document.createElement('button');
    btnDel.type = 'button';
    btnDel.textContent = '🗑';
    btnDel.title = 'Xóa dấu này';
    btnDel.onclick = () => { remember(); annotations = annotations.filter((x) => x.id !== f.id); changed('Đã xóa dấu.'); };

    dec.append(btnOk, btnNo, btnDel);
    top.append(jump, dec);

    const fields = document.createElement('div');
    fields.className = 'region-fields';
    const sev = document.createElement('select');
    sev.setAttribute('aria-label', 'Mức ưu tiên');
    sev.innerHTML = '<option value="watch">Theo dõi</option><option value="treat">Can thiệp</option><option value="urgent">Khẩn</option>';
    sev.value = f.severity || 'watch';
    sev.onchange = () => { remember(); f.severity = sev.value; changed(); };

    const note = document.createElement('input');
    note.placeholder = `Ghi chú ${modMeta.name.toLowerCase()}…`;
    note.maxLength = 240;
    note.value = f.note || '';
    note.onchange = () => { remember(); f.note = note.value; changed(); };

    fields.append(sev, note);
    card.append(top, fields);
    wrap.append(card);
  });
}

// --- Direct 3D Region Drag ---
let dragBefore = null;
installRegionDrag({
  canvas,
  gripLayer: $('#grips'),
  camera,
  controls,
  getTargets: () => overlay.children,
  getFindings: () => annotations,
  getTooth: (n) => teeth.find((t) => t.userData.fdi === n),
  getAnchor: anchor,
  getModule: () => 'surface',
  preview: (list) => { annotations = list; renderOverlay(); },
  commit: ({ id, patch }) => {
    const current = annotations.find((x) => x.id === id);
    if (!current) return;
    const after = copy(annotations);
    undoStack.push(dragBefore || snapshot());
    undoStack = undoStack.slice(-30);
    redoStack = [];
    const target = after.find((x) => x.id === id);
    Object.assign(target, patch);
    if (target.origin === 'ai_suggestion') target.status = 'edited';
    annotations = after;
    activeRegion = id;
    changed('Đã kéo sửa vùng 3D · chưa lưu.');
  },
});
window.addEventListener('dental-region-drag-state', (e) => {
  dragging = e.detail.active;
  if (dragging) dragBefore = snapshot();
  refreshButtons();
});

// Click tooth on 3D canvas
const ray = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let down = null;
canvas.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
canvas.addEventListener('pointerup', (e) => {
  if (!ready || !down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;
  const r = canvas.getBoundingClientRect();
  pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(pointer, camera);
  if (rulerMode) {
    const visibleTargets = meshes.filter((m) => m.visible && m.userData.kind !== 'pulp');
    const hit3d = ray.intersectObjects(visibleTargets)[0];
    if (!hit3d) return;
    if (!ruler3d || ruler3d.p2) {
      ruler3d = { p1: hit3d.point.clone(), p2: null, mm: null };
      $('#rulerReadout').textContent = '📏 3D: đã chọn điểm 1 — bấm điểm thứ 2 trên mô hình 3D…';
    } else {
      ruler3d.p2 = hit3d.point.clone();
      ruler3d.mm = ruler3d.p1.distanceTo(ruler3d.p2); // render coordinates are in exact mm!
      $('#rulerReadout').textContent = `📏 3D: ${ruler3d.mm.toFixed(1)} mm (khoảng cách trực tiếp trên 3D)`;
      toast(`Khoảng cách 3D: ${ruler3d.mm.toFixed(1)} mm`);
    }
    renderRuler3D();
    return;
  }
  const hit = ray.intersectObjects(teeth)[0];
  if (!hit) return;
  const tooth = hit.object;
  const normal = hit.face.normal.clone().transformDirection(tooth.matrixWorld);
  chooseTooth(tooth.userData.fdi, hit.point);
  if (addMode) {
    remember();
    const inverse = tooth.matrixWorld.clone().invert();
    const f = {
      id: crypto.randomUUID(),
      module: activeModuleId,
      tooth: tooth.userData.fdi,
      anchor_local: hit.point.clone().applyMatrix4(inverse).toArray(),
      normal_local: normal.transformDirection(inverse).toArray(),
      offset: [0, 0, 0],
      size: 1,
      angle: 0,
      severity: 'treat',
      note: '',
      origin: 'doctor_manual',
      status: 'confirmed',
    };
    delete normalConfirmed[activeModuleId];
    annotations.push(f);
    activeRegion = f.id;
    addMode = false;
    changed(`Đã đánh dấu (${activeModule().short_name}) trên răng ${f.tooth}.`);
    setDrag(true);
    toast(`Đã đánh dấu trên răng ${f.tooth}`);
  }
});

// --- Native <dialog> Modals + Modern Web Guidance Fallback ---
if (!('closedBy' in HTMLDialogElement.prototype)) {
  const outside = (e, d) => {
    const r = d.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  for (const dialog of document.querySelectorAll('dialog[closedby="any"]')) {
    let pressedOutside = false;
    dialog.addEventListener('pointerdown', (e) => { pressedOutside = outside(e, dialog); });
    dialog.addEventListener('pointerup', (e) => { if (pressedOutside && outside(e, dialog)) dialog.close(); });
  }
}

function switchUploadTab(which) {
  const isRaw = which === 'raw';
  $('#tabCtRaw').setAttribute('aria-selected', String(isRaw));
  $('#tabAiZip').setAttribute('aria-selected', String(!isRaw));
  $('#panelCtRaw').hidden = !isRaw;
  $('#panelAiZip').hidden = isRaw;
}

function inspectSelectedCtFiles(fileList) {
  if (uploadingCt) return;
  selectedCtFiles = Array.from(fileList || []);
  const info = $('#ctSelectionInfo');
  const btn = $('#startCtBuildBtn');
  $('#ctUploadResult').hidden = true;
  if (!selectedCtFiles.length) {
    info.textContent = 'Chưa chọn file nào.';
    info.className = 'selection-info';
    btn.disabled = true;
    return;
  }
  const hasBad2d = selectedCtFiles.some((f) => /\.(jpe?g|png|bmp|webp|tiff?)$/i.test(f.name));
  const niftis = selectedCtFiles.filter((f) => /\.nii(\.gz)?$/i.test(f.name));
  if (hasBad2d) {
    info.textContent = '✕ Phát hiện ảnh 2D thường (JPG/PNG) — hệ thống từ chối vì không thể dựng 3D thật.';
    info.className = 'selection-info err';
    btn.disabled = true;
    return;
  }
  if (niftis.length === 1 && selectedCtFiles.length === 1) {
    info.textContent = `✓ Đã chọn 1 file 3D NIfTI: ${niftis[0].name} (${(niftis[0].size / 1e6).toFixed(1)} MB) — Sẵn sàng dựng 3D.`;
    info.className = 'selection-info ok';
    btn.disabled = false;
    return;
  }
  if (niftis.length > 0) {
    info.textContent = '✕ Vui lòng chọn riêng 1 file .nii/.nii.gz hoặc chỉ chọn chuỗi file DICOM (.dcm).';
    info.className = 'selection-info err';
    btn.disabled = true;
    return;
  }
  const n = selectedCtFiles.length;
  if (n > 1 && n < 8) {
    info.textContent = `✕ Mới chọn ${n} lát 2D — cần tối thiểu 8 lát cắt DICOM liên tiếp (khuyến nghị ≥64 lát).`;
    info.className = 'selection-info err';
    btn.disabled = true;
  } else if (n === 1) {
    info.textContent = `⚠ Đã chọn 1 file (${selectedCtFiles[0].name}). Chỉ hợp lệ nếu là Multi-frame CBCT DICOM (≥8 lát bên trong).`;
    info.className = 'selection-info warn';
    btn.disabled = false;
  } else if (n < 64) {
    info.textContent = `⚠ Đã chọn ${n} lát 2D — đủ ngưỡng tối thiểu (≥8), dựng được 3D nhưng khuyến nghị ≥64 lát để sắc nét.`;
    info.className = 'selection-info warn';
    btn.disabled = false;
  } else {
    info.textContent = `✓ Đã chọn ${n} file lát cắt CT 2D — đạt chuẩn CBCT lâm sàng, sẵn sàng ghép 3D!`;
    info.className = 'selection-info ok';
    btn.disabled = false;
  }
}

async function refreshGpuStatus() {
  try {
    const r = await fetch('/api/gpu/status');
    if (r.ok) gpuStatus = await r.json();
  } catch {}
  const badge = $('#gpuStatusBadge');
  if (!badge) return;
  if (gpuStatus?.ready) {
    badge.textContent = `● Đã cấu hình GPU: ${gpuStatus.label}`;
    badge.className = 'gpu-badge ready';
  } else {
    badge.textContent = `○ ${gpuStatus?.label || 'Chưa kết nối GPU'} (chỉ dựng preview 3D mô cứng)`;
    badge.className = 'gpu-badge';
  }
}

const jobLabels = {running:'Đang xử lý',pausing:'Chờ tạm dừng',paused:'Đã tạm dừng',cancelling:'Đang hủy',cancelled:'Đã hủy',failed:'Lỗi',succeeded:'Hoàn tất'};
const jobActive = j => ['running','pausing','paused','cancelling'].includes(j.status);
const isGpu = j => j.job_type === 'full_3d_gpu_inference';
let pollingId = null, jobsBusy = false, jobsVersion = 0;
let pollCurrentGpuJob;
function duration(ms) {
  const seconds=Math.max(0,Math.floor(ms/1000));
  return Math.floor(seconds/60)+'p '+String(seconds%60).padStart(2,'0')+'s';
}
function jobDescription(j) {
  const s = j.summary || {};
  if (j.status === 'paused') return 'Đã tạm dừng local';
  if (j.status === 'pausing') return 'Chờ bước hiện tại kết thúc';
  if (j.status === 'failed') return j.error || s.message || 'Không hoàn tất';
  if (j.status==='running') {
    const since = Date.parse(s.stage_started_at || j.created_at);
    const elapsed = duration(Date.now()-since);
    const stale = Date.now()-Date.parse(s.updated_at || j.created_at);
    if (s.stage==='waiting_for_gpu') {
      const previous = s.message?.match(/[(]([0-9]+)p([0-9]+)s[)]/);
      const waited = previous ? duration((+previous[1]*60 + +previous[2])*1000 + stale) : s.queue_start_estimate ? duration(Date.now()-Date.parse(s.queue_start_estimate)) : elapsed;
      if (stale>90000) return 'Chưa có cập nhật '+duration(stale)+' · Kiểm tra Kaggle';
      return 'Chờ Kaggle cấp GPU · '+waited+' · Chưa chạy mô hình';
    }
    if (s.stage==='uploading_to_gpu') return 'Đang gửi CT lên Kaggle · '+elapsed;
    if (s.stage==='running_gpu_inference') return 'GPU đang chạy · '+elapsed;
    if (j.job_type==='upload_ct_to_3d') return (s.message || 'Đang ghép CT')+' · '+elapsed;
  }
  return s.message || jobLabels[j.status] || j.status;
}
async function actOnJob(j, action) {
  if (jobsBusy) return;
  const retry = action === 'retry';
  const watch = action === 'watchOutput';
  if (action === 'cancel' && !confirm('Hủy xử lý local cho '+j.case_id+'? CT và bản duyệt được giữ lại. Phiên cloud có thể vẫn chạy.')) return;
  if (retry && !confirm('Chuẩn bị notebook mới cho '+j.case_id+'? Nếu notebook cũ đã chạy hoặc có ZIP, dùng Nhận kết quả Run All.')) return;
  jobsBusy = true;
  ++jobsVersion;
  $('#jobsNotice').textContent = '';
  try {
    const r = await fetch(retry ? '/api/pipeline/trigger-full-3d' : '/api/jobs/'+encodeURIComponent(j.job_id)+(watch?'/watch-kaggle-output':'/control/'+action),
      retry ? {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({case_id:j.case_id,interactive:true,fast:Boolean(j.summary?.fast_preview)})} : {method:'POST'});
    const data = await r.json();
    if (!r.ok || !data.job_id) throw Error(data.detail || 'Không thực hiện được.');
    if (retry || watch || action === 'resume') startPollingGpuJob(data.job_id,j.case_id);
  } catch(e) { $('#jobsNotice').textContent = e.message; }
  finally { jobsBusy = false; refreshJobs(); }
}
function drawJobs(jobs) {
  const rows = $('#jobRows'), focused = document.activeElement?.dataset?.jobAction;
  const frag = document.createDocumentFragment();
  function add(parent, tag, label='') {
    const el = document.createElement(tag); el.textContent = label; parent.append(el); return el;
  }
  const seen = new Set();
  const history = document.createElement('details');
  history.open = Boolean(rows.querySelector('details[open]'));
  const title = add(history,'summary');
  for (const j of jobs) {
    const s = j.summary || {}, live = jobActive(j);
    const card = add(!live && isGpu(j) && seen.has(j.case_id) ? history : frag,'article'); card.className = 'job-'+j.status;
    const head = add(card,'header');
    add(head,'b',j.case_id || 'Hệ thống');
    add(head,'strong',live && s.stage==='waiting_for_gpu' && j.status==='running' ? 'Chờ GPU' : jobLabels[j.status] || j.status);
    const stamp = new Date(j.finished_at || s.updated_at || j.created_at);
    add(card,'small',(isGpu(j)?'Tách 3D':j.job_type==='upload_ct_to_3d'?'Ghép CT':j.job_type)+' · '+stamp.toLocaleString('vi-VN'));
    if (live) {
      const bar = add(card,'progress'); bar.max=100; bar.setAttribute('aria-label','Mốc xử lý');
    }
    add(card,'div',jobDescription(j));
    const metrics=s.import_summary?.runtime_metrics || s.runtime_metrics;
    const timings={tapseg_teeth:'Răng',tapseg_pulp:'Tủy',dental_segmentator:'Xương',viewer_build:'Dựng 3D'};
    const measured=metrics && Object.entries(timings).filter(([key])=>Number.isFinite(metrics[key]?.seconds));
    if (measured?.length) add(card,'small',measured.map(([key,label])=>label+' '+duration(metrics[key].seconds*1000)).join(' · '));
    if (Number.isFinite(s.download_seconds) && Number.isFinite(s.local_import_seconds)) {
      add(card,'small','Tải ZIP '+s.download_seconds.toFixed(1)+'s · Nhập '+s.local_import_seconds.toFixed(1)+'s');
    }
    const foot = add(card,'footer');
    function button(label,action) {
      const b=add(foot,'button',label); b.className='btn-sm'+(action==='cancel'?' stop-job':'');
      b.dataset.jobAction=j.job_id+action; b.onclick=()=>actOnJob(j,action);
    }
    if (isGpu(j)) {
      if (live && s.stage!=='staging_3d_viewer') {
        if (j.status==='running') button('Tạm dừng local','pause');
        if (['paused','pausing'].includes(j.status)) button('Tiếp tục','resume');
        button('Hủy local','cancel');
      } else if (!seen.has(j.case_id) && ['failed','cancelled'].includes(j.status)) button('Tạo notebook mới','retry');
      if (s.kernel_ref && s.dataset_ref && ['failed','cancelled'].includes(j.status)) button('Nhận kết quả Run All','watchOutput');
      seen.add(j.case_id);
      if (/^[a-zA-Z0-9_-]+[/][a-zA-Z0-9_-]+$/.test(s.kernel_ref)) {
        const editor=s.manual_watch || ['failed','cancelled'].includes(j.status);
        const link=add(foot,'a',editor?'Mở notebook · Run All ↗':'Xem Kaggle ↗');
        link.href='https://www.kaggle.com/code/'+s.kernel_ref+(editor?'/edit':'');
        link.target='_blank'; link.rel='noopener noreferrer';
      }
    }
  }
  if (!jobs.length) add(frag,'p','Chưa có tiến trình.');
  if (history.childElementCount>1) {
    title.textContent='Lịch sử các lần chạy trước ('+(history.childElementCount-1)+')';
    frag.append(history);
  }
  rows.replaceChildren(frag);
  if (focused) Array.from(rows.querySelectorAll('button')).find(b=>b.dataset.jobAction===focused)?.focus({preventScroll:true});
}
async function refreshJobs() {
  if (jobsBusy) return;
  const version=++jobsVersion;
  try {
    const r=await fetch('/api/jobs?limit=40',{cache:'no-store'});
    if (!r.ok) throw Error();
    const {jobs}=await r.json();
    if (version!==jobsVersion) return;
    jobs.forEach(updateKaggleHandoff);
    const live=jobs.filter(jobActive);
    const intake=live.find(j=>j.job_type==='upload_ct_to_3d' && j.case_id===uploadingCt?.caseId);
    if (intake?.summary?.message && uploadingCt.received) uploadingCt.message=intake.summary.message;
    $('#jobCount').textContent=live.length+(uploadingCt && !intake && !uploadingCt.done ? 1 : 0);
    if ($('#jobsNotice').textContent==='Không kết nối được máy chủ local.') $('#jobsNotice').textContent='';
    if ($('#jobsDialog').open) {
      if (uploadingCt && !intake && !uploadingCt.done) jobs.unshift({
        job_type:'upload_ct_to_3d',case_id:uploadingCt.caseId,status:'running',
        created_at:new Date(uploadingCt.started).toISOString(),summary:{message:uploadingCt.message}
      });
      drawJobs(jobs);
    }
    const gpu=live.find(j=>isGpu(j) && j.case_id===active?.id) || live.find(isGpu);
    if (!pollingId && gpu) startPollingGpuJob(gpu.job_id,gpu.case_id);
  } catch { $('#jobCount').textContent='?'; $('#jobsNotice').textContent='Không kết nối được máy chủ local.'; }
}
$('#jobsBtn').onclick=()=>{ $('#jobsDialog').showModal(); $('#jobsNotice').textContent=''; refreshJobs(); };
$('#refreshJobs').onclick=()=>{ $('#jobsNotice').textContent=''; refreshJobs(); };
setInterval(()=>{ if ($('#jobsDialog').open) refreshJobs(); },3000);
setInterval(()=>{ if (!$('#jobsDialog').open && !document.hidden) refreshJobs(); },15000);

function startPollingGpuJob(jobId, caseId) {
  pollingId = jobId;
  clearInterval(activeGpuJobTimer);
  runningGpuCaseId = caseId;
  if (active?.id === caseId) $('#prepareKaggleBtn').hidden=true;
  const pill = $('#gpuJobBanner');
  const txt = $('#gpuJobText');
  pill.hidden = false;
  txt.textContent = `Đang kiểm tra tiến trình ${caseId}…`;

  let fetching = false;
  const pollOnce = async () => {
    if (fetching || pollingId !== jobId) return;
    fetching = true;
    try {
      const r = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
      if (!r.ok) throw Error('status');
      const job = await r.json();
      if (pollingId !== jobId) return;
      const s = job.summary || {};
      updateKaggleHandoff(job);

      if (jobActive(job)) {
        txt.title = txt.textContent = `${caseId} · ${jobDescription(job)}`;
        return;
      }
      clearInterval(activeGpuJobTimer);
      activeGpuJobTimer = null;
      pollCurrentGpuJob = null;
      runningGpuCaseId = null; pollingId = null;
      pill.hidden = true;
      if (job.status === 'succeeded') {
        const targetId = s.staged_case_id || `AI_${caseId}`;
        toast(`✓ Đã tách xong full 3D (${targetId})! Đang tự động mở…`);
        // Do not discard the doctor's unsaved review when another case finishes.
        await reloadCasesCatalog(dirty ? active?.id : targetId, dirty);
      } else {
        if (active?.id === caseId) $('#prepareKaggleBtn').hidden=false;
        if (job.status === 'cancelled') return toast('Đã hủy local '+caseId);
        toast(`Lỗi chạy GPU ca ${caseId}: ${job.error || s.message || 'Không rõ'}`);
      }
    } catch { if (pollingId===jobId) txt.textContent=caseId+' · Chưa đọc được trạng thái, đang thử lại…'; } finally { fetching = false; }
  };
  pollCurrentGpuJob = pollOnce;
  pollOnce();
  activeGpuJobTimer = setInterval(pollOnce, 6000);
}

window.addEventListener('focus', () => {
  pollCurrentGpuJob?.();
  refreshJobs();
});

const kaggleHandoffs = new Map();

function reserveKaggleTab() {
  const tab = window.open('about:blank', '_blank');
  if (!tab) return null;
  tab.opener = null;
  tab.document.title = 'Đang chuẩn bị Kaggle';
  const heading = tab.document.createElement('h1');
  heading.textContent = 'Đang chuẩn bị notebook Kaggle';
  const note = tab.document.createElement('p');
  note.textContent = 'Tab này tự mở notebook khi phim đã sẵn sàng. Bạn có thể xem tiến trình ở tab Dental Studio.';
  tab.document.body.append(heading, note);
  return tab;
}

function updateKaggleHandoff(job) {
  if (!kaggleHandoffs.has(job.job_id)) return;
  const tab = kaggleHandoffs.get(job.job_id);
  if (!jobActive(job)) {
    kaggleHandoffs.delete(job.job_id);
    if (tab && !tab.closed) tab.close();
    return;
  }
  const summary = job.summary || {};
  if (summary.stage !== 'waiting_interactive_output' || summary.manual_watch !== true
      || !/^[a-zA-Z0-9_-]+[/]dental-worker-[a-f0-9]{32}$/.test(summary.kernel_ref || '')) return;
  kaggleHandoffs.delete(job.job_id);
  if (tab && !tab.closed) {
    tab.location.replace('https://www.kaggle.com/code/'+summary.kernel_ref+'/edit');
    toast('Notebook đã mở. Bấm Run All rồi quay lại app khi thấy Draft Session Running.');
  } else if (!$('#jobsDialog').open) {
    $('#jobsBtn').click();
  }
}

let uploadingCt = null, noticeTimer;
$('#ctDismiss').onclick=()=>{ $('#ctNotice').hidden=true; };
$('#gpuJobBanner').onclick=()=>$('#jobsBtn').click();
function showCtStatus(text, state='busy', percent=null) {
  const busy = state==='busy', error=state==='error';
  const out=$('#ctUploadResult'), notice=$('#ctNotice'), bar=$('#ctProgress');
  out.hidden=false;
  out.classList.toggle('err',error);
  out.textContent=text;
  notice.hidden=false;
  notice.classList.toggle('error',error);
  $('#ctMessage').textContent=text;
  $('#ctDismiss').hidden=busy;
  bar.hidden=!busy;
  if (percent==null) bar.removeAttribute('value'); else bar.value=percent;
  clearTimeout(noticeTimer);
  if (state==='ok') noticeTimer=setTimeout(()=>{ notice.hidden=true; },10000);
}
function paintCt() {
  const u=uploadingCt;
  if (!u) return;
  const time=duration(Date.now()-u.started);
  showCtStatus(u.caseId+' · '+u.message+' · '+time,'busy',u.percent);
  $('#startCtBuildBtn').textContent=u.received?'Đang xử lý · '+time:'Đang tải · '+(u.percent||0)+'%';
}
function postCt(form,u) {
  return new Promise((resolve,reject)=>{
    const xhr=new XMLHttpRequest();
    xhr.open('POST','/api/pipeline/upload-ct');
    xhr.responseType='json';
    xhr.upload.onprogress=e=>{
      if (!e.lengthComputable || u.received) return;
      u.percent=Math.floor(100*e.loaded/e.total);
      u.message='Tải vào máy · '+u.percent+'% ('+Math.round(e.loaded/1e6)+'/'+Math.round(e.total/1e6)+' MB)';
      paintCt();
    };
    xhr.upload.onload=()=>{
      u.received=true; u.percent=null;
      u.message='Đã gửi CT · Chờ máy ghép lát cắt và dựng 3D';
      paintCt(); refreshJobs();
    };
    xhr.onerror=xhr.onabort=()=>reject(Error('Mất kết nối local. Kiểm tra Tiến trình trước khi tải lại.'));
    xhr.onload=()=>{
      const d=xhr.response;
      if (xhr.status>=200 && xhr.status<300 && d?.result) resolve(d.result);
      else reject(Error(typeof d?.detail==='string'?d.detail:'Máy chủ trả lỗi '+xhr.status+'. Kiểm tra Tiến trình trước khi thử lại.'));
    };
    xhr.send(form);
  });
}
async function submitCtUpload() {
  const caseId=$('#uploadCaseId').value.trim();
  if (uploadingCt || !selectedCtFiles.length) return;
  if (!/^[A-Za-z0-9_-]{1,64}$/.test(caseId)) return showCtStatus('Nhập mã ca 1–64 ký tự, chỉ dùng chữ không dấu, số, - hoặc _.','error');
  if (runningGpuCaseId===caseId) return showCtStatus('Ca '+caseId+' đang xử lý. Xem Tiến trình hoặc nhập mã khác để gửi phim mới.','error');
  const runFull=$('#runFullAiCheck').checked, dialog=$('#uploadDialog');
  const kaggleTab=runFull ? reserveKaggleTab() : null;
  const fast=runFull && Boolean($('#fastPreviewCheck')?.checked);
  const u=uploadingCt={caseId, started:Date.now(),message:'Đang chuẩn bị tải CT',percent:0};
  const controls=['startCtBuildBtn','uploadCaseId','pickCtFilesBtn','pickCtFolderBtn','runFullAiCheck','fastPreviewCheck','tabAiZip'].map(id=>$('#'+id));
  controls.forEach(el=>el.disabled=true);
  $('#ctClose').textContent='Ẩn · tiếp tục xử lý';
  paintCt();
  $('#ctUploadResult').scrollIntoView({block:'nearest'});
  refreshJobs();
  const timer=setInterval(paintCt,1000);
  const poll=setInterval(()=>{ if (u.received && !u.done && !$('#jobsDialog').open) refreshJobs(); },2500);
  let res;
  try {
    const fd=new FormData();
    fd.append('case_id',caseId);
    fd.append('stage_to_viewer','true');
    fd.append('run_full_ai',String(runFull));
    fd.append('interactive',String(runFull));
    fd.append('fast',String(fast));
    for (const f of selectedCtFiles) fd.append('files',f,f.name);
    res=await postCt(fd,u);
    u.done=true;
    u.message='Đã dựng bản xem trước · Đang mở 3D';
    paintCt();
    if (res.ai_job_started && res.ai_job_id) {
      kaggleHandoffs.set(res.ai_job_id,kaggleTab);
      startPollingGpuJob(res.ai_job_id,res.case_id);
    } else if (kaggleTab && !kaggleTab.closed) {
      kaggleTab.close();
    }
    refreshJobs();
    if (dialog.open) dialog.close();
    const keep=dirty || loading;
    await reloadCasesCatalog(res.case_id,keep);
    const gpu=res.ai_job_started?' · Đang mở Kaggle để bấm Run All':(runFull?' · Chưa kết nối GPU':' · Không gửi GPU');
    const result=keep?'Đã thêm ca vào danh sách, giữ nguyên ca đang xem':ready && active?.id===res.case_id?'Đã mở bản xem trước 3D':'Đã nhập CT nhưng chưa mở được 3D';
    showCtStatus(caseId+' · '+result+gpu,keep || ready?'ok':'error');
    selectedCtFiles=[];
    $('#ctFilesInput').value=$('#ctFolderInput').value='';
    $('#ctSelectionInfo').textContent='Chưa chọn file nào.';
  } catch(e) {
    if (!res?.ai_job_started && kaggleTab && !kaggleTab.closed) kaggleTab.close();
    showCtStatus(caseId+' · '+(res?'Đã nhận CT nhưng chưa mở được bản xem trước. ':'')+e.message,'error');
  } finally {
    clearInterval(timer); clearInterval(poll);
    uploadingCt=null;
    controls.forEach(el=>el.disabled=false);
    $('#startCtBuildBtn').disabled=!selectedCtFiles.length;
    $('#startCtBuildBtn').textContent='Tải CT';
    $('#ctClose').textContent='Đóng';
    refreshJobs();
  }
}

async function submitZipUpload() {
  if (!selectedZipFile) return;
  const btn = $('#startZipImportBtn');
  const out = $('#zipUploadResult');
  btn.disabled = true;
  btn.textContent = 'Đang kiểm tra & nạp gói 3D…';
  out.hidden = false;
  out.className = 'upload-result';
  out.textContent = `Đang nạp ${selectedZipFile.name}…`;
  try {
    const fd = new FormData();
    fd.append('file', selectedZipFile, selectedZipFile.name);
    fd.append('stage_to_viewer', 'true');
    const r = await fetch('/api/pipeline/upload-zip', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) {
      out.className = 'upload-result err';
      out.textContent = d.detail || 'Gói ZIP không hợp lệ.';
      return;
    }
    const targetId = d.result?.staged_case_id || d.result?.case_id;
    out.textContent = `✓ Đã nạp xong gói AI 3D (${targetId}). Đang mở trên màn hình…`;
    await reloadCasesCatalog(targetId);
    setTimeout(() => $('#uploadDialog').close(), 800);
  } catch {
    out.className = 'upload-result err';
    out.textContent = 'Lỗi kết nối backend khi nạp gói ZIP.';
  } finally {
    btn.disabled = false;
    btn.textContent = 'Nạp gói AI 3D & Mở xem';
  }
}

function openInfoDialog() {
  const body = $('#infoDialogBody');
  const isAI = Boolean(meta?.ai_inference);
  const isPrev = Boolean(meta?.preview_only);
  body.innerHTML = `
    <p><b>Ca đang mở:</b> ${active?.title || '—'} (<code>${active?.id || ''}</code>)</p>
    <p><b>Nguồn dữ liệu:</b> ${meta?.source || '—'}</p>
    <p><b>Nguồn nhãn 3D:</b> ${meta?.label_source || '—'}</p>
    <p><b>Kích thước &amp; độ phân giải:</b> ${meta?.original_shape?.join(' × ') || '—'} voxel · ${meta?.spacing_mm?.map((x) => x.toFixed(2)).join(' × ') || '—'} mm</p>
    <div class="rule-banner">
      <strong>Giới hạn an toàn bắt buộc:</strong>
      <ul>
        <li>Hệ thống hiện ở giai đoạn nghiên cứu (<code>clinical_use: false</code>); mọi gợi ý AI và thước đo preview chỉ hỗ trợ bác sĩ đối chiếu, không tự kết luận chẩn đoán/điều trị.</li>
        <li>Lớp <b>Nướu minh họa</b> được ước lượng từ biên chân răng &amp; xương ổ răng để dễ quan sát, không phải phân đoạn mô mềm từ CBCT.</li>
        <li>${isPrev ? 'Ca này mới dựng bề mặt mô cứng theo ngưỡng HU; cần đẩy file NIfTI lên GPU (TAPSeg + DentalSegmentator) để tách riêng từng răng FDI và tủy.' : isAI ? 'Nhãn răng FDI do AI suy luận cần bác sĩ kiểm tra lại (nhất là răng mất/mọc lệch hoặc răng bọc mão).' : 'Ca đối chiếu ToothFairy3 v02 (CC BY-NC-SA 4.0) dùng nhãn chuyên gia có sẵn, không có nhãn bệnh lý.'}</li>
      </ul>
    </div>
  `;
  $('#infoDialog').showModal();
}

async function reloadCasesCatalog(selectCaseId = null, preserveReview = false) {
  let data;
  try {
    const r = await fetch('/api/cases');
    if (r.ok) data = await r.json();
  } catch {}
  if (!data) {
    const r = await fetch('assets/real-cbct/cases.json');
    if (!r.ok) throw Error('cases.json');
    data = await r.json();
  }
  cases = data.cases || [];
  const requested = selectCaseId || new URLSearchParams(location.search).get('case');
  const nextId = cases.some((c) => c.id === requested) ? requested : cases[0]?.id;
  if (preserveReview && active?.id) {
    $('#caseCurrent').textContent = active.title || active.id;
    return;
  }
  if (nextId) await loadCase(nextId);
  else {
    setLoading(true,'Chưa có ca. Tải CT mới hoặc khôi phục từ Thùng rác.');
    loading=false;
    $('#realCase').disabled=false;
    $('#caseCurrent').textContent='Chọn ca';
  }
}

// --- Event Wiring ---
const PAGE_SIZE=8;
let casePage=0, allCases=[], editTarget=null, savingCase=false;
const caseKind=c=>c.preview_only?'preview':c.id.startsWith('AI_')?'ai':'expert';
const caseWords=s=>String(s).normalize('NFD').replace(/[\u0300-\u036f]/g,'').toLowerCase().replace(/đ/g,'d').replace(/[^a-z0-9]/g,'');
function caseResults(items,filter,keyword,page) {
  const q=caseWords(keyword);
  const matches=items.filter(c=>{
    if (filter==='trash' ? !c.deleted_at : c.deleted_at) return false;
    if (!['all','trash'].includes(filter) && caseKind(c)!==filter) return false;
    return !q || caseWords(c.title).includes(q) || caseWords(c.id).includes(q);
  });
  const total=matches.length, pages=Math.max(1,Math.ceil(total/PAGE_SIZE));
  page=Math.max(0,Math.min(page,pages-1));
  return {total,pages,page,rows:matches.slice(page*PAGE_SIZE,(page+1)*PAGE_SIZE)};
}
function drawCases() {
  const {total,pages,page,rows}=caseResults(allCases,$('#caseFilter').value,$('#caseSearch').value,casePage);
  casePage=page;
  $('#caseCount').textContent=total?((page*PAGE_SIZE+1)+'–'+(page*PAGE_SIZE+rows.length)+' / '+total+' ca'):'0 ca';
  $('#casePage').textContent=(page+1)+' / '+pages;
  $('#casePrev').disabled=!page;
  $('#caseNext').disabled=page>=pages-1;
  const box=$('#caseRows');
  box.replaceChildren(); box.scrollTop=0;
  if (!rows.length) {
    const empty=document.createElement('p');
    empty.textContent=$('#caseSearch').value?'Không tìm thấy ca phù hợp.':'Không có ca trong mục này.';
    box.append(empty);
  }
  for (const c of rows) {
    const row=document.createElement('div');
    row.className='case-row'+(active?.id===c.id?' current':'');
    const add=(text,fn,cls='btn-sm')=>{
      const b=document.createElement('button');
      b.className=cls; b.textContent=text; b.onclick=fn; row.append(b); return b;
    };
    const open=add(c.title,async()=>{
      if (loading) return;
      $('#caseDialog').close();
      if (active?.id!==c.id || !ready) await loadCase(c.id);
    },'open-case');
    open.disabled=!!c.deleted_at;
    const detail=document.createElement('small');
    detail.textContent=[c.id,{preview:'Xem trước',ai:'AI 3D',expert:'Nhãn chuyên gia'}[caseKind(c)],c.teeth?c.teeth+' răng':'',c.server_reviews?.versions?'Có bản lưu':'',active?.id===c.id?'Đang mở':''].filter(Boolean).join(' · ');
    open.append(detail);
    if (c.deleted_at) add('Khôi phục',()=>editCase(c,'restore'));
    else {
      add('Sửa tên',()=>editCase(c,'rename'));
      add('Xóa',()=>editCase(c,'delete'),'btn-sm trash-case');
    }
    box.append(row);
  }
}
async function readCaseList() {
  const r=await fetch('/api/cases?include_deleted=true',{cache:'no-store'});
  if(!r.ok) throw Error('Không tải được danh sách ca.');
  allCases=(await r.json()).cases;
  cases=allCases.filter(c=>!c.deleted_at);
  drawCases();
}
$('#realCase').onclick=async()=>{
  $('#caseSearch').value=''; $('#caseFilter').value='all'; casePage=0;
  $('#caseAlert').textContent=''; $('#caseRows').textContent='Đang tải danh sách…';
  $('#caseDialog').showModal(); $('#caseSearch').focus();
  try { await readCaseList(); }
  catch { allCases=cases; drawCases(); $('#caseAlert').textContent='Đang hiển thị danh sách có sẵn. Kiểm tra kết nối local.'; }
};
$('#caseSearch').oninput=$('#caseFilter').onchange=()=>{casePage=0;drawCases();};
$('#casePrev').onclick=()=>{casePage--;drawCases();};
$('#caseNext').onclick=()=>{casePage++;drawCases();};
function editCase(c,action) {
  if (savingCase) return;
  editTarget={c,action};
  const removing=action==='delete', renaming=action==='rename';
  if (removing && c.id===active?.id && dirty) {
    $('#caseAlert').textContent='Hãy lưu nháp ca đang mở trước khi xóa.'; return;
  }
  $('#editTitle').textContent=(renaming?'Sửa tên ca ':removing?'Xóa ca ':'Khôi phục ca ')+c.id+'?';
  $('#editHelp').textContent=renaming?'Đổi tên hiển thị, giữ nguyên mã ca và bản duyệt.':
    c.title+(removing?' sẽ được chuyển vào Thùng rác. CT và bản duyệt vẫn được giữ để khôi phục.':' sẽ trở lại danh sách ca.');
  $('#editCaseTitle').hidden=!renaming;
  $('#editCaseTitle').value=c.title;
  $('#editCaseTitle').required=renaming;
  $('#editConfirm').textContent=renaming?'Lưu tên':removing?'Xác nhận xóa':'Khôi phục';
  $('#editConfirm').classList.toggle('danger',removing);
  $('#editError').textContent='';
  $('#caseEdit').showModal();
  if (renaming) $('#editCaseTitle').select(); else $('#editCancel').focus();
}
$('#editCancel').onclick=()=>$('#caseEdit').close();
$('#caseEditForm').onsubmit=async e=>{
  e.preventDefault();
  if (savingCase || !editTarget) return;
  const {c,action}=editTarget;
  savingCase=true; $('#editConfirm').disabled=true;
  try {
    const r=await fetch('/api/cases/'+encodeURIComponent(c.id)+'/manage',{method:'POST',
      headers:{'Content-Type':'application/json'},body:JSON.stringify({action,title:$('#editCaseTitle').value.trim(),confirm_id:c.id})});
    const data=await r.json();
    if(!r.ok) throw Error(data.detail || 'Không cập nhật được ca.');
    $('#caseEdit').close();
    $('#caseAlert').textContent='';
    await readCaseList();
    if (action==='delete' && active?.id===c.id) {
      if (!cases.length) { location.reload(); return; }
      await loadCase(cases[0].id);
    } else if (action==='rename' && active?.id===c.id) {
      active.title=cases.find(x=>x.id===c.id).title;
      $('#caseCurrent').textContent=$('#stageTitle').textContent=active.title;
      $('#caseTitle').textContent=active.title+(teeth.length?' · '+teeth.length+' răng':'');
    } else if (action==='restore' && !active) await loadCase(c.id);
    drawCases();
  } catch(err) {
    $($('#caseEdit').open?'#editError':'#caseAlert').textContent=err.message;
  } finally { savingCase=false; $('#editConfirm').disabled=false; }
};
$('#realTooth').onchange = (e) => chooseTooth(e.target.value);
$('#focusTooth').onclick = focusTooth;
$('#front').onclick = () => fit('front');
$('#side').onclick = () => fit('side');
$('#leftSide').onclick = () => fit('left');
$('#top').onclick = () => fit('top');
for (const id of ['bone', 'gums', 'pulp', 'toothColors', 'others']) $('#' + id).oninput = updateMaterials;
$('#labelOverlay').onchange = drawSlices;
$('#ctWindow').onchange = (e) => { ctWindowKey = e.target.value; drawSlices(); };
$('#rulerToggle').onclick = () => {
  rulerMode = !rulerMode;
  if (!rulerMode) {
    ruler = null;
    ruler3d = null;
    clearRuler3D();
    $('#rulerReadout').textContent = 'Preview · không dùng đo lâm sàng';
  } else {
    $('#rulerReadout').textContent = 'Bấm 2 điểm trên 3D hoặc trên 1 lát cắt để đo mm…';
  }
  refreshButtons();
  drawSlices();
};
$('#showAllModules').onchange = () => { renderRegions(); renderOverlay(); };
$('#runAiBtn').onclick = runAiAnalysis;
$('#extractRoiBtn').onclick = runExtractRois;

$('#addRegion').onclick = () => {
  if (!ready || !teeth.length) return toast('Ca này chưa có nhãn tách từng răng.');
  setDrag(false);
  addMode = !addMode;
  refreshButtons();
  $('#dragStatus').textContent = addMode
    ? `Bấm trực tiếp lên vị trí răng 3D để đặt dấu (${activeModule().name}).`
    : 'Đã hủy chế độ đặt dấu.';
};
$('#directEdit').onclick = () => {
  if (!annotations.length) return toast('Hãy thêm ít nhất một dấu trên răng trước.');
  addMode = false;
  setDrag(!dragMode);
};
$('#confirmNormalBtn').onclick = () => {
  remember();
  const id = activeModuleId;
  normalConfirmed[id] = !normalConfirmed[id];
  changed(normalConfirmed[id] ? `Đã xác nhận không bất thường (${activeModule().short_name}).` : 'Đã bỏ xác nhận bình thường.');
};
$('#undo').onclick = () => historyStep(false);
$('#redo').onclick = () => historyStep(true);
$('#caseNotes').oninput = () => { summaryNote = $('#caseNotes').value; dirty = true; updateReviewBadge(); };
$('#saveDraftBtn').onclick = () => saveReview(false);
$('#finalizeBtn').onclick = () => saveReview(true);
$('#toggleHistoryBtn').onclick = () => { $('#historyBox').hidden = !$('#historyBox').hidden; };
$('#exportReal').onclick = () => {
  if (!ready) return;
  summaryNote = $('#caseNotes').value;
  const a = document.createElement('a');
  const url = URL.createObjectURL(new Blob([JSON.stringify(buildReviewRecord(reviewComplete), null, 2)], { type: 'application/json' }));
  a.href = url;
  a.download = `${active.id}-clinical-review.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
$('#sourceInfo').onclick = openInfoDialog;

// Upload modal & GPU setup wiring
$('#openUploadBtn').onclick = async () => {
  if (!uploadingCt) $('#ctUploadResult').hidden = true;
  $('#zipUploadResult').hidden = true;
  $('#uploadDialog').showModal();
  await refreshGpuStatus();
  $('#gpuSetupBox').hidden = Boolean(gpuStatus?.ready);
};
$('#toggleGpuSetupBtn').onclick = () => { $('#gpuSetupBox').hidden = !$('#gpuSetupBox').hidden; };
$('#saveKaggleBtn').onclick = async () => {
  const username = ($('#kaggleUserInput').value || '').trim();
  const key = ($('#kaggleKeyInput').value || '').trim();
  if (!username || !key) return toast('Nhập đủ Kaggle username và API token/key.');
  const r = await fetch('/api/gpu/configure-kaggle', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, key }),
  });
  const d = await r.json();
  if (!r.ok) return toast(d.detail || 'Lỗi lưu cấu hình GPU.');
  $('#kaggleKeyInput').value = '';
  await refreshGpuStatus();
  $('#gpuSetupBox').hidden = true;
  toast('✓ Đã kết nối Kaggle GPU ngầm! Giờ tải CT lên sẽ tự dựng full 3D.');
};
$('#pickKaggleJsonBtn').onclick = () => $('#kaggleJsonInput').click();
$('#kaggleJsonInput').onchange = async (e) => {
  const f = e.target.files?.[0];
  if (!f) return;
  const fd = new FormData();
  fd.append('file', f, f.name);
  const r = await fetch('/api/gpu/configure-kaggle-file', { method: 'POST', body: fd });
  const d = await r.json();
  if (!r.ok) return toast(d.detail || 'File kaggle.json không hợp lệ.');
  await refreshGpuStatus();
  $('#gpuSetupBox').hidden = true;
  toast(`✓ Đã kết nối GPU (${d.username})!`);
};
async function prepareExistingCase() {
  const caseId=active?.id;
  if (!active) return;
  const kaggleTab=reserveKaggleTab();
  await refreshGpuStatus();
  if (!gpuStatus?.ready) {
    if (kaggleTab && !kaggleTab.closed) kaggleTab.close();
    $('#gpuSetupBox').hidden = false;
    $('#uploadDialog').showModal();
    toast('Cấu hình GPU 1 lần rồi bấm chạy lại nhé.');
    return;
  }
  try {
    const r = await fetch('/api/pipeline/trigger-full-3d', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({case_id:caseId, interactive:true, fast:$('#fastPreviewCheck').checked}),
    });
    const d = await r.json();
    if (!r.ok || !d.job_id) throw Error(d.detail || 'Chưa chuẩn bị được notebook Kaggle.');
    kaggleHandoffs.set(d.job_id,kaggleTab);
    startPollingGpuJob(d.job_id,caseId);
    toast('Đang chuẩn bị notebook Kaggle…');
  } catch (error) {
    if (kaggleTab && !kaggleTab.closed) kaggleTab.close();
    toast(error.message);
  }
}
$('#prepareKaggleBtn').onclick=prepareExistingCase;

$('#tabCtRaw').onclick = () => switchUploadTab('raw');
$('#tabAiZip').onclick = () => switchUploadTab('zip');
$('#pickCtFilesBtn').onclick = () => $('#ctFilesInput').click();
$('#pickCtFolderBtn').onclick = () => $('#ctFolderInput').click();
$('#ctFilesInput').onchange = (e) => inspectSelectedCtFiles(e.target.files);
$('#ctFolderInput').onchange = (e) => inspectSelectedCtFiles(e.target.files);
$('#startCtBuildBtn').onclick = submitCtUpload;

const ctDrop = $('#ctDropZone');
ctDrop.ondragover = (e) => { e.preventDefault(); ctDrop.classList.add('over'); };
ctDrop.ondragleave = () => ctDrop.classList.remove('over');
ctDrop.ondrop = (e) => { e.preventDefault(); ctDrop.classList.remove('over'); inspectSelectedCtFiles(e.dataTransfer.files); };

$('#pickZipBtn').onclick = () => $('#zipFileInput').click();
const setZipFile = (f) => {
  selectedZipFile = f || null;
  $('#zipUploadResult').hidden = true;
  $('#zipSelectionInfo').textContent = selectedZipFile
    ? `✓ Đã chọn: ${selectedZipFile.name} (${(selectedZipFile.size / 1e6).toFixed(1)} MB)`
    : 'Chưa chọn file .zip nào.';
  $('#zipSelectionInfo').className = 'selection-info' + (selectedZipFile ? ' ok' : '');
  $('#startZipImportBtn').disabled = !selectedZipFile;
};
$('#zipFileInput').onchange = (e) => setZipFile(e.target.files[0]);
const zipDrop = $('#zipDropZone');
zipDrop.ondragover = (e) => { e.preventDefault(); zipDrop.classList.add('over'); };
zipDrop.ondragleave = () => zipDrop.classList.remove('over');
zipDrop.ondrop = (e) => { e.preventDefault(); zipDrop.classList.remove('over'); setZipFile(e.dataTransfer.files[0]); };
$('#startZipImportBtn').onclick = submitZipUpload;

window.addEventListener('beforeunload', (e) => {
  if (dirty) { e.preventDefault(); e.returnValue = ''; }
});
window.addEventListener('keydown', (e) => {
  if (e.target.closest?.('input,textarea,select,[contenteditable="true"]')) return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
    e.preventDefault();
    historyStep(e.shiftKey);
  }
});

// --- Render Loop ---
const projected = new THREE.Vector3();
function frame() {
  requestAnimationFrame(frame);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (w && h) {
    const s = renderer.getSize(new THREE.Vector2());
    if (s.x !== w || s.y !== h) {
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }
    controls.update();
    renderer.render(scene, camera);
    for (const g of grips) {
      projected.copy(g.position).project(camera);
      const x = (projected.x * 0.5 + 0.5) * w;
      const y = (-projected.y * 0.5 + 0.5) * h;
      g.element.hidden = projected.z > 1 || projected.z < -1 || x < 12 || x > w - 12 || y < 40 || y > h - 65;
      g.element.style.left = x + 'px';
      g.element.style.top = y + 'px';
    }
  }
}
frame();

// --- Boot ---
(async () => {
  try {
    const rm = await fetch('/api/modules');
    if (rm.ok) {
      const md = await rm.json();
      if (Array.isArray(md.modules) && md.modules.length) modules = md.modules;
    }
  } catch {}
  selectModule(modules[0].id);
  refreshGpuStatus();
  try {
    await reloadCasesCatalog();
    refreshJobs();
  } catch (e) {
    console.error(e);
    setLoading(true, 'Không tìm thấy dữ liệu ca. Hãy chạy bằng python run_local.py.');
  }
})();
