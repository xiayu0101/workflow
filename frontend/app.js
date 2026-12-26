/* WF 可视化编排前端：纯原生 JS，无第三方依赖。支持多条 Pipeline 并行。 */
const state = { types: [], pipelines: [], activeId: null };

/* 现有交互代码仍使用 state.nodes / edges / selected / running / idSeq，
   这里把它们代理到当前激活的流水线，避免大面积改动。 */
function active() {
  return state.pipelines.find(p => p.id === state.activeId) || state.pipelines[0] || null;
}
Object.defineProperties(state, {
  nodes: {
    get: () => active() ? active().nodes : [],
    set: v => { if (active()) active().nodes = v; },
  },
  edges: {
    get: () => active() ? active().edges : [],
    set: v => { if (active()) active().edges = v; },
  },
  selected: {
    get: () => active() ? active().selected : null,
    set: v => { if (active()) active().selected = v; },
  },
  running: {
    get: () => active() ? active().running : false,
    set: v => { if (active()) active().running = v; },
  },
  idSeq: {
    get: () => active() ? active().idSeq : 1,
    set: v => { if (active()) active().idSeq = v; },
  },
});

const $ = (s) => document.querySelector(s);
const canvas = $('#canvas'), layer = $('#nodes-layer'), svg = $('#edges');
let typeMap = {}, dragging = null, linking = null;
const previews = new Map();     // pipelineId -> Map(channel -> WebSocket)
const previewEls = new Map();   // key(pid|channel) -> DOM 元素集合
const zoomImgs = new Map();     // 放大视图下 key -> <img>/<video>
let zoomHud = null;             // 单路放大视图底部的流参数浮层
const zoomLabels = new Map();   // 全屏网格下 key -> 参数文字节点
const mseState = new Map();     // key -> MediaSource 状态（H.264 通道）
let lastGridKeys = '';          // 上次渲染放大网格时的通道集合，避免定时体检反复重建 DOM
let zoomMode = null;            // null | 'one' | 'grid'
let zoomOneKey = null;
/* 实时画面管理：通道探测（帧计数是否在涨）+ 显示选择（自动跟随有画面 / 手动勾选） */
const liveProbe = new Map();    // key -> { frames, fps, growing, at, sig, running }
const LIVE_PREF_KEY = 'wf-live-pref';
const livePref = (() => {
  try {
    const o = JSON.parse(window.localStorage.getItem(LIVE_PREF_KEY) || 'null');
    if (o && typeof o === 'object') {
      return { auto: o.auto !== false, picks: (o.picks && typeof o.picks === 'object') ? o.picks : {} };
    }
  } catch (e) {}
  return { auto: true, picks: {} };
})();
function saveLivePref() { try { window.localStorage.setItem(LIVE_PREF_KEY, JSON.stringify(livePref)); } catch (e) {} }

function toast(msg) {
  const el = document.createElement('div'); el.className = 'toast'; el.textContent = msg;
  document.body.appendChild(el); setTimeout(() => el.remove(), 2000);
}
function nodeType(id) { return typeMap[id] || { label: id, category: 'base', params: [] }; }
function nodeById(id) { return state.nodes.find(n => n.id === id); }
function firstDisplayNode() { return state.nodes.find(n => n.type === 'WebDisplay'); }
function keyOf(pid, ch) { return pid + '|' + ch; }

/* 节点坐标由前端编排使用，随配置一起持久化；后端只读取 id/type/params，多余字段会被忽略。 */
function finite(v, fallback) { return Number.isFinite(v) ? v : fallback; }
function nodePos(n, i) {
  return { x: finite(n.x, 60 + (i % 3) * 230), y: finite(n.y, 60 + Math.floor(i / 3) * 150) };
}
/* 服务端配置可能来自旧版本（无 x/y），优先沿用内存坐标，否则按序自动排布，避免全堆在左上角。 */
function normalizeNodes(nodes, prevNodes) {
  const prev = new Map((prevNodes || []).map(n => [n.id, n]));
  let missing = false;
  nodes.forEach((n, i) => {
    if (Number.isFinite(n.x) && Number.isFinite(n.y)) return;
    missing = true;
    const p = prev.get(n.id);
    if (p && Number.isFinite(p.x) && Number.isFinite(p.y)) { n.x = p.x; n.y = p.y; }
    else { const d = nodePos({}, i); n.x = d.x; n.y = d.y; }
  });
  return missing;
}
function configOf(p) {
  if (!p) return { nodes: [], edges: [] };
  return {
    nodes: p.nodes.map((n, i) => {
      const d = nodePos(n, i);
      return { id: n.id, type: n.type, params: n.params, x: d.x, y: d.y };
    }),
    edges: p.edges,
  };
}
async function saveConfig(p) {
  if (!p) return;
  await api(`/api/pipelines/${encodeURIComponent(p.id)}`, {
    method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(configOf(p)),
  });
}

/* ---------- 节点库 ---------- */
async function loadTypes() {
  const r = await fetch('/api/node_types'); const data = await r.json();
  state.types = data.types; typeMap = {};
  data.types.forEach(t => typeMap[t.type] = t);
  const lib = $('#node-library'); lib.innerHTML = '';
  const cats = { source: '输入', algorithm: '算法', logic: '逻辑', sink: '输出', base: '基础' };
  Object.keys(cats).forEach(cat => {
    const items = data.types.filter(t => t.category === cat);
    if (!items.length) return;
    const h = document.createElement('div');
    h.className = 'hint'; h.style.margin = '8px 0 4px'; h.textContent = cats[cat];
    lib.appendChild(h);
    items.forEach(t => {
      const d = document.createElement('div'); d.className = 'lib-item'; d.draggable = true;
      d.dataset.type = t.type;
      d.innerHTML = `<div class="t">${t.label}</div><div class="c cat-${cat}">${t.type}</div>`;
      d.addEventListener('dragstart', e => e.dataTransfer.setData('text/plain', t.type));
      lib.appendChild(d);
    });
  });
}

/* ---------- 画布交互 ---------- */
canvas.addEventListener('dragover', e => e.preventDefault());
canvas.addEventListener('drop', e => {
  e.preventDefault();
  const type = e.dataTransfer.getData('text/plain'); if (!type) return;
  const rect = canvas.getBoundingClientRect();
  addNode(type, e.clientX - rect.left - 85, e.clientY - rect.top - 20);
});

function addNode(type, x, y) {
  const t = nodeType(type);
  const params = {};
  (t.params || []).forEach(p => params[p.name] = p.default);
  const id = `${type}_${state.idSeq++}`;
  state.nodes.push({ id, type, params, x, y });
  render(); selectNode(id);
}
function removeNode(id) {
  state.nodes = state.nodes.filter(n => n.id !== id);
  state.edges = state.edges.filter(e => e[0] !== id && e[1] !== id);
  if (state.selected === id) state.selected = null;
  render();
}

function render() {
  layer.innerHTML = ''; svg.innerHTML = '';
  state.nodes.forEach((n, i) => {
    const t = nodeType(n.type);
    const pos = nodePos(n, i);
    const el = document.createElement('div'); el.className = 'node' + (state.selected === n.id ? ' selected' : '');
    el.style.left = pos.x + 'px'; el.style.top = pos.y + 'px'; el.dataset.id = n.id;
    const modeTag = (n.type === 'WebDisplay' || n.type === 'WebDisplayH264')
      ? ` · ${(n.params && n.params.mode === 'h264' || n.type === 'WebDisplayH264') ? 'H.264' : 'JPEG'}` : '';
    el.innerHTML = `<div class="hd"><span>${t.label}${modeTag}</span><span class="del" title="删除">×</span></div>
      <div class="bd">${n.id}</div>
      <div class="port in" title="输入"></div><div class="port out" title="输出"></div>`;
    layer.appendChild(el);
    el.querySelector('.del').onclick = (ev) => { ev.stopPropagation(); removeNode(n.id); };
    el.querySelector('.port.out').onmousedown = (ev) => { ev.stopPropagation(); linking = { from: n.id }; };
    el.querySelector('.port.in').onmouseup = (ev) => {
      ev.stopPropagation();
      if (linking && linking.from !== n.id) {
        if (!state.edges.some(e => e[0] === linking.from && e[1] === n.id))
          state.edges.push([linking.from, n.id]);
        linking = null; render();
      }
    };
    el.onmousedown = (ev) => {
      if (ev.target.classList.contains('port') || ev.target.classList.contains('del')) return;
      selectNode(n.id);
      const pos = nodePos(n, state.nodes.indexOf(n));
      dragging = { id: n.id, sx: ev.clientX, sy: ev.clientY, ox: pos.x, oy: pos.y };
      ev.preventDefault();
    };
  });
  drawEdges();
  if (state.selected) renderParams();
}
function drawEdges() {
  svg.innerHTML = '';
  state.edges.forEach(([a, b], idx) => {
    const na = nodeById(a), nb = nodeById(b); if (!na || !nb) return;
    const x1 = na.x + 170, y1 = na.y + 26, x2 = nb.x, y2 = nb.y + 26;
    const mx = (x1 + x2) / 2;
    const d = `M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`;
    const p = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    p.setAttribute('d', d);
    p.setAttribute('fill', 'none'); p.setAttribute('stroke', '#2b5aed'); p.setAttribute('stroke-width', '2');
    svg.appendChild(p);
    // 透明加宽热区：悬停高亮，点击删除该连线
    const hit = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    hit.setAttribute('d', d);
    hit.setAttribute('fill', 'none'); hit.setAttribute('stroke', 'transparent');
    hit.setAttribute('stroke-width', '12'); hit.setAttribute('class', 'edge-hit');
    const tip = document.createElementNS('http://www.w3.org/2000/svg', 'title');
    tip.textContent = '点击删除连线'; hit.appendChild(tip);
    hit.onmouseenter = () => { p.setAttribute('stroke', '#f53f3f'); p.setAttribute('stroke-width', '3'); };
    hit.onmouseleave = () => { p.setAttribute('stroke', '#2b5aed'); p.setAttribute('stroke-width', '2'); };
    hit.onclick = (ev) => { ev.stopPropagation(); state.edges.splice(idx, 1); render(); toast('连线已删除'); };
    svg.appendChild(hit);
  });
}
document.addEventListener('mousemove', e => {
  if (!dragging) return;
  const n = nodeById(dragging.id); if (!n) return;
  n.x = dragging.ox + e.clientX - dragging.sx;
  n.y = dragging.oy + e.clientY - dragging.sy;
  // 只更新被拖节点与连线，避免重建整棵 DOM 导致拖拽中断
  const el = [...layer.children].find(c => c.dataset.id === n.id);
  if (el) { el.style.left = n.x + 'px'; el.style.top = n.y + 'px'; }
  drawEdges();
});
document.addEventListener('mouseup', () => {
  // 拖动结束即写回坐标，刷新页面或新建工作流后位置不丢失
  if (dragging) { dragging = null; saveConfig(active()); }
  dragging = null; linking = null;
});

/* ---------- 参数面板 ---------- */
function selectNode(id) {
  state.selected = id;
  render();
}
function renderParams() {
  const n = nodeById(state.selected); if (!n) return;
  const t = nodeType(n.type);
  const area = $('#params-area');
  const visible = (t.params || []).filter(p => !p.when || Object.entries(p.when).every(([k, v]) => {
    const def = (t.params || []).find(x => x.name === k);
    const cur = n.params[k] ?? (def ? def.default : '');
    return Array.isArray(v) ? v.includes(cur) : cur === v;
  }));
  area.innerHTML = `<div class="params-row"><label>节点 ID</label><input type="text" id="p-id" value="${n.id}"></div>` +
    visible.map(p => {
      const v = n.params[p.name] ?? p.default;
      if (p.type === 'select') return `<div class="params-row"><label>${p.label}</label><select data-p="${p.name}">${p.options.map(o => `<option ${o === v ? 'selected' : ''}>${o}</option>`).join('')}</select></div>`;
      if (p.type === 'bool') return `<div class="params-row"><label><input type="checkbox" data-p="${p.name}" ${v ? 'checked' : ''}> ${p.label}</label></div>`;
      if (p.picker === 'model') return `<div class="params-row"><label>${p.label}</label><div class="pick-line"><input type="text" class="pick-ro" data-p="${p.name}" value="${v ?? ''}" readonly placeholder="点击「选择…」从本地目录挑选" title="点击选择模型文件"><button type="button" class="pick-btn" data-pick="model">选择…</button></div></div>`;
      return `<div class="params-row"><label>${p.label}</label><input type="${p.type === 'number' ? 'number' : 'text'}" data-p="${p.name}" value="${v ?? ''}"></div>`;
    }).join('') + `<button id="p-apply" style="padding:7px 14px;background:#2b5aed;color:#fff;border:0;border-radius:5px;cursor:pointer">应用参数</button>`;
  const readForm = () => area.querySelectorAll('[data-p]').forEach(el => {
    n.params[el.dataset.p] = el.type === 'checkbox' ? el.checked : (el.type === 'number' ? Number(el.value) : el.value);
  });
  // 任意 select 变更都立即重排参数（如 WebDisplay 的「显示方式」、ObjectTracker 的「跟踪算法」）
  area.querySelectorAll('select[data-p]').forEach(sel => {
    sel.onchange = () => { readForm(); renderParams(); };
  });
  // 所有 picker=model 的参数（目标检测的模型路径、目标跟踪的 ReID 模型等）共用目录选择器
  area.querySelectorAll('[data-pick="model"]').forEach(btn => {
    const inputEl = btn.closest('.pick-line').querySelector('input[data-p]');
    if (!inputEl) return;
    const open = () => openModelPicker(inputEl.value.trim(), (path) => {
      inputEl.value = path;
      readForm();
    });
    btn.onclick = open;
    inputEl.onclick = open;
    inputEl.onkeydown = e => e.preventDefault();
  });
  $('#p-apply').onclick = async () => {
    const oldId = n.id;
    const newId = $('#p-id').value.trim() || oldId;
    readForm();
    if (newId !== oldId) {
      if (nodeById(newId)) { toast('ID 已存在'); return; }
      n.id = newId;
      state.edges = state.edges.map(e => [e[0] === oldId ? newId : e[0], e[1] === oldId ? newId : e[1]]);
      if (state.selected === oldId) state.selected = newId;
    }
    render();
    await saveConfig(active());
    await poll();
    toast(state.running ? '参数已应用，流水线已自动生效' : '参数已应用');
  };
}

/* ---------- 本地模型文件选择器（纯点击，无需输入路径） ---------- */
function openModelPicker(initialPath, onPick) {
  const old = document.getElementById('model-picker');
  if (old) old.remove();
  const ov = document.createElement('div');
  ov.id = 'model-picker'; ov.className = 'mp-overlay';
  ov.innerHTML = `<div class="mp-box">
    <div class="mp-head"><span>选择本地模型文件</span><button type="button" class="mp-close">✕</button></div>
    <div class="mp-shortcuts"></div>
    <div class="mp-bar"><button type="button" class="mp-up">↑ 上级</button><div class="mp-crumbs"></div></div>
    <div class="mp-list"></div>
    <div class="mp-foot">仅列出 .onnx / .mnn / .pt / .engine / .pth / .xml；点击文件夹进入，点击模型文件即可选中</div>
  </div>`;
  document.body.appendChild(ov);
  const listEl = ov.querySelector('.mp-list');
  const scEl = ov.querySelector('.mp-shortcuts');
  const crumbEl = ov.querySelector('.mp-crumbs');
  const upBtn = ov.querySelector('.mp-up');
  const close = () => ov.remove();
  ov.querySelector('.mp-close').onclick = close;
  ov.onclick = e => { if (e.target === ov) close(); };
  document.addEventListener('keydown', function esc(e) {
    if (!document.getElementById('model-picker')) { document.removeEventListener('keydown', esc); return; }
    if (e.key === 'Escape') { close(); document.removeEventListener('keydown', esc); }
  });
  let curParent = null;

  async function load(d) {
    try {
      let r = await fetch('/api/models?dir=' + encodeURIComponent(d || ''));
      let data = await r.json();
      if (!data.ok && d) { r = await fetch('/api/models?dir='); data = await r.json(); }
      if (!data.ok) { listEl.textContent = data.error || '无法读取目录'; return; }
      curParent = data.parent || null;
      upBtn.disabled = !curParent;

      // 快捷入口
      scEl.innerHTML = '';
      (data.shortcuts || []).forEach(s => {
        const b = document.createElement('button'); b.type = 'button'; b.className = 'mp-chip';
        b.textContent = s.name; b.onclick = () => load(s.path); scEl.appendChild(b);
      });

      // 面包屑：逐级可点
      crumbEl.innerHTML = '';
      const crumbs = data.crumbs || [];
      crumbs.forEach((c, i) => {
        if (i > 0) {
          const sep = document.createElement('span'); sep.className = 'mp-sep'; sep.textContent = '›';
          crumbEl.appendChild(sep);
        }
        const b = document.createElement('button'); b.type = 'button'; b.className = 'mp-crumb';
        if (i === crumbs.length - 1) b.classList.add('cur');
        b.textContent = c.name; b.title = c.path;
        b.onclick = () => load(c.path);
        crumbEl.appendChild(b);
      });

      // 目录与文件列表
      listEl.innerHTML = '';
      if (curParent) {
        const row = document.createElement('div'); row.className = 'mp-item mp-dir-item';
        row.textContent = '📁 .. （上级目录）'; row.onclick = () => load(curParent);
        listEl.appendChild(row);
      }
      (data.dirs || []).forEach(item => {
        const row = document.createElement('div'); row.className = 'mp-item mp-dir-item';
        row.textContent = '📁 ' + item.name; row.onclick = () => load(item.path);
        listEl.appendChild(row);
      });
      (data.files || []).forEach(item => {
        const row = document.createElement('div'); row.className = 'mp-item';
        const name = document.createElement('span'); name.className = 'mp-name'; name.textContent = item.name;
        const tag = document.createElement('span'); tag.className = 'mp-ext'; tag.textContent = item.ext.toUpperCase();
        const sz = document.createElement('span'); sz.className = 'mp-size'; sz.textContent = item.size + ' MB';
        row.append(name, tag, sz);
        row.onclick = () => { onPick(item.path); close(); };
        listEl.appendChild(row);
      });
      if (!(data.dirs || []).length && !(data.files || []).length) {
        const empty = document.createElement('div'); empty.className = 'mp-empty';
        empty.textContent = '该目录没有模型文件，可点击上方「上级」或快捷入口切换'; listEl.appendChild(empty);
      }
    } catch (e) { listEl.textContent = '读取目录失败: ' + e.message; }
  }
  upBtn.onclick = () => { if (curParent) load(curParent); };
  let start = '';
  if (initialPath) {
    const i = Math.max(initialPath.lastIndexOf('/'), initialPath.lastIndexOf('\\'));
    if (i > 0) start = initialPath.slice(0, i);
  }
  load(start);
}

/* ---------- 多条流水线标签页 ---------- */
function renderTabs() {
  const tabs = $('#pipeline-tabs'); if (!tabs) return;
  tabs.innerHTML = '';
  state.pipelines.forEach(p => {
    const el = document.createElement('div');
    el.className = 'tab' + (p.id === state.activeId ? ' active' : '');
    el.innerHTML = `<span class="dot ${p.running ? 'on' : ''}"></span><span class="name"></span>` +
      `<button class="tab-run" title="${p.running ? '停止' : '启动'}">${p.running ? '■' : '▶'}</button>` +
      `<button class="tab-del" title="删除">×</button>`;
    el.querySelector('.name').textContent = p.name;
    el.onclick = (ev) => { if (!ev.target.closest('button')) switchPipeline(p.id); };
    el.querySelector('.name').ondblclick = (ev) => {
      ev.stopPropagation();
      const name = prompt('重命名流水线', p.name);
      if (name && name.trim()) renamePipeline(p.id, name.trim());
    };
    el.querySelector('.tab-run').onclick = async (ev) => {
      ev.stopPropagation();
      if (p.running) await stopPipeline(p.id); else await startPipeline(p.id);
    };
    el.querySelector('.tab-del').onclick = async (ev) => {
      ev.stopPropagation(); await deletePipeline(p.id);
    };
    tabs.appendChild(el);
  });
}
function switchPipeline(id) {
  state.activeId = id;
  render(); renderTabs(); updateStatus(); syncPreviews(); poll();
}
async function refreshPipelines(preserveSelection = true) {
  const data = await api('/api/pipelines');
  const prevById = new Map(state.pipelines.map(p => [p.id, p]));
  const needSave = [];
  state.pipelines = (data.pipelines || []).map(p => {
    const nodes = (p.config && p.config.nodes) || [];
    const edges = (p.config && p.config.edges) || [];
    const prev = prevById.get(p.id);
    if (normalizeNodes(nodes, prev && prev.nodes)) needSave.push(p.id);
    let idSeq = nodes.length + 1;
    nodes.forEach(n => {
      const m = /_(\d+)$/.exec(n.id || '');
      if (m) idSeq = Math.max(idSeq, Number(m[1]) + 1);
    });
    return {
      id: p.id, name: p.name, nodes, edges, clone_of: p.clone_of || '',
      selected: preserveSelection ? ((prev && prev.selected) ?? null) : null,
      idSeq, running: !!p.running,
      channels: p.channels || [], status: p.status || { nodes: [] },
    };
  });
  const dataActive = data.active;
  state.activeId = state.pipelines.some(p => p.id === dataActive)
    ? dataActive : (state.pipelines[0] ? state.pipelines[0].id : null);
  updateLiveProbe();
  render(); renderTabs(); updateStatus(); syncPreviews();
  // 旧配置缺少坐标时立即补写，避免下次加载又堆叠
  for (const pid of needSave) {
    const p = state.pipelines.find(x => x.id === pid);
    if (p) await saveConfig(p);
  }
}
async function newPipeline() {
  const data = await api('/api/pipelines', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name: `工作流 ${state.pipelines.length + 1}` }),
  });
  if (data.ok) { await refreshPipelines(false); toast('已新建工作流'); }
}
async function clonePipeline() {
  const p = active(); if (!p) return;
  const data = await api(`/api/pipelines/${encodeURIComponent(p.id)}/clone`, { method: 'POST' });
  if (data.ok) { await refreshPipelines(false); toast('已复制工作流'); }
}
async function deletePipeline(id) {
  if (!confirm('删除这条工作流？')) return;
  const data = await api(`/api/pipelines/${encodeURIComponent(id)}`, { method: 'DELETE' });
  if (data.ok) { await refreshPipelines(false); toast('已删除'); }
}
async function renamePipeline(id, name) {
  await api(`/api/pipelines/${encodeURIComponent(id)}/rename`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name }),
  });
  await refreshPipelines();
}

/* ---------- 多路实时画面 ---------- */
const retryTimers = new Map();   // key -> 断线重连定时器
function isDead(ws) { return !!ws && typeof ws.readyState === 'number' && ws.readyState >= 2; }
function collectChannels() {
  const out = [];
  state.pipelines.forEach(p => {
    const chans = p.channels && p.channels.length ? p.channels :
      p.nodes.filter(n => n.type === 'WebDisplay' || n.type === 'WebDisplayH264')
        .map(n => ({ node: n.id, channel: `${p.id}::${(n.params && n.params.channel) || n.id}` }));
    chans.forEach(c => {
      const n = p.nodes.find(x => x.id === c.node);
      const codec = c.codec || ((n && (n.type === 'WebDisplayH264'
        || (n.params && n.params.mode === 'h264'))) ? 'h264' : 'jpeg');
      const sam3 = (p.nodes || []).find(x => x.type === 'Sam3Segmenter');
      const yoloe = (p.nodes || []).find(x => x.type === 'YoloESegmenter');
      out.push({ pid: p.id, name: p.name, node: c.node, channel: c.channel, codec,
                 sam3Node: sam3 ? sam3.id : '',
                 yoloeNode: yoloe ? yoloe.id : '' });
    });
  });
  // 当前激活工作流的画面排在最前，其余保持不变（多路同时显示仍保留）
  out.sort((a, b) => (a.pid === state.activeId ? 0 : 1) - (b.pid === state.activeId ? 0 : 1));
  return out;
}
/* 自动探测哪些通道真的有画面：看后端每个 WebDisplay 节点的帧计数有没有在涨（2s 一次采样），
   卡片已连上的通道再叠加「最近 3s 内真的收到帧」这一硬证据。同一份 status 对象只采样一次。 */
function updateLiveProbe() {
  const now = Date.now();
  const seen = new Set();
  collectChannels().forEach(w => {
    const key = keyOf(w.pid, w.channel);
    seen.add(key);
    const p = state.pipelines.find(x => x.id === w.pid);
    if (!p) return;
    const rec = liveProbe.get(key) || { frames: null, fps: 0, growing: false, at: 0, sig: null, running: null };
    if (rec.sig === p.status && rec.running === p.running) return;
    const st = p.status && p.status.nodes && p.status.nodes.find(n => n.name === w.node);
    const frames = st ? Number(st.frames) || 0 : 0;
    const dt = rec.at ? Math.max(0.2, (now - rec.at) / 1000) : 0;
    const reset = rec.frames === null || frames < rec.frames;        // 首次采样或流水线重启后计数清零
    rec.growing = p.running && (reset ? frames > 0 : frames > rec.frames);
    rec.fps = (!reset && rec.growing && dt > 0) ? (frames - rec.frames) / dt : 0;
    rec.frames = frames; rec.at = now; rec.sig = p.status; rec.running = p.running;
    liveProbe.set(key, rec);
  });
  for (const k of [...liveProbe.keys()]) if (!seen.has(k)) liveProbe.delete(k);
}
function forgetProbe(pid) {
  for (const k of [...liveProbe.keys()]) if (k.startsWith(pid + '|')) liveProbe.delete(k);
}
/* 通道状态：live=真的有画面 / idle=流水线在跑但没出新帧 / stopped=流水线未运行 */
function liveStateOf(w) {
  const p = state.pipelines.find(x => x.id === w.pid);
  if (!p || !p.running) return 'stopped';            // 先看运行状态：停止后残留的最后一帧不算「有画面」
  const key = keyOf(w.pid, w.channel);
  const els = previewEls.get(key);
  if (els && els.lastFrameAt && Date.now() - els.lastFrameAt < 3000) return 'live';
  const rec = liveProbe.get(key);
  return rec && rec.growing ? 'live' : 'idle';
}
/* 是否显示该通道：用户显式勾选优先；否则自动模式下跟随「有画面」 */
function liveShowing(w) {
  const pick = livePref.picks[keyOf(w.pid, w.channel)];
  if (pick === true) return true;
  if (pick === false) return false;
  return livePref.auto && liveStateOf(w) === 'live';
}
let liveBarSig = '';
function renderLiveBar(all) {
  const bar = $('#live-bar'); if (!bar) return;
  bar.hidden = !all.length;
  const counts = { live: 0, idle: 0, stopped: 0 };
  const nameCount = {};
  all.forEach(w => { nameCount[w.pid] = (nameCount[w.pid] || 0) + 1; });
  const items = all.map(w => {
    const st = liveStateOf(w);
    counts[st] = (counts[st] || 0) + 1;
    return { w, st, key: keyOf(w.pid, w.channel), name: nameCount[w.pid] > 1 ? `${w.name}·${w.node}` : w.name, on: liveShowing(w) };
  });
  const sum = $('#live-summary');
  if (sum) {
    sum.innerHTML = all.length
      ? `探测到 <b>${counts.live}</b> 路有画面` +
        (counts.idle ? ` · ${counts.idle} 路无画面` : '') +
        (counts.stopped ? ` · ${counts.stopped} 路已停止` : '') +
        ` · 正在显示 ${items.filter(i => i.on).length} 路`
      : '';
  }
  const auto = $('#live-auto'); if (auto) auto.checked = !!livePref.auto;
  const sig = items.map(i => `${i.key}:${i.st}:${i.on ? 1 : 0}:${i.name}`).join('|');
  if (sig === liveBarSig) return;
  liveBarSig = sig;
  const list = $('#live-list'); if (!list) return;
  list.innerHTML = '';
  items.forEach(it => {
    const lab = document.createElement('label');
    lab.className = `live-chip ${it.st}${it.on ? ' on' : ''}`;
    const stText = it.st === 'live' ? '有画面' : it.st === 'idle' ? '无画面' : '已停止';
    lab.title = `${it.w.channel} · ${it.st === 'live' ? '有画面（帧在持续增长）' : it.st === 'idle' ? '流水线在运行但没有新帧' : '流水线未运行'} · 点击${it.on ? '隐藏' : '显示'}`;
    const cb = document.createElement('input'); cb.type = 'checkbox'; cb.checked = it.on;
    cb.onchange = () => { livePref.picks[it.key] = cb.checked; saveLivePref(); syncPreviews(); };
    const dot = document.createElement('span'); dot.className = 'live-dot';
    const nm = document.createElement('span'); nm.className = 'live-name'; nm.textContent = it.name;
    const st = document.createElement('span'); st.className = 'live-st'; st.textContent = stText;
    lab.append(cb, dot, nm, st);
    list.appendChild(lab);
  });
}
/* ---------- H.264 / MSE（分片 MP4: ftyp+moov 初始化段 + 每帧 moof+mdat） ---------- */
function isInitSeg(buf) {
  const u8 = new Uint8Array(buf);
  return u8.length >= 12 && u8[4] === 102 && u8[5] === 116 && u8[6] === 121 && u8[7] === 112; // 'ftyp'
}
/* 该分片是否含 IDR 关键帧：fMP4 里样本是 AVCC 格式（4 字节长度前缀），不是 Annex-B 起始码，
   需定位 mdat 后逐个 NAL 看类型（5 = IDR 切片）。中途接入或丢分片后从关键帧开始喂才不会花屏。 */
function fragHasKeyframe(buf) {
  const u8 = new Uint8Array(buf);
  let p = -1;
  for (let i = 4; i + 8 <= u8.length; i++) {
    if (u8[i] === 0x6d && u8[i + 1] === 0x64 && u8[i + 2] === 0x61 && u8[i + 3] === 0x74) { p = i; break; }
  }
  if (p < 0) return false;
  const large = p >= 4 && u8[p - 4] === 1;       // mdat 的 size 字段为 1 表示 64 位 largesize
  let o = p + 4 + (large ? 8 : 0);
  const end = u8.length;
  while (o + 4 <= end) {
    const len = ((u8[o] << 24) | (u8[o + 1] << 16) | (u8[o + 2] << 8) | u8[o + 3]) >>> 0;
    if (len <= 0 || o + 4 + len > end) break;
    if ((u8[o + 4] & 0x1f) === 5) return true;
    o += 4 + len;
  }
  return false;
}
function h264CodecFromInit(buf) {
  const u8 = new Uint8Array(buf);
  for (let i = 0; i + 8 < u8.length; i++) {
    if (u8[i] === 97 && u8[i + 1] === 118 && u8[i + 2] === 99 && u8[i + 3] === 67) { // 'avcC'
      const o = i + 4;
      const hex = n => n.toString(16).padStart(2, '0');
      return `avc1.${hex(u8[o + 1])}${hex(u8[o + 2])}${hex(u8[o + 3])}`;
    }
  }
  return 'avc1.42E01E';
}
function flushMse(st) {
  if (!st.sb || st.sb.updating || !st.queue.length) return;
  try { st.sb.appendBuffer(st.queue.shift()); }
  catch (e) {
    // 分片被拒（配额/时间轴错误等）：丢掉积压，等下一个关键帧重新接上，绝不继续喂缺参考帧的数据
    st.queue.length = 0; st.needKey = true;
    console.warn('MSE appendBuffer', e);
  }
}
/* 丢弃很久以前的旧缓冲：长时间开着页面时 MSE 缓冲会无限增长（~70KB/s，一小时 250MB），
   撞上浏览器配额后 appendBuffer 开始报错、画面花屏/冻结。缓冲总长超过 15s 才批量清一次，
   播放头之前保留 5s（供追帧回退），这样每 ~10s 才触发一次 remove，避免频繁打断播放。 */
const MSE_KEEP_TOTAL = 15;
const MSE_KEEP_BEHIND = 5;
function trimMse(st) {
  const v = st.els && st.els.video, sb = st.sb;
  if (!v || !sb || sb.updating || !sb.buffered || !sb.buffered.length) return;
  try {
    const start = sb.buffered.start(0);
    const end = sb.buffered.end(sb.buffered.length - 1);
    if (end - start <= MSE_KEEP_TOTAL) return;
    const cutoff = Math.min((v.currentTime || 0) - MSE_KEEP_BEHIND, end - 3);
    if (cutoff > start + 2) sb.remove(start, cutoff);
  } catch (e) {}
}
/* 直播边缘追帧：播放头若落后已缓冲末尾太多（启动缓冲、后台标签节流等），跳到最新帧附近，
   否则会一直保持 0.5~1s 的固定显示延迟。 */
const LIVE_TARGET_LAG = 0.035;  // 追帧后落在缓冲末尾前约 1 帧处
const LIVE_MAX_LAG = 0.12;      // 超过 3 帧落后就追帧：任何卡顿/切后台造成的积压都会立刻压回 ~40ms，不会停在 200ms
const LIVE_FORCE_LAG = 0.06;    // 从后台/编排视图切回时必须压到的落后量
function catchUpLive(els, force) {
  const v = els && els.video;
  if (!v || v.readyState < 2 || !v.buffered || !v.buffered.length) return;
  try {
    const last = v.buffered.length - 1;
    const start = v.buffered.start(last);
    const end = v.buffered.end(last);
    const limit = force ? LIVE_FORCE_LAG : LIVE_MAX_LAG;
    if (end - v.currentTime > limit) {
      v.currentTime = Math.max(start, end - LIVE_TARGET_LAG);
    }
  } catch (e) {}
}
/* 视图切回/窗口重新可见：所有 H.264 画面立刻贴回直播边缘，否则会带着后台期间积压的缓冲延迟 */
function seekAllLive() {
  for (const [, els] of previewEls) {
    if (els.video) catchUpLive(els, true);
  }
}
function closeMse(key) {
  const st = mseState.get(key);
  if (!st) return;
  st.closed = true;
  if (st.url) URL.revokeObjectURL(st.url);
  try { if (st.sb && st.ms.readyState === 'open') st.ms.endOfStream(); } catch (e) {}
  mseState.delete(key);
}
function feedH264(key, els, buf) {
  if (isInitSeg(buf)) {
    closeMse(key);                       // 编码器重建或重连：换新 MediaSource
    const codec = h264CodecFromInit(buf);
    const ms = new MediaSource();
    const st = { ms, sb: null, queue: [buf], url: URL.createObjectURL(ms), codec, closed: false, els, needKey: true };
    mseState.set(key, st);
    els.video.src = st.url;
    ms.addEventListener('sourceopen', () => {
      if (st.closed) return;
      try {
        st.sb = ms.addSourceBuffer(`video/mp4; codecs="${codec}"`);
        st.sb.mode = 'sequence';
        st.sb.addEventListener('updateend', () => { flushMse(st); catchUpLive(st.els); trimMse(st); });
        els.video.play().catch(() => {});
        flushMse(st);
      } catch (e) {
        els.status.textContent = 'H.264 不支持';
        console.warn('MSE', codec, e);
      }
    });
    return;
  }
  const st = mseState.get(key);
  if (!st) return;                        // 还没收到初始化段，丢弃孤立 media 分片
  if (st.needKey) {
    // 关键帧之前的 P/B 分片引用了我们没收到的帧，喂进去就是花屏，直接丢到下一个 IDR
    if (!fragHasKeyframe(buf)) return;
    st.needKey = false;
  }
  st.queue.push(buf);
  // 最多留 ~1.2s 分片再丢最旧的（丢分片会破坏帧间参考，只作为极端滞后兜底）
  if (st.queue.length > 30) st.queue.splice(0, st.queue.length - 30);
  flushMse(st);
}

/* ---------- 实时画面放大视图 ---------- */
function detachZoomVideos() {
  for (const [, els] of previewEls) {
    if (els.video && els.video.parentElement !== els.card) {
      els.video.className = '';
      els.card.insertBefore(els.video, els.status);
      els.video.style.display = 'none';
    }
  }
}
/* 画面流参数浮层：源/输出分辨率 · 推流/源/显示帧率 · 丢帧 · 码流 · 延迟拆分 · 检测耗时 */
function tickRate(times, now, windowMs) {
  times.push(now);
  while (times.length > 2 && now - times[0] > windowMs) times.shift();
  if (times.length < 2) return 0;
  const span = (times[times.length - 1] - times[0]) / 1000;
  return span > 0 ? (times.length - 1) / span : 0;
}
function calcDisplayLatency(d, els) {
  if (typeof d.ts !== 'number') return null;
  // 采集时间戳 ts → 当前时刻：JPEG 在 onload+rAF 后调用，已包含传输、解码与一次绘制调度
  const base = Date.now() - d.ts * 1000;
  if (base < 0 || base > 30000) return null;    // 时钟异常时不给误导数字
  // H.264：MSE 播放头可能落后于已缓冲的末尾，这段排队时间也要算进"尚未显示"的延迟
  let ahead = 0;
  if (d.codec === 'h264' && els && els.video) {
    try {
      const v = els.video;
      if (v.buffered && v.buffered.length && v.readyState >= 2) {
        const bufferedEnd = v.buffered.end(v.buffered.length - 1);
        ahead = Math.max(0, bufferedEnd - v.currentTime) * 1000;
      }
    } catch (e) {}
  }
  const cap = Math.min(ahead, 3000);
  return { total: base + cap, ahead: cap };
}
function sampleDecodeQuality(els) {
  // H.264：浏览器播放质量（实际解码帧率、最近 1 秒的丢帧比例）
  // 丢帧数用「最近窗口的增量 / 解码帧数」而不是累计值：切换视图、后台标签期间视频元素
  // 不可见时浏览器会把所有帧记为 dropped，累计值会虚高且只会涨不会落。
  const v = els && els.video;
  if (!v || typeof v.getVideoPlaybackQuality !== 'function') return;
  try {
    const visible = !document.hidden && v.offsetParent !== null && v.readyState >= 2;
    if (!visible) { els.qSample = null; els.dropPct = 0; return; }   // 不可见期间不计丢帧
    const q = v.getVideoPlaybackQuality();
    const now = performance.now();
    if (!els.qSample) { els.qSample = { t: now, total: q.totalVideoFrames, dropped: q.droppedVideoFrames }; return; }
    const dt = (now - els.qSample.t) / 1000;
    if (dt >= 0.8) {
      const df = q.totalVideoFrames - els.qSample.total;
      const dd = Math.max(0, (q.droppedVideoFrames || 0) - els.qSample.dropped);
      els.decFps = df > 0 ? df / dt : 0;
      els.dropPct = df > 0 ? Math.min(100, (dd / df) * 100) : 0;
      els.qSample = { t: now, total: q.totalVideoFrames, dropped: q.droppedVideoFrames };
    }
  } catch (e) {}
}
// 参数浮层：按「标签 + 定宽数值 + 单位」分格渲染，数值变宽变窄不会把后面的文字顶动
// token 结构：{ id, label, val, unit, w, align } 为指标；{ s } 为原样文字（括号、分隔符等）
function hudLines(d, els) {
  const line1 = [], line2 = [];
  const it = (id, label, val, unit, w, align) => ({ id, label, val: String(val), unit: unit || '', w, align: align || 'right' });
  const sep = () => ({ s: '·' });
  const push = (line, ...tks) => { if (line.length) line.push(sep()); line.push(...tks); };

  const outRes = d.width && d.height ? `${d.width}×${d.height}` : '';
  const srcRes = d.src_width && d.src_height ? `${d.src_width}×${d.src_height}` : '';
  if (srcRes && outRes) {
    const same = srcRes === outRes;
    push(line1, it('res', '分辨率', same ? outRes : `${srcRes}→${outRes}`, '', same ? 9 : 15, 'left'));
  } else if (outRes) push(line1, it('res', '分辨率', outRes, '', 9, 'left'));

  if (typeof d.fps === 'number') {
    push(line1, it('fps', '推流', d.fps.toFixed(1), 'FPS', 4));
    if (d.src_fps) {
      line1.push({ s: '（' });
      line1.push(it('srcfps', '源', Number(d.src_fps).toFixed(1), '', 4));
      line1.push({ s: '）' });
    }
  } else if (d.src_fps) push(line1, it('srcfps', '源', Number(d.src_fps).toFixed(1), 'FPS', 4));

  const shown = d.codec === 'h264' ? ((els && els.decFps) || (els && els.recvFps)) : (els && els.shownFps);
  if (shown) push(line1, it('shown', '显示', shown.toFixed(1), 'FPS', 4));
  if (d.codec === 'h264' && els && typeof els.dropPct === 'number') {
    push(line1, it('drop', '丢帧', els.dropPct.toFixed(0), '%', 3));
  }
  // 码流统一用 Mbps + 两位小数，避免 kbps/Mbps 来回切换导致宽度跳变
  if (d.kbps != null && d.kbps > 0) push(line1, it('kbps', '码流', (d.kbps / 1000).toFixed(2), 'Mbps', 5));

  const lat = calcDisplayLatency(d, els);
  if (lat) {
    push(line2, it('lat', '延迟', Math.round(lat.total), 'ms', 4));
    const br = [];
    if (typeof d.enc_ms === 'number') br.push(it('enc', '编码', d.enc_ms.toFixed(1), 'ms', 4));
    if (d.codec === 'h264' && lat.ahead >= 0.5) br.push(it('buf', '缓冲', Math.round(lat.ahead), 'ms', 3));
    if (br.length) {
      line2.push({ s: '（' });
      br.forEach((t, i) => { if (i) line2.push(sep()); line2.push(t); });
      line2.push({ s: '）' });
    }
  }
  const det = [];
  if (typeof d.det_ms === 'number' && d.det_ms > 0) det.push(it('detms', '检测', d.det_ms.toFixed(1), 'ms', 5));
  if (typeof d.det_fps === 'number' && d.det_fps > 0) det.push(it('detfps', '检测', d.det_fps.toFixed(1), 'FPS', 4));
  if (typeof d.det_age_ms === 'number' && d.det_age_ms > 0.5) det.push(it('detage', '框龄', Math.round(d.det_age_ms), 'ms', 3));
  if (det.length) { if (line2.length) line2.push(sep()); line2.push(...det); }
  return [line1, line2].filter(l => l.length);
}
function hudText(lines) {
  return lines.map(line => line.map(t => t.s != null ? t.s : `${t.label} ${t.val}${t.unit ? ' ' + t.unit : ''}`).join(' ')).join('\n');
}
function renderHud(el, lines) {
  if (!el) return;
  if (!lines || !lines.length) {
    if (el._hudSig !== '') { el._hudSig = ''; el._hudSlots = {}; el.textContent = ''; }
    return;
  }
  // 仅在「有哪些指标/标签/单位/定宽」变化时重建 DOM，平时只改写数值文本
  const sig = lines.map(line => line.map(t => t.s != null ? `[${t.s}]` : `${t.id}:${t.label}:${t.unit}:${t.w}:${t.align}`).join('|')).join('\n');
  if (el._hudSig !== sig) {
    el._hudSig = sig;
    el._hudSlots = {};
    el.textContent = '';
    lines.forEach(line => {
      const ln = document.createElement('div'); ln.className = 'hud-line';
      line.forEach(t => {
        if (t.s != null) {
          const sp = document.createElement('span');
          sp.className = t.s === '·' ? 'hud-sep' : 'hud-punct';
          sp.textContent = t.s;
          ln.appendChild(sp);
          return;
        }
        const w = document.createElement('span'); w.className = 'hud-item';
        const k = document.createElement('span'); k.className = 'hud-k'; k.textContent = t.label;
        const v = document.createElement('span'); v.className = 'hud-v' + (t.unit ? '' : ' hud-v-unitless');
        v.style.minWidth = t.w + 'ch';
        v.style.textAlign = t.align;
        v.textContent = t.val;
        w.appendChild(k); w.appendChild(v);
        if (t.unit) { const u = document.createElement('span'); u.className = 'hud-u'; u.textContent = t.unit; w.appendChild(u); }
        el._hudSlots[t.id] = v;
        ln.appendChild(w);
      });
      el.appendChild(ln);
    });
  } else {
    lines.forEach(line => line.forEach(t => {
      if (t.s != null) return;
      const v = el._hudSlots && el._hudSlots[t.id];
      if (v && v.textContent !== t.val) v.textContent = t.val;
    }));
  }
}
const HUD_MIN_INTERVAL = 300;     // ms；25FPS 下每帧刷新数字观感跳动，限到 ~3.3Hz
function applyStats(els, d) {
  if (d.codec === 'h264') sampleDecodeQuality(els);
  const now = performance.now();
  if (now - (els.hudAt || 0) < HUD_MIN_INTERVAL) return;
  els.hudAt = now;
  els.hudLines = hudLines(d, els);
  els.stats = hudText(els.hudLines);
  renderHud(els.hud, els.hudLines);
}

function renderZoom() {
  const ov = $('#preview-overlay');
  if (!ov) return;
  const body = $('#pv-overlay-body'), title = $('#pv-overlay-title');
  detachZoomVideos();
  zoomImgs.clear();
  zoomLabels.clear();
  zoomHud = null;
  body.innerHTML = '';
  body.classList.toggle('pv-grid', zoomMode === 'grid');
  if (!zoomMode) { ov.hidden = true; return; }
  ov.hidden = false;
  if (zoomMode === 'one') {
    const els = previewEls.get(zoomOneKey);
    if (!els) { closeZoom(); return; }
    let media;
    if (els.video) {
      media = els.video; media.className = 'pv-zoom-img'; media.style.display = 'block';
    } else {
      media = document.createElement('img');
      media.className = 'pv-zoom-img';
      media.src = els.img.src || '';
      if (els.img.style.display === 'none') media.style.display = 'none';
    }
    body.appendChild(media);
    zoomImgs.set(zoomOneKey, media);
    zoomHud = document.createElement('div');
    zoomHud.className = 'pv-zoom-hud';
    renderHud(zoomHud, els.hudLines || []);
    body.appendChild(zoomHud);
    title.textContent = els.title.textContent
      + (els.meta.textContent ? ' · ' + els.meta.textContent : '');
  } else {
    title.textContent = '全部画面';
    collectChannels().forEach(w => {
      const key = keyOf(w.pid, w.channel);
      const els = previewEls.get(key); if (!els) return;
      const cell = document.createElement('div'); cell.className = 'pv-zoom-cell';
      let media;
      if (els.video) {
        media = els.video; media.className = 'pv-zoom-img'; media.style.display = 'block';
      } else {
        media = document.createElement('img');
        media.src = els.img.src || '';
        if (els.img.style.display === 'none') media.style.display = 'none';
      }
      const label = document.createElement('div'); label.className = 'pv-zoom-label';
      if (w.pid === state.activeId) label.classList.add('current');
      const nameEl = document.createElement('div'); nameEl.className = 'pv-zoom-name';
      nameEl.textContent = els.title.textContent;
      const statEl = document.createElement('div'); statEl.className = 'pv-zoom-stats';
      renderHud(statEl, els.hudLines || []);
      label.appendChild(nameEl); label.appendChild(statEl);
      cell.appendChild(media); cell.appendChild(label); body.appendChild(cell);
      zoomImgs.set(key, media);
      zoomLabels.set(key, statEl);
    });
  }
}
function openZoom(key) { zoomMode = 'one'; zoomOneKey = key; renderZoom(); }
function openZoomGrid() { zoomMode = 'grid'; zoomOneKey = null; renderZoom(); }
function closeZoom() {
  zoomMode = null; zoomOneKey = null; zoomImgs.clear(); detachZoomVideos();
  const ov = $('#preview-overlay'); if (ov) ov.hidden = true;
}
function syncZoomFrame(key) {
  const els = previewEls.get(key);
  const img = zoomImgs.get(key);
  if (img && els && img.tagName !== 'VIDEO') { img.src = els.img.src; img.style.display = 'block'; }
  const lab = zoomLabels.get(key);
  if (lab && els) renderHud(lab, els.hudLines || []);
  if (zoomMode === 'one' && key === zoomOneKey && els) {
    $('#pv-overlay-title').textContent = els.title.textContent
      + (els.meta.textContent ? ' · ' + els.meta.textContent : '');
    if (zoomHud) renderHud(zoomHud, els.hudLines || []);
  }
}

/* ---------- SAM3 提示交互：文本 / 正点 / 负点 / 框 / 掩码涂抹 ---------- */
const sam3State = new Map();   // key -> 当前提示状态
const sam3Timers = new Map();  // key -> 提交节流定时器
function sam3PromptOf(key) {
  if (!sam3State.has(key)) {
    sam3State.set(key, { text: '', points: [], boxes: [], mask: '', mode: 'text', imageW: 0, imageH: 0 });
  }
  return sam3State.get(key);
}
function imgContentRect(img) {
  const cw = img.clientWidth || 1, ch = img.clientHeight || 1;
  const nw = img.naturalWidth || 1, nh = img.naturalHeight || 1;
  const scale = Math.min(cw / nw, ch / nh);
  const w = nw * scale, h = nh * scale;
  return { ox: (cw - w) / 2, oy: (ch - h) / 2, scale, cw, ch, nw, nh };
}
function drawSam3Overlay(els) {
  const cv = els.promptCanvas; if (!cv) return;
  const rect = imgContentRect(els.img);
  const dpr = window.devicePixelRatio || 1;
  const W = Math.max(1, Math.round(rect.cw * dpr)), H = Math.max(1, Math.round(rect.ch * dpr));
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.cw, rect.ch);
  const st = sam3PromptOf(els.key);
  const ox = rect.ox, oy = rect.oy, s = rect.scale;
  // 掩码涂抹提示（低透明度蓝）
  if (st.mask && els.maskImg) {
    ctx.save();
    ctx.globalAlpha = 0.35;
    ctx.drawImage(els.maskImg, ox, oy, rect.nw * s, rect.nh * s);
    ctx.restore();
  }
  for (const b of st.boxes) {
    ctx.strokeStyle = '#00e676'; ctx.lineWidth = 2;
    ctx.strokeRect(ox + b[0] * s, oy + b[1] * s, (b[2] - b[0]) * s, (b[3] - b[1]) * s);
  }
  for (const p of st.points) {
    const x = ox + p.x * s, y = oy + p.y * s;
    if (p.label === 1) {
      ctx.beginPath(); ctx.arc(x, y, 6, 0, Math.PI * 2);
      ctx.fillStyle = '#00e676'; ctx.fill();
      ctx.lineWidth = 2; ctx.strokeStyle = '#fff'; ctx.stroke();
    } else {
      ctx.strokeStyle = '#ff3b30'; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.moveTo(x - 5, y - 5); ctx.lineTo(x + 5, y + 5);
      ctx.moveTo(x + 5, y - 5); ctx.lineTo(x - 5, y + 5); ctx.stroke();
    }
  }
}
function setMaskFromDataUrl(els, dataUrl) {
  const st = sam3PromptOf(els.key);
  st.mask = dataUrl || '';
  if (!dataUrl) { els.maskImg = null; return; }
  const im = new Image();
  im.onload = () => { els.maskImg = im; drawSam3Overlay(els); };
  im.src = dataUrl;
}
function postSam3Prompt(els, w) {
  if (!els || !w || !w.sam3Node) return;
  const key = els.key;
  const old = sam3Timers.get(key);
  if (old) clearTimeout(old);
  sam3Timers.set(key, setTimeout(async () => {
    sam3Timers.delete(key);
    const st = sam3PromptOf(key);
    try {
      const r = await fetch('/api/sam3/prompt', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          pipeline_id: w.pid, node_id: w.sam3Node,
          text: st.text, points: st.points, boxes: st.boxes, mask: st.mask,
          mask_points: st.maskPoints || [],
          image_w: st.imageW || (els.img && els.img.naturalWidth) || 0,
          image_h: st.imageH || (els.img && els.img.naturalHeight) || 0,
          mode: st.mode,
        }),
      });
      const d = await r.json();
      if (!d.ok) toast('SAM3 提示失败: ' + (d.error || '未知错误'));
    } catch (e) { toast('SAM3 提示请求失败: ' + e.message); }
  }, 120));
  drawSam3Overlay(els);
}
/* ---------- YOLOE 文本提示：逗号分隔类别，提交 /api/yoloe/prompt ---------- */
const yoloeState = new Map();   // key -> { labels: string[], rev: number }
const yoloeTimers = new Map();
function postYoloePrompt(els, w, labels) {
  if (!els || !w || !w.yoloeNode) return;
  const key = els.key;
  const old = yoloeTimers.get(key);
  if (old) clearTimeout(old);
  yoloeTimers.set(key, setTimeout(async () => {
    yoloeTimers.delete(key);
    try {
      const r = await fetch('/api/yoloe/prompt', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pipeline_id: w.pid, node_id: w.yoloeNode, labels }),
      });
      const d = await r.json();
      if (d.ok) {
        yoloeState.set(key, { labels, rev: d.rev || 0 });
        if (els.yoloeTip) els.yoloeTip.textContent = labels.length ? `已应用: ${labels.join(', ')}` : '已清空类别（无提示）';
      } else {
        toast('YOLOE 提示失败: ' + (d.error || '未知错误'));
      }
    } catch (e) { toast('YOLOE 提示请求失败: ' + e.message); }
  }, 120));
}
function setupYoloeUi(els, w) {
  const bar = document.createElement('div');
  bar.className = 'pv-sam3-bar pv-yoloe-bar';
  bar.innerHTML = `<input type="text" class="yoloe-text" placeholder="类别，逗号分隔，如 person,bus">` +
    `<button class="yoloe-apply" title="应用文本类别">应用</button>` +
    `<div class="pv-sam3-tip">YOLOE 开放词表：输入任意类别名（最多 16 个）</div>`;
  els.card.appendChild(bar);
  const txt = bar.querySelector('.yoloe-text');
  const tip = bar.querySelector('.pv-sam3-tip');
  els.yoloeTip = tip;
  bar.addEventListener('click', e => e.stopPropagation());
  txt.addEventListener('click', e => e.stopPropagation());
  const st = yoloeState.get(els.key);
  if (st && st.labels && st.labels.length) txt.value = st.labels.join(',');
  const apply = () => {
    const labels = txt.value.split(/[,，、]/).map(s => s.trim()).filter(Boolean);
    postYoloePrompt(els, w, labels);
  };
  txt.addEventListener('keydown', e => { if (e.key === 'Enter') { e.stopPropagation(); apply(); } });
  bar.querySelector('.yoloe-apply').onclick = apply;
}
function setupSam3Ui(els, w) {
  const card = els.card;
  card.classList.add('sam3-active');
  const bar = document.createElement('div'); bar.className = 'pv-sam3-bar';
  bar.innerHTML = `<input type="text" class="sam3-text" placeholder="文本提示，如 person">` +
    `<button class="sam3-apply" title="应用文本提示">应用</button>` +
    `<button data-m="text" title="文本概念分割">文本</button>` +
    `<button data-m="pos" title="点击画面添加正点">+点</button>` +
    `<button data-m="neg" title="点击画面添加负点">−点</button>` +
    `<button data-m="box" title="拖拽画框">框</button>` +
    `<button data-m="mask" title="涂抹掩码提示">掩码</button>` +
    `<button class="sam3-clear" title="清空所有提示">清空</button>` +
    `<div class="pv-sam3-tip">文本 / 点 / 框 / 掩码，左键正点，右键负点</div>`;
  const cv = document.createElement('canvas'); cv.className = 'pv-sam3-canvas';
  card.appendChild(cv); card.appendChild(bar);
  els.promptCanvas = cv; els.promptBar = bar; els.sam3Node = w.sam3Node;
  const st = sam3PromptOf(els.key);
  const txt = bar.querySelector('.sam3-text');
  const tip = bar.querySelector('.pv-sam3-tip');
  const modeBtns = () => bar.querySelectorAll('button[data-m]');
  const setMode = (m) => {
    st.mode = m;
    modeBtns().forEach(b => b.classList.toggle('on', b.dataset.m === m));
    const tips = {
      text: '文本概念分割：输入名词短语后回车或点「应用」',
      pos: '正点提示：在画面上点击目标区域',
      neg: '负点提示：在画面上点击排除区域',
      box: '框提示：在画面上拖拽一个矩形框',
      mask: '掩码提示：在画面上涂抹目标区域',
    };
    tip.textContent = tips[m] || '';
  };
  setMode(st.mode || 'text');
  const applyText = () => {
    st.text = txt.value.trim(); st.mode = 'text'; setMode('text');
    postSam3Prompt(els, w);
  };
  txt.addEventListener('keydown', e => { if (e.key === 'Enter') { e.stopPropagation(); applyText(); } });
  txt.addEventListener('click', e => e.stopPropagation());
  bar.addEventListener('click', e => e.stopPropagation());
  bar.querySelector('.sam3-apply').onclick = applyText;
  bar.querySelector('.sam3-clear').onclick = () => {
    st.text = ''; st.points = []; st.boxes = []; st.mask = ''; st.maskPoints = [];
    txt.value = ''; setMaskFromDataUrl(els, '');
    els.maskCanvas = null;
    setMode('text');                   // 清空后回到文本模式，避免残留点/框/掩码模式
    postSam3Prompt(els, w);
    tip.textContent = '已清空全部提示';
  };
  modeBtns().forEach(b => b.onclick = () => setMode(b.dataset.m));

  // 指针交互：坐标换算到图像像素坐标系，与后端提示缩放一致
  let drag = null;
  const toImg = (ev) => {
    const r = imgContentRect(els.img), cr = cv.getBoundingClientRect();
    const x = (ev.clientX - cr.left - r.ox) / r.scale;
    const y = (ev.clientY - cr.top - r.oy) / r.scale;
    return { x: Math.max(0, Math.min(r.nw, x)), y: Math.max(0, Math.min(r.nh, y)), rect: r, cr };
  };
  const ensureMaskCanvas = () => {
    if (!els.maskCanvas) {
      const mc = document.createElement('canvas'); mc.width = 512; mc.height = 512;
      els.maskCanvas = mc;
    }
    return els.maskCanvas;
  };
  const sampleMaskPoints = (mc, iw, ih) => {
    const data = mc.getContext('2d').getImageData(0, 0, 512, 512).data;
    const pos = [], neg = [], cells = 16, step = 512 / cells;
    for (let cy = 0; cy < cells; cy++) {
      for (let cx = 0; cx < cells; cx++) {
        let hit = 0;
        for (let y = 0; y < step; y += 4) {
          for (let x = 0; x < step; x += 4) {
            const py = cy * step + y, px = cx * step + x;
            if (data[(py * 512 + px) * 4 + 3] > 127) hit++;
          }
        }
        const ratio = hit / ((step / 4) * (step / 4));
        const p = { x: Math.round((cx + 0.5) / cells * iw), y: Math.round((cy + 0.5) / cells * ih) };
        // 0.35 而不是 0.5：细/短涂抹线常常只盖住格子一半多，阈值过高会采不出正点
        if (ratio > 0.35) pos.push({ ...p, label: 1 });
        else if (ratio < 0.05) neg.push({ ...p, label: 0 });
      }
    }
    const pick = (arr, n) => arr.length <= n ? arr :
      Array.from({ length: n }, (_, i) => arr[Math.floor(i * (arr.length - 1) / (n - 1))]);
    return [...pick(pos, 4), ...pick(neg, 2)];
  };
  const paintMask = (p0, p1) => {
    const r = p1.rect, mc = ensureMaskCanvas(), mctx = mc.getContext('2d');
    mctx.strokeStyle = '#fff'; mctx.lineWidth = 18; mctx.lineCap = 'round'; mctx.lineJoin = 'round';
    mctx.beginPath();
    mctx.moveTo(p0.x / r.nw * 512, p0.y / r.nh * 512);
    mctx.lineTo(p1.x / r.nw * 512, p1.y / r.nh * 512);
    mctx.stroke();
    st.imageW = r.nw; st.imageH = r.nh;
    st.maskPoints = sampleMaskPoints(mc, r.nw, r.nh);
    setMaskFromDataUrl(els, mc.toDataURL('image/png'));
  };
  cv.addEventListener('contextmenu', e => e.preventDefault());
  cv.addEventListener('click', e => e.stopPropagation());   // 防止冒泡到卡片 onclick 触发放大视图
  cv.addEventListener('pointerdown', e => {
    e.preventDefault(); e.stopPropagation();
    cv.setPointerCapture(e.pointerId);
    const p = toImg(e);
    st.imageW = p.rect.nw; st.imageH = p.rect.nh;
    const m = st.mode;
    if (m === 'pos' || (m === 'text' && e.button === 0 && (e.shiftKey || e.altKey))) {
      st.points.push({ x: Math.round(p.x), y: Math.round(p.y), label: 1 });
      postSam3Prompt(els, w);
    } else if (m === 'neg' || e.button === 2) {
      st.points.push({ x: Math.round(p.x), y: Math.round(p.y), label: 0 });
      postSam3Prompt(els, w);
    } else if (m === 'box' || m === 'mask') {
      drag = { mode: m, start: p, last: p };
    }
  });
  cv.addEventListener('pointermove', e => {
    if (!drag) return;
    const p = toImg(e);
    if (drag.mode === 'mask') paintMask(drag.last, p);
    drag.last = p;
  });
  const finishDrag = () => {
    if (!drag) return;
    const d = drag; drag = null;
    if (d.mode === 'box') {
      const x1 = Math.round(Math.min(d.start.x, d.last.x)), y1 = Math.round(Math.min(d.start.y, d.last.y));
      const x2 = Math.round(Math.max(d.start.x, d.last.x)), y2 = Math.round(Math.max(d.start.y, d.last.y));
      if (x2 - x1 > 4 && y2 - y1 > 4) { st.boxes.push([x1, y1, x2, y2]); postSam3Prompt(els, w); }
    } else if (d.mode === 'mask') postSam3Prompt(els, w);
  };
  cv.addEventListener('pointerup', finishDrag);
  cv.addEventListener('pointercancel', finishDrag);
}

function renderPreviewCards(wanted) {
  const grid = $('#preview-grid'); if (!grid) return;
  const keys = new Set(wanted.map(w => keyOf(w.pid, w.channel)));
  // 同一通道切换了显示方式（jpeg ↔ h264）：旧卡片媒体类型与旧连接不匹配，清理后按新 codec 重建
  let rebuilt = false;
  for (const w of wanted) {
    const key = keyOf(w.pid, w.channel);
    const els = previewEls.get(key);
    if (!els || !els.codec || els.codec === w.codec) continue;
    closePreview(w.pid, w.channel);
    const t = retryTimers.get(key);
    if (t) { clearTimeout(t); retryTimers.delete(key); }
    closeMse(key);
    if (els.video) els.video.remove();
    els.card.remove();
    previewEls.delete(key);
    rebuilt = true;
    if (zoomMode === 'one' && zoomOneKey === key) closeZoom();
  }
  for (const [key, els] of previewEls) {
    if (!keys.has(key)) {
      const t = retryTimers.get(key);
      if (t) { clearTimeout(t); retryTimers.delete(key); }
      closeMse(key);
      if (els.video) els.video.remove();
      els.card.remove(); previewEls.delete(key);
      if (zoomMode === 'one' && zoomOneKey === key) closeZoom();
    }
  }
  wanted.forEach(w => {
    const key = keyOf(w.pid, w.channel);
    if (!previewEls.has(key)) {
      const card = document.createElement('div'); card.className = 'pv-card';
      const media = w.codec === 'h264'
        ? '<video style="display:none" muted playsinline autoplay></video>'
        : '<img style="display:none">';
      card.innerHTML = `<div class="pv-title"></div>${media}` +
        `<div class="pv-status">未连接</div><div class="pv-meta"></div><div class="pv-hud"></div>`;
      card.onclick = () => openZoom(key);
      grid.appendChild(card);
      previewEls.set(key, {
        key,
        card,
        codec: w.codec,
        title: card.querySelector('.pv-title'),
        img: card.querySelector('img'),
        video: card.querySelector('video'),
        status: card.querySelector('.pv-status'),
        meta: card.querySelector('.pv-meta'),
        hud: card.querySelector('.pv-hud'),
        stats: '',
        hudLines: [], hudAt: 0,
        shownTimes: [], recvTimes: [],
        shownFps: 0, recvFps: 0, decFps: 0,
        dropPct: 0, qSample: null, lastFrameAt: 0,
      });
      const created = previewEls.get(key);
      if (w.sam3Node) setupSam3Ui(created, w);
      if (w.yoloeNode) setupYoloeUi(created, w);
    }
    const els = previewEls.get(key);
    els.codec = w.codec;
    els.title.textContent = `${w.name} · ${w.channel.split('::').pop()}`;
    els.card.classList.toggle('current', w.pid === state.activeId);
  });
  // 仅在顺序变化时重排 DOM，避免定时体检造成画面抖动
  const order = wanted.map(w => keyOf(w.pid, w.channel));
  if (order.some((k, i) => grid.children[i] !== (previewEls.get(k) && previewEls.get(k).card))) {
    order.forEach(k => { const els = previewEls.get(k); if (els) grid.appendChild(els.card); });
  }
  const placeholder = $('#preview-placeholder');
  if (placeholder) placeholder.style.display = wanted.length ? 'none' : 'flex';
  // 仅通道集合变化时才重建大画面，避免 2 秒定时体检把正在看的放大网格清空闪烁
  if (rebuilt) lastGridKeys = '';         // 显示方式变化重建了卡片，需刷新放大网格引用
  const sig = order.join('\n');
  if (sig !== lastGridKeys) {
    lastGridKeys = sig;
    if (!order.length && zoomMode) closeZoom();          // 画面全被隐藏/停止：关掉空的全屏视图
    else if (zoomMode === 'grid') renderZoom();
    else if (zoomMode === 'one' && !order.includes(zoomOneKey)) closeZoom();
  }
}
function closePreview(pid, channel) {
  const key = keyOf(pid, channel);
  const t = retryTimers.get(key);
  if (t) { clearTimeout(t); retryTimers.delete(key); }
  closeMse(key);
  const map = previews.get(pid); if (!map) return;
  const ws = map.get(channel);
  if (ws) {
    ws.wfDiscard = true;          // 主动关闭：不再触发重连
    try { ws.close(); } catch (e) {}
    map.delete(channel);
  }
  if (!map.size) previews.delete(pid);
}
function openPreview(pid, channel) {
  const key = keyOf(pid, channel);
  const els = previewEls.get(key); if (!els) return;
  let map = previews.get(pid);
  if (!map) { map = new Map(); previews.set(pid, map); }
  const cur = map.get(channel);
  if (cur && !isDead(cur)) return;        // 已连接或连接中，避免重复建连
  if (cur) map.delete(channel);
  closeMse(key);
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  els.status.textContent = '连接中…';
  const ws = new WebSocket(`${proto}://${location.host}/ws/frames/${encodeURIComponent(channel)}`);
  ws.binaryType = 'arraybuffer';          // H.264 分片按 ArrayBuffer 交付，feedH264 才能解析 ftyp/avcC 与 appendBuffer
  ws.onopen = () => { els.status.textContent = '已连接'; };
  ws.onerror = () => { els.status.textContent = '连接失败'; };
  ws.onclose = () => {
    const m = previews.get(pid);
    if (m && m.get(channel) === ws) m.delete(channel);
    if (ws.wfDiscard) return;
    els.status.textContent = '已断开';
    const old = retryTimers.get(key);
    if (old) clearTimeout(old);
    retryTimers.set(key, setTimeout(() => {
      retryTimers.delete(key);
      const stillWanted = collectChannels().some(w => keyOf(w.pid, w.channel) === key);
      if (stillWanted && previewEls.has(key)) {
        els.status.textContent = '重连中…';
        openPreview(pid, channel);
      }
    }, 1500));
  };
  ws.onmessage = ev => {
    // H.264 二进制帧：直接送 MSE；卡片未被替换才写入，杜绝多路串台
    if (typeof ev.data !== 'string') {
      if (previewEls.get(key) !== els || !els.video) return;
      els.lastFrameAt = Date.now();
      els.video.style.display = 'block';
      feedH264(key, els, ev.data);
      return;
    }
    const d = JSON.parse(ev.data);
    if (d.type !== 'frame' && d.type !== 'meta') return;
    // 消息必须属于本连接订阅的通道，且卡片未被替换，杜绝多路画面串台
    if (d.channel && d.channel !== channel) return;
    if (previewEls.get(key) !== els) return;
    els.lastFrameAt = Date.now();
    if (d.type === 'frame') {
      if (!els.img) return;              // 卡片媒体类型不匹配（正等待按新 codec 重建）
      // JPEG 延迟在图片解码完成、下一次绘制前再统计（含传输 + 解码 + 绘制调度）
      els.img.onload = () => requestAnimationFrame(() => {
        if (previewEls.get(key) !== els) return;
        els.shownFps = tickRate(els.shownTimes, performance.now(), 1000);
        applyStats(els, d);
        if (els.promptCanvas) {
          const st = sam3PromptOf(key);
          if (!st.imageW) { st.imageW = els.img.naturalWidth; st.imageH = els.img.naturalHeight; }
          drawSam3Overlay(els);
        }
        syncZoomFrame(key);
      });
      els.img.src = 'data:image/jpeg;base64,' + d.image;
      els.img.style.display = 'block';
    } else {
      // H.264 元数据先于分片到达，延迟由「采集→当前」+ MSE 缓冲排队时间组成
      els.recvFps = tickRate(els.recvTimes, performance.now(), 1000);
      applyStats(els, d);
    }
    const sam3Info = d.sam3 ? ` · SAM3 ${d.sam3.instances || 0} 实例 (${d.sam3.branch || 'concept'})` : '';
    const yoloeInfo = d.yoloe ? ` · YOLOE ${d.yoloe.instances || 0} 实例 [${(d.yoloe.labels || []).join(',')}]` : '';
    els.meta.textContent = `${d.stream || ''} · ${(d.boxes || []).length} 个目标${sam3Info}${yoloeInfo}`;
    els.status.textContent = '实时';
    syncZoomFrame(key);
  };
  map.set(channel, ws);
}
function syncPreviews() {
  const all = collectChannels();
  renderLiveBar(all);
  const wanted = all.filter(liveShowing);
  const badge = $('#preview-count');
  if (badge) badge.textContent = wanted.length ? `(${wanted.length})` : '';
  renderPreviewCards(wanted);
  const ph = $('#preview-placeholder');
  if (ph) ph.textContent = !all.length
    ? '点击「▶ 启动」后显示实时画面'
    : (all.some(w => liveStateOf(w) === 'live')
      ? '已探测到有画面的通道：在「画面管理」中勾选要显示的通道'
      : '没有探测到有画面的通道：启动流水线，或在「画面管理」中勾选通道查看');
  const desired = new Map();
  wanted.forEach(w => {
    if (!desired.has(w.pid)) desired.set(w.pid, new Set());
    desired.get(w.pid).add(w.channel);
  });
  for (const pid of [...previews.keys()]) {
    const map = previews.get(pid);
    for (const ch of [...map.keys()]) {
      if (!desired.has(pid) || !desired.get(pid).has(ch)) closePreview(pid, ch);
    }
  }
  wanted.forEach(w => {
    const map = previews.get(w.pid);
    const cur = map && map.get(w.channel);
    if (!cur || isDead(cur)) openPreview(w.pid, w.channel);
  });
}

/* ---------- 视图切换：编排画布 / 实时画面 ---------- */
const VIEW_KEY = 'wf-center-view';
let currentView = 'canvas';
function setView(view, remember = true) {
  currentView = view === 'preview' ? 'preview' : 'canvas';
  const cp = $('#canvas-pane'), pp = $('#preview-pane');
  if (cp) cp.hidden = currentView !== 'canvas';
  if (pp) pp.hidden = currentView !== 'preview';
  document.querySelectorAll('#view-switch button').forEach(b => {
    b.classList.toggle('active', b.dataset.view === currentView);
  });
  if (remember) { try { window.localStorage.setItem(VIEW_KEY, currentView); } catch (e) {} }
  if (currentView === 'canvas') drawEdges();
  else { syncPreviews(); seekAllLive(); }   // 切回实时画面：立刻贴回直播边缘，并清掉不可见期间的丢帧基线
}
document.addEventListener('visibilitychange', () => {
  if (!document.hidden && currentView === 'preview') seekAllLive();
});
document.querySelectorAll('#view-switch button').forEach(b => {
  b.onclick = () => setView(b.dataset.view);
});

/* ---------- 日志：增量追加 + 可选中复制不被自动滚动打断 ---------- */
const logState = { lines: [], follow: true, clearMark: null };
function logRow(text) {
  const d = document.createElement('div');
  if (text.includes('[ERROR]')) d.className = 'ERROR';
  d.textContent = text;
  return d;
}
function logsHasSelection() {
  const box = $('#logs'); const sel = window.getSelection && window.getSelection();
  if (!box || !sel || !sel.rangeCount || sel.isCollapsed) return false;
  const node = sel.anchorNode;
  return !!(node && (box === node || box.contains(node)));
}
function syncLogFollowUI() {
  const btn = $('#btn-log-follow'), hint = $('#log-hint');
  if (btn) btn.classList.toggle('on', !!logState.follow);
  if (hint) hint.textContent = logState.follow
    ? '新日志自动跟随，滚动或选中文本时暂停跟随'
    : '已暂停跟随（可自由选中/复制）；滚到底部或点「跟随最新」恢复';
}
async function renderLogs() {
  let lg;
  try { lg = await api('/api/logs'); } catch (e) { return; }
  const box = $('#logs'); if (!box) return;
  let incoming = (lg.logs || []).slice(-300);
  if (logState.clearMark) {
    const idx = incoming.lastIndexOf(logState.clearMark);
    if (idx >= 0) incoming = incoming.slice(idx + 1);
  }
  // 改动 DOM 之前判断用户是否就在底部（渲染后 scrollHeight 会变，不能事后判断）
  const wasNearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 24;
  const prev = logState.lines;
  let handled = false;
  if (prev.length && incoming.length >= prev.length) {
    // 服务端环形缓冲滚动：prev 完整落在 incoming 中（可能前面少了若干行、后面多了若干行）
    const off = incoming.indexOf(prev[0]);
    if (off >= 0 && off + prev.length <= incoming.length &&
        prev.every((l, i) => incoming[off + i] === l)) {
      for (let k = 0; k < off; k++) if (box.firstChild) box.removeChild(box.firstChild);
      for (let k = off + prev.length; k < incoming.length; k++) box.appendChild(logRow(incoming[k]));
      handled = true;
    }
  }
  if (!handled) {
    // 首次渲染或内容被重置：整块重建，但保留已有的选中文本
    const hadSel = logsHasSelection();
    if (!hadSel) {
      box.innerHTML = '';
      incoming.forEach(l => box.appendChild(logRow(l)));
    } else {
      // 正在选中文本时不重建 DOM，等下次轮询再更新，避免打断复制
      return;
    }
  }
  logState.lines = incoming;
  if (logState.follow && wasNearBottom && !logsHasSelection()) box.scrollTop = box.scrollHeight;
  syncLogFollowUI();
}
(function initLogDock() {
  const box = $('#logs'), dock = $('#log-dock'), bar = $('#log-resizer');
  if (!box || !dock) return;
  // 用户滚动/拖选时暂停跟随；滚回底部自动恢复
  box.addEventListener('scroll', () => {
    const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 24;
    if (atBottom !== logState.follow) { logState.follow = atBottom; syncLogFollowUI(); }
  });
  box.addEventListener('mousedown', () => {
    // 按下即暂停跟随：拖动选字期间上面不会追加新行把选中冲掉
    if (logState.follow) { logState.follow = false; syncLogFollowUI(); }
  });
  document.addEventListener('mouseup', () => {
    // 只是点了一下、没有选中文本且仍在底部：恢复自动跟随
    if (!logState.follow && !logsHasSelection()) {
      const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 24;
      if (atBottom) { logState.follow = true; syncLogFollowUI(); }
    }
  });
  const followBtn = $('#btn-log-follow');
  if (followBtn) followBtn.onclick = () => {
    logState.follow = true;
    box.scrollTop = box.scrollHeight;
    syncLogFollowUI();
  };
  const copyBtn = $('#btn-log-copy');
  if (copyBtn) copyBtn.onclick = async () => {
    const text = logState.lines.join('\n');
    try {
      await navigator.clipboard.writeText(text);
      toast(`已复制 ${logState.lines.length} 行日志`);
    } catch (e) {
      const ta = document.createElement('textarea');
      ta.value = text; document.body.appendChild(ta); ta.select();
      try { document.execCommand('copy'); toast('已复制日志'); } catch (e2) { toast('复制失败'); }
      ta.remove();
    }
  };
  const clearBtn = $('#btn-log-clear');
  if (clearBtn) clearBtn.onclick = () => {
    logState.clearMark = logState.lines.length ? logState.lines[logState.lines.length - 1] : null;
    logState.lines = [];
    box.innerHTML = '';
    toast('已清空显示（不影响服务端日志）');
  };
  // 顶部拖拽调整日志高度
  const HKEY = 'wf-log-height';
  try {
    const h = Number(window.localStorage.getItem(HKEY));
    if (Number.isFinite(h) && h >= 60) dock.style.height = h + 'px';
  } catch (e) {}
  if (bar) {
    let sy = 0, sh = 0;
    bar.addEventListener('mousedown', e => {
      e.preventDefault();
      sy = e.clientY; sh = dock.getBoundingClientRect().height;
      bar.classList.add('dragging');
      document.body.style.cursor = 'row-resize';
      document.body.style.userSelect = 'none';
    });
    document.addEventListener('mousemove', e => {
      if (!bar.classList.contains('dragging')) return;
      const max = Math.max(120, window.innerHeight * 0.7);
      const h = Math.min(max, Math.max(60, sh + sy - e.clientY));
      dock.classList.remove('collapsed');
      dock.style.height = h + 'px';
    });
    document.addEventListener('mouseup', () => {
      if (!bar.classList.contains('dragging')) return;
      bar.classList.remove('dragging');
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
      try { window.localStorage.setItem(HKEY, String(Math.round(dock.getBoundingClientRect().height))); } catch (e) {}
    });
    // 双击分隔条折叠/展开日志
    bar.ondblclick = () => dock.classList.toggle('collapsed');
  }
  // 节点库折叠
  const libBtn = $('#btn-lib-toggle');
  const lib = $('#library-panel');
  const LKEY = 'wf-library-collapsed';
  const applyLib = () => {
    if (!lib) return;
    const off = lib.classList.contains('hidden');
    if (libBtn) libBtn.classList.toggle('on', !off);
    if (libBtn) libBtn.textContent = off ? '☰ 节点库' : '☰ 节点库（已展开）';
  };
  try { if (window.localStorage.getItem(LKEY) === '1' && lib) lib.classList.add('hidden'); } catch (e) {}
  applyLib();
  if (libBtn && lib) libBtn.onclick = () => {
    lib.classList.toggle('hidden');
    try { window.localStorage.setItem(LKEY, lib.classList.contains('hidden') ? '1' : '0'); } catch (e) {}
    applyLib();
    drawEdges();
  };
})();

/* ---------- API ---------- */
function config() { return configOf(active()); }
async function api(path, options) { const r = await fetch(path, options); return r.json(); }

/* ---------- 配置文件（方案）切换 ---------- */
let configChanging = false;
async function loadConfigs() {
  try {
    const d = await api('/api/configs');
    const sel = $('#config-select');
    sel.innerHTML = '';
    (d.files || []).forEach(f => {
      const o = document.createElement('option');
      o.value = f.name; o.textContent = f.name;
      if (f.active) o.selected = true;
      sel.appendChild(o);
    });
  } catch (e) { /* 旧版后端无此接口时忽略 */ }
}
async function selectConfig(name) {
  if (configChanging) return;
  configChanging = true;
  try {
    const r = await api('/api/configs/select', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name }),
    });
    if (!r.ok) { toast('切换失败: ' + (r.error || '')); await loadConfigs(); return; }
    await refreshPipelines(false);
    await loadConfigs();
    toast('已切换配置');
  } finally { configChanging = false; }
}
$('#config-select').onchange = (e) => selectConfig(e.target.value);
$('#btn-config-new').onclick = async () => {
  const r = await api('/api/configs/create', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}',
  });
  if (!r.ok) { toast('新建失败: ' + (r.error || '')); return; }
  await loadConfigs();
  await selectConfig(r.name);
};
$('#btn-config-rename').onclick = async () => {
  const old = $('#config-select').value;
  if (!old) return;
  const input = prompt('新文件名', old);
  if (input === null) return;
  let name = input.trim();
  if (!name) return;
  if (!name.toLowerCase().endsWith('.json')) name += '.json';
  const r = await api('/api/configs/rename', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name: old, new_name: name }),
  });
  if (!r.ok) { toast('改名失败: ' + (r.error || '')); return; }
  await refreshPipelines(false);
  await loadConfigs();
  toast('已重命名');
};
$('#btn-config-delete').onclick = async () => {
  const old = $('#config-select').value;
  if (!old) return;
  if (!confirm('删除配置 ' + old + '？')) return;
  const r = await api('/api/configs/delete', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name: old }),
  });
  if (!r.ok) { toast('删除失败: ' + (r.error || '')); return; }
  await refreshPipelines(false);
  await loadConfigs();
  toast('已删除');
};
/* 右侧面板可拖宽：多路画面同时看不再被 320px 挤没 */
(function initResizer() {
  const bar = $('#inspector-resizer'), panel = $('.panel.inspector');
  if (!bar || !panel) return;
  const KEY = 'wf-inspector-width';
  let saved = 0;
  try { saved = Number(window.localStorage.getItem(KEY)); } catch (e) {}
  if (Number.isFinite(saved) && saved >= 260) panel.style.width = saved + 'px';
  let startX = 0, startW = 0;
  bar.addEventListener('mousedown', e => {
    e.preventDefault();
    startX = e.clientX; startW = panel.getBoundingClientRect().width;
    bar.classList.add('dragging');
    document.body.style.cursor = 'col-resize';
    document.body.style.userSelect = 'none';
  });
  document.addEventListener('mousemove', e => {
    if (!bar.classList.contains('dragging')) return;
    const w = Math.min(900, Math.max(260, startW + startX - e.clientX));
    panel.style.width = w + 'px';
  });
  document.addEventListener('mouseup', () => {
    if (!bar.classList.contains('dragging')) return;
    bar.classList.remove('dragging');
    document.body.style.cursor = '';
    document.body.style.userSelect = '';
    try { window.localStorage.setItem(KEY, String(Math.round(panel.getBoundingClientRect().width))); } catch (e) {}
    drawEdges();
  });
})();
$('#live-auto').onchange = e => {
  livePref.auto = e.target.checked; saveLivePref(); syncPreviews();
  toast(livePref.auto ? '已开启：自动显示有画面的通道' : '已关闭自动跟随：只显示手动勾选的通道');
};
$('#live-all').onclick = () => {
  collectChannels().forEach(w => { livePref.picks[keyOf(w.pid, w.channel)] = true; });
  saveLivePref(); syncPreviews();
};
$('#live-reset').onclick = () => {
  livePref.auto = true; livePref.picks = {}; saveLivePref(); syncPreviews(); toast('已恢复默认：自动显示有画面的通道');
};
$('#live-bar-toggle').onclick = () => {
  const bar = $('#live-bar'); if (!bar) return;
  const col = bar.classList.toggle('collapsed');
  $('#live-bar-toggle').textContent = (col ? '▸' : '▾') + ' 画面管理';
  try { window.localStorage.setItem('wf-live-bar-collapsed', col ? '1' : '0'); } catch (e) {}
};
try {
  if (window.localStorage.getItem('wf-live-bar-collapsed') === '1') {
    $('#live-bar').classList.add('collapsed');
    $('#live-bar-toggle').textContent = '▸ 画面管理';
  }
} catch (e) {}
$('#btn-preview-expand').onclick = openZoomGrid;
$('#btn-pv-grid').onclick = openZoomGrid;
$('#btn-pv-close').onclick = closeZoom;
$('#preview-overlay').onclick = (e) => {
  if (e.target === $('#preview-overlay') || e.target === $('#pv-overlay-body')) closeZoom();
};
document.addEventListener('keydown', e => { if (e.key === 'Escape' && zoomMode) closeZoom(); });
$('#btn-save').onclick = async () => {
  for (const p of state.pipelines) await saveConfig(p);
  toast('已保存全部工作流');
};
$('#btn-new').onclick = newPipeline;
$('#btn-clone').onclick = clonePipeline;
$('#btn-start').onclick = async () => {
  const p = active(); if (!p) return;
  const r = await api(`/api/pipelines/${encodeURIComponent(p.id)}/start`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ config: config() }),
  });
  if (r.ok) {
    p.running = true; p.channels = r.pipeline.channels;
    forgetProbe(p.id); updateLiveProbe();
    updateStatus(); renderTabs(); syncPreviews(); setView('preview'); toast('已启动'); poll();
  } else toast('启动失败: ' + r.error);
};
$('#btn-stop').onclick = async () => {
  const p = active(); if (!p) return;
  await api(`/api/pipelines/${encodeURIComponent(p.id)}/stop`, { method: 'POST' });
  p.running = false; updateLiveProbe(); updateStatus(); renderTabs(); syncPreviews(); toast('已停止');
};
$('#btn-clear').onclick = () => {
  if (confirm('清空当前画布？')) { state.nodes = []; state.edges = []; state.selected = null; render(); }
};
async function startPipeline(id) {
  const p = state.pipelines.find(x => x.id === id); if (!p) return;
  const r = await api(`/api/pipelines/${encodeURIComponent(id)}/start`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ config: configOf(p) }),
  });
  if (r.ok) { p.running = true; p.channels = r.pipeline.channels; forgetProbe(id); updateLiveProbe(); renderTabs(); syncPreviews(); setView('preview'); toast('已启动'); poll(); }
  else toast('启动失败: ' + r.error);
}
async function stopPipeline(id) {
  const p = state.pipelines.find(x => x.id === id); if (!p) return;
  await api(`/api/pipelines/${encodeURIComponent(id)}/stop`, { method: 'POST' });
  p.running = false; updateLiveProbe(); renderTabs(); syncPreviews(); toast('已停止');
}
function updateStatus() {
  const el = $('#run-status'); el.textContent = state.running ? '● 运行中' : '● 未启动';
  el.className = 'status' + (state.running ? ' running' : '');
}
async function poll() {
  const data = await api('/api/pipelines');
  (data.pipelines || []).forEach(d => {
    const p = state.pipelines.find(x => x.id === d.id);
    if (p) { p.running = !!d.running; p.channels = d.channels; p.status = d.status; }
  });
  updateLiveProbe();
  renderTabs();
  syncPreviews();            // 定时体检：发现新增通道或断开的订阅立即补连
  const p = active();
  document.querySelectorAll('.node').forEach(el => {
    const st = p && p.status && p.status.nodes && p.status.nodes.find(x => x.name === el.dataset.id);
    if (st) el.querySelector('.bd').textContent = `${el.dataset.id} · ${st.frames} 帧${st.error ? ' ⚠' : ''}`;
  });
  await renderLogs();
}
try { if (window.localStorage.getItem(VIEW_KEY) === 'preview') setView('preview', false); } catch (e) {}
Promise.all([loadTypes(), loadConfigs()]).then(() => refreshPipelines(false)).then(() => {
  poll();
  // 打开页面时流水线已在运行：直接进入实时画面视图
  if (state.pipelines.some(p => p.running)) setView('preview', false);
});
setInterval(() => {
  if (state.pipelines.some(p => p.running)) poll();
  else if (currentView === 'preview' && previewEls.size) syncPreviews();   // 全部停止后仍残留画面时继续收敛（自动模式下隐藏已停止通道）
}, 2000);
