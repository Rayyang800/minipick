// minipick 前端：輪詢 /api/state，按鈕呼叫 API。
let logN = 0, st = null, selId = null, slidersBuilt = false, lastResultKey = null;
const $ = (id) => document.getElementById(id);

document.querySelectorAll('header nav button').forEach(b => b.onclick = () => {
  document.querySelectorAll('header nav button').forEach(x => x.classList.toggle('on', x === b));
  document.querySelectorAll('section.tab').forEach(s => s.classList.toggle('on', s.id === 'tab-' + b.dataset.tab));
});
$('stop').onclick = () => post('/api/stop', {});
document.addEventListener('keydown', e => { if (e.key === 'Escape') post('/api/stop', {}); });

async function post(url, body) {
  const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  const j = await r.json().catch(() => ({}));
  if (!r.ok) alert(j.error || r.statusText);
  return j;
}
function confirmPost(url, msg) { if (confirm(msg)) post(url, {confirm: true}); }

async function loadImages() {
  const j = await (await fetch('/api/images')).json();
  $('imgsel').innerHTML = j.images.map(p => `<option value="${p}">${p.split('/').slice(-2).join('/')}</option>`).join('');
}
function run(image) { post('/api/run', image ? {image} : {}); }
function plan(id) { selId = id; post('/api/plan', {id}); }
function execute() {
  if (selId == null) return;
  if (confirm(`手臂會去夾 #${selId}，確定？`)) post('/api/execute', {id: selId, confirm: true});
}
function auto() { if (confirm('開始自動夾取迴圈？(Esc / 立刻停止 可以中斷)')) post('/api/auto', {confirm: true, max: +$('automax').value}); }
async function charucoShot() { const j = await post('/api/charuco/shot', {}); if (j.n) $('charn').textContent = j.n + ' 張'; }
function saveGap() { post('/api/gripper_table', {points: [[0, +$('g0').value], [25, +$('g25').value], [50, +$('g50').value]]}); }
function saveRoi() {
  post('/api/roi', {enabled: $('roi-en').checked, center_m: [+$('roi-cx').value, +$('roi-cy').value],
                    size_m: [+$('roi-w').value, +$('roi-h').value], yaw_deg: +$('roi-yaw').value})
    .then(j => j.warnings && j.warnings.length && alert('注意：\n' + j.warnings.join('\n')));
}
function savePose(note) { post('/api/pose/save', {note}); }
function moveTo() {
  const q = st.joints.map((j, i) => +$('s' + i).value);
  if (confirm('移動到滑桿的角度？')) post('/api/move', {q, confirm: true});
}
function goPose(p) {
  const q = st.joints.map(j => p.joints_deg[j]);
  if (confirm(`移動到「${p.note}」？`)) post('/api/move', {q, confirm: true});
}
function buildSliders() {
  $('sliders').innerHTML = st.joints.map((j, i) =>
    `<div class="slider"><span>${j}</span><input type="range" id="s${i}" step="0.5" min="${st.bounds[0][i]}" max="${st.bounds[1][i]}" value="${st.q[i]}"
      oninput="v${i}.textContent=(+this.value).toFixed(1)"><span id="v${i}">${st.q[i].toFixed(1)}</span></div>`).join('');
  slidersBuilt = true;
}
function syncSliders() { st.joints.forEach((j, i) => { $('s' + i).value = st.q[i]; $('v' + i).textContent = st.q[i].toFixed(1); }); }
$('grip').oninput = () => $('gripv').textContent = $('grip').value + '%';

function renderResult() {
  const r = st.result;
  $('rescard').style.display = '';
  const key = r.image + r.timing.total_s;
  if (key !== lastResultKey) {
    const t = Date.now();
    $('r-ann').src = `/api/result/annotated.jpg?t=${t}`; $('r-hgt').src = `/api/result/height.jpg?t=${t}`;
    $('r-top').src = `/api/result/top_view.jpg?t=${t}`;
    lastResultKey = key; loadImages();
  }
  const da = r.depth_align;
  $('r-sum').textContent = `pick order：${r.pick_order.join(' → ')}　｜　深度對齊：桌面 inlier ${(da.table_inlier_frac * 100).toFixed(0)}%、` +
    `tag 誤差 ${(da.tag_rmse_m * 1000).toFixed(1)}mm、手臂錨點 ${da.arm_anchors_used} 個　｜　${r.timing.total_s.toFixed(1)} 秒　｜　剔除 ${r.rejected.length} 塊`;
  const rows = r.objects.map(o => {
    const p = st.plans && st.plans[o.id];
    const ps = p ? (p.ok ? `<span class="pill ok">可夾：${p.tilt_deg}° ${p.jaw_dir} ${(p.opening_m * 100).toFixed(1)}cm</span>`
                         : `<span class="pill no" title="${p.why}">規劃不出來</span>`) : '';
    return `<tr class="${o.id === selId ? 'sel' : ''}"><td>${o.pick_rank}</td><td>#${o.id}</td>
      <td>${(o.height_top_m * 100).toFixed(1)}cm</td><td>${(o.footprint_size_m[0] * 100).toFixed(1)}×${(o.footprint_size_m[1] * 100).toFixed(1)}</td>
      <td>${o.orientation_class}</td><td>${o.supported_by.length ? '壓在 ' + o.supported_by.map(x => '#' + x).join(',') : ''}</td>
      <td>${o.in_roi ? '<span class="pill ok">ROI 內</span>' : '<span class="pill">ROI 外</span>'}</td>
      <td><button class="b ghost" onclick="plan(${o.id})" ${o.supports.length ? 'title="上面還壓著東西"' : ''}>規劃</button> ${ps}</td></tr>`;
  }).join('');
  $('objtab').innerHTML = `<tr><th>順序</th><th>id</th><th>頂部</th><th>俯視 cm</th><th>姿態</th><th>疊放</th><th>ROI</th><th></th></tr>` + rows;
  const p = selId != null && st.plans && st.plans[selId];
  $('plancard').style.display = p ? '' : 'none';
  if (p) {
    const src = `/api/plan_preview/${selId}.jpg?k=${p._t}`;
    if ($('planimg').dataset.src !== src) { $('planimg').src = src; $('planimg').dataset.src = src; }
    $('plantxt').textContent = p.ok
      ? `#${selId}：傾角 ${p.tilt_deg}°、沿${p.jaw_dir}夾、開口 ${(p.opening_m * 100).toFixed(1)}cm(${p.gripper_pct.toFixed(0)}%)、指尖離桌 ${(p.tip_above_table_m * 100).toFixed(1)}cm、安全高度 ${(p.safe_height_m * 100).toFixed(0)}cm`
      : `#${selId} 規劃不出來：${p.why}`;
    $('execbtn').disabled = !p.ok;
  }
}

async function poll() {
  try {
    st = await (await fetch('/api/state?log=' + logN)).json();
    if (st.logs.length) {
      const el = $('log'); const atBottom = el.scrollTop + el.clientHeight >= el.scrollHeight - 30;
      el.textContent += st.logs.join('\n') + '\n'; logN = st.log_n;
      if (atBottom) el.scrollTop = el.scrollHeight;
    }
    $('status').textContent = (st.job ? `執行中：${st.job}` : '待命') + (st.fake_arm ? '　｜　假手臂' : '　｜　SO-101 已連線') +
      (st.camera ? '' : '　｜　沒有 webcam');
    $('calibstate').innerHTML = Object.entries(st.calib).map(([k, v]) =>
      `<span class="pill ${v ? 'ok' : 'no'}">${v ? '✓' : '✗'} ${k}</span>`).join('');
    $('charn').textContent = st.charuco_n + ' 張';
    if (st.q && !slidersBuilt) buildSliders();
    if (st.roi && st.roi.center_m && !$('roi-cx').value) {
      $('roi-cx').value = st.roi.center_m[0]; $('roi-cy').value = st.roi.center_m[1];
      $('roi-w').value = st.roi.size_m[0]; $('roi-h').value = st.roi.size_m[1]; $('roi-yaw').value = st.roi.yaw_deg || 0;
      $('roi-en').checked = !!st.roi.enabled;
    }
    $('posetab').innerHTML = st.poses.map((p, i) => `<tr><td>${p.note}</td><td class="note">${st.joints.map(j => p.joints_deg[j].toFixed(0)).join(', ')}</td>
      <td><button class="b ghost" onclick='goPose(st.poses[${i}])'>移過去</button></td></tr>`).join('');
    const pend = st.pending && Object.keys(st.pending).length;
    $('pendcard').style.display = pend ? '' : 'none';
    if (pend) $('pending').textContent = JSON.stringify(st.pending, null, 1).slice(0, 1500);
    if (st.has_result) renderResult();
  } catch (e) { $('status').textContent = '跟伺服器斷線'; }
  setTimeout(poll, 700);
}

function liveLoop() {
  const img = $('live');
  if ($('liveon').checked && $('tab-op').classList.contains('on') && st && st.camera) {
    const n = new Image(); n.onload = () => { img.src = n.src; setTimeout(liveLoop, 150); };
    n.onerror = () => setTimeout(liveLoop, 1000); n.src = '/api/live.jpg?t=' + Date.now();
  } else {
    if (st && !st.camera) img.alt = '沒有 webcam：從下拉選單選範例照片';
    setTimeout(liveLoop, 500);
  }
  if ($('chlive').checked && st && st.camera) { $('chimg').style.display = ''; $('chimg').src = '/api/charuco/live.jpg?t=' + Date.now(); }
  else $('chimg').style.display = 'none';
}

loadImages(); poll(); liveLoop();
