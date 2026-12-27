// minipick 前端：輪詢 /api/state，按鈕呼叫 API。
let gapFilled = false, logN = 0, st = null, selId = null, slidersBuilt = false, lastResultKey = null;
const $ = (id) => document.getElementById(id);

document.querySelectorAll('header nav button').forEach(b => b.onclick = () => {
  document.querySelectorAll('header nav button').forEach(x => x.classList.toggle('on', x === b));
  document.querySelectorAll('section.tab').forEach(s => s.classList.toggle('on', s.id === 'tab-' + b.dataset.tab));
});
$('stop').onclick = () => post('/api/stop', {});
document.addEventListener('keydown', e => { if (e.key === 'Escape') post('/api/stop', {}); });
// 暫停 / 繼續(空白鍵；在輸入框裡打字時不算)
function togglePause() { post('/api/pause', {on: !(st && st.paused)}); }
$('pause').onclick = togglePause;
$('finish').onclick = () => post('/api/auto/finish', {});
document.addEventListener('keydown', e => {
  if (e.key === ' ' && !/INPUT|TEXTAREA|SELECT|BUTTON/.test(document.activeElement.tagName)) { e.preventDefault(); togglePause(); }
});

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
// 夾取速度：存在瀏覽器裡，重新整理後保留
function speed() { return +$('speed').value; }
function setSpeed(v) {
  $('speed').value = v;
  $('speedv').textContent = (+$('speed').value).toFixed(2) + '×';
  localStorage.setItem('minipick.speed', $('speed').value);
}
$('speed').oninput = () => setSpeed($('speed').value);
setSpeed(localStorage.getItem('minipick.speed') || 1);
function speedNote() { return speed() === 1 ? '' : `\n搬運速度 ${speed().toFixed(2)}×`; }
function execute() {
  if (selId == null) return;
  if (confirm(`手臂會去夾 #${selId}，確定？${speedNote()}`)) post('/api/execute', {id: selId, confirm: true, speed: speed()});
}
function auto() {
  if (confirm(`開始自動夾取迴圈？(Esc / 立刻停止 可以中斷)${speedNote()}`))
    post('/api/auto', {confirm: true, max: +$('automax').value, speed: speed(), confirm_each: $('autoconfirm').checked});
}
function toggleFocus() { post('/api/camera/focus', {lock: !(st && st.focus && st.focus.locked)}); }
async function charucoShot() { const j = await post('/api/charuco/shot', {}); if (j.n) $('charn').textContent = j.n + ' 張'; }
function saveGap() { post('/api/gripper_table', {points: [[0, +$('g0').value], [25, +$('g25').value], [50, +$('g50').value]]}); }
function saveRoi() {
  // 欄位是公分，API 是公尺
  post('/api/roi', {enabled: $('roi-en').checked, center_m: [$('roi-cx').value / 100, $('roi-cy').value / 100],
                    size_m: [$('roi-w').value / 100, $('roi-h').value / 100], yaw_deg: +$('roi-yaw').value})
    .then(j => { roiPts = []; drawRoiDots(); $('roimsg').textContent = (j.warnings || []).join('；') || (j.ok ? '已存' : ''); })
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
      oninput="v${i}.textContent=(+this.value).toFixed(1); armPreview()"><span id="v${i}">${st.q[i].toFixed(1)}</span></div>`).join('');
  slidersBuilt = true;
  setSliders(st.q, st.gripper);
}
function setSliders(q, grip) {
  q.forEach((v, i) => { $('s' + i).value = v; $('v' + i).textContent = v.toFixed(1); });
  if (grip != null) { $('grip').value = grip; $('gripv').textContent = Math.round(grip) + '%'; }
  armPreview();
}
function syncSliders() { setSliders(st.q, st.gripper); }
function showPose(p) { setSliders(st.joints.map(j => p.joints_deg[j]), p.gripper_pct); $('arm3dbox').scrollIntoView({block: 'center'}); }
$('grip').oninput = () => { $('gripv').textContent = $('grip').value + '%'; armPreview(); };

// ── 3D 姿態預覽：滑桿一動就問後端 FK(只算、不動手臂)。上一個還沒回來就只記最後一次 ──
let pvBusy = false, pvAgain = false, pvReady = false, pvKey = '';
async function armPreview() {
  if (!pvReady || !slidersBuilt) return;
  if (pvBusy) { pvAgain = true; return; }
  pvBusy = true;
  try {
    const r = await fetch(`/api/arm/preview?q=${st.joints.map((j, i) => $('s' + i).value).join(',')}&g=${$('grip').value}`);
    const d = await r.json();
    if (!r.ok) throw new Error(d.error);
    Arm3D.set(d);
    const c = d.target.clear_m * 100, p = d.path_clear_m * 100, ref = d.table.calibrated ? '桌面' : '底座平面(桌面還沒校正)';
    $('arm3dmsg').innerHTML = `指尖 x ${(d.tip_m[0] * 100).toFixed(1)}、y ${(d.tip_m[1] * 100).toFixed(1)}cm　｜　` +
      (c < 0 ? `<span class="bad">⚠ 這個姿態會撞到${ref}(低了 ${(-c).toFixed(1)}cm)</span>`
        : `最低點離${ref} ${c.toFixed(1)}cm` + (d.differs && p < 0 ? `　<span class="bad">⚠ 但移過去的路上會撞到${ref}</span>` : ''));
  } catch (e) { $('arm3dmsg').textContent = '預覽失敗：' + e.message; }
  pvBusy = false;
  if (pvAgain) { pvAgain = false; armPreview(); }
}
Arm3D.init($('arm3d')).then(() => { pvReady = true; armPreview(); }).catch(e => $('arm3dmsg').textContent = '3D 預覽不能用：' + e.message);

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
  $('pvwrap').style.display = st.preview_t ? '' : 'none';
  if (st.preview_t && $('r-pv').dataset.t !== String(st.preview_t)) {
    $('r-pv').src = `/api/result/grasp_preview.jpg?t=${st.preview_t}`; $('r-pv').dataset.t = String(st.preview_t);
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
    $('finish').disabled = st.job !== '自動夾取' || st.auto_finish;
    $('finish').classList.toggle('on', !!st.auto_finish);
    $('finish').textContent = st.auto_finish ? '這個做完就停…' : '做完這個就停';
    $('pause').textContent = st.paused ? '繼續' : '暫停'; $('pause').classList.toggle('on', !!st.paused);
    $('status').textContent = (st.paused ? '⏸ 暫停中　' : '') + (st.job ? `執行中：${st.job}` : '待命') + (st.fake_arm ? '　｜　假手臂' : '　｜　SO-101 已連線') +
      (st.camera ? '' : '　｜　沒有 webcam');
    $('calibstate').innerHTML = Object.entries(st.calib).map(([k, v]) =>
      `<span class="pill ${v ? 'ok' : 'no'}">${v ? '✓' : '✗'} ${k}</span>`).join('');
    $('charn').textContent = st.charuco_n + ' 張';
    const fo = st.focus;
    $('focusbtn').disabled = !(fo && fo.supported);
    $('focusbtn').textContent = fo && fo.locked ? '改回自動對焦' : '鎖定焦距';
    $('focusst').textContent = !fo ? '沒有相機' : !fo.supported ? '定焦相機，不用鎖' : fo.locked ? `焦距鎖定 ${fo.value}` : '自動對焦中';
    $('focusst').className = 'pill ' + (fo && (fo.locked || !fo.supported) ? 'ok' : 'no');
    if (st.q && !slidersBuilt) buildSliders();
    const pk = JSON.stringify([(st.q || []).map(v => Math.round(v * 2)), Math.round(st.gripper), st.roi, st.calib]);
    if (pk !== pvKey && $('tab-arm').classList.contains('on')) { pvKey = pk; armPreview(); }     // 手臂動了 → 藍色跟著更新
    if (st.gap_table && !gapFilled) {     // 夾爪開口表欄位顯示目前在用的值(公尺 → mm)
      const mm = (pct) => { const r = st.gap_table.find(x => x[0] === pct); return r ? +(r[1] * 1000).toFixed(1) : ''; };
      $('g0').value = mm(0); $('g25').value = mm(25); $('g50').value = mm(50); gapFilled = true;
    }
    if (st.roi && st.roi.center_m && !$('roi-cx').value) {
      fillRoi(st.roi);
      $('roi-en').checked = !!st.roi.enabled;
    }
    $('posetab').innerHTML = st.poses.map((p, i) => `<tr><td>${p.note}</td><td class="note">${st.joints.map(j => p.joints_deg[j].toFixed(0)).join(', ')}</td>
      <td style="white-space:nowrap"><button class="b ghost" onclick='showPose(st.poses[${i}])'>預覽</button> <button class="b ghost" onclick='goPose(st.poses[${i}])'>移過去</button></td></tr>`).join('');
    const pend = st.pending && Object.keys(st.pending).length;
    $('pendcard').style.display = pend ? '' : 'none';
    if (pend) $('pending').textContent = JSON.stringify(st.pending, null, 1).slice(0, 1500);
    if (st.has_result) renderResult();
  } catch (e) { $('status').textContent = '跟伺服器斷線'; }
  setTimeout(poll, 700);
}

// ── ROI：在即時畫面上點角 ──
let roiPts = [];
const cm = (m) => +(m * 100).toFixed(1);
function fillRoi(r) {
  $('roi-cx').value = cm(r.center_m[0]); $('roi-cy').value = cm(r.center_m[1]);
  $('roi-w').value = cm(r.size_m[0]); $('roi-h').value = cm(r.size_m[1]); $('roi-yaw').value = r.yaw_deg || 0;
}
function drawRoiDots() {
  $('roidots').innerHTML = roiPts.map((p, i) =>
    `<div style="position:absolute; left:${p[0] * 100}%; top:${p[1] * 100}%; transform:translate(-50%,-50%);
      width:16px; height:16px; border-radius:8px; background:#FF00FF; color:#fff; font:bold 11px/16px sans-serif;
      text-align:center; box-shadow:0 0 0 2px #fff">${i + 1}</div>`).join('');
}
async function roiUpdate() {
  drawRoiDots();
  if (roiPts.length < 2) { $('roimsg').textContent = roiPts.length ? '再點一個角' : ''; return; }
  const j = await post('/api/roi/from_pixels', {points: roiPts});
  if (j.roi) {
    fillRoi(j.roi); $('roi-en').checked = true;
    $('roimsg').textContent = `預覽 ${cm(j.roi.size_m[0])}×${cm(j.roi.size_m[1])}cm` +
      ((j.warnings || []).length ? '；注意：' + j.warnings.join('；') : '，沒問題就按「存」');
  }
}
function roiClear() { roiPts = []; post('/api/roi/from_pixels', {points: []}); drawRoiDots(); $('roimsg').textContent = ''; }
$('roiimg').addEventListener('click', e => {
  const r = e.target.getBoundingClientRect();
  if (roiPts.length >= 4) roiPts = [];
  roiPts.push([(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]);
  roiUpdate();
});
function roiLoop() {     // 校正分頁開著時更新 ROI 用的即時畫面
  const img = $('roiimg');
  if ($('tab-cal') && $('tab-cal').classList.contains('on') && st && st.camera) {
    const n = new Image(); n.onload = () => { img.src = n.src; setTimeout(roiLoop, 250); };
    n.onerror = () => setTimeout(roiLoop, 1000); n.src = '/api/live.jpg?t=' + Date.now();
  } else setTimeout(roiLoop, 600);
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

loadImages(); poll(); liveLoop(); roiLoop();
