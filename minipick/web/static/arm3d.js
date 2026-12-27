// 手臂 3D 姿態預覽：純 WebGL，不用外部函式庫(現場沒有網路也能用)。
// 網格來自 /api/arm/mesh，每個連桿的位置由後端 FK 算好(/api/arm/preview)，前端只負責畫。
// 座標 = 手臂底座座標(公尺)，z 朝上。
const Arm3D = (() => {
  let gl, cv, prog, U = {}, parts = [], data = null, dirty = true;
  const view = {yaw: -55, pitch: 24, dist: 0.8, at: [0.14, 0, 0.12]};
  const HOME = JSON.parse(JSON.stringify(view));
  const VS = `#version 300 es
    in vec3 p; uniform mat4 VP, M; uniform float unit; out vec3 w;
    void main() { w = (M * vec4(p * unit, 1.)).xyz; gl_Position = VP * vec4(w, 1.); }`;
  const FS = `#version 300 es
    precision highp float; in vec3 w; uniform vec4 color; uniform vec3 eye; uniform float lit; out vec4 o;
    void main() {
      float k = 1.;
      if (lit > .5) { vec3 v = normalize(eye - w), n = normalize(cross(dFdx(w), dFdy(w)));
        if (dot(n, v) < 0.) n = -n;
        k = .42 + .38 * max(dot(n, normalize(vec3(.3, -.4, .9))), 0.) + .28 * dot(n, v); }
      o = vec4(color.rgb * k, color.a); }`;

  // ── 4x4 矩陣(column-major) ──
  const mul = (a, b) => { const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
    return o; };
  const I4 = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  function camera() {
    const y = view.yaw * Math.PI / 180, p = view.pitch * Math.PI / 180;
    const back = [Math.cos(p) * Math.cos(y), Math.cos(p) * Math.sin(y), Math.sin(p)];     // 目標 → 眼睛
    const right = [-Math.sin(y), Math.cos(y), 0], up = cross(back, right);
    const eye = view.at.map((v, i) => v + back[i] * view.dist);
    const V = new Float32Array([right[0], up[0], back[0], 0, right[1], up[1], back[1], 0, right[2], up[2], back[2], 0,
      -dot(right, eye), -dot(up, eye), -dot(back, eye), 1]);
    const f = 1 / Math.tan(19 * Math.PI / 180), n = 0.02, z = 5;
    const P = new Float32Array([f * cv.height / cv.width, 0, 0, 0, 0, f, 0, 0, 0, 0, (z + n) / (n - z), -1, 0, 0, 2 * z * n / (n - z), 0]);
    return {VP: mul(P, V), eye, right, up};
  }

  function buffer(verts, faces) {
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, verts instanceof Int16Array ? gl.SHORT : gl.FLOAT, false, 0, 0);
    if (faces) { gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, faces, gl.STATIC_DRAW); }
    gl.bindVertexArray(null);
    return vao;
  }
  const bytes = (s) => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;

  let dyn;
  function shape(pts, mode, color) {      // 桌面格線、tag、ROI 這些簡單圖形
    gl.bindVertexArray(dyn.vao); gl.bindBuffer(gl.ARRAY_BUFFER, dyn.buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(pts.flat()), gl.DYNAMIC_DRAW);
    gl.uniformMatrix4fv(U.M, false, I4); gl.uniform1f(U.unit, 1); gl.uniform1f(U.lit, 0); gl.uniform4fv(U.color, color);
    gl.drawArrays(mode, 0, pts.length);
  }
  function arm(frames, colors, skip) {
    gl.uniform1f(U.lit, 1);
    for (const p of parts) {
      if (!frames[p.link] || p.link === skip) continue;
      gl.uniformMatrix4fv(U.M, false, frames[p.link]); gl.uniform1f(U.unit, p.unit);
      gl.uniform4fv(U.color, colors[p.part]);
      gl.bindVertexArray(p.vao); gl.drawElements(gl.TRIANGLES, p.n, gl.UNSIGNED_SHORT, 0);
    }
  }

  function draw() {
    requestAnimationFrame(draw);
    const w = Math.round(cv.clientWidth * devicePixelRatio), h = Math.round(cv.clientHeight * devicePixelRatio);
    if (!w || !h) return;                 // 分頁沒開著
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; dirty = true; }
    if (!dirty || !data) return;
    dirty = false;
    gl.viewport(0, 0, w, h); gl.clearColor(.945, .933, .902, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(prog); gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND);
    const c = camera();
    gl.uniformMatrix4fv(U.VP, false, c.VP); gl.uniform3fv(U.eye, c.eye);
    const [a, b, d] = data.table.plane, Z = (x, y, up = 0) => [x, y, a + b * x + d * y + up];     // 桌面(tag 平面)高度
    const quad = (q, up) => [q[0], q[1], q[2], q[0], q[2], q[3]].map(p => Z(p[0], p[1], up));
    const grid = [];
    for (let i = -8; i <= 8; i++) grid.push(Z(-.3, i * .05), Z(.5, i * .05));
    for (let i = -6; i <= 10; i++) grid.push(Z(i * .05, -.4), Z(i * .05, .4));
    shape(grid, gl.LINES, [.78, .75, .68, 1]);
    if (data.table.tag) shape(quad(data.table.tag, .001), gl.TRIANGLES, [.15, .17, .22, 1]);
    if (data.table.roi) shape(data.table.roi.map(p => Z(p[0], p[1], .002)), gl.LINE_LOOP, [.80, .55, 0, 1]);
    const bad = data.target.clear_m < 0;
    arm(data.target.frames, {print: bad ? [.86, .25, .20, 1] : [.93, .53, .24, 1], motor: [.27, .29, .34, 1]});
    if (data.differs) {                   // 目前位置：半透明藍色。先只寫深度，再上色，才不會看到裡面的零件
      const blue = {print: [.22, .47, .78, .5], motor: [.12, .27, .50, .5]};
      gl.colorMask(false, false, false, false); arm(data.current.frames, blue, 'base_link'); gl.colorMask(true, true, true, true);
      gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthFunc(gl.LEQUAL);
      arm(data.current.frames, blue, 'base_link'); gl.depthFunc(gl.LESS); gl.disable(gl.BLEND);
    }
  }

  function mouse() {
    let last = null;
    cv.addEventListener('pointerdown', e => { last = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); });
    cv.addEventListener('pointerup', () => last = null);
    cv.addEventListener('pointercancel', () => last = null);
    cv.addEventListener('pointermove', e => {
      if (!last) return;
      const dx = e.clientX - last[0], dy = e.clientY - last[1]; last = [e.clientX, e.clientY];
      if (e.shiftKey || e.buttons === 4) {
        const c = camera(), s = view.dist * .69 / cv.clientHeight;
        view.at = view.at.map((v, i) => v - c.right[i] * dx * s + c.up[i] * dy * s);
      } else { view.yaw -= dx * .4; view.pitch = Math.max(-5, Math.min(89, view.pitch + dy * .4)); }
      dirty = true;
    });
    cv.addEventListener('wheel', e => { e.preventDefault(); view.dist = Math.max(.25, Math.min(2.5, view.dist * Math.exp(e.deltaY * .001))); dirty = true; }, {passive: false});
  }

  async function init(canvas) {
    cv = canvas; gl = cv.getContext('webgl2', {antialias: true, alpha: false});
    if (!gl) throw new Error('瀏覽器不支援 WebGL2');
    prog = gl.createProgram();
    for (const [t, src] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS]]) {
      const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(prog, s);
    }
    gl.bindAttribLocation(prog, 0, 'p'); gl.linkProgram(prog);
    for (const n of ['VP', 'M', 'unit', 'color', 'eye', 'lit']) U[n] = gl.getUniformLocation(prog, n);
    dyn = {vao: gl.createVertexArray(), buf: gl.createBuffer()};
    gl.bindVertexArray(dyn.vao); gl.bindBuffer(gl.ARRAY_BUFFER, dyn.buf);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    const m = await (await fetch('/api/arm/mesh')).json();
    parts = m.parts.map(p => { const f = new Uint16Array(bytes(p.f));
      return {link: p.link, part: p.part, unit: m.unit_m, n: f.length, vao: buffer(new Int16Array(bytes(p.v)), f)}; });
    mouse(); draw();
  }
  return {
    init,
    set(d) { data = d; dirty = true; },
    look(yaw, pitch) { Object.assign(view, JSON.parse(JSON.stringify(HOME)), {yaw, pitch}); dirty = true; },
  };
})();
