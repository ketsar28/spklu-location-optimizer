/* Beranda: peta 3D yang mengikuti gulir, dan perbandingan yang bisa digeser. */

const UNIT = 20000;
const YEARS_LOOP = 11000; // lama pertumbuhan dari tahun pertama sampai terakhir, milidetik
const YEARS_REST = 3500;

const CAMERA = `
  uniform vec2 uTarget, uShift; uniform vec4 uView; uniform float uAspect;
  vec4 place(vec3 p) {
    vec2 d = p.xy - uTarget;
    float cb = cos(uView.x), sb = sin(uView.x), cp = cos(uView.y), sp = sin(uView.y);
    vec2 r = vec2(d.x * cb - d.y * sb, d.x * sb + d.y * cb);
    float w = uView.z - p.z * cp + r.y * sp;
    return vec4(vec2(r.x / uAspect, r.y * cp + p.z * sp) * uView.w + uShift * w, 0., w);
  }`;

const BORDER = [`${CAMERA}
  attribute vec2 aAt; uniform float uLight; varying float vLight;
  void main() { gl_Position = place(vec3(aAt, 0.)); vLight = uLight * smoothstep(6.5, 1.5, gl_Position.w); }`, `
  precision mediump float; varying float vLight;
  void main() { gl_FragColor = vec4(vec3(.36, .5, .78) * vLight, 1.); }`];

const LIGHTS = [`${CAMERA}
  attribute vec4 aAt; uniform float uYear, uPixel, uLight; varying vec3 vColor;
  void main() {
    gl_Position = place(vec3(aAt.xy, 0.));
    float age = uYear - aAt.z, size = pow(aAt.w, .42);
    float on = step(0., age), fresh = on * exp(-age * 1.9);
    gl_PointSize = on * clamp(uPixel / gl_Position.w * (.0042 + .0036 * size + .012 * fresh), 1.4, 34.);
    vColor = mix(vec3(.24, .5, 1.), vec3(.95, .98, 1.), clamp(.1 * size + fresh, 0., 1.)) * on * uLight * (.42 + .1 * size + fresh);
  }`, `
  precision mediump float; varying vec3 vColor;
  void main() { gl_FragColor = vec4(vColor * smoothstep(1., .15, length(gl_PointCoord - .5) * 2.), 1.); }`];

const TOWERS = [`${CAMERA}
  attribute vec4 aAt; uniform mediump float uRise; varying float vPart, vTall;
  void main() {
    float up = clamp(uRise * 1.8 - (aAt.x + 1.6) * .25, 0., 1.);
    vTall = aAt.z; vPart = aAt.w;
    gl_Position = place(vec3(aAt.xy, aAt.z * aAt.w * up * (2. - up)));
  }`, `
  precision mediump float; varying float vPart, vTall; uniform mediump float uRise;
  void main() { gl_FragColor = vec4(mix(vec3(.5, .13, .02), vec3(1., .62, .3), vPart) * (.35 + min(vTall * 4., 1.)) * min(uRise * 3., 1.), 1.); }`];

const RINGS = [`${CAMERA}
  attribute vec4 aAt; uniform float uCount, uSize; varying float vLight;
  void main() {
    float on = clamp(uCount - aAt.w, 0., 1.);
    float angle = aAt.z, wide = uSize * (1. + (1. - on) * 3.);
    gl_Position = place(vec3(aAt.xy + vec2(cos(angle), sin(angle)) * wide, (1. - on) * .5));
    vLight = on;
  }`, `
  precision mediump float; varying float vLight;
  void main() { gl_FragColor = vec4(vec3(1., .5, .18) * vLight, vLight); }`];

function program(gl, [vertex, fragment]) {
  const made = gl.createProgram();
  for (const [kind, code] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const shader = gl.createShader(kind);
    gl.shaderSource(shader, code);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(made, shader);
  }
  gl.linkProgram(made);
  if (!gl.getProgramParameter(made, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(made));
  return made;
}

function mesh(gl, shaders, size, values) {
  const made = program(gl, shaders);
  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(gl.ARRAY_BUFFER, values, gl.STATIC_DRAW);
  const slot = gl.getAttribLocation(made, "aAt");
  const spots = new Map();
  return (kind, uniforms) => {
    gl.useProgram(made);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.enableVertexAttribArray(slot);
    gl.vertexAttribPointer(slot, size, gl.FLOAT, false, 0, 0);
    for (const [name, value] of Object.entries(uniforms)) {
      if (!spots.has(name)) spots.set(name, gl.getUniformLocation(made, name));
      const list = Array.isArray(value) ? value : [value];
      gl[`uniform${list.length}fv`](spots.get(name), list);
    }
    gl.drawArrays(kind, 0, values.length / size);
  };
}

function buildScene(canvas, raw, info) {
  const gl = canvas.getContext("webgl", { antialias: true, alpha: false, powerPreference: "high-performance" });
  if (!gl) throw new Error("WebGL tidak tersedia");
  const [borders, lights, towers] = info.bagian;
  const at = (from, count) => raw.subarray(from, from + count);
  const border = Float32Array.from(at(0, borders * 4), (v) => v / UNIT);
  const light = Float32Array.from(at(borders * 4, lights * 4), (v, i) => (i % 4 < 2 ? v / UNIT : v));
  const base = at(borders * 4 + lights * 4, towers * 3);
  const tower = new Float32Array(towers * 8);
  for (let i = 0; i < towers; i++) {
    const [x, y, tall] = [base[3 * i] / UNIT, base[3 * i + 1] / UNIT, Math.sqrt(base[3 * i + 2] / 20) * 0.021];
    tower.set([x, y, tall, 0, x, y, tall, 1], 8 * i);
  }
  // Cincin digambar sebagai pita tipis supaya tebalnya sama di semua layar.
  const ring = [];
  info.lokasi.forEach(([x, y], order) => {
    for (let k = 0; k < 24; k++) ring.push(x, y, (k / 24) * Math.PI * 2, order, x, y, ((k + 1) / 24) * Math.PI * 2, order);
  });
  return {
    gl,
    borders: mesh(gl, BORDER, 2, border),
    lights: mesh(gl, LIGHTS, 4, light),
    towers: mesh(gl, TOWERS, 4, tower),
    rings: mesh(gl, RINGS, 4, new Float32Array(ring)),
  };
}

// Sudut pandang tiap bab: sasaran, arah, kemiringan, jarak, terang stasiun, tinggi menara.
const SHOTS = [
  { x: 0.05, y: 0.02, turn: -0.2, tilt: 0.86, far: 3.25, light: 1, rise: 0 },
  { x: 0.1, y: 0.0, turn: 0, tilt: 0.32, far: 3.6, light: 1, rise: 0 },
  { x: 0.05, y: 0.05, turn: 0.32, tilt: 1.02, far: 3.55, light: 0.24, rise: 1 },
  { x: 0.1, y: 0.0, turn: 0.06, tilt: 0.42, far: 3.6, light: 0.26, rise: 0 },
];

function shotAt(progress) {
  const from = Math.min(Math.floor(progress), SHOTS.length - 2);
  const part = ease(clamp(progress - from));
  return Object.fromEntries(Object.keys(SHOTS[0]).map((key) => [key, mix(SHOTS[from][key], SHOTS[from + 1][key], part)]));
}

function drawScene(scene, canvas, state, now) {
  const { gl } = scene;
  const ratio = Math.min(devicePixelRatio || 1, state.sharp);
  const [width, height] = [canvas.clientWidth, canvas.clientHeight];
  if (!width) return;
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.clearColor(0.039, 0.059, 0.102, 1);
  gl.clear(gl.COLOR_BUFFER_BIT);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE);

  const shot = shotAt(state.progress);
  const upright = width <= 860 && width / height < 1.3;
  const sway = calm.matches ? 0 : 1;
  const zoom = 1.9;
  const story = clamp(state.progress);
  const camera = {
    uTarget: [shot.x, shot.y],
    uView: [
      shot.turn + sway * (Math.sin(now / 8000) * 0.03 + state.pointer[0] * 0.05),
      shot.tilt + sway * state.pointer[1] * 0.03,
      // Di layar tegak peta dijauhkan sampai lebarnya muat.
      upright ? shot.far * clamp(1.3 / (width / height), 1, 2.1) : shot.far * clamp(1.55 / (width / height), 1, 1.4),
      zoom,
    ],
    uShift: upright ? [0, mix(-0.38, 0.28, story)] : [mix(0.42, 0.35, story), mix(-0.06, 0, story)],
    uAspect: width / height,
  };
  scene.borders(gl.LINES, { ...camera, uLight: 0.62 });
  scene.lights(gl.POINTS, { ...camera, uYear: state.year, uPixel: height * ratio * zoom, uLight: shot.light });
  if (shot.rise > 0.02) scene.towers(gl.LINES, { ...camera, uRise: shot.rise });
  const shown = clamp((state.progress - 2.25) / 0.7) * 50;
  if (shown > 0) for (const uSize of [0.03, 0.0312, 0.0324, 0.0336, 0.0348]) scene.rings(gl.LINES, { ...camera, uCount: shown, uSize });
}

function setupStory(root, scroller, scene, info, signal) {
  const story = root.querySelector(".cerita");
  const canvas = story.querySelector("canvas");
  const sign = story.querySelector(".tahun");
  const [label, count] = [sign.querySelector("b"), sign.querySelector("span")];
  const last = info.tahun.length - 1;
  const state = { progress: 0, pointer: [0, 0], sharp: 1.75, year: last, begin: performance.now() };
  const aim = [0, 0];
  let before = 0;
  let slow = 0;

  const target = () => {
    const step = story.querySelector(".panggung").clientHeight || 1;
    return clamp((scroller.getBoundingClientRect().top - story.getBoundingClientRect().top) / step, 0, SHOTS.length - 1);
  };
  story.addEventListener("pointermove", (event) => {
    if (event.pointerType !== "mouse") return;
    aim[0] = (event.clientX / innerWidth) * 2 - 1;
    aim[1] = (event.clientY / innerHeight) * 2 - 1;
  }, { signal });
  canvas.addEventListener("webglcontextlost", () => root.classList.add("tanpa-3d"), { signal });

  state.progress = target();
  animateWhileVisible(canvas, (now) => {
    const gap = Math.min(now - (before || now), 100);
    // Perangkat yang lambat mendapat ketajaman lebih rendah supaya gerakannya tetap halus.
    slow = before && now - before > 45 ? slow + 1 : Math.max(0, slow - 1);
    if (slow > 24 && state.sharp > 0.8) [state.sharp, slow] = [state.sharp * 0.75, 0];
    before = now;
    const follow = calm.matches ? 1 : 1 - Math.exp(-gap / 140);
    state.progress = mix(state.progress, target(), follow);
    state.pointer = state.pointer.map((value, i) => mix(value, aim[i], follow * 0.4));
    const lap = Math.max(0, now - state.begin) % (YEARS_LOOP + YEARS_REST);
    const growing = !calm.matches && state.progress < 0.6;
    state.year = growing ? Math.min(last, (lap / YEARS_LOOP) * last) : last;
    if (!growing) state.begin = now - YEARS_LOOP; // saat kembali ke atas, mulai dari gambar penuh
    const year = Math.floor(state.year + 0.001);
    label.textContent = 2010 + year;
    count.textContent = `${number(info.tahun[year])} stasiun umum`;
    sign.classList.toggle("hilang", state.progress > 0.6);
    drawScene(scene, canvas, state, now);
    return !calm.matches || Math.abs(state.progress - target()) > 0.001;
  }, signal);
  // Bila animasi dimatikan, gambar tetap mengikuti gulir.
  scroller.addEventListener("scroll", () => {
    if (calm.matches) {
      state.progress = target();
      drawScene(scene, canvas, state, 0);
      sign.classList.toggle("hilang", state.progress > 0.6);
    }
  }, { signal, passive: true });
}

function setupCompare(root, info) {
  const board = root.querySelector(".papan");
  const slider = board.querySelector("input");
  const paint = () => {
    const count = Number(slider.value);
    board.querySelector("output").textContent = count;
    board.querySelectorAll(".jalur").forEach((lane) => {
      const share = info[lane.dataset.cara][count - 1];
      lane.style.setProperty("--isi", `${(share / 0.5) * 100}%`);
      lane.querySelector("b").textContent = percent(share, 1);
    });
  };
  slider.oninput = paint;
  paint();
}

const pages = new WeakMap();

export default function (component) {
  const { parentElement } = component;
  const root = parentElement.querySelector(".beranda");
  // Pindah halaman lewat Streamlit, supaya tidak memuat ulang seluruh aplikasi.
  root.onclick = (event) => {
    const link = event.target.closest("a[data-buka]");
    if (!link || event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    component.setTriggerValue("buka", link.dataset.buka);
  };
  if (!pages.has(parentElement)) {
    const controller = new AbortController();
    const { signal } = controller;
    pages.set(parentElement, controller);
    const host = parentElement.host ?? parentElement;
    const scroller = host.closest('[data-testid="stMain"]') ?? document.documentElement;
    const measure = () => root.style.setProperty("--layar", `${scroller.clientHeight}px`);
    const resized = new ResizeObserver(measure);
    resized.observe(scroller);
    signal.addEventListener("abort", () => resized.disconnect());
    measure();
    root.classList.add("siap");

    const shown = new IntersectionObserver((entries) => entries.forEach((entry) => {
      if (entry.isIntersecting) entry.target.classList.add("terlihat");
    }), { threshold: 0.2 });
    root.querySelectorAll(".muncul").forEach((node) => shown.observe(node));
    signal.addEventListener("abort", () => shown.disconnect());

    const facts = asset("beranda.json").then((reply) => reply.json());
    facts.then((info) => {
      const values = {
        stasiun: number(info.stasiun),
        separuh: percent(info.separuh, 1),
        wilayah: number(info.wilayah),
        terjangkau: percent(info.terjangkau),
      };
      root.querySelectorAll("[data-isi]").forEach((node) => { node.textContent = values[node.dataset.isi]; });
      setupCompare(root, info);
    }).catch((error) => {
      root.querySelector(".banding").hidden = true;
      console.warn(error.message);
    });
    Promise.all([facts, asset("beranda.bin").then((reply) => reply.arrayBuffer())]).then(([info, raw]) => {
      if (signal.aborted) return;
      const scene = buildScene(root.querySelector(".panggung canvas"), new Int16Array(raw), info);
      signal.addEventListener("abort", () => scene.gl.getExtension("WEBGL_lose_context")?.loseContext());
      setupStory(root, scroller, scene, info, signal);
    }).catch((error) => {
      root.classList.add("tanpa-3d");
      console.warn("Peta 3D tidak ditampilkan:", error.message);
    });
  }
  return () => {
    pages.get(parentElement)?.abort();
    pages.delete(parentElement);
  };
}
