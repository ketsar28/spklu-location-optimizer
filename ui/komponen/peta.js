/* Peta interaktif untuk tiga halaman: rencana, cek, dan stasiun.
   Puluhan ribu titik digambar langsung dengan WebGL, jadi tetap halus di HP. */

const STYLES = {
  light: "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
  dark: "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
};
// Dipakai bila peta dasar tidak terjangkau, supaya titik dan lokasinya tetap tampil.
const PLAIN = { light: "#e9edf3", dark: "#10151e" };
const INK = {
  light: { blue: "#0b57c4", orange: "#d9590b", edge: "#ffffff" },
  dark: { blue: "#4c8dff", orange: "#e8691c", edge: "#10151e" },
};
const ZONES = {
  light: ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
  dark: ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
};
const MAINLAND = [[-125.2, 24.2], [-66.6, 49.6]];
const [LON, LAT] = [[-180, 120], [15, 60]]; // sama dengan scripts/buat_data_peta.py
const FIRST_YEAR = 2010;
const PLAY_MS = 9000;

const instances = new WeakMap();

/* ---------- Pustaka dan berkas ---------- */

function loadLibrary() {
  if (window.maplibregl) return Promise.resolve(window.maplibregl);
  // Dipasang lewat blob, karena berkas .js di folder static bisa dikirim sebagai teks biasa.
  window.__petaPustaka ??= asset("maplibre-gl.js").then((reply) => reply.text())
    .then((code) => new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = URL.createObjectURL(new Blob([code], { type: "text/javascript" }));
      script.onload = () => resolve(window.maplibregl);
      script.onerror = () => reject(new Error("Pustaka peta gagal dijalankan"));
      document.head.append(script);
    }))
    .catch((error) => {
      window.__petaPustaka = undefined;
      throw error;
    });
  return window.__petaPustaka;
}

const files = new Map();
function binary(name) {
  if (!files.has(name)) {
    files.set(name, asset(name).then((reply) => reply.arrayBuffer()).catch((error) => {
      files.delete(name);
      throw error;
    }));
  }
  return files.get(name);
}

const mercatorX = (lon) => (lon + 180) / 360;
const mercatorY = (lat) => 0.5 - Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) / (2 * Math.PI);
const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

/* ---------- Titik dalam jumlah besar ---------- */

const POINTS = [`
  uniform mat4 uMatrix; uniform float uSize, uNow, uGrow;
  attribute vec2 aAt; attribute float aSize, aWhen; attribute vec4 aColor;
  varying vec4 vColor;
  void main() {
    gl_Position = uMatrix * vec4(aAt, 0., 1.);
    float age = uNow - aWhen, on = step(0., age) * step(.001, aColor.a);
    gl_PointSize = on * uSize * (aSize + uGrow * 1.6 * exp(-age * 2.2));
    vColor = vec4(aColor.rgb, aColor.a * on);
  }`, `
  precision mediump float; varying vec4 vColor;
  void main() {
    float edge = smoothstep(1., .72, length(gl_PointCoord - .5) * 2.) * vColor.a;
    if (edge < .01) discard;
    gl_FragColor = vec4(vColor.rgb * edge, edge);
  }`];

class PointLayer {
  constructor(id, count) {
    Object.assign(this, { id, type: "custom", renderingMode: "2d", count, now: 1e6, grow: 0, near: 1, dirty: true });
    this.at = new Float32Array(count * 2);
    this.size = new Float32Array(count).fill(1);
    this.when = new Float32Array(count);
    this.color = new Uint8Array(count * 4);
  }

  onAdd(map, gl) {
    this.map = map;
    this.program = gl.createProgram();
    [gl.VERTEX_SHADER, gl.FRAGMENT_SHADER].forEach((kind, i) => {
      const shader = gl.createShader(kind);
      gl.shaderSource(shader, POINTS[i]);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) console.warn(gl.getShaderInfoLog(shader));
      gl.attachShader(this.program, shader);
    });
    gl.linkProgram(this.program);
    this.buffers = [["at", 2, gl.FLOAT], ["size", 1, gl.FLOAT], ["when", 1, gl.FLOAT], ["color", 4, gl.UNSIGNED_BYTE]]
      .map(([name, width, kind]) => ({
        name, width, kind, buffer: gl.createBuffer(),
        slot: gl.getAttribLocation(this.program, `a${name[0].toUpperCase()}${name.slice(1)}`),
      }));
    this.dirty = true;
  }

  render(gl, args) {
    gl.useProgram(this.program);
    if (gl.bindVertexArray) gl.bindVertexArray(null);
    for (const { name, width, kind, buffer, slot } of this.buffers) {
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      if (this.dirty) gl.bufferData(gl.ARRAY_BUFFER, this[name], gl.STATIC_DRAW);
      gl.enableVertexAttribArray(slot);
      gl.vertexAttribPointer(slot, width, kind, kind === gl.UNSIGNED_BYTE, 0, 0);
    }
    this.dirty = false;
    const uniform = (name) => gl.getUniformLocation(this.program, name);
    gl.uniformMatrix4fv(uniform("uMatrix"), false, args.defaultProjectionData?.mainMatrix ?? args);
    const zoom = this.map.getZoom();
    gl.uniform1f(uniform("uSize"), devicePixelRatio * this.near * Math.min(11, 1.5 * 1.32 ** Math.max(0, zoom - 2.5)));
    gl.uniform1f(uniform("uNow"), this.now);
    gl.uniform1f(uniform("uGrow"), this.grow);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(gl.POINTS, 0, this.count);
  }

  place(i, lon, lat) {
    this.at[2 * i] = mercatorX(lon);
    this.at[2 * i + 1] = mercatorY(lat);
  }

  paint(i, [r, g, b], alpha) {
    this.color.set([r, g, b, alpha], 4 * i);
  }

  changed() {
    this.dirty = true;
    this.map?.triggerRepaint();
  }

  nearest({ lng, lat }) {
    const [x, y] = [mercatorX(lng), mercatorY(lat)];
    let [best, found] = [Infinity, -1];
    for (let i = 0; i < this.count; i++) {
      if (!this.color[4 * i + 3] || this.when[i] > this.now) continue;
      const gap = (this.at[2 * i] - x) ** 2 + (this.at[2 * i + 1] - y) ** 2;
      if (gap < best) [best, found] = [gap, i];
    }
    const pixels = Math.sqrt(best) * 512 * 2 ** this.map.getZoom();
    return pixels < 14 ? found : -1;
  }
}

/* ---------- Alat bantu ---------- */

function circle([lon, lat], km, steps = 56) {
  const [dy, dx] = [km / 111.2, km / (111.2 * Math.cos((lat * Math.PI) / 180))];
  return [Array.from({ length: steps + 1 }, (_, i) => {
    const angle = (i / steps) * Math.PI * 2;
    return [lon + dx * Math.cos(angle), lat + dy * Math.sin(angle)];
  })];
}

function setSource(map, id, features) {
  const data = { type: "FeatureCollection", features };
  if (map.getSource(id)) map.getSource(id).setData(data);
  else map.addSource(id, { type: "geojson", data });
}

function drawCircles(state, circles, color) {
  setSource(state.map, "jangkauan", circles.map((coordinates, i) => ({
    type: "Feature", properties: { i }, geometry: { type: "Polygon", coordinates },
  })));
  if (!state.map.getLayer("jangkauan")) {
    state.map.addLayer({ id: "jangkauan", type: "fill", source: "jangkauan", paint: { "fill-opacity": 0.17 } });
    state.map.addLayer({ id: "jangkauan-tepi", type: "line", source: "jangkauan", paint: { "line-width": 1.6 } });
  }
  state.map.setPaintProperty("jangkauan", "fill-color", color);
  state.map.setPaintProperty("jangkauan-tepi", "line-color", color);
}

function popup(state, title, lines) {
  const body = document.createElement("div");
  body.append(make("b", "", title), ...lines.map((line) => make("span", "", line)));
  return new state.library.Popup({ offset: 14, closeButton: false, maxWidth: "270px" }).setDOMContent(body);
}

function marker(state, node, at, content, options = {}) {
  const made = new state.library.Marker({ element: node, ...options }).setLngLat(at);
  if (content) made.setPopup(content);
  made.addTo(state.map);
  state.markers.push(made);
  return made;
}

function fit(state, bounds, options = {}) {
  const { clientWidth, clientHeight } = state.map.getContainer();
  const padding = Math.round(Math.max(18, Math.min(60, clientWidth * 0.06, clientHeight * 0.1)));
  state.home = bounds;
  state.view = { padding, maxZoom: 10, ...options };
  state.moved = false;
  state.map.fitBounds(bounds, { ...state.view, duration: calm.matches || !state.fitted ? 0 : 1300 });
  state.fitted = true;
}

function addPoints(state, layer) {
  if (state.map.getLayer(layer.id)) state.map.removeLayer(layer.id);
  // Titik diletakkan di bawah nama kota supaya nama tetap terbaca.
  const label = state.map.getStyle().layers.find((item) => item.type === "symbol");
  state.map.addLayer(layer, label?.id);
}

function clearScene(state) {
  cancelAnimationFrame(state.frame);
  state.stopWaiting?.();
  state.playing = false;
  state.markers.forEach((item) => item.remove());
  state.markers = [];
  state.onMapClick = undefined;
  state.map?.getCanvas().style.removeProperty("cursor");
}

/* ---------- Halaman rencana ---------- */

async function drawPlan(state) {
  const { data, map } = state;
  const ink = INK[state.theme];
  const spots = new Uint16Array(await binary("wilayah.bin"));
  if (state.data !== data || !state.ready) return;
  const weight = Uint8Array.from(atob(data.weight), (char) => char.charCodeAt(0));
  const layer = new PointLayer("kebutuhan", weight.length);
  const color = rgb(ink.orange);
  for (let i = 0; i < weight.length; i++) {
    layer.place(i, LON[0] + (spots[2 * i] / 65535) * LON[1], LAT[0] + (spots[2 * i + 1] / 65535) * LAT[1]);
    layer.size[i] = 0.7 + (weight[i] / 255) * 3.6;
    layer.paint(i, color, weight[i] ? 70 + weight[i] * 0.45 : 0);
  }
  addPoints(state, layer);

  drawCircles(state, data.sites.map(({ at }) => circle(at, data.radius)), ink.blue);
  state.nodes = data.sites.map((site) => {
    const node = make("button", "lokasi");
    node.append(make("span", "", site.order));
    node.setAttribute("aria-label", `Lokasi ${site.order}, ${site.title}`);
    marker(state, node, site.at, popup(state, site.title, site.lines));
    return node;
  });
  const bounds = new state.library.LngLatBounds();
  data.sites.forEach(({ at }) => circle(at, data.radius, 4)[0].forEach((point) => bounds.extend(point)));
  const wide = bounds.getEast() - bounds.getWest() > 45;
  fit(state, wide ? MAINLAND : bounds, { maxZoom: 9.5 });

  state.slider.max = data.sites.length;
  state.slider.setAttribute("aria-label", "Jumlah lokasi yang sudah dibangun");
  state.last = data.sites.length;
  state.show = (value) => {
    const count = Math.round(value);
    state.nodes.forEach((node, i) => node.classList.toggle("belum", i >= count));
    for (const id of ["jangkauan", "jangkauan-tepi"]) map.setFilter(id, ["<", ["get", "i"], count]);
    state.label.textContent = count
      ? `${count} lokasi, ${percent(data.sites[count - 1].share, 1)} terjangkau`
      : "Belum ada yang dibangun";
  };
  if (calm.matches) setValue(state, state.last);
  else {
    setValue(state, 0);
    state.stopWaiting = whenSeen(state.bar.parentElement, () => setPlaying(state, true));
  }
}

/* ---------- Halaman cek ---------- */

function drawArea(state) {
  const { data, map } = state;
  const ink = INK[state.theme];
  drawCircles(state, [circle(data.at, data.radius)], data.short ? ink.orange : ink.blue);
  data.stations.forEach(({ at, title, lines, fast }) => {
    const node = make("button", `stasiun${fast ? " cepat" : ""}`);
    node.setAttribute("aria-label", title);
    const made = marker(state, node, at, popup(state, title, lines));
    // Kliknya tidak diteruskan ke peta, supaya wilayah yang dipilih tidak ikut berganti.
    node.onclick = (event) => {
      event.stopPropagation();
      made.togglePopup();
    };
  });
  marker(state, make("div", "pusat", data.label), data.at, null, { anchor: "bottom", offset: [0, -4] });
  const bounds = new state.library.LngLatBounds();
  circle(data.at, data.radius, 8)[0].forEach((point) => bounds.extend(point));
  fit(state, bounds, { maxZoom: 13 });
  map.getCanvas().style.cursor = "crosshair";
  state.onMapClick = ({ lngLat }) =>
    state.component.setTriggerValue("picked", { latitude: lngLat.lat, longitude: lngLat.lng, id: Date.now() });
}

/* ---------- Halaman stasiun ---------- */

async function drawNetwork(state) {
  const { data, map } = state;
  const raw = await binary("stasiun.bin");
  if (state.data !== data || !state.ready) return;
  const count = raw.byteLength / 8;
  const [spots, bytes] = [new Uint16Array(raw), new Uint8Array(raw)];
  const layer = new PointLayer("stasiun", count);
  const base = rgb(INK[state.theme].blue);
  const colors = ZONES[state.theme].map(rgb);
  const states = new Set(data.states);
  const networks = new Set(data.networks);
  const bounds = new state.library.LngLatBounds();
  for (let i = 0; i < count; i++) {
    const [lon, lat] = [LON[0] + (spots[4 * i] / 65535) * LON[1], LAT[0] + (spots[4 * i + 1] / 65535) * LAT[1]];
    const [year, where, network, fast] = bytes.subarray(8 * i + 4, 8 * i + 8);
    layer.place(i, lon, lat);
    layer.when[i] = year;
    const kept = (!states.size || states.has(where)) && (!networks.size || networks.has(network))
      && (data.kind === "semua" || (data.kind === "cepat") === Boolean(fast));
    let color = base;
    if (kept && data.zones.length) {
      let near = Infinity;
      data.zones.forEach(([zoneLat, zoneLon], zone) => {
        const gap = (lat - zoneLat) ** 2 + ((lon - zoneLon) * data.squeeze) ** 2;
        if (gap < near) [near, color] = [gap, colors[zone]];
      });
    }
    layer.paint(i, color, kept ? 165 : 0);
    if (kept) bounds.extend([lon, lat]);
  }
  addPoints(state, layer);
  data.zones.forEach(([lat, lon], zone) => {
    const node = make("div", "zona", zone + 1);
    node.style.setProperty("--warna", ZONES[state.theme][zone]);
    marker(state, node, [lon, lat]);
  });
  if (!bounds.isEmpty()) fit(state, bounds.getEast() - bounds.getWest() > 45 ? MAINLAND : bounds);
  state.onMapClick = ({ lngLat }) => {
    const i = layer.nearest(lngLat);
    if (i < 0) return;
    const [year, where, network, fast] = bytes.subarray(8 * i + 4, 8 * i + 8);
    popup(state, data.networkNames[network] ?? "Jaringan lain", [
      data.stateNames[where], year ? `Dibuka ${FIRST_YEAR + year}` : `Dibuka ${FIRST_YEAR} atau sebelumnya`,
      fast ? "Ada pengisian cepat" : "Pengisian biasa",
    ]).setLngLat(lngLat).addTo(map);
  };

  state.slider.max = data.totals.length - 1;
  state.slider.setAttribute("aria-label", "Tahun");
  state.last = data.totals.length - 1;
  state.show = (value, moving) => {
    layer.now = moving ? value : Math.round(value);
    layer.grow = moving ? 1 : 0;
    map.triggerRepaint();
    const index = Math.min(state.last, Math.floor(value + 0.001));
    state.label.textContent = `${FIRST_YEAR + index}: ${number(data.totals[index])} stasiun`;
  };
  setValue(state, state.last);
}

/* ---------- Pemutar ---------- */

function setValue(state, value, moving = false) {
  state.value = clamp(value, 0, state.last);
  state.slider.value = state.value;
  state.show(state.value, moving);
  state.slider.setAttribute("aria-valuetext", state.label.textContent);
}

function setPlaying(state, playing) {
  cancelAnimationFrame(state.frame);
  state.stopWaiting?.();
  state.playing = playing;
  state.button.textContent = playing ? "Jeda" : "Putar";
  if (!playing) return;
  if (state.value >= state.last) setValue(state, 0, true);
  let before = performance.now();
  const tick = (now) => {
    const step = (Math.min(now - before, 100) / PLAY_MS) * state.last;
    before = now;
    const done = state.value + step >= state.last;
    setValue(state, done ? state.last : state.value + step, !done);
    if (done) setPlaying(state, false);
    else state.frame = requestAnimationFrame(tick);
  };
  state.frame = requestAnimationFrame(tick);
}

function buildControls(state, bar) {
  state.button = make("button", "", "Putar");
  state.slider = make("input");
  Object.assign(state.slider, { type: "range", min: 0, step: "any", value: 0 });
  state.label = make("output");
  state.button.onclick = () => state.show && setPlaying(state, !state.playing);
  state.slider.oninput = () => {
    if (!state.show) return;
    const value = Math.round(Number(state.slider.value));
    setPlaying(state, false);
    setValue(state, value);
  };
  state.slider.onkeydown = (event) => {
    const step = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[event.key];
    if (!step || !state.show) return;
    event.preventDefault();
    setPlaying(state, false);
    setValue(state, Math.round(state.value) + step);
  };
  bar.replaceChildren(state.button, state.slider, state.label);
}

/* ---------- Siklus hidup ---------- */

function draw(state) {
  clearScene(state);
  state.show = undefined;
  const { mode } = state.data;
  state.bar.hidden = mode === "cek";
  if (mode === "cek") return drawArea(state);
  const drawing = mode === "rencana" ? drawPlan(state) : drawNetwork(state);
  return drawing.catch((error) => console.warn("Titik peta tidak termuat:", error.message));
}

async function createState(root, component) {
  const canvas = root.querySelector(".kanvas");
  const state = { markers: [], component, bar: root.querySelector(".kendali"), value: 0, last: 0 };
  instances.set(component.parentElement, state);
  buildControls(state, state.bar);
  try {
    state.library = await loadLibrary();
    if (instances.get(component.parentElement) !== state) return;
    state.theme = currentTheme(root);
    state.map = new state.library.Map({
      container: canvas,
      style: STYLES[state.theme],
      bounds: MAINLAND,
      minZoom: 1.5,
      maxZoom: 15,
      dragRotate: false,
      pitchWithRotate: false,
      cooperativeGestures: true,
      fadeDuration: 0,
      attributionControl: { compact: true },
      locale: {
        "CooperativeGesturesHandler.WindowsHelpText": "Tahan Ctrl sambil menggulir untuk memperbesar peta",
        "CooperativeGesturesHandler.MacHelpText": "Tahan ⌘ sambil menggulir untuk memperbesar peta",
        "CooperativeGesturesHandler.MobileHelpText": "Pakai dua jari untuk menggeser peta",
        "NavigationControl.ZoomIn": "Perbesar",
        "NavigationControl.ZoomOut": "Perkecil",
      },
    });
  } catch (error) {
    canvas.replaceChildren(make("div", "pesan", "Peta tidak bisa ditampilkan di peramban ini. Hasil lengkapnya tetap ada di bawah."));
    state.bar.hidden = true;
    console.error(error);
    return;
  }
  const { map } = state;
  map.touchZoomRotate.disableRotation();
  map.addControl(new state.library.NavigationControl({ showCompass: false }), "top-right");
  map.on("click", (event) => state.onMapClick?.(event));
  const scale = () => root.classList.toggle("jauh", map.getZoom() < 6);
  map.on("zoom", scale);
  scale();
  // Ukuran layar berubah atau HP diputar: paskan lagi, kecuali petanya sudah digeser sendiri.
  map.on("movestart", ({ originalEvent }) => { state.moved ||= Boolean(originalEvent); });
  map.on("resize", () => {
    if (state.home && !state.moved) map.fitBounds(state.home, { ...state.view, duration: 0 });
  });
  map.on("error", ({ error }) => {
    console.warn("Peta:", error?.message);
    if (state.ready || state.plain) return;
    state.plain = true;
    const paint = { "background-color": PLAIN[state.theme] };
    map.setStyle({ version: 8, sources: {}, layers: [{ id: "latar", type: "background", paint }] });
  });
  // Terpanggil saat pertama dimuat dan setiap kali tema berganti.
  map.on("style.load", () => {
    state.ready = true;
    state.plain = false;
    draw(state);
  });
}

export default function (component) {
  const { data, parentElement } = component;
  const root = parentElement.querySelector(".peta");
  const signature = JSON.stringify(data);
  const state = instances.get(parentElement);

  if (!state) {
    createState(root, component);
    Object.assign(instances.get(parentElement), { data, signature });
  } else {
    state.component = component;
    const changed = state.signature !== signature;
    if (changed) Object.assign(state, { data, signature });
    const theme = currentTheme(root);
    if (state.map && theme !== state.theme) {
      state.theme = theme;
      state.ready = false;
      state.map.setStyle(STYLES[theme]);
    } else if (changed && state.ready) {
      draw(state);
    }
  }

  return () => {
    const current = instances.get(parentElement);
    if (!current) return;
    clearScene(current);
    current.map?.remove();
    instances.delete(parentElement);
  };
}
