/* Papan 3D di Beranda: peta Amerika Serikat dari petak segi enam yang bisa disentuh. */

const TONES = {
  bare: [0.96, 0.975, 0.95], blue: [0.12, 0.46, 0.98], navy: [0.05, 0.25, 0.66],
  orange: [1, 0.4, 0.04], yellow: [1, 0.8, 0.16], shade: [0.026, 0.3, 0.215],
};
const DROP = 900; // lama satu petak jatuh ke papan, milidetik
const TURN = 560; // lama satu petak berbalik

const VERTEX = `
  attribute vec3 aPoint, aNormal; attribute vec4 aSpot; attribute vec3 aTone; attribute float aAngle;
  uniform vec2 uTarget, uShift; uniform vec4 uView; uniform float uAspect, uFlat;
  varying vec3 vColor;
  void main() {
    vec3 p = vec3(aPoint.xy, aPoint.z * aSpot.w), n = aNormal;
    float c = cos(aAngle), s = sin(aAngle), middle = aSpot.w * .5;
    p = vec3(p.x, p.y * c - (p.z - middle) * s, p.y * s + (p.z - middle) * c + middle);
    n = vec3(n.x, n.y * c - n.z * s, n.y * s + n.z * c);
    p += vec3(aSpot.xy, aSpot.z);
    vec2 d = p.xy - uTarget;
    float cb = cos(uView.x), sb = sin(uView.x), cp = cos(uView.y), sp = sin(uView.y);
    vec2 r = vec2(d.x * cb - d.y * sb, d.x * sb + d.y * cb);
    float w = uView.z - p.z * cp + r.y * sp;
    gl_Position = vec4(vec2(r.x / uAspect, r.y * cp + p.z * sp) * uView.w + uShift * w, ((w - 1.) / 5. - 1.) * w, w);
    vec2 across = vec2(n.x * cb - n.y * sb, n.x * sb + n.y * cb);
    float light = max(dot(vec3(across, n.z), normalize(vec3(-.45, -.5, .9))), 0.);
    vColor = aTone * mix(.5 + .58 * light, 1., uFlat);
  }`;
const FRAGMENT = `
  precision mediump float; varying vec3 vColor;
  void main() { gl_FragColor = vec4(vColor, 1.); }`;

// Benda putar dari garis tepi [jari-jari, tinggi], dari bawah ke atas.
function lathe(profile, sides, start = 0) {
  const points = [];
  for (let k = 0; k < sides; k++) {
    const [a, b] = [start + (k / sides) * Math.PI * 2, start + ((k + 1) / sides) * Math.PI * 2];
    const face = (a + b) / 2;
    for (let i = 0; i < profile.length - 1; i++) {
      const [[r1, z1], [r2, z2]] = [profile[i], profile[i + 1]];
      const long = Math.hypot(r2 - r1, z2 - z1) || 1;
      const [out, up] = [(z2 - z1) / long, (r1 - r2) / long];
      const at = (r, z, angle) => {
        const turn = sides > 6 ? angle : face;
        points.push(r * Math.cos(angle), r * Math.sin(angle), z, out * Math.cos(turn), out * Math.sin(turn), up);
      };
      at(r1, z1, a); at(r1, z1, b); at(r2, z2, b);
      at(r1, z1, a); at(r2, z2, b); at(r2, z2, a);
    }
  }
  return new Float32Array(points);
}

function createPainter(canvas) {
  const gl = canvas.getContext("webgl2", { antialias: true, alpha: true, powerPreference: "high-performance" });
  if (!gl) throw new Error("WebGL tidak tersedia");
  const program = gl.createProgram();
  for (const [kind, code] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
    const shader = gl.createShader(kind);
    gl.shaderSource(shader, code);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  gl.enable(gl.DEPTH_TEST);
  const spots = Object.fromEntries(["uTarget", "uShift", "uView", "uAspect", "uFlat"].map((name) => [name, gl.getUniformLocation(program, name)]));
  const slot = (name) => gl.getAttribLocation(program, name);

  // Setiap jenis benda digambar sekaligus. Satu benda memakai 8 angka: letak, tinggi, warna, sudut.
  const shape = (points, limit) => {
    const array = gl.createVertexArray();
    gl.bindVertexArray(array);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, points, gl.STATIC_DRAW);
    for (const [name, from] of [["aPoint", 0], ["aNormal", 12]]) {
      gl.enableVertexAttribArray(slot(name));
      gl.vertexAttribPointer(slot(name), 3, gl.FLOAT, false, 24, from);
    }
    const data = new Float32Array(limit * 8);
    const buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, data.byteLength, gl.DYNAMIC_DRAW);
    for (const [name, size, from] of [["aSpot", 4, 0], ["aTone", 3, 16], ["aAngle", 1, 28]]) {
      gl.enableVertexAttribArray(slot(name));
      gl.vertexAttribPointer(slot(name), size, gl.FLOAT, false, 32, from);
      gl.vertexAttribDivisor(slot(name), 1);
    }
    let count = 0;
    return {
      clear() { count = 0; },
      add(x, y, z, tall, tone, angle = 0) {
        if (count < limit) data.set([x, y, z, tall, tone[0], tone[1], tone[2], angle], 8 * count++);
      },
      draw(flat = 0) {
        if (!count) return;
        gl.bindVertexArray(array);
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, data.subarray(0, 8 * count));
        gl.uniform1f(spots.uFlat, flat);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, points.length / 6, count);
      },
    };
  };
  const begin = (camera) => {
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    for (const [name, value] of Object.entries(camera)) {
      const list = [].concat(value);
      gl[`uniform${list.length}fv`](spots[name], list);
    }
  };
  return { gl, shape, begin };
}

function createBoard(canvas, info, tell) {
  const { gl, shape, begin } = createPainter(canvas);
  const side = info.sisi / 1000;
  const last = info.tahun.length - 1;
  const worst = Math.max(...info.petak.map((tile) => tile[3]));
  const left = Math.min(...info.petak.map((tile) => tile[0])) / 1000;
  const tiles = info.petak.map(([x, y, name, short, picked, opened]) => ({
    x: x / 1000, y: y / 1000, name, short, picked, opened: opened || null,
    heat: (short / worst) ** 0.42, lift: 0, speed: 0, tone: TONES.bare, tall: 0.03, turn: 0,
    begin: calm.matches ? -1e9 : (x / 1000 - left) * 330 + Math.random() * 260,
  }));
  const hex = lathe([[side * 0.95, 0], [side * 0.95, 0.78], [side * 0.85, 1], [0, 1]], 6, Math.PI / 6);
  const parts = {
    shade: shape(lathe([[side * 1.06, 0], [0, 0]], 6, Math.PI / 6), tiles.length),
    tile: shape(hex, tiles.length),
    peg: shape(lathe([[side * 0.42, 0], [side * 0.42, 0.9], [side * 0.3, 1], [0, 1]], 12), tiles.length),
    pawn: shape(lathe([[0.03, 0], [0.03, 0.1], [0.018, 0.22], [0.011, 0.55], [0.017, 0.62], [0.023, 0.74], [0.023, 0.84], [0.016, 0.95], [0, 1]], 14), 80),
  };
  const state = {
    mode: "stasiun", year: calm.matches ? last : 0, playing: !calm.matches, turn: -0.16, aim: -0.16, sharp: 1.75,
    pawns: [], waves: [], pointer: null, camera: null, born: performance.now(), modeSince: performance.now(),
    spin: 0, rest: performance.now() + 7500,
  };

  const look = (tile, mode) => {
    if (mode === "stasiun") return { tone: TONES.bare, tall: 0.03 };
    const warm = tile.short ? 0.1 + 0.9 * clamp(tile.heat * 1.35) : 0;
    const tone = TONES.bare.map((value, i) => mix(value, TONES.orange[i], warm));
    return { tone, tall: 0.03 + (mode === "kekurangan" ? 0.27 : 0.05) * tile.heat };
  };

  const setMode = (mode) => {
    if (mode === state.mode) return;
    state.mode = mode;
    state.modeSince = performance.now();
    tiles.forEach((tile) => {
      tile.next = look(tile, mode);
      tile.when = calm.matches ? -1e9 : state.modeSince + (tile.x - left) * 230 + Math.random() * 120;
    });
  };

  // Petak di bawah penunjuk: sinar dari kamera dipotongkan dengan permukaan papan.
  const tileAt = (clientX, clientY) => {
    if (!state.camera) return null;
    const box = canvas.getBoundingClientRect();
    const { uTarget, uView: [turn, tilt, far, zoom], uShift, uAspect } = state.camera;
    const sx = (((clientX - box.left) / box.width) * 2 - 1 - uShift[0]) * uAspect / zoom;
    const sy = (1 - ((clientY - box.top) / box.height) * 2 - uShift[1]) / zoom;
    const z = 0.04;
    const base = far - z * Math.cos(tilt);
    const ry = (sy * base - z * Math.sin(tilt)) / (Math.cos(tilt) - sy * Math.sin(tilt));
    const rx = sx * (base + ry * Math.sin(tilt));
    const x = rx * Math.cos(turn) + ry * Math.sin(turn) + uTarget[0];
    const y = -rx * Math.sin(turn) + ry * Math.cos(turn) + uTarget[1];
    let [best, near] = [null, (side * 1.6) ** 2];
    tiles.forEach((tile) => {
      const away = (tile.x - x) ** 2 + (tile.y - y) ** 2;
      if (away < near) [best, near] = [tile, away];
    });
    return best;
  };

  const ripple = (tile, born) => { state.waves = [...state.waves.slice(-3), { x: tile.x, y: tile.y, born }]; };
  const busy = () => { state.rest = performance.now() + 6000; };
  const picked = tiles.filter((tile) => tile.picked);

  const place = (tile) => {
    const now = performance.now();
    busy();
    state.pawns = [...state.pawns.filter((pawn) => pawn.tile !== tile).slice(-11), { tile, born: now }];
    ripple(tile, now + 260);
  };

  const updateTile = (tile, now, gap) => {
    if (tile.next) {
      const part = (now - tile.when) / TURN;
      if (part >= 0.5 && tile.tone !== tile.next.tone) [tile.tone, tile.tall] = [tile.next.tone, tile.next.tall];
      tile.turn = part <= 0 || part >= 1 ? 0 : (part < 0.5 ? part : part - 1) * Math.PI;
      if (part >= 1) tile.next = null;
    }
    let goal = 0;
    if (state.pointer) goal += 0.05 * Math.exp(-((tile.x - state.pointer.x) ** 2 + (tile.y - state.pointer.y) ** 2) / 0.006);
    for (const wave of state.waves) {
      const age = (now - wave.born) / 1000;
      if (age < 0 || age > 1.8) continue;
      const away = Math.hypot(tile.x - wave.x, tile.y - wave.y);
      goal += 0.085 * Math.exp(-(((away - age * 0.95) / 0.07) ** 2)) * (1 - age / 1.8);
    }
    tile.speed = (tile.speed + (goal - tile.lift) * 190 * gap) * Math.exp(-13 * gap);
    tile.lift += tile.speed * gap;
    const fall = clamp((now - state.born - tile.begin) / DROP);
    const bounce = fall < 0.62 ? 1 - (fall / 0.62) ** 2 : 0.09 * Math.sin(((fall - 0.62) / 0.38) * Math.PI);
    return { z: tile.lift + bounce * 1.5, shown: fall > 0 };
  };

  let before = 0;
  let slow = 0;
  const draw = (now) => {
    const wait = before ? now - before : 16;
    const gap = Math.min(wait, 40) / 1000;
    before = now;
    // Perangkat yang lambat mendapat ketajaman lebih rendah supaya gerakannya tetap halus.
    slow = wait > 45 && wait < 400 ? slow + 1 : Math.max(0, slow - 1);
    if (slow > 24 && state.sharp > 0.8) [state.sharp, slow] = [state.sharp * 0.75, 0];
    const [width, height] = [canvas.clientWidth, canvas.clientHeight];
    if (!width) return true;
    const ratio = Math.min(devicePixelRatio || 1, state.sharp);
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }

    // Papan yang lama tidak disentuh beriak sendiri dari salah satu lokasi terbaik.
    if (!calm.matches && now > state.rest && picked.length) {
      ripple(picked[Math.floor(Math.random() * picked.length)], now);
      state.rest = now + 3200;
    }
    if (state.spin) {
      state.aim = clamp(state.aim + state.spin * gap, -1.1, 0.9);
      state.spin = Math.abs(state.spin) < 0.02 ? 0 : state.spin * Math.exp(-3.2 * gap);
    }
    state.turn = calm.matches ? state.aim : mix(state.turn, state.aim, 1 - Math.exp(-gap * 7));
    const aspect = width / height;
    const beside = width > 860;
    const short = height < 777; // judulnya hanya satu baris, jadi papannya bisa naik
    const sway = calm.matches ? 0 : Math.sin(now / (beside ? 5200 : 3400)) * (beside ? 0.03 : 0.09);
    state.camera = {
      uTarget: [0.02, -0.06],
      uView: [state.turn + sway, 0.8, (beside ? (short ? 3.2 : 3.4) : 2.35) * clamp((beside ? 1.6 : 1.42) / aspect, beside ? 1 : 0.8, 2.4), 2.05],
      uShift: beside ? [-0.03, short ? 0.02 : -0.1] : [0, 0.03],
      uAspect: aspect,
    };

    const settled = now - state.born > 1900;
    if (state.playing && settled) {
      state.year = Math.min(last, state.year + gap * 3.1);
      if (state.year >= last) state.playing = false;
    }
    Object.values(parts).forEach((part) => part.clear());
    const low = Math.floor(state.year);
    const showPegs = clamp((now - state.modeSince) / 450);
    const pegs = calm.matches ? Number(state.mode === "stasiun") : state.mode === "stasiun" ? showPegs : 1 - showPegs;
    tiles.forEach((tile) => {
      const { z, shown } = updateTile(tile, now, gap);
      if (!shown) return;
      parts.tile.add(tile.x, tile.y, z, tile.tall, tile.tone, tile.turn);
      parts.shade.add(tile.x + 0.008 + z * 0.12, tile.y - 0.016 - z * 0.16, -0.002, 0, TONES.shade);
      const top = z + tile.tall;
      if (tile.opened && settled && pegs > 0.01) {
        const count = mix(tile.opened[low], tile.opened[Math.min(last, low + 1)], state.year - low);
        if (count > 0.4) parts.peg.add(tile.x, tile.y, top, (0.008 + 0.0085 * Math.sqrt(count)) * pegs, TONES.blue);
      }
      if (tile.picked && state.mode === "terbaik") {
        const fall = calm.matches ? 1 : clamp((now - state.modeSince - 500 - (tile.x - left) * 420) / 520);
        if (fall > 0) parts.pawn.add(tile.x, tile.y, top + (1 - fall) ** 2 * 1.1, 0.17, TONES.navy);
      }
    });
    state.pawns.forEach(({ tile, born }) => {
      const fall = calm.matches ? 1 : clamp((now - born) / 300);
      parts.pawn.add(tile.x, tile.y, tile.lift + tile.tall + (1 - fall * fall) * 0.7, 0.21, TONES.yellow);
    });

    begin(state.camera);
    parts.shade.draw(1);
    parts.tile.draw();
    parts.peg.draw();
    parts.pawn.draw();
    tell({ year: Math.round(state.year), playing: state.playing });
    return !calm.matches;
  };

  return {
    gl, draw, setMode, place, tileAt,
    setYear(year) { [state.year, state.playing] = [year, false]; },
    turnBy(angle) {
      state.aim = clamp(state.aim + angle, -1.1, 0.9);
      busy();
    },
    spin(speed) { state.spin = calm.matches ? 0 : clamp(speed, -5, 5); },
    touch(tile) {
      state.pointer = tile;
      if (tile) busy();
    },
  };
}
