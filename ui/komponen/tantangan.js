/* Tantangan lima lokasi: pengunjung menaruh bidak, lalu hasilnya dibandingkan dengan jawaban terbaik. */

const COLD = [255, 255, 255];
const WARM = [255, 116, 26];
const SKY = [203, 224, 255];
const DEEP = [16, 92, 214];
const blend = (a, b, part) => a.map((value, i) => mix(value, b[i], part));
const ink = (tone, light = 1) => `rgb(${tone.map((value) => Math.round(value * light)).join(" ")})`;

function setupChallenge(root, game, signal) {
  const find = (name) => root.querySelector(name);
  const canvas = find("canvas");
  const context = canvas.getContext("2d");
  const [wide, tall] = game.ukuran.map((size) => size + 2 * game.sisi); // sisa di tepi untuk petak terluar
  const tray = find(".sisa");
  const pawns = Array.from({ length: game.bidak }, (_, i) => make("i"));
  pawns.forEach((pawn, i) => pawn.style.setProperty("--n", i));
  tray.replaceChildren(...pawns);
  const buttons = { undo: find(".batal"), best: find(".jawaban"), again: find(".ulang") };
  const state = { pieces: [], best: [], hover: null, begin: 0 };
  let city;
  let tiles;
  let scale = 1;
  let wake = () => {};

  const near = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 <= game.jangkauan ** 2 + 1e-6;
  const reached = (pieces) => city.wilayah.reduce((sum, spot) => sum + (pieces.some((piece) => near(piece.spot, spot)) ? spot[2] : 0), 0);
  const total = (pieces) => Math.round(reached(pieces));

  // Petak berbalik satu per satu, dari bidak yang baru ditaruh ke arah luar.
  const refresh = (from) => {
    const now = performance.now();
    const pieces = [...state.pieces, ...state.best];
    tiles.forEach((tile) => {
      const covered = pieces.some((piece) => near(piece.spot, tile.at));
      if (covered === tile.covered) return;
      tile.covered = covered;
      tile.when = calm.matches ? -1e9 : now + 180 + (from ? Math.hypot(tile.at[0] - from[0], tile.at[1] - from[1]) * 24 : 0);
    });
  };

  const report = () => {
    const mine = total(state.pieces);
    const left = game.bidak - state.pieces.length;
    const done = !left;
    find(".nilai").textContent = number(mine);
    find(".meter").style.setProperty("--isi", `${(mine / city.terbaik) * 100}%`);
    pawns.forEach((pawn, i) => pawn.classList.toggle("terpakai", i >= left));
    tray.classList.toggle("ajak", left === game.bidak);
    buttons.undo.disabled = !state.pieces.length || state.best.length > 0;
    buttons.best.disabled = !done || state.best.length > 0;
    buttons.again.disabled = !state.pieces.length;
    const score = Math.min(100, Math.floor((mine / city.terbaik) * 100 + 0.05));
    const words = score >= 100 ? "Sempurna. Tidak ada susunan lain yang lebih baik."
      : score >= 95 ? `${score}% dari hasil terbaik. Nyaris sempurna.`
        : `${score}% dari hasil terbaik. Masih ada ${number(Math.round(city.terbaik) - mine)} colokan yang bisa dijangkau.`;
    find(".kabar").textContent = state.best.length ? `Bidak biru adalah jawaban terbaik: ${number(city.terbaik)} colokan terjangkau, Anda ${number(mine)}.`
      : done ? words
        : left === game.bidak ? "Taruh bidak pertama di petak yang paling oranye. Bidak bisa diambil lagi." : `Tinggal ${left} bidak. Lingkaran yang bertumpuk tidak dihitung dua kali.`;
  };

  const drop = (index) => {
    if (state.pieces.length >= game.bidak || state.pieces.some((piece) => piece.index === index)) return;
    const spot = city.wilayah[index];
    state.pieces.push({ index, spot, born: performance.now() });
    refresh(spot);
    report();
    wake();
  };
  const remove = (piece) => {
    state.pieces = state.pieces.filter((other) => other !== piece);
    refresh(piece.spot);
    report();
    wake();
  };

  const choose = (name) => {
    city = game.kota.find((item) => item.nama === name);
    const sorted = city.petak.map((tile) => tile[2]).sort((a, b) => a - b);
    const worst = sorted[Math.floor(sorted.length * 0.985)];
    [state.pieces, state.best, state.hover, state.begin] = [[], [], null, performance.now()];
    tiles = city.petak.map(([x, y, value]) => ({
      at: [x, y], heat: clamp(value / worst) ** 0.55, covered: false, when: -1e9,
      born: calm.matches ? -1e9 : (x + wide / 2) * 5 + (tall / 2 - y) * 2 + Math.random() * 90,
    }));
    tiles.sort((a, b) => b.at[1] - a.at[1]);
    root.querySelectorAll("[data-kota]").forEach((button) => button.setAttribute("aria-pressed", button.dataset.kota === name));
    report();
    wake();
  };

  const hexagon = (x, y, size, squash) => {
    context.beginPath();
    for (let k = 0; k < 6; k++) {
      const angle = (k / 6) * Math.PI * 2 + Math.PI / 6;
      context.lineTo(x + size * Math.cos(angle), y + size * Math.sin(angle) * squash);
    }
    context.closePath();
    context.fill();
  };
  const pawn = (x, y, size, tone, alpha = 1) => {
    context.globalAlpha = alpha * 0.22;
    context.fillStyle = "#06281d";
    context.beginPath();
    context.ellipse(x + size * 0.16, y + size * 0.06, size * 0.5, size * 0.2, 0, 0, 7);
    context.fill();
    context.globalAlpha = alpha;
    context.fillStyle = ink(tone, 0.78);
    context.beginPath();
    context.ellipse(x, y, size * 0.42, size * 0.18, 0, 0, 7);
    context.fill();
    context.fillStyle = ink(tone);
    context.beginPath();
    context.moveTo(x - size * 0.36, y - size * 0.04);
    context.quadraticCurveTo(x - size * 0.08, y - size * 0.3, x - size * 0.12, y - size * 0.86);
    context.lineTo(x + size * 0.12, y - size * 0.86);
    context.quadraticCurveTo(x + size * 0.08, y - size * 0.3, x + size * 0.36, y - size * 0.04);
    context.fill();
    context.beginPath();
    context.arc(x, y - size * 1.05, size * 0.3, 0, 7);
    context.fill();
    context.fillStyle = "rgb(255 255 255 / 0.55)";
    context.beginPath();
    context.arc(x - size * 0.1, y - size * 1.15, size * 0.08, 0, 7);
    context.fill();
    context.globalAlpha = 1;
  };
  const onScreen = ([x, y]) => [(x + wide / 2) * scale, (tall / 2 - y) * scale];

  const draw = (now) => {
    const width = canvas.clientWidth;
    if (!width) return false;
    const ratio = Math.min(devicePixelRatio || 1, 2);
    scale = width / wide;
    if (canvas.width !== Math.round(width * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(tall * scale * ratio);
    }
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, tall * scale);
    let moving = false;
    const size = game.sisi * scale * 0.95;
    const thick = Math.max(2, size * 0.32);
    for (const tile of tiles) {
      const born = clamp((now - state.begin - tile.born) / 420);
      if (born < 1) moving = true;
      if (!born) continue;
      const part = clamp((now - tile.when) / 420);
      if (part < 1) moving = true;
      const covered = part < 0.5 ? !tile.covered : tile.covered;
      const tone = covered ? blend(SKY, DEEP, tile.heat) : blend(COLD, WARM, tile.heat);
      const squash = part <= 0 ? 1 : Math.abs(Math.cos(part * Math.PI));
      const [x, ground] = onScreen(tile.at);
      const y = ground - (1 - born) ** 2 * 60 - Math.sin(part * Math.PI) * size * 1.1;
      context.globalAlpha = Math.min(1, born * 2);
      context.fillStyle = ink(tone, 0.74);
      hexagon(x, y + thick, size, squash);
      context.fillStyle = ink(tone);
      hexagon(x, y, size, squash);
    }
    context.globalAlpha = 1;

    const pieces = [...state.pieces.map((piece) => ({ ...piece, tone: [255, 204, 41] })), ...state.best.map((piece) => ({ ...piece, tone: [12, 60, 160] }))];
    const free = state.pieces.length < game.bidak && state.hover !== null && !state.pieces.some((piece) => piece.index === state.hover);
    const ghost = free ? [{ spot: city.wilayah[state.hover], tone: [255, 204, 41], ghost: true, born: -1e9 }] : [];
    for (const piece of [...pieces, ...ghost]) {
      const age = calm.matches ? 1 : clamp((now - piece.born) / 420);
      if (age < 1) moving = true;
      const [x, y] = onScreen(piece.spot);
      context.beginPath();
      context.arc(x, y, game.jangkauan * scale * (1 - (1 - age) ** 3), 0, 7);
      context.lineWidth = 2;
      context.setLineDash(piece.ghost ? [6, 5] : []);
      context.strokeStyle = "#0b3f2e";
      context.stroke();
      context.setLineDash([]);
    }
    [...pieces, ...ghost].sort((a, b) => b.spot[1] - a.spot[1]).forEach((piece) => {
      const age = calm.matches ? 1 : clamp((now - piece.born) / 300);
      const [x, y] = onScreen(piece.spot);
      pawn(x, y - (1 - age * age) * 120, clamp(width / 26, 17, 30), piece.tone, piece.ghost ? 0.62 : 1);
    });
    return moving;
  };
  wake = animateWhileVisible(canvas, draw, signal);

  const nearest = ({ clientX, clientY }) => {
    const box = canvas.getBoundingClientRect();
    const at = [(clientX - box.left) / scale - wide / 2, tall / 2 - (clientY - box.top) / scale];
    let [best, away] = [null, 14 ** 2];
    city.wilayah.forEach((spot, index) => {
      const far = (spot[0] - at[0]) ** 2 + (spot[1] - at[1]) ** 2;
      if (far < away) [best, away] = [index, far];
    });
    return best;
  };
  const preview = (index) => {
    state.hover = index;
    if (index !== null && state.pieces.length < game.bidak) {
      const spot = city.wilayah[index];
      const more = total([...state.pieces, { spot }]) - total(state.pieces);
      find(".kabar").textContent = `${spot[3]}: menambah ${number(more)} colokan.`;
    } else report();
    wake();
  };
  const press = (index) => {
    if (state.best.length || index === null) return;
    const taken = state.pieces.find((piece) => near(piece.spot, city.wilayah[index]) && Math.hypot(piece.spot[0] - city.wilayah[index][0], piece.spot[1] - city.wilayah[index][1]) < 3);
    if (taken) remove(taken);
    else drop(index);
  };
  canvas.addEventListener("pointermove", (event) => {
    if (event.pointerType === "touch") return;
    const index = nearest(event);
    if (index !== state.hover) preview(index);
  }, { signal });
  // Jari yang ditahan menampilkan jangkauannya dulu, dan bisa digeser ke samping sebelum dilepas.
  let finger = null;
  let dropped = -1e9; // sesudah digeser, ketukan yang menyusul tidak dihitung lagi
  const letGo = () => {
    clearTimeout(finger?.timer);
    finger = null;
    preview(null);
  };
  canvas.addEventListener("pointerdown", (event) => {
    if (event.pointerType === "mouse" || !event.isPrimary) return;
    const show = () => { if (finger && !state.best.length) preview(finger.index); };
    finger = { x: event.clientX, index: nearest(event), slid: false, timer: setTimeout(show, 130) };
  }, { signal });
  canvas.addEventListener("pointermove", (event) => {
    if (!finger || !event.isPrimary) return;
    if (Math.abs(event.clientX - finger.x) > 12) finger.slid = true;
    const index = nearest(event);
    if (!finger.slid || index === finger.index || state.best.length) return;
    finger.index = index;
    preview(index);
  }, { signal });
  canvas.addEventListener("pointerup", (event) => {
    if (!finger || !event.isPrimary) return;
    const { index, slid } = finger;
    letGo();
    if (!slid) return;
    dropped = performance.now();
    if (index !== null && !state.best.length) drop(index);
  }, { signal });
  canvas.addEventListener("pointercancel", () => { if (finger) letGo(); }, { signal });
  canvas.addEventListener("pointerleave", (event) => { if (event.pointerType === "mouse" && document.activeElement !== canvas) preview(null); }, { signal });
  canvas.addEventListener("click", (event) => { if (performance.now() - dropped > 60) press(nearest(event)); }, { signal });

  // Bidak juga bisa diseret dari deretannya ke papan. Di layar sentuh letaknya sedikit di atas
  // jari, supaya petaknya tidak tertutup.
  const carried = make("i", "dibawa");
  carried.hidden = true;
  root.append(carried);
  let hand = null;
  const carry = (event) => {
    const box = root.getBoundingClientRect();
    const y = event.clientY - hand.above;
    const index = nearest({ clientX: event.clientX, clientY: y });
    if (index !== state.hover) preview(index);
    carried.hidden = index !== null;
    carried.style.transform = `translate(${event.clientX - box.left}px, ${y - box.top}px)`;
  };
  tray.addEventListener("pointerdown", (event) => {
    if (!event.isPrimary || state.best.length || state.pieces.length >= game.bidak) return;
    event.preventDefault();
    tray.setPointerCapture(event.pointerId);
    hand = { above: event.pointerType === "mouse" ? 0 : 44 };
    carry(event);
  }, { signal });
  tray.addEventListener("pointermove", (event) => { if (hand && event.isPrimary) carry(event); }, { signal });
  const putDown = (event) => {
    if (!hand || !event.isPrimary) return;
    const index = event.type === "pointerup" ? state.hover : null;
    hand = null;
    carried.hidden = true;
    preview(null);
    if (index !== null) drop(index);
  };
  tray.addEventListener("pointerup", putDown, { signal });
  tray.addEventListener("pointercancel", putDown, { signal });
  // Papan juga bisa dimainkan dengan tombol panah dan Enter.
  canvas.addEventListener("keydown", (event) => {
    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[event.key];
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      press(state.hover);
    } else if (step) {
      event.preventDefault();
      const from = state.hover === null ? [0, 0] : city.wilayah[state.hover];
      let [best, cost] = [state.hover, Infinity];
      city.wilayah.forEach((spot, index) => {
        const [dx, dy] = [spot[0] - from[0], spot[1] - from[1]];
        const along = dx * step[0] + dy * step[1];
        const aside = Math.abs(dx * step[1]) + Math.abs(dy * step[0]);
        if (along > 0.5 && along + aside * 2 < cost) [best, cost] = [index, along + aside * 2];
      });
      preview(best);
    }
  }, { signal });
  canvas.addEventListener("blur", () => preview(null), { signal });

  buttons.undo.onclick = () => remove(state.pieces.at(-1));
  buttons.again.onclick = () => choose(city.nama);
  buttons.best.onclick = () => {
    const now = performance.now();
    state.best = city.jawaban.map((index, order) => ({ index, spot: city.wilayah[index], born: now + order * 260 }));
    refresh(null);
    report();
    wake();
  };
  find(".kota").replaceChildren(...game.kota.map(({ nama }) => {
    const button = make("button", "", nama);
    button.dataset.kota = nama;
    button.onclick = () => choose(nama);
    return button;
  }));
  const resized = new ResizeObserver(() => wake());
  resized.observe(canvas);
  signal.addEventListener("abort", () => resized.disconnect());
  choose(game.kota[0].nama);
}
