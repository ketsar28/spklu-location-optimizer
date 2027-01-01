/* Beranda: papan 3D, tantangan lima lokasi, dan seratus petak pembanding. */

const MEANING = {
  stasiun: (info) => `Tiang biru menandai ${number(info.stasiun)} stasiun umum. Separuhnya berdiri di ${percent(info.separuh, 1)} kode pos.`,
  kekurangan: (info) => `Makin tinggi dan oranye petaknya, makin kurang. Seluruhnya kurang ${number(info.kekurangan)} colokan.`,
  terbaik: (info) => `Lima puluh bidak ini menjangkau ${percent(info.terjangkau)} dari seluruh kekurangan.`,
};

// Di layar sentuh tidak ada kursor yang mendekat, jadi yang terlihat terangkat bergantian.
function takeTurns(nodes, signal) {
  if (calm.matches || !matchMedia("(hover: none)").matches) return;
  const seen = new Set();
  let [active, timer] = [null, 0];
  const next = () => {
    const list = nodes.filter((node) => seen.has(node));
    active?.classList.remove("giliran");
    active = list[(list.indexOf(active) + 1) % list.length] ?? null;
    active?.classList.add("giliran");
    timer = active ? setTimeout(next, 2400) : 0;
  };
  const observer = new IntersectionObserver((entries) => {
    entries.forEach(({ isIntersecting, target }) => seen[isIntersecting ? "add" : "delete"](target));
    if (seen.size && !timer) timer = setTimeout(next, 1400);
  }, { threshold: 0.7 });
  nodes.forEach((node) => observer.observe(node));
  signal.addEventListener("abort", () => {
    clearTimeout(timer);
    observer.disconnect();
  });
}

function setupBoard(root, info, signal) {
  const table = root.querySelector(".meja");
  const canvas = table.querySelector("canvas");
  const sign = table.querySelector(".papan-nama");
  const year = table.querySelector(".tahun");
  const [label, slider] = [year.querySelector("b"), year.querySelector("input")];
  const meaning = table.querySelector(".arti");
  slider.max = info.tahun.length - 1;
  const board = createBoard(canvas, info, ({ year: now, playing }) => {
    if (label.textContent !== String(2010 + now)) label.textContent = 2010 + now;
    if (playing) slider.value = now;
  });
  signal.addEventListener("abort", () => board.gl.getExtension("WEBGL_lose_context")?.loseContext());
  canvas.addEventListener("webglcontextlost", () => root.classList.add("tanpa-3d"), { signal });
  const wake = animateWhileVisible(canvas, board.draw, signal);

  const setMode = (mode) => {
    board.setMode(mode);
    meaning.textContent = MEANING[mode](info);
    year.classList.toggle("hilang", mode !== "stasiun");
    slider.disabled = mode !== "stasiun";
    table.querySelectorAll("[data-mode]").forEach((button) => button.setAttribute("aria-pressed", button.dataset.mode === mode));
    wake();
  };
  table.querySelectorAll("[data-mode]").forEach((button) => { button.onclick = () => setMode(button.dataset.mode); });
  slider.oninput = () => {
    board.setYear(Number(slider.value));
    wake();
  };
  setMode("stasiun");

  const tell = (tile, event) => {
    sign.hidden = !tile;
    board.touch(tile);
    if (tile) {
      const box = table.getBoundingClientRect();
      sign.textContent = `${tile.name}: ${tile.short ? `kurang ${number(tile.short)} colokan` : "sudah cukup"}`;
      const [x, y] = [event.clientX - box.left, event.clientY - box.top];
      sign.style.transform = `translate(${clamp(x + 16, 8, box.width - sign.offsetWidth - 8)}px, ${Math.max(8, y - 48)}px)`;
    }
    wake();
  };
  let grip = null;
  canvas.addEventListener("pointerdown", (event) => {
    grip = { x: event.clientX, moved: 0, at: event.timeStamp, speed: 0 };
    board.spin(0);
    // Petak langsung terangkat di bawah jari, sebelum disentuh penuh.
    if (event.pointerType !== "mouse") board.touch(board.tileAt(event.clientX, event.clientY));
    wake();
  }, { signal });
  addEventListener("pointermove", (event) => {
    if (!grip) return;
    const step = event.clientX - grip.x;
    grip.x = event.clientX;
    grip.moved += Math.abs(step);
    grip.speed = mix(grip.speed, step / Math.max(1, event.timeStamp - grip.at), 0.4);
    grip.at = event.timeStamp;
    if (grip.moved > 6) {
      canvas.classList.add("geser");
      board.touch(null);
      board.turnBy(step * 0.005);
      wake();
    }
  }, { signal, passive: true });
  const release = (event) => {
    canvas.classList.remove("geser");
    // Papan yang dilempar masih berputar sebentar, lalu melambat.
    if (grip?.moved > 6 && event.timeStamp - grip.at < 90) board.spin(grip.speed * 5);
    setTimeout(() => { grip = null; });
  };
  addEventListener("pointerup", release, { signal });
  addEventListener("pointercancel", release, { signal });
  canvas.addEventListener("pointermove", (event) => {
    if (event.pointerType === "mouse") tell(grip?.moved > 6 ? null : board.tileAt(event.clientX, event.clientY), event);
  }, { signal });
  canvas.addEventListener("pointerleave", (event) => { if (event.pointerType === "mouse") tell(null); }, { signal });
  canvas.addEventListener("pointercancel", () => tell(null), { signal });
  onPick(canvas, (event) => {
    const tile = grip?.moved > 6 ? null : board.tileAt(event.clientX, event.clientY);
    tell(tile, event);
    if (tile) board.place(tile);
  }, signal);
}

function setupCompare(root, info) {
  const part = root.querySelector(".banding");
  const slider = part.querySelector("input");
  part.querySelectorAll(".sarang i").forEach((cell, order) => cell.style.setProperty("--n", order % 100));
  slider.oninput = () => {
    const count = Number(slider.value);
    part.querySelector("output").textContent = count;
    part.querySelectorAll("[data-cara]").forEach((side) => {
      const share = info[side.dataset.cara][count - 1];
      side.querySelector("b").textContent = percent(share, 1);
      side.querySelectorAll(".sarang i").forEach((cell, order) => cell.classList.toggle("isi", order < Math.round(share * 100)));
    });
  };
}

const pages = new WeakMap();

export default function (component) {
  const { parentElement } = component;
  const root = parentElement.querySelector(".beranda");
  root.onclick = (event) => {
    const link = event.target.closest("a");
    if (!link || event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    if (link.dataset.gulir) root.querySelector(link.dataset.gulir).scrollIntoView({ behavior: calm.matches ? "auto" : "smooth" });
    // Pindah halaman lewat Streamlit, supaya tidak memuat ulang seluruh aplikasi.
    else component.setTriggerValue("buka", link.dataset.buka);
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

    // `waiting` berisi pekerjaan yang baru dijalankan saat bagiannya mulai terlihat.
    const waiting = new Map();
    const shown = new IntersectionObserver((entries) => entries.forEach(({ isIntersecting, target }) => {
      if (!isIntersecting) return;
      target.classList.add("terlihat");
      waiting.get(target)?.();
      shown.unobserve(target);
    }), { threshold: 0.15 });
    const when = (node, job) => {
      waiting.set(node, job);
      shown.observe(node);
    };
    root.querySelectorAll(".muncul").forEach((node) => shown.observe(node));
    takeTurns([...root.querySelectorAll(".ajakan a")], signal);
    takeTurns([...root.querySelectorAll(".kartu")], signal);
    signal.addEventListener("abort", () => shown.disconnect());

    asset("beranda.json").then((reply) => reply.json()).then((info) => {
      if (signal.aborted) return;
      setupCompare(root, info);
      when(root.querySelector(".adu"), () => root.querySelector(".banding input").oninput());
      try {
        setupBoard(root, info, signal);
      } catch (error) {
        root.classList.add("tanpa-3d");
        console.warn("Papan 3D tidak ditampilkan:", error.message);
      }
    }).catch((error) => {
      root.classList.add("tanpa-3d");
      root.querySelector(".banding").hidden = true;
      console.warn(error.message);
    });
    asset("tantangan.json").then((reply) => reply.json()).then((game) => {
      if (!signal.aborted) setupChallenge(root.querySelector(".tantangan"), game, signal);
    }).catch((error) => {
      root.querySelector(".tantangan").hidden = true;
      console.warn(error.message);
    });
  }
  return () => {
    pages.get(parentElement)?.abort();
    pages.delete(parentElement);
  };
}
