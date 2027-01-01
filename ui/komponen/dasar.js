/* Dipakai bersama oleh semua komponen. Digabung di depan berkas komponen oleh ui/komponen/__init__.py. */

const calm = matchMedia("(prefers-reduced-motion: reduce)");
const clamp = (value, low = 0, high = 1) => Math.min(high, Math.max(low, value));
const mix = (a, b, part) => a + (b - a) * part;
const ease = (part) => part * part * (3 - 2 * part);
const number = (value, digits = 0) => value.toLocaleString("id-ID", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const percent = (value, digits = 0) => `${number(value * 100, digits)}%`;

const asset = (name) => fetch(new URL(`app/static/${name}`, document.baseURI)).then((reply) => {
  if (!reply.ok) throw new Error(`${name} tidak ditemukan`);
  return reply;
});

function make(tag, className = "", text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  if (tag === "button") node.type = "button";
  return node;
}

function currentTheme(element) {
  const probe = make("span");
  probe.style.color = "var(--st-background-color)";
  element.append(probe);
  const [r, g, b] = getComputedStyle(probe).color.match(/[\d.]+/g).map(Number);
  probe.remove();
  return 0.299 * r + 0.587 * g + 0.114 * b < 128 ? "dark" : "light";
}

// Menjalankan `job` sekali, saat elemennya sudah terlihat. Di HP kebanyakan isi baru terlihat
// setelah digulir, jadi gerakannya tidak boleh habis lebih dulu. `wait` dipanggil bila belum terlihat.
function whenSeen(element, job, wait) {
  let first = true;
  const observer = new IntersectionObserver((entries) => {
    if (entries.some((entry) => entry.isIntersecting)) {
      observer.disconnect();
      job();
    } else if (first) wait?.();
    first = false;
  }, { threshold: 0.3, rootMargin: "0px 0px -60px" });
  observer.observe(element);
  return () => observer.disconnect();
}

// Animasi hanya berjalan saat elemennya terlihat. `draw` mengembalikan false bila sudah diam.
function animateWhileVisible(element, draw, signal) {
  let frame = 0;
  let visible = false;
  const loop = (now) => {
    const more = draw(now) !== false;
    frame = more && visible && !document.hidden ? requestAnimationFrame(loop) : 0;
  };
  const wake = () => {
    if (visible && !frame && !signal.aborted) frame = requestAnimationFrame(loop);
  };
  const observer = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    wake();
  }, { rootMargin: "80px" });
  observer.observe(element);
  document.addEventListener("visibilitychange", wake, { signal });
  signal.addEventListener("abort", () => {
    visible = false;
    observer.disconnect();
    cancelAnimationFrame(frame);
  });
  return wake;
}

// Sentuhan dihitung saat jari diangkat. Di HP, "click" bisa terlambat atau tidak datang setelah jari ditahan.
function onPick(canvas, pick, signal) {
  let lifted = -1e9;
  canvas.addEventListener("pointerup", (event) => {
    if (event.pointerType === "mouse" || !event.isPrimary) return;
    lifted = performance.now();
    pick(event);
  }, { signal });
  canvas.addEventListener("click", (event) => {
    const finger = event.pointerType ? event.pointerType !== "mouse" : performance.now() - lifted < 700;
    if (!finger) pick(event);
  }, { signal });
}
