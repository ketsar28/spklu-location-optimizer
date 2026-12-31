/* Grafik SVG ringan: garis, batang tegak, dan batang mendatar. */

const COLORS = {
  light: { biru: "#0b57c4", oranye: "#d9590b", abu: "#6b7890" },
  dark: { biru: "#4c8dff", oranye: "#e8691c", abu: "#8b98b0" },
};
const SPACE = { top: 14, right: 14, bottom: 28 };
const HEIGHT = 280;
const views = new WeakMap();

const FORMATS = {
  persen: (value) => percent(value, value < 0.1 && value > 0 ? 1 : 0),
  bulat: (value) => number(value),
  dolar: (value) => {
    const size = Math.abs(value);
    const text = size >= 1e6 ? `${number(size / 1e6, size >= 1e7 ? 0 : 1)} jt` : size >= 1e3 ? `${number(size / 1e3)} rb` : number(size);
    return `${value < 0 ? "-" : ""}$${text}`;
  },
};

function ticks(low, high, wanted = 5) {
  const rough = (high - low) / wanted || 1;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map((n) => n * power).find((n) => n >= rough);
  const list = [];
  for (let value = Math.ceil(low / step) * step; value <= high + step * 1e-6; value += step) list.push(Math.abs(value) < step / 1e6 ? 0 : value);
  return list;
}

function draw(name, attributes, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

function frame(view, labels, low, high) {
  const { data, field } = view;
  const width = Math.max(240, field.clientWidth);
  const format = FORMATS[data.format];
  const marks = ticks(low, high);
  const top = Math.max(high, marks[marks.length - 1]);
  const bottom = Math.min(low, marks[0]);
  const left = 14 + Math.max(...marks.map((mark) => format(mark).length)) * 7.4;
  const y = (value) => SPACE.top + ((top - value) / (top - bottom || 1)) * (HEIGHT - SPACE.top - SPACE.bottom);
  const svg = draw("svg", { viewBox: `0 0 ${width} ${HEIGHT}`, height: HEIGHT, role: "img", "aria-label": data.alt });
  for (const mark of marks) {
    svg.append(draw("line", { class: mark === 0 && bottom < 0 ? "nol" : "kisi", x1: left, x2: width - SPACE.right, y1: y(mark), y2: y(mark) }));
    svg.append(draw("text", { x: left - 8, y: y(mark) + 4, "text-anchor": "end" }, format(mark)));
  }
  const inner = width - left - SPACE.right;
  const every = Math.ceil(labels.length / Math.max(2, Math.floor(inner / 58)));
  return { svg, width, left, inner, y, every, format };
}

function pointer(view, svg, count, spot, describe, highlight) {
  const { tip, field } = view;
  const hide = () => {
    tip.hidden = true;
    highlight(-1);
  };
  const show = (event) => {
    const box = svg.getBoundingClientRect();
    const i = clamp(spot(event.clientX - box.left), 0, count - 1);
    highlight(i);
    const [title, ...lines] = describe(i);
    tip.replaceChildren(make("b", "", title), ...lines.map((line) => make("div", "", line)));
    tip.hidden = false;
    const x = event.clientX - box.left;
    tip.style.transform = `translate(${clamp(x + 14, 0, Math.max(0, field.clientWidth - tip.offsetWidth))}px, ${clamp(event.clientY - box.top - tip.offsetHeight - 12, 0, HEIGHT)}px)`;
  };
  svg.addEventListener("pointermove", show);
  svg.addEventListener("pointerdown", show);
  svg.addEventListener("pointerleave", hide);
}

function lines(view) {
  const { data, colors } = view;
  const all = data.series.flatMap((item) => item.values);
  const plot = frame(view, data.labels, Math.min(0, ...all), Math.max(0, ...all));
  const last = Math.max(1, data.labels.length - 1);
  const x = (i) => plot.left + (i / last) * plot.inner;
  data.labels.forEach((label, i) => {
    if (i % plot.every && i !== last) return;
    if (i !== last && last - i < plot.every * 0.7) return;
    plot.svg.append(draw("text", { x: x(i), y: HEIGHT - 6, "text-anchor": i === last ? "end" : i ? "middle" : "start" }, label));
  });
  const dots = [];
  for (const item of data.series) {
    const path = item.values.map((value, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${plot.y(value).toFixed(1)}`).join("");
    plot.svg.append(draw("path", { class: "garis", d: path, stroke: colors[item.color], pathLength: 1, "stroke-dasharray": 1 }));
    const dot = draw("circle", { class: "tanda", r: 5, fill: colors[item.color], visibility: "hidden" });
    dots.push(dot);
  }
  const guide = draw("line", { class: "sorot", y1: SPACE.top, y2: HEIGHT - SPACE.bottom, visibility: "hidden" });
  plot.svg.append(guide, ...dots);
  const rest = data.mark ?? -1;
  const highlight = (i) => {
    const at = i < 0 ? rest : i;
    guide.setAttribute("visibility", at < 0 ? "hidden" : "visible");
    guide.setAttribute("x1", x(at));
    guide.setAttribute("x2", x(at));
    dots.forEach((dot, k) => {
      dot.setAttribute("visibility", at < 0 ? "hidden" : "visible");
      dot.setAttribute("cx", x(at));
      dot.setAttribute("cy", plot.y(data.series[k].values[Math.max(at, 0)]));
    });
  };
  highlight(-1);
  pointer(view, plot.svg, data.labels.length, (px) => Math.round(((px - plot.left) / plot.inner) * last),
    (i) => [`${data.unit ?? ""} ${data.labels[i]}`.trim(), ...data.series.map((item) => `${item.name}: ${plot.format(item.values[i])}`)], highlight);
  return plot.svg;
}

function bars(view) {
  const { data, colors } = view;
  const plot = frame(view, data.labels, Math.min(0, ...data.values), Math.max(0, ...data.values));
  const slot = plot.inner / data.values.length;
  const wide = Math.max(2, Math.min(44, slot - 3));
  const nodes = data.values.map((value, i) => {
    const [a, b] = [plot.y(Math.max(0, value)), plot.y(Math.min(0, value))];
    const node = draw("rect", {
      class: `batang${value < 0 ? " turun" : ""}`, x: plot.left + slot * (i + 0.5) - wide / 2, y: a,
      width: wide, height: Math.max(1, b - a), rx: Math.min(4, wide / 3), fill: colors[value < 0 ? "oranye" : "biru"],
      style: `animation-delay:${i * 22}ms`,
    });
    plot.svg.append(node);
    if (i % plot.every === 0) plot.svg.append(draw("text", { x: plot.left + slot * (i + 0.5), y: HEIGHT - 6, "text-anchor": "middle" }, data.labels[i]));
    return node;
  });
  pointer(view, plot.svg, nodes.length, (px) => Math.floor((px - plot.left) / slot),
    (i) => [`${data.unit ?? ""} ${data.labels[i]}`.trim(), `${data.name}: ${plot.format(data.values[i])}`, ...(data.notes?.[i] ? [data.notes[i]] : [])],
    (active) => nodes.forEach((node, i) => node.classList.toggle("redup", active >= 0 && i !== active)));
  return plot.svg;
}

/* Batang mendatar. Bila `dua` benar, tengahnya berarti rata-rata dan panjangnya mengikuti logaritma. */
function rows(view) {
  const { data, colors } = view;
  const size = data.rows.map(({ value }) => (data.dua ? Math.abs(Math.log(value)) : value));
  const top = Math.max(...size, data.dua ? Math.log(2) : 1e-9);
  const box = make("div", "daftar");
  data.rows.forEach(({ label, value, text }, i) => {
    const row = make("div", "baris");
    const lane = make("div", data.dua ? "lajur dua" : "lajur");
    const bar = make("i");
    const part = (size[i] / top) * (data.dua ? 50 : 100);
    const below = data.dua && value < 1;
    bar.className = below ? "kiri" : "";
    bar.style.setProperty("--lebar", `${part}%`);
    bar.style.setProperty("--awal", `${data.dua ? (below ? 50 - part : 50) : 0}%`);
    bar.style.setProperty("--warna", below ? colors.abu : colors.biru);
    bar.style.animationDelay = `${i * 45}ms`;
    lane.append(bar);
    row.append(make("span", "", label), lane, make("b", "", text));
    box.append(row);
  });
  return box;
}

function render(view) {
  const { data, field, legend } = view;
  view.colors = COLORS[currentTheme(field)];
  view.tip.hidden = true;
  field.replaceChildren({ garis: lines, batang: bars, mendatar: rows }[data.type](view));
  legend.replaceChildren(...(data.series?.length > 1 ? data.series : []).map((item) => {
    const node = make("span", "", item.name);
    const key = make("i");
    key.style.setProperty("--warna", view.colors[item.color]);
    node.prepend(key);
    return node;
  }));
}

export default function (component) {
  const { data, parentElement } = component;
  const root = parentElement.querySelector(".grafik");
  let view = views.get(parentElement);
  if (!view) {
    view = { field: root.querySelector(".bidang"), legend: root.querySelector(".legenda"), tip: root.querySelector(".tip"), width: 0 };
    view.observer = new ResizeObserver(() => {
      if (Math.abs(view.field.clientWidth - view.width) < 2 || !view.data) return;
      view.width = view.field.clientWidth;
      render(view);
    });
    view.observer.observe(view.field);
    views.set(parentElement, view);
  }
  const signature = JSON.stringify(data) + currentTheme(root);
  if (signature !== view.signature) {
    Object.assign(view, { data, signature, width: view.field.clientWidth });
    view.stop?.();
    root.classList.remove("masuk");
    root.classList.toggle("tunggu", !calm.matches);
    render(view);
    view.stop = whenSeen(root, () => root.classList.replace("tunggu", "masuk"));
  }
  return () => {
    views.get(parentElement)?.observer.disconnect();
    views.get(parentElement)?.stop?.();
    views.delete(parentElement);
  };
}
