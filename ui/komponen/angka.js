/* Deretan angka yang bergulir ke nilai barunya. */

const boards = new WeakMap();

function write(node, { before = "", value, digits = 0, after = "" }) {
  node.textContent = `${before}${number(value, digits)}${after}`;
}

// Setelah tombol hitung ditekan, hasilnya didatangkan ke layar bila letaknya masih di bawah.
function revealResult() {
  const result = document.querySelector(".st-key-putusan");
  if (result && result.getBoundingClientRect().top > innerHeight * 0.45) {
    result.scrollIntoView({ block: "start", behavior: calm.matches ? "auto" : "smooth" });
  }
}

export default function (component) {
  const { data, parentElement } = component;
  const list = parentElement.querySelector(".angka");
  const board = boards.get(parentElement) ?? { values: [] };
  boards.set(parentElement, board);
  const signature = JSON.stringify(data.items);
  if (signature !== board.signature) {
    board.signature = signature;
    cancelAnimationFrame(board.frame);
    board.stop?.();
    const nodes = data.items.map((item) => {
      const box = make("div", item.tone ?? "");
      const figure = make("dd");
      box.append(make("dt", "", item.label), figure);
      if (item.note) box.append(make("small", "", item.note));
      if (item.text !== undefined) figure.textContent = item.text;
      return { box, figure, item };
    });
    list.replaceChildren(...nodes.map(({ box }) => box));
    const moving = nodes.map(({ figure, item }, i) => ({ figure, item, from: board.values[i] ?? 0 })).filter(({ item }) => item.text === undefined);
    board.values = data.items.map((item) => item.value ?? 0);
    const show = (part) => moving.forEach(({ figure, item, from }) => write(figure, { ...item, value: mix(from, item.value, part) }));
    const roll = () => {
      const begin = performance.now();
      const tick = (now) => {
        const part = 1 - (1 - clamp((now - begin) / 900)) ** 3;
        show(part);
        if (part < 1) board.frame = requestAnimationFrame(tick);
      };
      board.frame = requestAnimationFrame(tick);
    };
    // Nilai akhirnya ditulis lebih dulu, supaya tetap benar bila animasi tidak pernah berjalan.
    show(1);
    if (!calm.matches) board.stop = whenSeen(list, roll, () => show(0));
  }
  if (data.tuju && data.tuju !== board.reveal) {
    board.reveal = data.tuju;
    revealResult();
  }
  return () => {
    cancelAnimationFrame(boards.get(parentElement)?.frame);
    boards.get(parentElement)?.stop?.();
    boards.delete(parentElement);
  };
}
