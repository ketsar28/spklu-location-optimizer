/* Deretan angka yang bergulir ke nilai barunya. */

const boards = new WeakMap();

function write(node, { before = "", value, digits = 0, after = "" }) {
  node.textContent = `${before}${number(value, digits)}${after}`;
}

export default function (component) {
  const { data, parentElement } = component;
  const list = parentElement.querySelector(".angka");
  const board = boards.get(parentElement) ?? { values: [] };
  boards.set(parentElement, board);
  const signature = JSON.stringify(data);
  if (signature !== board.signature) {
    board.signature = signature;
    cancelAnimationFrame(board.frame);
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
    const begin = performance.now();
    const tick = (now) => {
      const part = calm.matches ? 1 : 1 - (1 - clamp((now - begin) / 900)) ** 3;
      moving.forEach(({ figure, item, from }) => write(figure, { ...item, value: mix(from, item.value, part) }));
      if (part < 1) board.frame = requestAnimationFrame(tick);
    };
    // Nilai akhirnya ditulis lebih dulu, supaya tetap benar bila animasi tidak pernah berjalan.
    moving.forEach(({ figure, item }) => write(figure, item));
    if (!document.hidden) board.frame = requestAnimationFrame(tick);
  }
  return () => {
    cancelAnimationFrame(boards.get(parentElement)?.frame);
    boards.delete(parentElement);
  };
}
