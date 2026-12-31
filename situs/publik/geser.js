const data = JSON.parse(document.getElementById("angka").textContent);
const [slider, count] = [document.querySelector("input"), document.querySelector("output")];
slider.oninput = () => {
  count.textContent = slider.value;
  document.querySelectorAll(".jalur").forEach((lane) => {
    const share = data[lane.dataset.cara][slider.value - 1];
    lane.querySelector("i").style.setProperty("--isi", share * 200 + "%");
    lane.querySelector("b").textContent = share.toLocaleString(document.documentElement.lang, { style: "percent", minimumFractionDigits: 1 });
  });
};
slider.oninput();
