"""Memakai aplikasi seperti pengunjung sungguhan, di Google Chrome.

Jalankan dengan: pytest -m browser
"""

import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from playwright.sync_api import expect, sync_playwright

pytestmark = pytest.mark.browser

ROOT = Path(__file__).resolve().parents[2]
WAIT = 45_000  # batas atas saja, tes lanjut begitu halamannya siap
CSV = "nama,latitude,longitude\nOntario,34.0633,-117.6509\nPresidio,37.7989,-122.4662\n"
BLANK_MAP = {"version": 8, "sources": {}, "layers": []}
PAGES = ["", "rencana", "cek", "biaya", "stasiun", "cara-kerja"]
SIZES = [(320, 640), (390, 844), (768, 1024), (844, 390), (1024, 768), (1440, 900)]

expect.set_options(timeout=WAIT)


@pytest.fixture(scope="module")
def url():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [sys.executable, "-m", "streamlit", "run", "spklu_app.py"]
    options = ["--server.headless=true", "--server.address=127.0.0.1", f"--server.port={port}"]
    server = subprocess.Popen(
        [*command, *options], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    address = f"http://127.0.0.1:{port}"
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"{address}/_stcore/health", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        yield address
    finally:
        server.terminate()
        server.wait(10)


@pytest.fixture(scope="module")
def chrome():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", args=["--enable-unsafe-swiftshader"])
        yield browser
        browser.close()


def new_page(chrome, width=1280, height=900, **options):
    context = chrome.new_context(viewport={"width": width, "height": height}, **options)
    # Peta publik tidak dipanggil dari tes, supaya hasilnya tidak bergantung internet.
    context.route("**/basemaps.cartocdn.com/**", lambda route: route.fulfill(json=BLANK_MAP))
    tab = context.new_page()
    tab.set_default_timeout(WAIT)
    tab.errors = []
    tab.on("pageerror", lambda error: tab.errors.append(str(error)))
    return tab


@pytest.fixture
def page(chrome):
    tab = new_page(chrome)
    yield tab
    tab.context.close()
    assert not tab.errors


def ready(page, path):
    """Menunggu sampai kaki halaman tampil, tanda seluruh isinya selesai dihitung."""
    expect(page.locator(".kaki")).to_be_attached()
    expect(page.get_by_test_id("stStatusWidget")).to_have_count(0)
    if not path:
        expect(page.locator(".pembuka h1")).to_be_visible()


@pytest.mark.parametrize("size", SIZES, ids=lambda size: f"{size[0]}x{size[1]}")
def test_tidak_ada_yang_melebar_keluar_layar(chrome, url, size):
    tab = new_page(chrome, *size)
    for path in PAGES:
        tab.goto(f"{url}/{path}")
        ready(tab, path)
        wide = tab.evaluate(
            """() => {
              const main = document.querySelector('[data-testid="stMain"]');
              return main.scrollWidth - main.clientWidth;
            }"""
        )
        assert wide <= 1, f"/{path} melebar {wide} px"
    tab.context.close()
    assert not tab.errors


def test_beranda_menggambar_dan_membuka_halaman(page, url):
    page.goto(url)
    canvas = page.locator(".meja canvas")
    expect(canvas).to_be_visible()
    expect(page.locator(".beranda.tanpa-3d")).to_have_count(0)
    expect(page.locator(".arti")).to_contain_text("stasiun umum")
    page.locator("[data-mode=kekurangan]").click()
    expect(page.locator(".arti")).to_contain_text("colokan")
    page.locator(".banding input").fill("1")
    expect(page.locator(".banding output")).to_have_text("1")
    page.locator(".ajakan .utama").click()
    expect(page.locator(".kepala h1")).to_have_text("Rencana lokasi")
    assert page.url.split("?")[0].endswith("/rencana")


def test_beranda_tanpa_gerak(chrome, url):
    tab = new_page(chrome, reduced_motion="reduce")
    tab.goto(url)
    expect(tab.locator(".tahun b")).to_have_text("2025")
    tab.wait_for_timeout(1500)
    expect(tab.locator(".tahun b")).to_have_text("2025")
    tab.context.close()


def test_tantangan_lima_lokasi(page, url):
    """Jawaban terbaik yang dimainkan sendiri harus bernilai 100%, dan bidak bisa diambil lagi."""
    game = json.loads((ROOT / "static" / "tantangan.json").read_text(encoding="utf-8"))
    city = game["kota"][1]
    page.goto(url)
    page.get_by_role("button", name=city["nama"]).click()
    board = page.locator(".tantangan canvas")
    board.scroll_into_view_if_needed()
    page.wait_for_timeout(800)
    wide, tall = (size + 2 * game["sisi"] for size in game["ukuran"])
    for order, index in enumerate(city["jawaban"], start=1):
        x, y = city["wilayah"][index][:2]
        box = board.bounding_box()
        scale = box["width"] / wide
        board.click(position={"x": (x + wide / 2) * scale, "y": (tall / 2 - y) * scale})
        expect(page.locator(".sisa .terpakai")).to_have_count(order)
    page.mouse.move(2, 300)
    expect(page.locator(".kabar")).to_contain_text("Sempurna")
    page.locator(".batal").click()
    expect(page.locator(".sisa .terpakai")).to_have_count(4)
    page.locator(".ulang").click()
    expect(page.locator(".nilai")).to_have_text("0")


def test_tantangan_dengan_papan_ketik(page, url):
    page.goto(url)
    board = page.locator(".tantangan canvas")
    expect(page.locator(".kota button")).to_have_count(4)
    board.focus()
    board.press("ArrowRight")
    board.press("Enter")
    expect(page.locator(".sisa .terpakai")).to_have_count(1)


def test_peta_rencana_bisa_diputar(page, url):
    page.goto(f"{url}/rencana?wilayah=NV&lokasi=6&radius=10&tujuan=kekurangan&naik=0")
    label = page.locator(".kendali output")
    expect(label).to_contain_text("6 lokasi")
    expect(page.locator(".lokasi")).to_have_count(6)
    slider = page.locator(".kendali input")
    slider.focus()
    slider.press("ArrowLeft")
    expect(label).to_contain_text("5 lokasi")
    expect(page.locator(".lokasi.belum")).to_have_count(1)
    page.locator(".lokasi").first.click()
    expect(page.locator(".maplibregl-popup-content")).to_contain_text("NV")


def test_isian_rencana_mengubah_hasil(page, url):
    page.goto(f"{url}/rencana?wilayah=NV&lokasi=6&radius=10&tujuan=kekurangan&naik=0")
    expect(page.locator(".putusan b")).to_contain_text("6 lokasi")
    page.get_by_text("Penduduk tanpa pengisian cepat").click()
    page.get_by_role("button", name="Hitung rencana").click()
    expect(page.locator(".putusan b")).to_contain_text("penduduk yang dituju")
    assert "tujuan=cepat" in page.url
    with page.expect_download() as download:
        page.get_by_role("button", name="Unduh CSV").click()
    text = Path(download.value.path()).read_text(encoding="utf-8")
    assert len(text.splitlines()) == 7


def send(page, event, text, filename=None):
    """Menjatuhkan berkas atau menempel teks ke badan halaman, bukan ke kotak unggah."""
    page.evaluate(
        """([event, text, filename]) => {
          const data = new DataTransfer();
          if (filename) data.items.add(new File([text], filename));
          else data.setData("text/plain", text);
          const init = { bubbles: true, cancelable: true };
          const made = event === "paste"
            ? new ClipboardEvent("paste", { ...init, clipboardData: data })
            : new DragEvent("drop", { ...init, dataTransfer: data });
          document.body.dispatchEvent(made);
        }""",
        [event, text, filename],
    )


@pytest.mark.parametrize("way", ["klik", "seret", "tempel"])
def test_calon_lokasi_diunggah_lalu_dihapus(page, url, way):
    page.goto(f"{url}/rencana")
    page.get_by_text("Pakai calon lokasi sendiri").click()
    box = page.locator(".kotak")
    expect(box).to_contain_text("Unggah daftar calon")
    if way == "klik":
        file = {"name": "calon.csv", "mimeType": "text/csv", "buffer": CSV.encode()}
        page.locator(".kotak input").set_input_files(file)
    else:
        send(page, "drop" if way == "seret" else "paste", CSV, "calon.csv" * (way == "seret"))
    expect(page.locator(".tabel").first).to_contain_text("Presidio")
    expect(page.locator(".putusan b")).to_contain_text("2 lokasi")
    page.get_by_role("button", name="Hapus daftar").click()
    expect(page.locator(".putusan b")).to_contain_text("30 lokasi")


def test_berkas_salah_dijelaskan(page, url):
    page.goto(f"{url}/rencana")
    page.get_by_text("Pakai calon lokasi sendiri").click()
    expect(page.locator(".kotak")).to_be_visible()
    send(page, "drop", "x", "foto.png")
    expect(page.locator(".kotak .galat")).to_contain_text("CSV")
    send(page, "drop", "a,b\n1,2", "salah.csv")
    expect(page.get_by_test_id("stAlert")).to_contain_text("latitude")


def test_klik_peta_memilih_wilayah(page, url):
    page.goto(f"{url}/cek?kode=93535")
    expect(page.locator(".pusat")).to_have_text("93535")
    expect(page.locator(".putusan")).to_contain_text("Lancaster")
    page.wait_for_timeout(1500)  # menunggu peta selesai bergerak
    page.locator(".kanvas canvas").click(position={"x": 60, "y": 60})
    expect(page.locator(".pusat")).not_to_have_text("93535")
    expect(page.get_by_label("Kode pos")).not_to_have_value("93535")


def test_grafik_menampilkan_nilai_saat_disentuh(page, url):
    page.goto(f"{url}/biaya")
    chart = page.locator(".grafik svg").first
    chart.scroll_into_view_if_needed()
    chart.hover(position={"x": 200, "y": 100})
    expect(page.locator(".tip").first).to_contain_text("Saldo")


def test_stasiun_memutar_tahun(page, url):
    page.goto(f"{url}/stasiun")
    label = page.locator(".kendali output")
    expect(label).to_contain_text("2025")
    page.locator(".kendali button").click()
    expect(label).not_to_contain_text("2025")
    expect(label).to_contain_text("2025")


def test_tema_gelap_terbaca(chrome, url):
    tab = new_page(chrome, color_scheme="dark")
    tab.goto(f"{url}/biaya")
    ready(tab, "biaya")
    color = tab.evaluate("getComputedStyle(document.querySelector('.stApp')).backgroundColor")
    assert color == "rgb(11, 23, 19)"
    tab.context.close()


@pytest.mark.parametrize("size", [(320, 640), (390, 844), (1280, 900)], ids=str)
def test_rak_menu_membuka_halaman(chrome, url, size):
    """Semua petak menu harus muat di layar, dan petak halaman yang dibuka berwarna kuning."""
    tab = new_page(chrome, *size, has_touch=size[0] < 700, is_mobile=size[0] < 700)
    tab.goto(f"{url}/biaya")
    ready(tab, "biaya")
    links = tab.locator(".st-key-rak a")
    expect(links).to_have_count(len(PAGES))
    for index in range(len(PAGES)):
        box = links.nth(index).bounding_box()
        assert box["x"] >= 0 and box["x"] + box["width"] <= size[0]
        text = links.nth(index).locator("p")
        assert text.evaluate("node => node.scrollWidth - node.clientWidth") <= 1
    links.filter(has_text="Wilayah").click()
    expect(tab.locator(".kepala h1")).to_have_text("Cek wilayah")
    yellow = "node => getComputedStyle(node).backgroundColor === 'rgb(255, 204, 41)'"
    tab.wait_for_timeout(900)  # menunggu petaknya selesai berbalik
    assert [links.nth(i).evaluate(yellow) for i in range(len(PAGES))].index(True) == 2
    tab.context.close()


@pytest.fixture
def phone(chrome):
    """HP dengan layar sentuh."""
    tab = new_page(chrome, 390, 844, has_touch=True, is_mobile=True)
    yield tab
    tab.context.close()
    assert not tab.errors


def swipe(tab, start, end, steps=8):
    """Satu jari menyentuh `start`, bergeser ke `end`, lalu dilepas."""
    finger = tab.context.new_cdp_session(tab)

    def send_touch(kind, points):
        spots = [{"x": x, "y": y} for x, y in points]
        finger.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": spots})

    send_touch("touchStart", [start])
    for step in range(1, steps + 1):
        part = step / steps
        send_touch("touchMove", [[a + (b - a) * part for a, b in zip(start, end, strict=True)]])
        tab.wait_for_timeout(16)
    send_touch("touchEnd", [])


def middle(locator):
    box = locator.bounding_box()
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def test_hp_bidak_diseret_ke_papan(phone, url):
    phone.goto(url)
    board, tray = phone.locator(".tantangan canvas"), phone.locator(".sisa")
    expect(phone.locator(".sisa i")).to_have_count(5)
    tray.scroll_into_view_if_needed()
    board.evaluate("node => node.scrollIntoView({ block: 'center' })")
    phone.wait_for_timeout(900)
    before = phone.get_by_test_id("stMain").evaluate("node => node.scrollTop")
    swipe(phone, middle(tray), middle(board))
    expect(phone.locator(".sisa .terpakai")).to_have_count(1)
    expect(phone.locator(".dibawa")).to_be_hidden()
    assert phone.get_by_test_id("stMain").evaluate("node => node.scrollTop") == before
    x, y = middle(board)
    swipe(phone, (x - 90, y - 60), (x + 60, y - 60))  # digeser di atas papan, lalu dilepas
    expect(phone.locator(".sisa .terpakai")).to_have_count(2)
    phone.wait_for_timeout(200)
    phone.touchscreen.tap(x - 60, y + 60)
    expect(phone.locator(".sisa .terpakai")).to_have_count(3)


def test_hp_bidak_ditaruh_setelah_jari_ditahan(phone, url):
    """Bidak turun saat jari diangkat, walau HP tidak mengirim "click" setelah jari ditahan."""
    phone.goto(url)
    phone.evaluate("addEventListener('click', event => event.stopImmediatePropagation(), true)")
    board, message = phone.locator(".tantangan canvas"), phone.locator(".tantangan .kabar")
    expect(phone.locator(".sisa i")).to_have_count(5)
    board.scroll_into_view_if_needed()
    board.evaluate("node => node.scrollIntoView({ block: 'center' })")
    phone.wait_for_timeout(900)
    x, y = middle(board)
    finger = phone.context.new_cdp_session(phone)
    spot = [{"x": x, "y": y}]
    finger.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": spot})
    expect(message).to_contain_text("menambah")
    phone.wait_for_timeout(900)
    finger.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    expect(phone.locator(".sisa .terpakai")).to_have_count(1, timeout=5000)


def test_hp_satu_ketukan_dihitung_sekali(phone, url):
    phone.goto(url)
    board = phone.locator(".tantangan canvas")
    expect(phone.locator(".sisa i")).to_have_count(5)
    board.evaluate("node => node.scrollIntoView({ block: 'center' })")
    phone.wait_for_timeout(900)
    for count in (1, 0, 1):  # ketukan di bidak yang sama mengambilnya lagi
        phone.touchscreen.tap(*middle(board))
        phone.wait_for_timeout(900)
        expect(phone.locator(".sisa .terpakai")).to_have_count(count)


def test_hp_papan_tidak_menahan_guliran(phone, url):
    phone.goto(url)
    canvas = phone.locator(".meja canvas")
    expect(phone.locator(".arti")).to_contain_text("stasiun umum")
    phone.wait_for_timeout(1000)
    x, y = middle(canvas)
    scrolled = "node => node.scrollTop"
    swipe(phone, (x - 80, y), (x + 80, y))
    assert phone.get_by_test_id("stMain").evaluate(scrolled) == 0
    swipe(phone, (x, y + 60), (x, y - 160))
    moved = "document.querySelector('[data-testid=stMain]').scrollTop > 80"
    phone.wait_for_function(moved)


def test_hp_kartu_bergerak_tanpa_kursor(phone, url):
    phone.goto(url)
    expect(phone.locator(".arti")).to_contain_text("stasiun umum")
    phone.locator(".kartu").nth(1).evaluate("node => node.scrollIntoView({ block: 'center' })")
    expect(phone.locator(".kartu.giliran")).to_have_count(1)
    first = phone.locator(".kartu.giliran").get_attribute("data-buka")
    expect(phone.locator(f".kartu.giliran:not([data-buka={first}])")).to_have_count(1)


def test_hp_gerakan_menunggu_sampai_terlihat(phone, url):
    phone.goto(f"{url}/biaya")
    ready(phone, "biaya")
    chart = phone.locator(".grafik").first
    expect(chart).to_have_class("grafik tunggu")
    chart.scroll_into_view_if_needed()
    chart.evaluate("node => node.scrollIntoView({ block: 'center' })")
    expect(chart).to_have_class("grafik masuk")


def test_hp_hasil_datang_ke_layar_setelah_dihitung(phone, url):
    phone.goto(f"{url}/rencana?wilayah=NV&lokasi=6&radius=10&tujuan=kekurangan&naik=0")
    ready(phone, "rencana")
    phone.get_by_text("Penduduk tanpa pengisian cepat").click()
    phone.get_by_role("button", name="Hitung rencana").click()
    expect(phone.locator(".putusan b")).to_contain_text("penduduk yang dituju")
    expect(phone.locator(".putusan")).to_be_in_viewport(ratio=0.9)


def test_judul_tabel_penuh_sampai_jalur_penggulir(page, url):
    """Warna judul juga dipasang di bingkai luar, jadi jalur penggulirnya tidak tampak terpotong."""
    page.goto(f"{url}/rencana?wilayah=NV&lokasi=9&radius=10&tujuan=kekurangan&naik=0")
    frame = page.locator(".tabel").first
    head = frame.locator("th").first
    frame.evaluate("node => node.scrollIntoView({ block: 'center' })")
    page.wait_for_timeout(300)  # kotaknya baru berukuran penuh setelah terlihat
    assert abs(head.bounding_box()["height"] - 59.2) < 1
    assert "59.2px" in frame.evaluate("node => getComputedStyle(node).backgroundSize")
