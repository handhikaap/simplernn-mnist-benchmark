"""
Tahap 5: Generator Dokumen Laporan Akademik (.docx)
Menghasilkan laporan lengkap standar makalah/laporan kuliah:
  D:\PengerjaanSemester5\Jst\report\Laporan_SimpleRNN_Handhika.docx

Format standar akademik:
- Kertas A4, Margin Kiri 4 cm, Atas/Kanan/Bawah 3 cm
- Font Times New Roman 12 pt, spasi 1.5, rata kiri-kanan (Justify)
- Nomor halaman otomatis di footer (kecuali halaman sampul)
- Tabel bergaya akademik & seluruh gambar visualisasi otomatis tersemat
"""

import csv
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parent
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
REPORT_DIR = PROJECT_ROOT / "report"
OUTPUT_DOCX = REPORT_DIR / "Laporan_SimpleRNN_Handhika.docx"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
DARK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x4B, 0x55, 0x63)


def set_cell_shading(cell, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tc_pr.append(shd)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def set_table_borders(table, color="CBD5E1", sz="4") -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f"</w:tblBorders>"
    )
    tbl_pr.append(borders)


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)


def setup_document() -> Document:
    doc = Document()

    # Konfigurasi halaman A4 dengan margin standar makalah Indonesia (4-3-3-3 cm)
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.left_margin = Cm(4.0)
        section.top_margin = Cm(3.0)
        section.right_margin = Cm(3.0)
        section.bottom_margin = Cm(3.0)
        section.different_first_page_header_footer = True

        footer_p = section.footer.paragraphs[0]
        add_page_number(footer_p)

    # Gaya normal standar
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.font.color.rgb = DARK
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)

    return doc


def add_chapter_title(doc: Document, bab: str, title: str, page_break: bool = True) -> None:
    if page_break:
        doc.add_page_break()
    p1 = doc.add_paragraph()
    p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p1.paragraph_format.space_before = Pt(0)
    p1.paragraph_format.space_after = Pt(2)
    p1.paragraph_format.line_spacing = 1.15
    r1 = p1.add_run(bab.upper())
    r1.bold = True
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(14)
    r1.font.color.rgb = NAVY

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_before = Pt(0)
    p2.paragraph_format.space_after = Pt(14)
    p2.paragraph_format.line_spacing = 1.15
    r2 = p2.add_run(title.upper())
    r2.bold = True
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(14)
    r2.font.color.rgb = NAVY


def add_sub_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.font.color.rgb = NAVY


def add_sub_sub_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.font.color.rgb = DARK


def add_body(doc: Document, text: str, bold_prefix: str = None, indent: bool = False) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(6)
    if indent:
        p.paragraph_format.first_line_indent = Cm(1.0)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(12)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)


def add_bullet(doc: Document, bold_prefix: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_after = Pt(3)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(11.5)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.5)


def add_code_block(doc: Document, code: str) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.cell(0, 0)
    set_cell_shading(cell, "F1F5F9")
    set_cell_margins(cell, top=100, bottom=100, left=140, right=140)
    set_table_borders(table, color="CBD5E1", sz="4")
    p = cell.paragraphs[0]
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(code)
    r.font.name = "Consolas"
    r.font.size = Pt(9.5)
    r.font.color.rgb = DARK

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)


def add_styled_table(
    doc: Document,
    headers: list,
    rows: list,
    caption: str = None,
    highlight_rows: set = None,
    font_size: float = 9.5,
    center_cols: set = None,
) -> None:
    if caption:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.space_before = Pt(6)
        cp.paragraph_format.space_after = Pt(4)
        cp.paragraph_format.keep_with_next = True
        cr = cp.add_run(caption)
        cr.bold = True
        cr.font.name = "Times New Roman"
        cr.font.size = Pt(10.5)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table, color="94A3B8", sz="4")

    # Header row
    hdr_cells = table.rows[0].cells
    for j, h in enumerate(headers):
        cell = hdr_cells[j]
        set_cell_shading(cell, "1B365D")
        set_cell_margins(cell, top=80, bottom=80, left=80, right=80)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.1
        r = p.add_run(str(h))
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Data rows
    highlight_rows = highlight_rows or set()
    center_cols = center_cols or set()
    for i, row_data in enumerate(rows):
        row_cells = table.rows[i + 1].cells
        is_hl = i in highlight_rows
        bg = "DCFCE7" if is_hl else ("F8FAFC" if i % 2 == 1 else "FFFFFF")
        for j, val in enumerate(row_data):
            cell = row_cells[j]
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=65, bottom=65, left=80, right=80)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = (
                WD_ALIGN_PARAGRAPH.CENTER if j in center_cols else WD_ALIGN_PARAGRAPH.LEFT
            )
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.1
            r = p.add_run(str(val))
            r.bold = is_hl
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, img_path: Path, caption: str, width_cm: float = 13.5) -> None:
    if not img_path.exists():
        add_body(doc, f"[Gambar tidak ditemukan: {img_path.name}]")
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(10)
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.5)
    r.font.color.rgb = MUTED


def build_cover_page(doc: Document) -> None:
    p_top = doc.add_paragraph()
    p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_top.paragraph_format.space_before = Pt(12)
    p_top.paragraph_format.space_after = Pt(6)
    r = p_top.add_run("LAPORAN PROJEK MATA KULIAH\nJARINGAN SYARAF TIRUAN (JST)")
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)
    r.font.color.rgb = NAVY

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(28)
    p_title.paragraph_format.space_after = Pt(10)
    p_title.paragraph_format.line_spacing = 1.3
    rt = p_title.add_run(
        "IMPLEMENTASI DAN ANALISIS KINERJA BERBAGAI ARSITEKTUR\n"
        "JARINGAN SYARAF TIRUAN (MLP, CNN, DAN SIMPLE RNN)\n"
        "PADA DATASET MNIST, FASHION-MNIST, DAN KUZUSHIJI-MNIST"
    )
    rt.bold = True
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(15)
    rt.font.color.rgb = DARK

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(30)
    rs = p_sub.add_run(
        "Fokus Implementasi Individu: Arsitektur Simple Recurrent Neural Network (Simple RNN)\n"
        "Disusun untuk Memenuhi Tugas Projek Mata Kuliah Jaringan Syaraf Tiruan"
    )
    rs.italic = True
    rs.font.name = "Times New Roman"
    rs.font.size = Pt(11.5)
    rs.font.color.rgb = MUTED

    p_by = doc.add_paragraph()
    p_by.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_by.paragraph_format.space_before = Pt(10)
    p_by.paragraph_format.space_after = Pt(8)
    rb = p_by.add_run("DISUSUN OLEH KELOMPOK:")
    rb.bold = True
    rb.font.name = "Times New Roman"
    rb.font.size = Pt(12)

    add_styled_table(
        doc,
        headers=["No", "Nama Anggota", "NIM", "Dataset Usulan", "Arsitektur JST"],
        rows=[
            ["1", "Samuel Tambunan", "[Isi NIM]", "MNIST", "Multi-Layer Perceptron (MLP)"],
            ["2", "Ilham Rizky Fauli", "[Isi NIM]", "Fashion-MNIST", "Convolutional Neural Network (CNN)"],
            [
                "3",
                "Handhika Adhitya Pranata",
                "[Isi NIM]",
                "Kuzushiji-MNIST (KMNIST)",
                "Simple Recurrent Neural Network (Simple RNN)",
            ],
        ],
        highlight_rows={2},
        font_size=10.5,
        center_cols={0, 2},
    )

    p_meta = doc.add_paragraph()
    p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_meta.paragraph_format.space_before = Pt(36)
    p_meta.paragraph_format.line_spacing = 1.35
    rm = p_meta.add_run(
        "Dosen Pengampu: [Isi Nama Dosen Pengampu]\n"
        "Program Studi: [Isi Program Studi — misal Teknik Informatika]\n"
        "Fakultas: [Isi Nama Fakultas]\n"
        "[Isi Nama Universitas]\n"
        "2026"
    )
    rm.bold = True
    rm.font.name = "Times New Roman"
    rm.font.size = Pt(12)
    rm.font.color.rgb = NAVY


def build_toc_page(doc: Document) -> None:
    add_chapter_title(doc, "DAFTAR ISI", "", page_break=True)
    toc_items = [
        ("BAB I", "PENDAHULUAN (Latar Belakang, Rumusan Masalah, Tujuan, Pembagian Kelompok)"),
        ("BAB II", "LANDASAN TEORI DAN DESKRIPSI DATASET (Simple RNN & 3 Dataset Kelompok)"),
        ("BAB III", "ARSITEKTUR MODEL DAN SISTEM KERJA IMPLEMENTASI PROGRAM"),
        ("BAB IV", "HASIL EKSPERIMEN DAN ANALISIS KINERJA SIMPLE RNN (E1–E6, Parameter, & Waktu)"),
        ("BAB V", "HASIL DISKUSI KELOMPOK (Perbandingan MLP, CNN, dan Simple RNN)"),
        ("BAB VI", "KESIMPULAN DAN SARAN"),
        ("DAFTAR PUSTAKA", "Referensi Ilmiah dan Sumber Dataset"),
    ]
    add_styled_table(
        doc,
        headers=["Bagian", "Ringkasan Isi"],
        rows=toc_items,
        font_size=10.5,
        center_cols={0},
    )
    add_body(
        doc,
        "Catatan: Nomor halaman otomatis dapat diperbarui langsung melalui menu References -> "
        "Table of Contents di Microsoft Word apabila diperlukan setelah hasil teman kelompok digabungkan.",
        indent=False,
    )


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with open(METRICS_DIR / "simplernn_experiments_summary.csv", "r", encoding="utf-8") as f:
        exp_rows = list(csv.DictReader(f))
    with open(METRICS_DIR / "simplernn_best_models.json", "r", encoding="utf-8") as f:
        best_models = json.load(f)

    doc = setup_document()

    # ===================== COVER & DAFTAR ISI =====================
    build_cover_page(doc)
    build_toc_page(doc)

    # ===================== BAB I: PENDAHULUAN =====================
    add_chapter_title(doc, "BAB I", "PENDAHULUAN", page_break=True)

    add_sub_heading(doc, "1.1 Latar Belakang")
    add_body(
        doc,
        "Jaringan Syaraf Tiruan (JST) atau Artificial Neural Network (ANN) merupakan salah satu "
        "paradigma utama dalam kecerdasan buatan yang meniru mekanisme pemrosesan informasi pada "
        "jaringan saraf biologis manusia. Dalam praktiknya, tidak terdapat satu arsitektur JST tunggal "
        "yang selalu unggul di semua jenis permasalahan. Pemilihan arsitektur seperti Multi-Layer "
        "Perceptron (MLP), Convolutional Neural Network (CNN), maupun Recurrent Neural Network (RNN) "
        "sangat memengaruhi akurasi klasifikasi, jumlah parameter yang harus dipelajari, serta waktu "
        "komputasi saat pelatihan (training) maupun pengujian (testing).",
        indent=True,
    )
    add_body(
        doc,
        "Untuk memahami perbedaan karakteristik arsitektur JST secara empiris, kelompok kami "
        "merancang eksperimen silang pada tiga dataset citra standar berukuran seragam 28 × 28 piksel "
        "grayscale dengan 10 kelas, yaitu MNIST, Fashion-MNIST, dan Kuzushiji-MNIST (KMNIST). "
        "Keseragaman dimensi input memungkinkan setiap anggota kelompok menguji dan mengoptimalkan "
        "arsitektur JST pilihannya secara adil terhadap seluruh dataset kelompok. Laporan ini "
        "memaparkan secara mendalam implementasi dan optimasi arsitektur Simple Recurrent Neural "
        "Network (Simple RNN) oleh Handhika Adhitya Pranata pada ketiga dataset tersebut, sekaligus "
        "menyediakan kerangka perbandingan diskusi kelompok bersama arsitektur MLP (Samuel Tambunan) "
        "dan CNN (Ilham Rizky Fauli).",
        indent=True,
    )

    add_sub_heading(doc, "1.2 Rumusan Masalah dan Tujuan")
    add_bullet(
        doc,
        "Implementasi Arsitektur: ",
        "Bagaimana merancang dan mengimplementasikan arsitektur Simple RNN untuk mengklasifikasikan "
        "citra 28 × 28 pada dataset MNIST, Fashion-MNIST, dan KMNIST?",
    )
    add_bullet(
        doc,
        "Optimasi Hyperparameter (E1–E6): ",
        "Faktor apa saja (fungsi aktivasi, optimizer, loss function, jumlah layer, kapasitas unit, "
        "bidirectional, regularisasi, dan learning rate scheduler) yang paling memengaruhi tercapainya "
        "kinerja terbaik Simple RNN pada masing-masing dataset?",
    )
    add_bullet(
        doc,
        "Kompleksitas & Efisiensi: ",
        "Bagaimana pengaruh kompleksitas arsitektur terhadap jumlah parameter model dan waktu eksekusi "
        "(training serta inferensi)?",
    )
    add_bullet(
        doc,
        "Perbandingan Kelompok: ",
        "Bagaimana perbandingan kinerja antara arsitektur MLP, CNN, dan Simple RNN pada ketiga dataset "
        "yang telah ditetapkan kelompok?",
    )

    add_sub_heading(doc, "1.3 Pembagian Dataset dan Arsitektur Kelompok")
    add_styled_table(
        doc,
        headers=["Anggota", "Dataset Usulan", "Arsitektur JST", "Sumber Dataset Publik"],
        rows=[
            [
                "Samuel Tambunan",
                "MNIST",
                "Multi-Layer Perceptron (MLP)",
                "https://www.kaggle.com/datasets/hojjatk/mnist-dataset",
            ],
            [
                "Ilham Rizky Fauli",
                "Fashion-MNIST",
                "Convolutional Neural Network (CNN)",
                "https://www.kaggle.com/datasets/zalando-research/fashionmnist",
            ],
            [
                "Handhika Adhitya Pranata",
                "Kuzushiji-MNIST (KMNIST)",
                "Simple Recurrent Neural Network (Simple RNN)",
                "https://github.com/rois-codh/kmnist",
            ],
        ],
        caption="Tabel 1.1 Pembagian Dataset dan Arsitektur JST Kelompok",
        highlight_rows={2},
        font_size=9.5,
    )

    # ===================== BAB II: LANDASAN TEORI & DATASET =====================
    add_chapter_title(doc, "BAB II", "LANDASAN TEORI DAN DESKRIPSI DATASET", page_break=True)

    add_sub_heading(doc, "2.1 Konsep Fundamental Simple Recurrent Neural Network (Simple RNN)")
    add_body(
        doc,
        "Simple Recurrent Neural Network (Simple RNN), yang pertama kali diperkenalkan oleh Jeffrey "
        "Elman (1990) sebagai Elman Network, merupakan arsitektur JST dasar yang memiliki koneksi "
        "umpan balik (recurrent loop). Berbeda dengan jaringan feedforward seperti MLP yang memproses "
        "seluruh fitur secara independen tanpa memori urutan, Simple RNN memelihara sebuah vektor "
        "keadaan tersembunyi (hidden state) h_t yang berfungsi sebagai memori jangka pendek untuk "
        "merangkum informasi dari langkah-langkah waktu (timestep) sebelumnya.",
        indent=True,
    )
    add_body(
        doc,
        "Pada setiap langkah waktu t = 1, 2, ..., T, sel Simple RNN memperbarui hidden state h_t "
        "berdasarkan input baris sekarang x_t dan hidden state sebelumnya h_(t-1) melalui persamaan:",
        indent=True,
    )
    add_code_block(
        doc,
        "h_t = f( W_ih * x_t + b_ih + W_hh * h_(t-1) + b_hh )\n"
        "dengan f ∈ { tanh, ReLU }, W_ih = bobot input-ke-hidden, W_hh = bobot hidden-ke-hidden.",
    )
    add_body(
        doc,
        "Keunggulan utama Simple RNN adalah mekanisme berbagi bobot (weight sharing), yaitu matriks "
        "W_ih dan W_hh yang sama digunakan berulang kali di setiap timestep sehingga jumlah parameter "
        "sangat efisien. Namun, Simple RNN murni memiliki dua tantangan klasik: (1) Vanishing Gradient, "
        "di mana informasi dari baris awal citra memudar setelah melewati banyak langkah berulang; dan "
        "(2) Exploding Gradient, di mana nilai gradien melonjak ekstrem saat Backpropagation Through "
        "Time (BPTT). Pada projek ini, kedua masalah tersebut diatasi dengan Gradient Clipping, "
        "optimizer adaptif (Adam/AdamW), Layer Normalization, dan pembacaan dua arah (Bidirectional "
        "Simple RNN) yang memindai citra dari atas-ke-bawah sekaligus bawah-ke-atas.",
        indent=True,
    )

    add_sub_heading(doc, "2.2 Deskripsi Tiga Dataset Kelompok")
    add_body(
        doc,
        "Ketiga dataset yang digunakan dalam eksperimen kelompok memiliki struktur dimensi identik "
        "(citra grayscale 28 × 28 piksel, 10 kelas, 60.000 data latih, dan 10.000 data uji), tetapi "
        "memiliki karakteristik visual dan tingkat kesulitan yang sangat berbeda:",
        indent=True,
    )
    add_bullet(
        doc,
        "MNIST (Modified National Institute of Standards and Technology): ",
        "Kumpulan citra tulisan tangan angka 0–9 yang dimodifikasi oleh Yann LeCun dkk. (1998). "
        "Memiliki kontras tinggi dan bentuk antar-kelas yang tegas sehingga relatif paling mudah.",
    )
    add_bullet(
        doc,
        "Fashion-MNIST: ",
        "Dirilis oleh Zalando Research (2017) berisi 10 kategori produk pakaian (T-shirt/top, Trouser, "
        "Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot). Memiliki tekstur padat, "
        "gradasi abu-abu, serta kemiripan siluet antar-kelas yang tinggi (inter-class similarity) "
        "terutama antara Shirt, T-shirt/top, Pullover, dan Coat.",
    )
    add_bullet(
        doc,
        "Kuzushiji-MNIST (KMNIST): ",
        "Dirilis oleh ROIS-CODH Jepang (2018) berisi 10 kelas aksara Hiragana klasik kursif Jepang "
        "(o, ki, su, tsu, na, ha, ma, ya, re, wo). Memiliki variasi gaya goresan kuas yang sangat "
        "beragam di dalam satu kelas yang sama (high intra-class variation).",
    )

    add_styled_table(
        doc,
        headers=["Dataset", "Dimensi Citra", "Bentuk Input RNN", "Train / Val / Test", "Jumlah Kelas"],
        rows=[
            ["MNIST", "1 × 28 × 28", "28 timesteps × 28 fitur", "54.000 / 6.000 / 10.000", "10"],
            ["Fashion-MNIST", "1 × 28 × 28", "28 timesteps × 28 fitur", "54.000 / 6.000 / 10.000", "10"],
            ["Kuzushiji-MNIST", "1 × 28 × 28", "28 timesteps × 28 fitur", "54.000 / 6.000 / 10.000", "10"],
        ],
        caption="Tabel 2.1 Ringkasan Struktur dan Pembagian Tiga Dataset Kelompok",
        font_size=9.5,
        center_cols={1, 2, 3, 4},
    )

    add_figure(
        doc,
        FIGURES_DIR / "samples_mnist.png",
        "Gambar 2.1 Sampel Citra 10 Kelas Dataset MNIST (28 × 28 Grayscale)",
        width_cm=12.0,
    )
    add_figure(
        doc,
        FIGURES_DIR / "samples_fashion_mnist.png",
        "Gambar 2.2 Sampel Citra 10 Kelas Dataset Fashion-MNIST (28 × 28 Grayscale)",
        width_cm=12.0,
    )
    add_figure(
        doc,
        FIGURES_DIR / "samples_kmnist.png",
        "Gambar 2.3 Sampel Citra 10 Kelas Dataset Kuzushiji-MNIST / KMNIST (28 × 28 Grayscale)",
        width_cm=12.0,
    )
    add_figure(
        doc,
        FIGURES_DIR / "dataset_class_distribution.png",
        "Gambar 2.4 Distribusi Jumlah Sampel Training per Kelas pada Ketiga Dataset (Seimbang / Balanced)",
        width_cm=13.5,
    )

    # ===================== BAB III: ARSITEKTUR & SISTEM KERJA =====================
    add_chapter_title(
        doc, "BAB III", "ARSITEKTUR MODEL DAN SISTEM KERJA IMPLEMENTASI PROGRAM", page_break=True
    )

    add_sub_heading(doc, "3.1 Arsitektur Model Simple RNN Terbaik (E6_BiRNN_2L_AdamW_Tuned)")
    add_body(
        doc,
        "Dari enam variasi konfigurasi Simple RNN yang diuji (E1 hingga E6), model dengan kinerja "
        "terbaik pada seluruh dataset adalah E6_BiRNN_2L_AdamW_Tuned (Bidirectional 2-Layer Simple RNN "
        "dengan Layer Normalization, Dropout, dan Fully Connected Head). Seluruh sel rekuren yang "
        "digunakan tetap murni Simple RNN (nn.RNN dengan aktivasi tanh). Diagram arsitektur lengkap "
        "beserta jumlah parameter tiap layer ditunjukkan pada Gambar 3.1 dan Tabel 3.1.",
        indent=True,
    )
    add_figure(
        doc,
        FIGURES_DIR / "architecture_simplernn.png",
        "Gambar 3.1 Diagram Arsitektur Model Terbaik Bidirectional 2-Layer Simple RNN (E6)",
        width_cm=12.5,
    )

    add_styled_table(
        doc,
        headers=["No", "Nama Layer", "Dimensi Output", "Jumlah Parameter", "Fungsi / Penjelasan Layer"],
        rows=[
            [
                "1",
                "Input & Reshape (Squeeze)",
                "(B, 28, 28)",
                "0",
                "Mengubah citra (B, 1, 28, 28) menjadi sekuens 28 baris × 28 fitur piksel.",
            ],
            [
                "2",
                "Bidirectional Simple RNN Layer 1 (tanh)",
                "(B, 28, 256)",
                "40.448",
                "Memindai baris piksel dua arah (128 unit forward + 128 unit backward) untuk menangkap fitur tepi/garis dasar.",
            ],
            [
                "3",
                "Dropout Antar-Layer (p = 0,25)",
                "(B, 28, 256)",
                "0",
                "Menonaktifkan 25% aktivasi secara acak saat training guna mencegah overfitting antar-layer RNN.",
            ],
            [
                "4",
                "Bidirectional Simple RNN Layer 2 (tanh)",
                "(B, 256)",
                "98.816",
                "Menangkap pola bentuk tingkat tinggi dari Layer 1, lalu menggabungkan hidden state akhir forward & backward.",
            ],
            [
                "5",
                "Layer Normalization + Dropout (0,25)",
                "(B, 256)",
                "512",
                "Menstabilkan distribusi 256 fitur rangkuman sebelum masuk ke lapisan klasifikasi.",
            ],
            [
                "6",
                "Fully Connected Hidden (Linear + ReLU + Dropout)",
                "(B, 128)",
                "32.896",
                "Memproyeksikan representasi 256 fitur menjadi 128 fitur non-linear yang lebih terpisah antar-kelas.",
            ],
            [
                "7",
                "Output Classifier Layer (Linear)",
                "(B, 10)",
                "1.290",
                "Menghasilkan 10 skor logits (satu skor per kelas 0–9) untuk dihitung Cross-Entropy Loss / Softmax.",
            ],
            ["", "TOTAL PARAMETER MODEL TERBAIK (E6)", "", "173.962", "Seluruh parameter bersifat trainable."],
        ],
        caption="Tabel 3.1 Rincian Setiap Layer dan Perhitungan Parameter Model Simple RNN Terbaik (E6)",
        highlight_rows={7},
        font_size=9.0,
        center_cols={0, 2, 3},
    )

    add_sub_heading(doc, "3.2 Ringkasan Arsitektur Anggota Kelompok Lainnya (Siap Dilengkapi)")
    add_body(
        doc,
        "Bagian ini disediakan untuk menyatukan diagram arsitektur dan rincian layer dari dua anggota "
        "kelompok lainnya agar dokumen laporan kelompok menjadi satu kesatuan utuh:",
        indent=True,
    )
    add_bullet(
        doc,
        "Arsitektur Multi-Layer Perceptron (MLP) — Samuel Tambunan: ",
        "[Tempelkan gambar arsitektur MLP, rincian layer Linear/ReLU/Dropout, dan total parameter dari Samuel].",
    )
    add_bullet(
        doc,
        "Arsitektur Convolutional Neural Network (CNN) — Ilham Rizky Fauli: ",
        "[Tempelkan gambar arsitektur CNN, rincian layer Conv2D/MaxPool/Dense, dan total parameter dari Ilham].",
    )

    add_sub_heading(doc, "3.3 Penjelasan Sistem Kerja Implementasi Program")
    add_body(
        doc,
        "Program diimplementasikan secara modular menggunakan bahasa pemrograman Python 3.13 dan "
        "framework PyTorch 2.6.0 (CUDA 12.4) dengan alur kerja end-to-end mulai dari pembacaan "
        "dataset, pelatihan, pengujian, visualisasi, hingga penyajian aplikasi web berbasis REST API:",
        indent=True,
    )

    add_sub_sub_heading(doc, "A. Tahap Load Dataset dan Preprocessing (src/data_loader.py)")
    add_body(
        doc,
        "Modul data_loader.py memuat tiga dataset (MNIST, Fashion-MNIST, KMNIST) dari torchvision.datasets "
        "ke folder lokal data/. Seluruh 60.000 citra latih dan 10.000 citra uji langsung dikonversi "
        "sekali ke tensor float32 pada rentang [0, 1] dengan membagi nilai piksel dengan 255,0 dan "
        "dibungkus dalam TensorDataset agar tidak terjadi bottleneck konversi PIL di CPU setiap epoch. "
        "Untuk eksperimen E5 dan E6, diterapkan standardisasi Z-score (x - μ) / σ menggunakan rata-rata "
        "dan simpangan baku masing-masing dataset. Data latih kemudian dibagi secara deterministik "
        "(seed = 42) menjadi 54.000 data Training (90%) dan 6.000 data Validation (10%), lalu dibentuk "
        "menjadi mini-batch berukuran 128 (422 batch per epoch) dengan pin_memory=True untuk percepatan GPU.",
        indent=True,
    )

    add_sub_sub_heading(doc, "B. Tahap Inisialisasi Model (src/models.py)")
    add_body(
        doc,
        "Kelas SimpleRNNClassifier(nn.Module) dirancang fleksibel agar satu definisi arsitektur dapat "
        "membangun seluruh enam skenario eksperimen (E1–E6) cukup melalui kamus konfigurasi. Pada metode "
        "forward(x), tensor citra (128, 1, 28, 28) diubah melalui x.squeeze(1) menjadi sekuens (128, 28, 28), "
        "diproses oleh nn.RNN, diambil hidden state terakhirnya (digabungkan forward & backward bila "
        "bidirectional), melewati LayerNorm dan Dropout, lalu diklasifikasikan menjadi logits (128, 10).",
        indent=True,
    )

    add_sub_sub_heading(doc, "C. Tahap Training dan Optimasi (src/trainer.py)")
    add_body(
        doc,
        "Setiap konfigurasi dilatih selama 15 epoch (total 6.330 pembaruan bobot) dengan random seed "
        "identik (42). Dalam setiap iterasi batch dijalankan lima tahapan inti: (1) pembersihan gradien "
        "optimizer.zero_grad(); (2) forward pass untuk memperoleh logits; (3) perhitungan kesalahan dengan "
        "CrossEntropyLoss (ditambah label_smoothing=0,05 pada E6); (4) Backpropagation Through Time "
        "melalui loss.backward(); serta (5) Gradient Clipping (clip_grad_norm_ max_norm=1,0) diikuti "
        "pembaruan bobot optimizer.step(). Pada akhir setiap epoch, learning rate scheduler memperbarui "
        "laju belajar sesuai strategi yang dipilih (ReduceLROnPlateau atau CosineAnnealingLR).",
        indent=True,
    )

    add_sub_sub_heading(doc, "D. Tahap Validasi, Seleksi Model Terbaik, dan Testing")
    add_body(
        doc,
        "Di setiap akhir epoch, model dievaluasi pada 6.000 data validation dalam mode model.eval() "
        "dan blok @torch.no_grad() agar Dropout nonaktif dan gradien tidak dihitung. Salinan bobot "
        "(state_dict) dengan akurasi validasi tertinggi disimpan di memori. Setelah 15 epoch selesai, "
        "bobot terbaik tersebut dimuat kembali dan diuji satu kali pada 10.000 data test untuk "
        "memperoleh Test Accuracy, Test Loss, Macro F1-Score, Confusion Matrix, serta waktu inferensi "
        "secara jujur tanpa kebocoran data (data leakage). Bobot juara dari masing-masing dataset "
        "kemudian disimpan permanen ke folder results/models/ dalam format .pth.",
        indent=True,
    )

    add_sub_sub_heading(doc, "E. Tahap Implementasi Aplikasi Web & REST API (api_server.py & web/)")
    add_body(
        doc,
        "Sebagai wujud projek aplikasi, dibangun backend REST API menggunakan FastAPI (api_server.py) "
        "dan antarmuka Landing Page interaktif (web/index.html, style.css, app.js). Pengguna dapat "
        "melihat ringkasan metrik real-time (GET /api/summary), menguji sampel acak dari data test "
        "(GET /api/sample/{dataset}), maupun menggambar langsung di kanvas / mengunggah citra "
        "(POST /api/predict) untuk melihat prediksi kelas, probabilitas Top-5, dan waktu inferensi "
        "dalam milidetik secara langsung.",
        indent=True,
    )

    # ===================== BAB IV: HASIL EKSPERIMEN & ANALISIS =====================
    add_chapter_title(doc, "BAB IV", "HASIL EKSPERIMEN DAN ANALISIS KINERJA", page_break=True)

    add_sub_heading(doc, "4.1 Lingkungan Eksekusi")
    add_body(
        doc,
        "Seluruh 18 skenario eksperimen (6 konfigurasi × 3 dataset) dijalankan pada perangkat keras "
        "dan perangkat lunak yang konsisten: Python 3.13.1, PyTorch 2.6.0+cu124, GPU NVIDIA GeForce "
        "RTX 3050 Ti Laptop GPU, jumlah epoch = 15, batch size = 128, dan random seed = 42.",
        indent=True,
    )

    add_sub_heading(doc, "4.2 Rekapitulasi Hasil Kinerja 18 Eksperimen Simple RNN (E1–E6)")
    table_rows = []
    hl_idx = set()
    for idx, r in enumerate(exp_rows):
        if r["exp_id"].startswith("E6_"):
            hl_idx.add(idx)
        table_rows.append(
            [
                r["dataset"].replace("Kuzushiji-MNIST (KMNIST)", "KMNIST"),
                r["exp_id"],
                r["activation"],
                r["optimizer"],
                f"{int(r['total_params']):,}".replace(",", "."),
                f"{r['best_val_acc_pct']}%",
                f"{r['test_acc_pct']}%",
                f"{r['test_macro_f1_pct']}%",
                f"{r['train_time_sec']}s",
            ]
        )

    add_styled_table(
        doc,
        headers=[
            "Dataset",
            "Konfigurasi",
            "Akt.",
            "Opt.",
            "Params",
            "Val Acc",
            "Test Acc",
            "Macro F1",
            "Train Time",
        ],
        rows=table_rows,
        caption="Tabel 4.1 Rekapitulasi Lengkap Hasil 18 Eksperimen Simple RNN pada 3 Dataset Kelompok",
        highlight_rows=hl_idx,
        font_size=8.5,
        center_cols={2, 3, 4, 5, 6, 7, 8},
    )

    add_figure(
        doc,
        FIGURES_DIR / "comparison_configs_accuracy.png",
        "Gambar 4.1 Perbandingan Test Accuracy 6 Konfigurasi Simple RNN (E1–E6) pada 3 Dataset",
        width_cm=13.5,
    )

    add_sub_heading(doc, "4.3 Analisis Mendalam Evolusi Konfigurasi E1 hingga E6")

    add_sub_sub_heading(doc, "1. E1_Baseline_SGD_Tanh_64 (6.666 Parameter)")
    add_body(
        doc,
        "Konfigurasi E1 merupakan baseline paling polos: 1 layer Simple RNN (64 unit, 1 arah), "
        "aktivasi tanh, normalisasi [0, 1] tanpa standardisasi, optimizer SGD (lr = 0,01, momentum = 0,9), "
        "tanpa Gradient Clipping, tanpa Dropout, dan tanpa LR Scheduler. Perhitungan parameternya terdiri "
        "atas W_ih (64×28 = 1.792), W_hh (64×64 = 4.096), bias RNN (128), serta Linear(64→10) beserta "
        "bias (650), berjumlah tepat 6.666 parameter. Pada MNIST yang polanya sederhana, E1 masih mampu "
        "mencapai Test Accuracy 94,55%. Namun, pada Fashion-MNIST (61,99%, terbaik di epoch 1 lalu anjlok "
        "hingga 14,6% di epoch 15) dan KMNIST (62,19%, terbaik di epoch 4 lalu merosot ke 23,9%), terjadi "
        "ketidakstabilan berat akibat Exploding Gradient pada 28 langkah rekuren yang tidak direm "
        "(tanpa Gradient Clipping) dan diperparah oleh laju belajar kaku SGD + momentum.",
        indent=True,
    )

    add_sub_sub_heading(doc, "2. E2_Adam_Tanh_64 (6.666 Parameter — Pengaruh Optimizer & Gradient Clipping)")
    add_body(
        doc,
        "Pada E2, arsitektur dan jumlah parameter dipertahankan 100% identik (6.666 parameter), tetapi "
        "optimizer diganti dari SGD menjadi Adam (lr = 0,001) dan dipasang Gradient Clipping (max_norm = 1,0). "
        "Adam menyediakan laju belajar adaptif untuk setiap parameter berdasarkan momen pertama dan kedua "
        "gradien, sedangkan Gradient Clipping memotong lonjakan gradien ekstrem. Hasilnya sangat drastis: "
        "proses belajar menjadi stabil di seluruh epoch sehingga Test Accuracy melonjak +21,69% pada "
        "Fashion-MNIST (61,99% → 83,68%), +14,70% pada KMNIST (62,19% → 76,89%), dan +0,67% pada MNIST "
        "(94,55% → 95,22%).",
        indent=True,
    )

    add_sub_sub_heading(doc, "3. E3_Adam_ReLU_64 (6.666 Parameter — Pengaruh Fungsi Aktivasi)")
    add_body(
        doc,
        "Konfigurasi E3 hanya mengubah satu variabel dari E2, yaitu fungsi aktivasi internal Simple RNN "
        "dari tanh menjadi ReLU (max(0, z)) dengan tetap mempertahankan Gradient Clipping agar tidak "
        "meledak. Hasilnya menunjukkan pola menarik yang bergantung pada karakteristik dataset: ReLU "
        "unggul tipis pada MNIST (95,58%, +0,36%) dan Fashion-MNIST (84,12%, +0,44%) karena turunan ReLU "
        "bernilai konstan 1 untuk sinyal positif sehingga mengurangi vanishing gradient, serta sedikit "
        "lebih cepat secara komputasi. Sebaliknya, pada KMNIST yang pola kaligrafinya kompleks, tanh "
        "justru lebih unggul (+0,93% dibanding ReLU yang 75,96%) karena rentang [-1, +1] menjaga dinamika "
        "memori rekuren tetap stabil tanpa membuang sinyal negatif.",
        indent=True,
    )

    add_sub_sub_heading(doc, "4. E4_RMSprop_Tanh_128 (21.514 Parameter — Pengaruh Kapasitas & RMSprop)")
    add_body(
        doc,
        "Pada E4, kapasitas hidden state digandakan dari 64 menjadi 128 unit dan diuji optimizer adaptif "
        "klasik RNN yaitu RMSprop (lr = 0,001). Parameter meningkat ~3,2× lipat menjadi 21.514 karena "
        "matriks W_hh bertambah kuadratik (128×128 = 16.384). Perluasan kapasitas memori ini langsung "
        "meningkatkan kinerja di seluruh dataset: MNIST naik menjadi 96,87% (+1,65% dari E2), Fashion-MNIST "
        "menjadi 85,31% (+1,63%), dan lonjakan terbesar terjadi pada KMNIST menjadi 83,71% (+6,82%) karena "
        "128 unit jauh lebih sanggup menampung tingginya variasi gaya tulisan aksara klasik.",
        indent=True,
    )

    add_sub_sub_heading(doc, "5. E5_Stacked2L_Adam_Tanh_128 (54.794 Parameter — Pengaruh Kedalaman & Stabilisasi)")
    add_body(
        doc,
        "Konfigurasi E5 memperdalam arsitektur menjadi 2 layer Simple RNN bertumpuk (128 unit), ditambah "
        "standardisasi input Z-score, Layer Normalization, Dropout (0,2), Weight Decay (1e-4), serta "
        "scheduler ReduceLROnPlateau. Standardisasi membuat akurasi langsung tinggi sejak epoch pertama "
        "(MNIST 91,9%, KMNIST 81,5%), sementara ReduceLROnPlateau terbukti efektif memicu lonjakan akurasi "
        "pada epoch akhir begitu learning rate diturunkan otomatis dari 0,001 menjadi 0,0005. Akurasi test "
        "meningkat signifikan menjadi 98,32% (MNIST), 87,48% (Fashion-MNIST), dan 88,55% (KMNIST).",
        indent=True,
    )

    add_sub_sub_heading(doc, "6. E6_BiRNN_2L_AdamW_Tuned (173.962 Parameter — Model Terbaik di 3 Dataset)")
    add_body(
        doc,
        "Sebagai penyempurnaan akhir, E6 menerapkan Bidirectional 2-Layer Simple RNN (128 unit per arah → "
        "256 fitur gabungan), LayerNorm(256), Dropout(0,25), Fully Connected Head (256→128→10), optimizer "
        "AdamW (lr = 0,001, weight_decay = 1e-4), CrossEntropyLoss dengan label_smoothing = 0,05, dan "
        "scheduler CosineAnnealingLR. Pemindaian dua arah (atas→bawah dan bawah→atas) secara efektif "
        "mengatasi kelemahan memori jangka pendek Simple RNN karena baris atas maupun bawah citra sama-sama "
        "direkam kuat pada hidden state akhir. E6 meraih kinerja terbaik di seluruh dataset: MNIST 98,81% "
        "(Macro F1 98,80%), Fashion-MNIST 89,76% (Macro F1 89,75%), dan KMNIST 91,07% (Macro F1 91,07%).",
        indent=True,
    )

    add_sub_heading(doc, "4.4 Kurva Pembelajaran dan Confusion Matrix Model Terbaik")
    add_figure(
        doc,
        FIGURES_DIR / "learning_curves_best_models.png",
        "Gambar 4.2 Kurva Training dan Validation (Accuracy & Loss) Model Terbaik E6 pada 3 Dataset",
        width_cm=13.5,
    )
    add_body(
        doc,
        "Kurva pembelajaran pada Gambar 4.2 memperlihatkan penurunan loss dan kenaikan akurasi yang "
        "sangat halus tanpa lonjakan liar berkat kombinasi Gradient Clipping dan CosineAnnealingLR. "
        "Keselarasan antara nilai Macro F1 dan Test Accuracy pada ketiga dataset menunjukkan bahwa "
        "performa klasifikasi merata di seluruh 10 kelas. Detail ketepatan dan kesalahan klasifikasi "
        "antar-kelas disajikan pada Confusion Matrix Gambar 4.3 hingga Gambar 4.5.",
        indent=True,
    )
    add_figure(
        doc,
        FIGURES_DIR / "confusion_matrix_mnist.png",
        "Gambar 4.3 Confusion Matrix Model Simple RNN Terbaik (E6) pada Dataset MNIST (98,81%)",
        width_cm=11.0,
    )
    add_figure(
        doc,
        FIGURES_DIR / "confusion_matrix_fashion_mnist.png",
        "Gambar 4.4 Confusion Matrix Model Simple RNN Terbaik (E6) pada Dataset Fashion-MNIST (89,76%)",
        width_cm=11.0,
    )
    add_figure(
        doc,
        FIGURES_DIR / "confusion_matrix_kmnist.png",
        "Gambar 4.5 Confusion Matrix Model Simple RNN Terbaik (E6) pada Dataset KMNIST (91,07%)",
        width_cm=11.0,
    )
    add_body(
        doc,
        "Dari Confusion Matrix terlihat bahwa pada MNIST hampir seluruh sampel berada pada diagonal "
        "utama dengan kesalahan sangat minim. Pada Fashion-MNIST, sumber kesalahan terbesar berasal dari "
        "kelas Shirt yang sering tertukar dengan T-shirt/top, Pullover, dan Coat akibat kemiripan siluet "
        "pakaian atasan pada resolusi 28×28. Pada KMNIST, kelas dengan variasi gaya kaligrafi kursif "
        "tinggi tetap mampu mencapai diagonal rata-rata di atas 900 dari 1.000 sampel uji per kelas.",
        indent=True,
    )

    add_sub_heading(doc, "4.5 Pengaruh Arsitektur terhadap Jumlah Parameter dan Waktu Eksekusi")
    add_body(
        doc,
        "Kompleksitas arsitektur Simple RNN berbanding lurus dengan jumlah parameter dan beban komputasi. "
        "Tabel 4.2 dan Gambar 4.6 merangkum hubungan antara skala arsitektur, jumlah parameter, waktu "
        "pelatihan (15 epoch), serta waktu inferensi pengujian (10.000 citra) pada GPU RTX 3050 Ti.",
        indent=True,
    )

    # Ringkasan rata-rata waktu & parameter untuk 4 skala arsitektur
    scale_ids = [
        ("E2_Adam_Tanh_64", "1-Layer, 64u, 1-Arah"),
        ("E4_RMSprop_Tanh_128", "1-Layer, 128u, 1-Arah"),
        ("E5_Stacked2L_Adam_Tanh_128", "2-Layer, 128u, 1-Arah + LN"),
        ("E6_BiRNN_2L_AdamW_Tuned", "2-Layer, 128u×2, BiRNN + FC"),
    ]
    param_rows = []
    for eid, label in scale_ids:
        matched = [r for r in exp_rows if r["exp_id"] == eid]
        params = int(matched[0]["total_params"])
        avg_train = sum(float(r["train_time_sec"]) for r in matched) / len(matched)
        avg_ep = sum(float(r["avg_epoch_time_sec"]) for r in matched) / len(matched)
        avg_inf = sum(float(r["test_inference_time_sec"]) for r in matched) / len(matched)
        avg_acc = sum(float(r["test_acc_pct"]) for r in matched) / len(matched)
        param_rows.append(
            [
                eid.split("_")[0],
                label,
                f"{params:,}".replace(",", "."),
                f"{avg_train:.2f}s",
                f"{avg_ep:.2f}s",
                f"{avg_inf:.3f}s",
                f"{avg_acc:.2f}%",
            ]
        )

    add_styled_table(
        doc,
        headers=[
            "Kode",
            "Skala Arsitektur",
            "Jumlah Parameter",
            "Rata-rata Train (15 ep)",
            "Rata-rata / Epoch",
            "Waktu Test (10k citra)",
            "Rata-rata Test Acc",
        ],
        rows=param_rows,
        caption="Tabel 4.2 Pengaruh Skala Arsitektur Simple RNN terhadap Parameter, Waktu Eksekusi, dan Akurasi",
        highlight_rows={3},
        font_size=9.0,
        center_cols={0, 2, 3, 4, 5, 6},
    )
    add_figure(
        doc,
        FIGURES_DIR / "params_vs_accuracy_and_time.png",
        "Gambar 4.6 Pengaruh Jumlah Parameter terhadap Test Accuracy dan Waktu Training (15 Epoch)",
        width_cm=13.5,
    )
    add_body(
        doc,
        "Analisis trade-off menunjukkan bahwa peningkatan jumlah parameter sebesar ~26× lipat dari "
        "E2 (6.666) ke E6 (173.962) menaikkan rata-rata waktu training dari ~40,7 detik menjadi ~56,4 "
        "detik (naik sekitar 1,4×) karena operasi rekuren 2 layer × 2 arah harus dijalankan berurutan "
        "sepanjang 28 timestep. Meski demikian, peningkatan tersebut sangat sepadan karena mendongkrak "
        "rata-rata Test Accuracy lintas 3 dataset dari 85,26% menjadi 93,21% (+7,95%), sementara waktu "
        "inferensi untuk menguji 10.000 gambar tetap sangat cepat (~0,22 detik atau ~0,022 ms/citra).",
        indent=True,
    )

    add_sub_heading(doc, "4.6 Ringkasan Faktor-Faktor yang Mempengaruhi Kinerja Terbaik")
    add_bullet(
        doc,
        "1. Optimizer & Gradient Clipping (Pengaruh Paling Dominan): ",
        "Peralihan dari SGD tanpa clipping (E1) ke Adam/AdamW + clip_grad_norm_(1,0) mencegah "
        "exploding gradient dan langsung menaikkan akurasi hingga +21,69% (Fashion-MNIST) dan +14,70% (KMNIST).",
    )
    add_bullet(
        doc,
        "2. Arsitektur Bidirectional & Kedalaman Layer (E5 → E6): ",
        "Penumpukan 2 layer dan pembacaan dua arah (atas→bawah + bawah→atas) mengatasi keterbatasan "
        "memori jangka pendek Simple RNN sehingga mendorong akurasi puncak di seluruh dataset.",
    )
    add_bullet(
        doc,
        "3. Kapasitas Hidden Units (64 → 128): ",
        "Sangat krusial pada dataset dengan variasi pola tinggi seperti KMNIST (+6,82% dari E2 ke E4).",
    )
    add_bullet(
        doc,
        "4. Fungsi Aktivasi (tanh vs ReLU): ",
        "Berpengaruh moderat (±0,4%–0,9%) dan bergantung dataset: ReLU sedikit unggul pada MNIST & "
        "Fashion-MNIST, sedangkan tanh lebih stabil dan unggul pada KMNIST.",
    )
    add_bullet(
        doc,
        "5. Fungsi Loss, Regularisasi, & LR Scheduler: ",
        "Kombinasi Standardisasi Z-score, LayerNorm, Dropout (0,25), Label Smoothing (0,05), dan "
        "CosineAnnealingLR menjaga generalisasi di data uji dan membuat konvergensi mendarat halus.",
    )

    # ===================== BAB V: HASIL DISKUSI KELOMPOK =====================
    add_chapter_title(doc, "BAB V", "HASIL DISKUSI KELOMPOK", page_break=True)

    add_sub_heading(doc, "5.1 Perbandingan Kinerja Antar-Arsitektur Kelompok (MLP vs CNN vs Simple RNN)")
    add_body(
        doc,
        "Tabel 5.1 dan Tabel 5.2 merangkum perbandingan kinerja terbaik masing-masing arsitektur JST "
        "yang dikembangkan oleh anggota kelompok pada ketiga dataset. Kolom Simple RNN telah terisi "
        "berdasarkan hasil eksperimen E6, sedangkan kolom MLP (Samuel Tambunan) dan CNN (Ilham Rizky "
        "Fauli) disiapkan untuk penggabungan akhir hasil kelompok.",
        indent=True,
    )

    add_styled_table(
        doc,
        headers=[
            "Dataset",
            "MLP\n(Samuel Tambunan)",
            "CNN\n(Ilham Rizky Fauli)",
            "Simple RNN (E6)\n(Handhika Adhitya P.)",
            "Arsitektur Terbaik",
        ],
        rows=[
            ["MNIST", "[Isi Test Acc %]", "[Isi Test Acc %]", "98,81%", "[Isi Pemenang]"],
            ["Fashion-MNIST", "[Isi Test Acc %]", "[Isi Test Acc %]", "89,76%", "[Isi Pemenang]"],
            ["Kuzushiji-MNIST (KMNIST)", "[Isi Test Acc %]", "[Isi Test Acc %]", "91,07%", "[Isi Pemenang]"],
            ["Rata-rata 3 Dataset", "[Isi Rata-rata %]", "[Isi Rata-rata %]", "93,21%", "[Isi Pemenang]"],
        ],
        caption="Tabel 5.1 Perbandingan Test Accuracy Terbaik 3 Arsitektur JST pada 3 Dataset Kelompok",
        highlight_rows={3},
        font_size=9.5,
        center_cols={1, 2, 3, 4},
    )

    add_styled_table(
        doc,
        headers=["Aspek Perbandingan", "MLP (Samuel)", "CNN (Ilham)", "Simple RNN — E6 (Handhika)"],
        rows=[
            ["Cara Membaca Citra 28×28", "Flatten 1D (784 fitur)", "Spasial 2D (Kernel Konvolusi)", "Sekuens (28 baris × 28 fitur)"],
            ["Jumlah Parameter Model Terbaik", "[Isi Params]", "[Isi Params]", "173.962"],
            ["Rata-rata Waktu Training", "[Isi Detik]", "[Isi Detik]", "56,41 detik (15 epoch, GPU)"],
            ["Waktu Inferensi 10.000 Citra", "[Isi Detik]", "[Isi Detik]", "0,223 detik (~0,022 ms/citra)"],
        ],
        caption="Tabel 5.2 Perbandingan Karakteristik, Parameter, dan Waktu Eksekusi Antar-Arsitektur",
        font_size=9.5,
        center_cols={1, 2, 3},
    )

    add_sub_heading(doc, "5.2 Poin-Poin Pembahasan Hasil Diskusi Kelompok")
    add_bullet(
        doc,
        "Perbandingan Pemrosesan Spasial vs Sekuensial: ",
        "CNN secara alami dirancang untuk data citra 2D karena kernel konvolusinya mempertahankan "
        "korelasi spasial tetangga (atas-bawah-kiri-kanan) sekaligus bersifat translation-invariant, "
        "sehingga pada citra bertekstur seperti Fashion-MNIST dan KMNIST umumnya mencapai akurasi tertinggi.",
    )
    add_bullet(
        doc,
        "Keunggulan dan Keterbatasan Simple RNN pada Data Citra: ",
        "Meskipun awalnya dirancang untuk data berurutan, Simple RNN yang dioptimalkan dengan desain "
        "Bidirectional 2-Layer (E6) terbukti mampu bersaing sangat ketat (98,81% di MNIST, 91,07% di "
        "KMNIST, dan 89,76% di Fashion-MNIST) dengan jumlah parameter yang relatif ringkas (173.962) "
        "berkat mekanisme weight sharing antar-baris. Namun, sifat komputasinya yang sekuensial "
        "(28 langkah berurutan) membuat paralelisasi training di GPU tidak secepat operasi feedforward murni.",
    )
    add_bullet(
        doc,
        "Posisi MLP sebagai Baseline Feedforward: ",
        "MLP memipihkan citra menjadi vektor 784 dimensi sehingga kehilangan struktur posisi 2D dan "
        "cenderung membutuhkan lebih banyak parameter pada layer input pertama, namun memiliki waktu "
        "komputasi per epoch yang sangat cepat pada dataset sederhana seperti MNIST.",
    )
    add_bullet(
        doc,
        "Catatan Penggabungan Diskusi: ",
        "[Tambahkan perbandingan angka spesifik selisih akurasi, parameter, dan waktu setelah hasil "
        "eksperimen MLP Samuel dan CNN Ilham dimasukkan ke Tabel 5.1 dan 5.2].",
    )

    # ===================== BAB VI: KESIMPULAN DAN SARAN =====================
    add_chapter_title(doc, "BAB VI", "KESIMPULAN DAN SARAN", page_break=True)

    add_sub_heading(doc, "6.1 Kesimpulan")
    add_bullet(
        doc,
        "1. Kinerja Terbaik Simple RNN Tercapai di Seluruh Dataset: ",
        "Melalui 18 skenario eksperimen sistematis (E1–E6), arsitektur Bidirectional 2-Layer Simple RNN "
        "(E6_BiRNN_2L_AdamW_Tuned) dengan 173.962 parameter mencapai kinerja terbaik pada ketiga dataset: "
        "MNIST sebesar 98,81% (Macro F1 98,80%), Fashion-MNIST sebesar 89,76% (Macro F1 89,75%), dan "
        "Kuzushiji-MNIST (KMNIST) sebesar 91,07% (Macro F1 91,07%).",
    )
    add_bullet(
        doc,
        "2. Faktor Kunci Penentu Performa Simple RNN: ",
        "Pemilihan optimizer adaptif (Adam/AdamW) yang dipadukan dengan Gradient Clipping (max_norm=1,0) "
        "terbukti menjadi faktor paling kritikal untuk mencegah exploding gradient pada Simple RNN "
        "(menaikkan akurasi Fashion-MNIST +21,69% dan KMNIST +14,70% dari baseline SGD). Selanjutnya, "
        "kapasitas hidden units (128), kedalaman 2 layer, arah baca Bidirectional, LayerNorm, Dropout, "
        "Label Smoothing, dan CosineAnnealingLR mendorong akurasi hingga titik optimal.",
    )
    add_bullet(
        doc,
        "3. Trade-off Parameter dan Waktu Eksekusi: ",
        "Menaikkan kompleksitas arsitektur dari 6.666 parameter (E2) menjadi 173.962 parameter (E6) "
        "meningkatkan rata-rata waktu training sekitar 1,4× (dari ~40,7 detik menjadi ~56,4 detik untuk "
        "15 epoch di RTX 3050 Ti), namun memberikan lonjakan akurasi rata-rata +7,95% dengan waktu "
        "inferensi yang tetap sangat instan (~0,022 ms/citra).",
    )
    add_bullet(
        doc,
        "4. Realisasi Projek Aplikasi: ",
        "Seluruh model terbaik telah terintegrasi ke dalam aplikasi web interaktif berbasis FastAPI "
        "REST API dan Landing Page yang mendukung evaluasi sampel test acak, menggambar langsung di "
        "kanvas, serta unggah citra secara real-time.",
    )

    add_sub_heading(doc, "6.2 Saran")
    add_body(
        doc,
        "Untuk pengembangan penelitian selanjutnya, kinerja pemrosesan sekuensial pada citra dapat "
        "dibandingkan lebih lanjut dengan varian RNN bergerbang seperti LSTM atau GRU, serta "
        "dikombinasikan dengan ekstraktor fitur konvolusional (hybrid CNN-RNN) dan augmentasi data "
        "(rotasi/pergeseran kecil) guna meningkatkan akurasi terutama pada kelas-kelas yang saling "
        "mirip di Fashion-MNIST dan variasi kaligrafi pada KMNIST.",
        indent=True,
    )

    # ===================== DAFTAR PUSTAKA =====================
    add_chapter_title(doc, "DAFTAR PUSTAKA", "", page_break=True)
    refs = [
        "Clanuwat, T., Bober-Irizar, M., Kitamoto, A., Lamb, A., Yamamoto, K., & Ha, D. (2018). "
        "Deep Learning for Classical Japanese Literature (Kuzushiji-MNIST). arXiv preprint arXiv:1812.01718.",
        "Elman, J. L. (1990). Finding Structure in Time. Cognitive Science, 14(2), 179–211.",
        "Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. International "
        "Conference on Learning Representations (ICLR).",
        "LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-Based Learning Applied to "
        "Document Recognition (MNIST). Proceedings of the IEEE, 86(11), 2278–2324.",
        "Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization (AdamW). "
        "International Conference on Learning Representations (ICLR).",
        "Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning "
        "Library. Advances in Neural Information Processing Systems (NeurIPS).",
        "Xiao, H., Rasul, K., & Vollgraf, R. (2017). Fashion-MNIST: A Novel Image Dataset for "
        "Benchmarking Machine Learning Algorithms. arXiv preprint arXiv:1708.07747.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(1.0)
        p.paragraph_format.first_line_indent = Cm(-1.0)
        p.paragraph_format.line_spacing = 1.35
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run(ref)
        r.font.name = "Times New Roman"
        r.font.size = Pt(11.5)

    doc.save(str(OUTPUT_DOCX))
    print(f"[OK] Laporan berhasil dibuat: {OUTPUT_DOCX}")


if __name__ == "__main__":
    main()
