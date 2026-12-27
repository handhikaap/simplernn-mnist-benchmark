"""Gaya cetak untuk kurva dan confusion matrix hasil eksperimen."""

from base64 import b64encode
from html import escape
from io import BytesIO

import streamlit as st

from figures import architecture_figure, learning_curves_figure


PRINT_STYLES = """
<style>
@media screen {
    .jst-print-only,
    [data-testid="stElementContainer"]:has(.jst-print-only) { display: none !important; }
}
@media print {
    @page { size: A4; margin: 14mm; }
    html, body, #root, [data-testid="stApp"],
    [data-testid="stAppViewContainer"], [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] {
        position: static !important;
        height: auto !important;
        min-height: 0 !important;
        max-height: none !important;
        width: 100% !important;
        max-width: none !important;
        overflow: visible !important;
        padding-block: 0 !important;
        background: #fff !important;
    }
    [data-testid="stMainBlockContainer"] { padding-inline: 0 !important; }
    [data-testid="stVerticalBlock"] { gap: 0.45rem !important; }
    [data-testid="stMarkdownContainer"] p { margin-block: 0.12rem !important; }
    [data-testid="stHeader"], [data-testid="stToolbar"],
    [data-testid="stDownloadButton"], [role="tablist"],
    [data-testid="stExpander"]:has(details:not([open])),
    .st-key-experiment_setup, .jst-preview, .st-key-active_training,
    .st-key-active_architecture_plot, .st-key-selected_live_plots,
    .st-key-history_live_plots { display: none !important; }
    .jst-hero h1 { font-size: 20pt; margin: 0 0 1mm; }
    .jst-hero p { font-size: 10pt; margin: 0 0 4mm; }
    .jst-print-only { display: block !important; color: #17283f; width: 100%; }
    .jst-print-architecture { break-inside: avoid; margin: 0; }
    .jst-print-architecture img {
        display: block;
        width: 100%;
        max-height: 76mm;
        object-fit: contain;
    }
    .jst-print-title { margin: 0 0 3mm; font-size: 12pt; }
    .jst-print-curves { break-inside: avoid; margin: 4mm 0 6mm; }
    .jst-print-curves img { display: block; width: 100%; height: auto; }
    .jst-print-matrix { margin: 3mm 0 5mm; }
    .jst-print-compact { break-inside: avoid; }
    .st-key-selected_analysis, .st-key-history_analysis,
    .st-key-selected_result_metrics, .st-key-history_result_metrics { break-inside: avoid; }
    .jst-print-matrix h4 { break-after: avoid; }
    .jst-print-matrix table {
        border-collapse: collapse;
        table-layout: fixed;
        width: 100%;
        font-size: 8pt;
        margin: 0 0 3mm;
    }
    .jst-print-matrix thead { display: table-header-group; }
    .jst-print-matrix tr { break-inside: avoid; }
    .jst-print-matrix th, .jst-print-matrix td {
        border: 0.3mm solid #cbd5e1;
        padding: 1.1mm;
        text-align: right;
        overflow-wrap: anywhere;
        vertical-align: top;
    }
    .jst-print-matrix th:first-child { text-align: left; width: 14%; }
    .jst-print-matrix p { margin: 0; font-size: 9pt; }
}
</style>
"""


@st.cache_data(max_entries=12, show_spinner=False)
def architecture_png(spec, num_classes):
    return b64encode(architecture_figure(spec, num_classes)).decode("ascii")


def show_print_architecture(spec, num_classes, title="Arsitektur JST aktif"):
    image = architecture_png(spec, num_classes)
    heading = escape(title)
    st.html(f'<figure class="jst-print-only jst-print-architecture">'
            f'<h4 class="jst-print-title">{heading}</h4>'
            f'<img src="data:image/png;base64,{image}" alt="{heading}">'
            '</figure>')


@st.cache_data(max_entries=8, show_spinner=False)
def curve_png(history, checkpoint):
    figure = learning_curves_figure(history, checkpoint)
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=180, facecolor="white")
    return b64encode(buffer.getvalue()).decode("ascii")


def show_print_plots(history, checkpoint, matrix):
    # Kelompokkan kolom agar kelas CSV yang banyak tetap terbaca pada lebar A4.
    tables = []
    values = matrix.to_numpy()
    for start in range(0, len(matrix.columns), 10):
        header = "".join(f'<th scope="col">{escape(str(label))}</th>'
                         for label in matrix.columns[start:start + 10])
        rows = []
        for label, row in zip(matrix.index, values[:, start:start + 10]):
            cells = "".join(f"<td>{value:d}</td>" for value in row)
            rows.append(f'<tr><th scope="row">{escape(str(label))}</th>{cells}</tr>')
        tables.append(f'<table><thead><tr><th scope="col">Aktual</th>{header}</tr></thead>'
                      f'<tbody>{"".join(rows)}</tbody></table>')
    matrix_class = "jst-print-matrix jst-print-compact" if len(matrix) <= 12 else "jst-print-matrix"
    st.html(f"""
        <div class="jst-print-only">
            <section class="jst-print-curves">
                <h4 class="jst-print-title">Kurva loss dan akurasi</h4>
                <img src="data:image/png;base64,{curve_png(history, checkpoint)}"
                     alt="Kurva loss dan akurasi pelatihan serta validasi">
            </section>
            <section class="{matrix_class}">
                <h4 class="jst-print-title">Matriks konfusi data uji</h4>
                {"".join(tables)}
                <p>Baris menunjukkan kelas aktual. Kolom menunjukkan prediksi.</p>
            </section>
        </div>
    """)
