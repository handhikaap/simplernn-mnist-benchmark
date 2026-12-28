"""Tampilan hasil, riwayat, perbandingan, dan alur eksperimen."""

from datetime import datetime
from math import floor

import altair as alt
import pandas as pd
import streamlit as st

from experiments import GROUP_BENCHMARK_SOURCE, validation_rank
from figures import TRAIN_COLOR, VALIDATION_COLOR
from jst_data import DATASETS
from models import DEFAULT_MODELS, ModelSpec
from result_print import show_print_architecture, show_print_plots

ARCH_ORDER = tuple(DEFAULT_MODELS)
TEST_COLOR = "#B14B36"


def date_label(run):
    return datetime.fromisoformat(run["created_at"]).astimezone().strftime("%d/%m/%Y %H:%M:%S")


def width_label(run):
    return " → ".join(str(width) for width in run["model"]["widths"])


def history_rows(runs):
    return pd.DataFrame([
        {
            "Waktu": date_label(run),
            "Dataset": run["dataset"],
            "Arsitektur": run["model"]["architecture"],
            "Hidden layer": len(run["model"]["widths"]),
            "Unit/filter per layer": width_label(run),
            "Aktivasi": run["model"]["activation"],
            "Optimizer": run["config"]["optimizer"],
            "Learning rate": run["config"]["learning_rate"],
            "Epoch": run["config"]["epochs"],
            "Batch size": run["config"]["batch_size"],
            "Checkpoint": run["best_epoch"],
            "Macro-F1 validasi": run["validation_f1"],
            "Akurasi validasi": run["validation_accuracy"],
            "Loss validasi": run["validation_loss"],
            "Akurasi test": run["test_accuracy"],
            "Macro-F1 test": run["test_f1"],
            "Loss test": run["test_loss"],
            "Parameter": run["parameters"],
            "Waktu latih (s)": run["train_seconds"],
            "Inferensi test (ms)": run["inference_ms"],
            "Seed": str(run["seed"]),
            "Sumber": run["source"],
            "ID dataset": run["dataset_id"],
            "ID eksperimen": run["id"],
        }
        for run in runs
    ])


def percent_columns(frame):
    return {column: st.column_config.NumberColumn(format="percent")
            for column in frame.columns if column.startswith(("Akurasi", "Macro-F1"))}


def csv_download(label, frame, filename, key):
    st.download_button(label, frame.to_csv(index=False).encode("utf-8-sig"),
                       file_name=filename, mime="text/csv", key=key)


def learning_chart(history, fields, y_label, checkpoint, percent=False):
    values = history[["epoch", *fields]].rename(columns=fields).melt(
        id_vars="epoch", var_name="Subset", value_name="Nilai"
    )
    decimals = ".1%" if percent else ".4f"
    subsets = alt.Scale(domain=["Latih", "Validasi"], range=[TRAIN_COLOR, VALIDATION_COLOR])
    curves = alt.Chart(values).mark_line(point=alt.OverlayMarkDef(size=38), strokeWidth=2.2).encode(
        x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("Nilai:Q", title=y_label, axis=alt.Axis(format=decimals), scale=alt.Scale(zero=percent)),
        color=alt.Color("Subset:N", scale=subsets, legend=alt.Legend(orient="top", title=None)),
        tooltip=["epoch:Q", "Subset:N", alt.Tooltip("Nilai:Q", format=decimals)],
    )
    marker = alt.Chart(pd.DataFrame({"epoch": [checkpoint]})).mark_rule(
        color="#8292AC", strokeDash=[4, 4],
    ).encode(x="epoch:Q", tooltip=[alt.Tooltip("epoch:Q", title="Epoch terpilih")])
    return (marker + curves).properties(height=225).configure_axis(gridColor="#E6EDF7").configure_view(stroke=None)


def result_analysis(run, details):
    first = details["history"][0]["validation_f1"]
    change = (run["validation_f1"] - first) * 100
    checkpoint = (f"Checkpoint epoch {run['best_epoch']} dipilih menggunakan macro-F1 validasi "
                  f"{run['validation_f1']:.2%} dan loss {run['validation_loss']:.4f}.")
    if run["best_epoch"] > 1:
        checkpoint += f" Perubahan macro-F1 dari epoch pertama adalah {change:+.2f} poin persentase."

    difference = (run["test_f1"] - run["validation_f1"]) * 100
    test_count = f"{run['splits']['test']:,}".replace(",", ".")
    testing = (f"Pada {test_count} sampel uji, macro-F1 mencapai {run['test_f1']:.2%}. "
               f"Selisih terhadap validasi adalah {difference:+.2f} poin persentase.")
    matrix = details["confusion_matrix"]
    count, actual, prediction = max(
        ((value, i, j) for i, row in enumerate(matrix) for j, value in enumerate(row) if i != j),
        default=(0, 0, 0),
    )
    classes = run["classes"]
    confusion = (
        f"Kesalahan terbanyak adalah kelas “{classes[actual]}” diprediksi sebagai "
        f"“{classes[prediction]}” pada {count} sampel."
        if count else "Semua sampel uji diprediksi dengan benar."
    )
    return checkpoint, testing, confusion


def show_result(run, details, key_prefix, selection_note="Eksperimen tersimpan dari riwayat."):
    config = run["config"]
    spec = run["model"]
    st.subheader(f"{run['dataset']} · {spec['architecture']}")
    st.caption(selection_note)
    with st.container(key=f"{key_prefix}_result_metrics"):
        left, middle, right, last = st.columns(4)
        left.metric("Macro-F1 validasi", f"{run['validation_f1']:.2%}", border=True,
                    help="Metrik yang menentukan konfigurasi terbaik. Jika seri, loss validasi yang lebih kecil diutamakan.")
        middle.metric("Akurasi uji", f"{run['test_accuracy']:.2%}", border=True,
                      help="Persentase prediksi yang benar pada data uji.")
        right.metric("Macro-F1 uji", f"{run['test_f1']:.2%}", border=True,
                     help="Rata-rata F1 seluruh kelas pada data uji, dengan bobot sama untuk tiap kelas.")
        last.metric("Parameter terlatih", f"{run['parameters']:,}".replace(",", "."), border=True)
        test_loss = f" Loss uji {run['test_loss']:.4f}." if run["test_loss"] is not None else ""
        st.caption(f"Checkpoint epoch {run['best_epoch']}, loss validasi {run['validation_loss']:.4f}."
                   f"{test_loss} Waktu latih {run['train_seconds']:.2f} detik. "
                   f"Inferensi data uji {run['inference_ms']:.2f} ms.")
    st.caption(f"**Konfigurasi tersimpan** · {width_label(run)} unit/filter, {spec['activation']}, "
               f"{config['optimizer']}, LR {config['learning_rate']:g}, {config['epochs']} epoch, "
               f"batch {config['batch_size']}, seed {run['seed']}. {run['source']}, {date_label(run)}.")
    with st.container(key=f"{key_prefix}_analysis", border=True):
        st.markdown("**Ringkasan analisis**")
        st.markdown("\n".join(f"- {finding}" for finding in result_analysis(run, details)))
    classes = run["classes"]
    history = pd.DataFrame(details["history"])
    matrix = pd.DataFrame(details["confusion_matrix"], index=classes, columns=classes)
    with st.container(key=f"{key_prefix}_live_plots"):
        loss_col, accuracy_col = st.columns(2, border=True)
        with loss_col:
            st.markdown("**Kurva loss**")
            st.altair_chart(learning_chart(history, {"train_loss": "Latih", "validation_loss": "Validasi"},
                                         "Cross-entropy", run["best_epoch"]),
                            width="stretch", theme=None, key=f"{key_prefix}_loss")
        with accuracy_col:
            st.markdown("**Kurva akurasi**")
            st.altair_chart(learning_chart(history, {"train_accuracy": "Latih", "validation_accuracy": "Validasi"},
                                         "Akurasi", run["best_epoch"], percent=True),
                            width="stretch", theme=None, key=f"{key_prefix}_accuracy")
        with st.container(border=True):
            st.markdown("**Matriks konfusi data uji**")
            st.caption("Baris menunjukkan kelas aktual. Kolom menunjukkan prediksi.")
            st.dataframe(matrix.style.background_gradient(cmap="Blues", axis=None).format("{:.0f}"),
                         width="stretch", key=f"{key_prefix}_matrix")
    show_print_architecture(ModelSpec(**spec), len(classes), title="Arsitektur model tersimpan")
    show_print_plots(details["history"], run["best_epoch"], matrix)
    with st.expander("Metrik per kelas"):
        per_class = pd.DataFrame([details["class_report"][str(index)] for index in range(len(classes))],
                                 index=classes)
        st.dataframe(per_class.rename(columns={"support": "jumlah sampel"}).round(4),
                     width="stretch", key=f"{key_prefix}_classes")
    csv_download("Unduh ringkasan eksperimen (CSV)", history_rows([run]),
                 "ringkasan_eksperimen.csv", f"{key_prefix}_summary")
    csv_download("Unduh riwayat per epoch (CSV)", history, "riwayat_epoch.csv", f"{key_prefix}_epochs")


def best_per_architecture(runs):
    best = {}
    for run in runs:
        architecture = run["model"]["architecture"]
        if architecture not in best or validation_rank(run) > validation_rank(best[architecture]):
            best[architecture] = run
    return best


def show_comparison(runs, dataset_id, dataset_name):
    st.subheader("Perbandingan arsitektur")
    datasets = {key: spec.name for key, spec in DATASETS.items()}
    datasets.update({run["dataset_id"]: run["dataset"] for run in runs if run["dataset_id"] not in datasets})
    datasets[dataset_id] = dataset_name
    selected = st.selectbox("Dataset pembanding", tuple(datasets), index=list(datasets).index(dataset_id),
                            format_func=datasets.__getitem__, key=f"comparison_{dataset_id}")
    dataset_runs = [run for run in runs if run["dataset_id"] == selected]
    group_runs = [run for run in dataset_runs if run["source"] == GROUP_BENCHMARK_SOURCE]
    if group_runs:
        view = st.selectbox("Catatan pembanding", (GROUP_BENCHMARK_SOURCE, "Seluruh riwayat"),
                            key="comparison_scope")
        dataset_runs = group_runs if view == GROUP_BENCHMARK_SOURCE else dataset_runs
    best = best_per_architecture(dataset_runs)
    if not best:
        st.info("Belum ada hasil untuk dataset ini. Latih salah satu arsitektur untuk memulai perbandingan.")
    else:
        winner = max(best.values(), key=validation_rank)
        st.info(f"**{winner['model']['architecture']}** mencapai macro-F1 validasi tertinggi "
                f"pada {datasets[selected]} dengan skor **{winner['validation_f1']:.2%}**.")
        st.caption("Setiap arsitektur ditampilkan dengan konfigurasi terbaik berdasarkan macro-F1 validasi. "
                   "Loss validasi menjadi penentu jika skor seri.")
    rows = []
    for architecture in ARCH_ORDER:
        run = best.get(architecture)
        rows.append({
            "Arsitektur": architecture,
            "Konfigurasi": (f"{width_label(run)} · {run['model']['activation']} · "
                            f"{run['config']['optimizer']} · LR {run['config']['learning_rate']:g} · "
                            f"{run['config']['epochs']} epoch · batch {run['config']['batch_size']}"
                            if run else "Belum diuji"),
            "Macro-F1 validasi": run["validation_f1"] if run else None,
            "Loss validasi": run["validation_loss"] if run else None,
            "Akurasi uji": run["test_accuracy"] if run else None,
            "Macro-F1 uji": run["test_f1"] if run else None,
            "Parameter": run["parameters"] if run else None,
            "Waktu latih (s)": run["train_seconds"] if run else None,
        })
    frame = pd.DataFrame(rows)
    if best:
        metrics = ["Macro-F1 validasi", "Macro-F1 uji"]
        values = frame.melt(id_vars="Arsitektur", value_vars=metrics,
                            var_name="Metrik", value_name="Nilai").dropna()
        lower_score = max(0, floor((values["Nilai"].min() - 0.025) * 20) / 20)
        chart = alt.Chart(values).mark_point(filled=True, size=95).encode(
            x=alt.X("Nilai:Q", title="Macro-F1", scale=alt.Scale(domain=[lower_score, 1]),
                    axis=alt.Axis(format=".0%", tickCount=6)),
            y=alt.Y("Arsitektur:N", sort=list(ARCH_ORDER), title=None),
            yOffset=alt.YOffset("Metrik:N", sort=metrics),
            color=alt.Color("Metrik:N", legend=alt.Legend(orient="top", title=None), scale=alt.Scale(
                domain=metrics, range=[VALIDATION_COLOR, TEST_COLOR])),
            shape=alt.Shape("Metrik:N", title=None, sort=metrics),
            tooltip=["Arsitektur:N", "Metrik:N", alt.Tooltip("Nilai:Q", format=".2%")],
        ).properties(height=190).configure_axis(gridColor="#E6EDF7").configure_view(stroke=None)
        with st.container(border=True):
            st.altair_chart(chart, width="stretch", theme=None)
    st.dataframe(frame, hide_index=True, width="stretch", column_config=percent_columns(frame))
    if best:
        export = history_rows([best[name] for name in ARCH_ORDER if name in best])
        csv_download("Unduh perbandingan (CSV)", export, "perbandingan_jst.csv", "export_comparison")


def run_label(run):
    return (f"{date_label(run)} · {run['dataset']} / {run['model']['architecture']}"
            f" · F1 validasi {run['validation_f1']:.2%} · {run['id'][:8]}")


def show_history(runs, store):
    st.subheader("Riwayat eksperimen")
    if not runs:
        st.info("Riwayat muncul setelah satu eksperimen selesai.")
        return
    frame = history_rows(runs)
    overview = frame[["Waktu", "Dataset", "Arsitektur", "Macro-F1 validasi", "Akurasi test", "Seed"]]
    overview = overview.rename(columns={"Akurasi test": "Akurasi uji"})
    st.dataframe(overview, hide_index=True, width="stretch", column_config=percent_columns(overview))
    with st.expander("Seluruh kolom riwayat"):
        visible = [column for column in frame.columns if column not in ("ID dataset", "ID eksperimen")]
        st.dataframe(frame[visible], hide_index=True, width="stretch", column_config=percent_columns(frame))
    csv_download("Unduh semua hasil eksperimen (CSV)", frame, "hasil_eksperimen_jst.csv", "export_all")
    run_by_id = {run["id"]: run for run in runs}
    selected = st.selectbox("Rincian eksperimen sebelumnya", (None, *run_by_id),
                            format_func=lambda key: run_label(run_by_id[key]) if key else "Pilih eksperimen",
                            key="history_details")
    if selected:
        show_result(run_by_id[selected], store.details(selected), "history")


def show_workflow(splits):
    stages = ("Praproses", "Pelatihan", "Validasi", "Pengujian")
    descriptions = (
        "Baca IDX atau CSV, normalisasi piksel, dan pisahkan train, validasi, serta test.",
        f"Latih bobot yang baru diinisialisasi dengan {splits['train']:,} sampel train.",
        f"Nilai checkpoint pada {splits['validation']:,} sampel. Utamakan macro-F1 validasi.",
        f"Uji checkpoint terpilih pada {splits['test']:,} sampel test terpisah.",
    )
    rows = pd.DataFrame([dict(Sumbu=index, Label=stage, Detail=description)
                         for index, (stage, description) in enumerate(zip(stages, descriptions))])
    step = alt.X("Sumbu:Q", axis=None, scale=alt.Scale(domain=[-0.38, 3.38], nice=False))
    path = alt.Chart(rows).mark_line(color="#8296B0", strokeWidth=2).encode(x=step, y=alt.value(29))
    arrows = alt.Chart(pd.DataFrame({"Sumbu": [0.5, 1.5, 2.5]})).mark_point(
        shape="triangle-right", size=74, filled=True, color="#667E9D"
    ).encode(x=step, y=alt.value(29))
    points = alt.Chart(rows).mark_circle(size=180, color=VALIDATION_COLOR, filled=True).encode(
        x=alt.X("Sumbu:Q", axis=None), y=alt.value(29), tooltip=["Label:N", "Detail:N"])
    labels = alt.Chart(rows).mark_text(fontSize=13, color="#17283F", dy=24).encode(
        x=alt.X("Sumbu:Q", axis=None), y=alt.value(29), text="Label:N")
    st.altair_chart((path + arrows + points + labels).properties(height=82).configure_view(stroke=None),
                    width="stretch")
    st.caption("Validasi berlangsung setiap epoch. Pengujian akhir memakai checkpoint terpilih pada validasi.")
