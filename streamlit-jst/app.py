"""Eksperimen silang dataset dan arsitektur JST melalui Streamlit."""

from hashlib import sha256
import json
import sqlite3

import streamlit as st
import torch

from architecture_view import architecture_chart
from experiment_panels import show_comparison, show_history, show_result, show_workflow
from experiments import ExperimentStore, run_experiment, validation_rank
from jst_data import DATASETS, PIXELS, csv_columns, prepare_csv, prepare_dataset
from models import DEFAULT_MODELS, IMAGE_SIZE, MODEL_ACTIVATIONS, ModelSpec
from result_print import PRINT_STYLES, show_print_architecture
from training import BASELINE, OPTIMIZERS, Config

CSV_KEY = "csv"


@st.cache_resource(max_entries=1)
def load_dataset(dataset_key):
    return prepare_dataset(dataset_key)


@st.cache_resource
def open_store():
    store = ExperimentStore()
    store.import_baseline()
    return store


@st.cache_resource(max_entries=4)
def load_checkpoint(experiment_id, _store, _summary):
    return _store.load_model(_summary)


def dataset_selection_label(key):
    if key == CSV_KEY:
        return "Unggah CSV"
    spec = DATASETS[key]
    return f"{spec.member} ({spec.name})"


def upload_dataset():
    uploaded = st.file_uploader("Open File Dataset", type=["csv"], key="dataset_csv")
    st.caption(f"Sertakan satu kolom label dan {PIXELS} kolom piksel 28 × 28 berurutan per baris.")
    if uploaded is None:
        st.stop()

    separator = st.selectbox("Pemisah CSV", (",", ";"), format_func=lambda item: {
        ",": "Koma (,)", ";": "Titik koma (;)",
    }[item])
    data = uploaded.getvalue()
    try:
        columns = csv_columns(data, separator)
    except (ValueError, UnicodeError) as exc:
        st.error(f"Header CSV tidak bisa dibaca. {exc}")
        st.stop()
    preferred = next((name for name in columns if name.strip().casefold() in
                      {"label", "target", "kelas", "class", "digit"}), columns[0])
    label = st.selectbox("Kolom label", columns, index=columns.index(preferred),
                         key=f"label_{uploaded.file_id}_{separator}")
    upload_key = (uploaded.file_id, separator, label)
    prepared = st.session_state.get("prepared_csv")
    if prepared is None or prepared[0] != upload_key:
        try:
            dataset = prepare_csv(data, separator, label, columns)
        except (ValueError, UnicodeError) as exc:
            st.error(f"CSV belum bisa digunakan. Periksa label dan nilai piksel. {exc}")
            st.stop()
        digest = sha256(data)
        digest.update(json.dumps([separator, label]).encode("utf-8"))
        prepared = upload_key, f"csv:{digest.hexdigest()}", dataset
        st.session_state["prepared_csv"] = prepared
    return prepared[1], f"CSV {uploaded.name}", prepared[2]


def configure_model(architecture):
    default = DEFAULT_MODELS[architecture]
    with st.expander("Konfigurasi arsitektur aktif"):
        count_col, activation_col = st.columns(2)
        layer_kind = {"MLP": "hidden layer", "CNN": "layer konvolusi", "Simple RNN": "layer RNN"}[architecture]
        depth = count_col.number_input(f"Jumlah {layer_kind}", min_value=1, max_value=4,
                                       value=len(default.widths), key=f"depth_{architecture}")
        activations = MODEL_ACTIVATIONS[architecture]
        activation = activation_col.selectbox("Fungsi aktivasi", activations,
                                              index=activations.index(default.activation),
                                              key=f"activation_{architecture}")
        if architecture == "Simple RNN":
            units = st.number_input("Unit per layer RNN", 4, 256, default.widths[0])
            widths = (units,) * depth
        else:
            name, maximum = ("Filter konvolusi", 128) if architecture == "CNN" else ("Neuron hidden", 512)
            widths = tuple(
                col.number_input(f"{name} {index + 1}", 4, maximum,
                                 default.widths[min(index, len(default.widths) - 1)],
                                 key=f"width_{architecture}_{index}")
                for index, col in enumerate(st.columns(depth))
            )
        if architecture == "CNN":
            st.caption("Pooling 2 × 2 ditempatkan setelah konvolusi pertama.")
        if architecture == "Simple RNN":
            st.caption("Layer RNN bertumpuk memakai jumlah unit yang sama. Keluaran memakai state terakhir.")
    return ModelSpec(architecture, widths, activation)


def configure_and_train(store, dataset_id, dataset_name, dataset, model):
    with st.form("training_config"):
        optimizer_col, rate_col, epoch_col, batch_col = st.columns(4)
        optimizer = optimizer_col.selectbox("Optimizer", tuple(OPTIMIZERS))
        lr = rate_col.number_input("Learning rate", 0.0001, 0.2, BASELINE.learning_rate, 0.0001, format="%.4f")
        epochs = epoch_col.number_input("Epoch", 1, 100, BASELINE.epochs)
        batch = batch_col.number_input("Batch size", 8, 512, BASELINE.batch_size, step=8)
        seed = st.text_input("Random seed", str(BASELINE.seed), max_chars=19,
                             help="Seed mengatur bobot awal dan urutan batch. Isi seed yang sama untuk "
                                  "mengulang konfigurasi pada kondisi yang sama.")
        start = st.form_submit_button("Latih dan uji model", type="primary")
    if not start:
        return None

    try:
        seed_text = seed.strip()
        if not seed_text.isascii() or not seed_text.isdecimal():
            raise ValueError("Random seed harus diisi dengan angka bulat nonnegatif.")
        config = Config(learning_rate=lr, epochs=epochs, batch_size=batch, optimizer=optimizer,
                        seed=int(seed_text))
    except ValueError as exc:
        st.error(str(exc))
        return None

    progress = st.progress(0, text=f"Menginisialisasi model dengan seed {config.seed}")

    def update(record, total):
        epoch = record["epoch"]
        message = (
            f"Epoch {epoch}/{total}. Macro-F1 validasi {record['validation_f1']:.2%}."
            if epoch < total else "Menguji checkpoint yang terpilih pada validasi."
        )
        progress.progress(epoch / total, text=message)

    try:
        return run_experiment(store, dataset_id, dataset_name, dataset, model, config, update)
    except (ValueError, RuntimeError, sqlite3.Error) as exc:
        st.error(f"Eksperimen belum tersimpan. {exc}")
        return None
    finally:
        progress.empty()


def show_test_sample(dataset, run, model):
    index = st.number_input("Nomor sampel test", 0, len(dataset.test.y) - 1, 0)
    features = dataset.test.x[index]
    image = features.reshape(IMAGE_SIZE, IMAGE_SIZE).mul(255).round().to(torch.uint8).numpy()
    actual = dataset.classes[dataset.test.y[index].item()]
    image_col, prediction_col = st.columns([1, 3])
    image_col.image(image, width=140, caption=f"Label aktual {actual}")
    if model is not None:
        with torch.inference_mode():
            probabilities = model(features.unsqueeze(0))[0]
        predicted = probabilities.argmax().item()
        prediction_col.metric(f"Prediksi {run['model']['architecture']}", dataset.classes[predicted])
        prediction_col.caption(f"Probabilitas Softmax {probabilities[predicted].item():.2%}. "
                               f"Eksperimen {run['id'][:8]}.")


def main():
    st.set_page_config(page_title="Eksperimen JST", layout="wide")
    st.html(PRINT_STYLES)
    st.title("Eksperimen JST")
    store = open_store()
    left, right = st.columns(2)
    dataset_key = left.selectbox("Dataset anggota", (*DATASETS, CSV_KEY), format_func=dataset_selection_label)
    architecture = right.selectbox("Arsitektur JST", tuple(DEFAULT_MODELS))

    if dataset_key == CSV_KEY:
        identity, dataset_name, dataset = upload_dataset()
        st.caption("CSV dibagi per kelas dengan proporsi train, validasi, dan test mendekati 70%, 10%, dan 20%.")
    else:
        identity = dataset_key
        spec = DATASETS[dataset_key]
        dataset_name = spec.name
        try:
            dataset = load_dataset(dataset_key)
        except (OSError, ValueError) as exc:
            st.error(f"Dataset {spec.name} belum bisa dibaca. Periksa folder data/{dataset_key}/. {exc}")
            st.stop()
        st.link_button(f"Sumber {spec.name}", spec.source)

    splits = {name: len(split.y) for name, split in (
        ("train", dataset.train), ("validation", dataset.validation), ("test", dataset.test),
    )}
    st.caption(", ".join([
        f"{splits['train']:,}".replace(",", ".") + " train",
        f"{splits['validation']:,}".replace(",", ".") + " validasi",
        f"{splits['test']:,}".replace(",", ".") + " test",
        f"{len(dataset.classes)} kelas",
    ]) + ".")
    model_spec = configure_model(architecture)
    st.subheader(f"Arsitektur JST {architecture}")
    chart_key = f"jst_{architecture}_{model_spec.activation}_{model_spec.widths}_{len(dataset.classes)}"
    with st.container(key="active_architecture_plot"):
        st.altair_chart(architecture_chart(model_spec, len(dataset.classes)), width="stretch",
                        theme=None, key=chart_key)
    show_print_architecture(model_spec, len(dataset.classes))
    st.caption("Visualisasi menunjukkan konfigurasi arsitektur aktif. Arahkan kursor ke node untuk detail. "
               "Klik untuk menyorot koneksi, "
               "gulir untuk zoom, seret untuk menggeser, dan klik dua kali untuk reset.")

    with st.expander("Alur preprocessing, pelatihan, validasi, dan testing"):
        show_workflow(splits)

    with st.container(key="active_training"):
        st.subheader("Konfigurasi pelatihan aktif")
        st.caption("Pengaturan ini dipakai saat memulai pelatihan berikutnya. Model diinisialisasi ulang "
                   "berdasarkan random seed, dengan loss Sparse Categorical Crossentropy.")
        new_run = configure_and_train(store, identity, dataset_name, dataset, model_spec)
    runs = store.summaries()
    candidates = [run for run in runs if run["dataset_id"] == identity and
                  run["model"]["architecture"] == architecture]
    results_tab, comparison_tab, history_tab, sample_tab = st.tabs((
        "Hasil pengujian", "Perbandingan", "Riwayat", "Sampel dataset",
    ))
    selected = None
    with results_tab:
        if not candidates:
            st.info("Klik Latih dan uji model untuk melihat hasil pada kombinasi ini.")
        else:
            best = max(candidates, key=validation_rank)
            pair = (identity, architecture)
            recent_runs = st.session_state.setdefault("recent_training_runs", {})
            if new_run is not None:
                recent_runs[pair] = new_run["id"]
                st.success("Eksperimen selesai dan tersimpan.")
            selected = next((run for run in candidates if run["id"] == recent_runs.get(pair)), best)
            if selected["id"] == best["id"]:
                st.caption("Terbaik untuk pasangan ini berdasarkan macro-F1 validasi. "
                           "Jika seri, loss validasi yang lebih kecil diutamakan.")
            else:
                st.caption(f"Hasil pelatihan terakhir dalam sesi ini. Macro-F1 validasi terbaik "
                           f"untuk pasangan ini adalah {best['validation_f1']:.2%}.")
            show_result(selected, store.details(selected["id"]), "selected")
    with comparison_tab:
        show_comparison(runs, identity, dataset_name)
    with history_tab:
        show_history(runs, store)
    with sample_tab:
        model = load_checkpoint(selected["id"], store, selected) if selected else None
        show_test_sample(dataset, selected, model)


if __name__ == "__main__":
    main()
