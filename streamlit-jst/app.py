"""Eksperimen silang dataset dan arsitektur JST melalui Streamlit."""

from base64 import b64encode
from hashlib import sha256
from html import escape
from io import BytesIO
import json
from pathlib import Path
import sqlite3

from PIL import Image
import streamlit as st
import torch

from architecture_view import architecture_chart
from experiment_panels import show_comparison, show_history, show_result, show_workflow
from experiments import ExperimentStore, run_experiment, validation_rank
from jst_data import DATASETS, PIXELS, csv_columns, prepare_csv, prepare_dataset
from models import DEFAULT_MODELS, IMAGE_SIZE, MODEL_ACTIVATIONS, RECURRENT_ARCHITECTURES, ModelSpec
from result_print import PRINT_STYLES, show_print_architecture
from training import BASELINE, GROUP_BENCHMARK, OPTIMIZERS, Config

CSV_KEY = "csv"
PRESENTATION_STYLES = Path(__file__).with_name("presentation.css")
PROJECT_PROFILE = Path(__file__).with_name("project_profile.json")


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


def default_dataset():
    if not PROJECT_PROFILE.is_file():
        return "mnist"
    try:
        dataset = json.loads(PROJECT_PROFILE.read_text(encoding="utf-8")).get("dataset")
    except (AttributeError, ValueError):
        dataset = None
    return dataset if isinstance(dataset, str) and dataset in DATASETS else "mnist"


def dataset_selection_label(key):
    if key == CSV_KEY:
        return "Unggah CSV"
    spec = DATASETS[key]
    return f"{spec.name} · {spec.member}"


def presentation_header(dataset=None):
    samples = ""
    if dataset is not None:
        tiles = []
        for features, target in zip(dataset.test.x[:3], dataset.test.y[:3]):
            pixels = features.reshape(IMAGE_SIZE, IMAGE_SIZE).mul(255).round().to(torch.uint8).numpy()
            label = escape(str(dataset.classes[target.item()]))
            buffer = BytesIO()
            Image.fromarray(pixels).save(buffer, format="PNG")
            image = b64encode(buffer.getvalue()).decode("ascii")
            tiles.append(
                f'<div class="jst-preview-tile"><img src="data:image/png;base64,{image}" '
                f'alt="Citra uji kelas {label}" width="28" height="28"><span>{label}</span></div>'
            )
        samples = (
            '<figure class="jst-preview"><figcaption>Contoh citra uji</figcaption>'
            f'<div class="jst-preview-images">{"".join(tiles)}</div></figure>'
        )
    return f"""
        <div class="jst-hero">
            <div class="jst-hero-copy">
                <h1>Eksperimen JST</h1>
                <p>Bandingkan MLP, CNN, Simple RNN, dan LSTM pada citra 28 × 28.</p>
            </div>
            {samples}
        </div>
    """


def dataset_overview(splits, classes):
    counts = {label: f"{count:,}".replace(",", ".") for label, count in splits.items()}
    return f"""
        <dl class="jst-dataset-overview" aria-label="Pembagian dataset">
            <div><dt>Latih</dt><dd>{counts["train"]}</dd></div>
            <div><dt>Validasi</dt><dd>{counts["validation"]}</dd></div>
            <div><dt>Uji</dt><dd>{counts["test"]}</dd></div>
            <div><dt>Kelas</dt><dd>{len(classes)}</dd></div>
        </dl>
    """


def upload_dataset():
    uploaded = st.file_uploader("Unggah file dataset (CSV)", type=["csv"], key="dataset_csv")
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
        layer_kind = {"MLP": "hidden layer", "CNN": "layer konvolusi",
                      "Simple RNN": "layer RNN", "LSTM": "layer LSTM"}[architecture]
        depth = count_col.number_input(f"Jumlah {layer_kind}", min_value=1, max_value=4,
                                       value=len(default.widths), key=f"depth_{architecture}")
        activations = MODEL_ACTIVATIONS[architecture]
        activation = activation_col.selectbox("Fungsi aktivasi", activations,
                                              index=activations.index(default.activation),
                                              key=f"activation_{architecture}", disabled=len(activations) == 1)
        if architecture in RECURRENT_ARCHITECTURES:
            units = st.number_input(f"Unit per layer {architecture}", 4, 256, default.widths[0],
                                    key=f"units_{architecture}")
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
        if architecture == "LSTM":
            st.caption("LSTM memakai gerbang sigmoid dan aktivasi tanh. Keluaran memakai hidden state terakhir.")
    return ModelSpec(architecture, widths, activation)


def configure_and_train(store, dataset_id, dataset_name, dataset, model):
    default = GROUP_BENCHMARK if model.architecture == "LSTM" else BASELINE
    optimizers = tuple(OPTIMIZERS)
    with st.form("training_config"):
        optimizer_col, rate_col, epoch_col, batch_col = st.columns(4)
        optimizer = optimizer_col.selectbox("Optimizer", optimizers, index=optimizers.index(default.optimizer))
        lr = rate_col.number_input("Learning rate", 0.0001, 0.2, default.learning_rate, 0.0001, format="%.4f")
        epochs = epoch_col.number_input("Epoch", 1, 100, default.epochs)
        batch = batch_col.number_input("Batch size", 8, 512, default.batch_size, step=8)
        seed = st.text_input("Random seed", str(default.seed), max_chars=19,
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
    st.subheader("Prediksi pada sampel uji")
    index = st.number_input("Nomor sampel uji", 0, len(dataset.test.y) - 1, 0)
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
    else:
        prediction_col.info("Prediksi tersedia setelah model untuk kombinasi ini selesai dilatih.")


def main():
    st.set_page_config(page_title="Eksperimen JST", layout="wide")
    st.html(PRESENTATION_STYLES)
    st.html(PRINT_STYLES)
    headline = st.empty()
    headline.html(presentation_header())
    store = open_store()
    with st.container(key="experiment_setup", border=True):
        left, right, source_column = st.columns([4, 3, 2], vertical_alignment="bottom")
        dataset_options = (*DATASETS, CSV_KEY)
        architecture_options = tuple(DEFAULT_MODELS)
        profile_dataset = default_dataset()
        dataset_key = left.selectbox("Dataset anggota", dataset_options, index=dataset_options.index(profile_dataset),
                                     format_func=dataset_selection_label)
        architecture = right.selectbox("Arsitektur JST", architecture_options,
                                       index=architecture_options.index(DATASETS[profile_dataset].architecture))

        if dataset_key == CSV_KEY:
            identity, dataset_name, dataset = upload_dataset()
            st.caption("CSV dibagi per kelas dengan proporsi latih, validasi, dan uji mendekati 70%, 10%, dan 20%.")
        else:
            identity = dataset_key
            spec = DATASETS[dataset_key]
            dataset_name = spec.name
            source_column.link_button("Sumber dataset", spec.source, width="stretch")
            try:
                dataset = load_dataset(dataset_key)
            except (OSError, ValueError) as exc:
                st.error(f"Dataset {spec.name} belum bisa dibaca. Periksa folder data/{dataset_key}/. {exc}")
                st.stop()

        splits = {name: len(split.y) for name, split in (
            ("train", dataset.train), ("validation", dataset.validation), ("test", dataset.test),
        )}
        st.html(dataset_overview(splits, dataset.classes))
    headline.html(presentation_header(dataset))

    results_tab, setup_tab, comparison_tab, history_tab, sample_tab = st.tabs((
        "Hasil", "Arsitektur & pelatihan", "Perbandingan", "Riwayat", "Sampel uji",
    ))
    with setup_tab:
        st.subheader(f"Arsitektur JST {architecture}")
        model_spec = configure_model(architecture)
        chart_key = f"jst_{architecture}_{model_spec.activation}_{model_spec.widths}_{len(dataset.classes)}"
        with st.container(key="active_architecture_plot", border=True):
            st.altair_chart(architecture_chart(model_spec, len(dataset.classes)), width="stretch",
                            theme=None, key=chart_key)
            st.caption("Arahkan kursor ke node untuk melihat detail. Klik untuk menyorot koneksi, "
                       "gulir untuk memperbesar, dan klik dua kali untuk mengatur ulang.")
        show_print_architecture(model_spec, len(dataset.classes))
        with st.expander("Alur eksperimen"):
            show_workflow(splits)
        with st.container(key="active_training", border=True):
            st.subheader("Konfigurasi pelatihan aktif")
            st.caption("Pelatihan dimulai dengan bobot baru sesuai seed. Fungsi loss memakai "
                       "cross-entropy dengan label kelas berupa indeks.")
            new_run = configure_and_train(store, identity, dataset_name, dataset, model_spec)
            if new_run is not None:
                st.success(f"Eksperimen tersimpan dengan macro-F1 validasi {new_run['validation_f1']:.2%}. "
                           "Buka tab Hasil untuk melihat evaluasinya.")

    runs = store.summaries()
    candidates = [run for run in runs if run["dataset_id"] == identity and
                  run["model"]["architecture"] == architecture]
    selected = None
    with results_tab:
        if not candidates:
            st.subheader(f"{dataset_name} · {architecture}")
            st.info("Belum ada hasil untuk kombinasi ini. Buka tab Arsitektur & pelatihan, "
                    "lalu pilih Latih dan uji model.")
        else:
            best = max(candidates, key=validation_rank)
            pair = (identity, architecture)
            recent_runs = st.session_state.setdefault("recent_training_runs", {})
            if new_run is not None:
                recent_runs[pair] = new_run["id"]
            selected = next((run for run in candidates if run["id"] == recent_runs.get(pair)), best)
            if selected["id"] == best["id"]:
                selection_note = "Konfigurasi terbaik berdasarkan macro-F1 validasi."
            else:
                selection_note = (f"Pelatihan terakhir dalam sesi ini. Skor macro-F1 validasi terbaik "
                                  f"untuk pasangan ini adalah {best['validation_f1']:.2%}.")
            show_result(selected, store.details(selected["id"]), "selected", selection_note)
    with comparison_tab:
        show_comparison(runs, identity, dataset_name)
    with history_tab:
        show_history(runs, store)
    with sample_tab:
        model = load_checkpoint(selected["id"], store, selected) if selected else None
        show_test_sample(dataset, selected, model)


if __name__ == "__main__":
    main()
