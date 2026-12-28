"""Geometri jaringan yang dipakai grafik Streamlit dan ekspor PNG."""

from dataclasses import dataclass, field

import altair as alt
import pandas as pd

from models import CONV_SIZE, DEFAULT_MODELS, IMAGE_SIZE, PIXELS, POOLED_SIZE, RECURRENT_ARCHITECTURES

INK = "#17283F"
WIRE = "#40516A"
COLORS = {
    "input": ("#D7EBD9", "#4C7756"),
    "hidden": ("#DCE9FA", "#4E709E"),
    "output": ("#FFE7C8", "#A66E32"),
    "bias": ("#F8D4D1", "#B95654"),
}
SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


@dataclass
class ArchitectureGraph:
    width: float
    height: float
    xlim: tuple[float, float]
    ylim: tuple[float, float]
    nodes: list[dict] = field(default_factory=list)
    edges: list[dict] = field(default_factory=list)
    labels: list[dict] = field(default_factory=list)

    def node(self, x, y, kind, layer, details, label="", radius=0.38):
        fill, border = COLORS[kind]
        node = dict(x=x, y=y, layer=layer, details=details.replace("\n", " · "),
                    label=label, radius=radius, fill=fill, border=border)
        self.nodes.append(node)
        return node

    def connect(self, sources, targets):
        for source in sources:
            for target in targets:
                self.edges.append(dict(x=source["x"], y=source["y"], x2=target["x"], y2=target["y"],
                                       source=source["layer"], destination=target["layer"],
                                       style="solid", head=""))

    def arrow(self, start, end, source, destination, dashed=False):
        x, y = start
        x2, y2 = end
        head = "triangle-down" if x == x2 else "triangle-right"
        self.edges.append(dict(x=x, y=y, x2=x2, y2=y2, source=source, destination=destination,
                               style="dashed" if dashed else "solid", head=head))

    def label(self, x, y, text, *, size=13, bold=False, align="center"):
        self.labels.append(dict(x=x, y=y, text=text, size=size,
                                weight="bold" if bold else "normal", align=align))

    def column(self, x, top, bottom, count, maximum, kind, layer, details, symbol):
        visible = min(count, maximum)
        truncated = count > visible
        slots = visible + int(truncated)
        rows = [top - (top - bottom) * index / max(1, slots - 1) for index in range(slots)]
        if truncated:
            self.label(x, rows.pop(-2), "⋮", size=18)
        nodes = []
        for index, y in enumerate(rows):
            number = count if index == visible - 1 else index + 1
            nodes.append(self.node(x, y, kind, layer, details, symbol + str(number).translate(SUBSCRIPT)))
        return nodes

    def layer_label(self, x, title, count, y=-0.24):
        self.label(x, y, title, size=15, bold=True)
        for index, line in enumerate(count.splitlines(), start=1):
            self.label(x, y - index * 0.29, line, size=12)


def mlp_graph(spec, num_classes):
    specs = [("Input layer", PIXELS, "input", "Vektor piksel", "x")]
    specs.extend(
        ("Hidden layer" if len(spec.widths) == 1 else f"Hidden {index}", width,
         "hidden", f"Dense + {spec.activation}", "h")
        for index, width in enumerate(spec.widths, start=1)
    )
    specs.append(("Output layer", num_classes, "output", "Dense + Softmax", "p"))
    positions = [0.65 + 3.9 * index for index in range(len(specs))]
    graph = ArchitectureGraph(8.1 + 2 * (len(spec.widths) - 1), 4.75,
                              (-0.8, positions[-1] + 1.45), (-1.12, 5.52))
    previous = []
    for index, (x, (title, count, kind, operation, symbol)) in enumerate(zip(positions, specs)):
        nodes = graph.column(
            x, 3.45 if kind == "input" else 4.05, 0.55, count, 4 if kind == "hidden" else 3,
            kind, title, f"{operation}, {count} neuron", symbol,
        )
        graph.connect(previous, nodes)
        note = operation.removeprefix("Dense + ")
        count_label = f"{count} neuron" if kind == "input" else f"{count} neuron\n{note}"
        graph.layer_label(x, title, count_label)
        if index < len(specs) - 1:
            destination = specs[index + 1][0]
            y = 4.72 if index == 0 else 4.96
            bias = graph.node(x, y, "bias", f"Bias {destination}",
                              f"Konstanta 1 untuk suku bias menuju {destination}", "1", radius=0.30)
            graph.label(x - 0.46, y, "Bias", align="right")
            previous = [*nodes, bias]
    return graph


def cnn_graph(spec, num_classes):
    stages = [("Input", "input", PIXELS, "1 × 28 × 28", "Citra grayscale")]
    for index, filters in enumerate(spec.widths, start=1):
        spatial = CONV_SIZE if index == 1 else POOLED_SIZE
        stages.append((f"Conv {index}", "hidden", filters * spatial ** 2,
                       f"{filters} × {spatial} × {spatial}", f"Konvolusi 3 × 3 + {spec.activation}"))
        if index == 1:
            stages.append(("Pooling", "hidden", filters * POOLED_SIZE ** 2,
                           f"{filters} × {POOLED_SIZE} × {POOLED_SIZE}", "MaxPool 2 × 2"))
    units = spec.widths[-1] * POOLED_SIZE ** 2
    stages.extend((
        ("Flatten", "hidden", units, f"{units:,}".replace(",", ".") + " unit", "Vektor fitur"),
        ("Output", "output", num_classes, f"{num_classes} neuron", "Dense + Softmax"),
    ))
    positions = [1.12 + 2.98 * index for index in range(len(stages))]
    graph = ArchitectureGraph(12.2, 3.45, (-0.4, positions[-1] + 1.4), (-0.9, 3.98))
    graph.label(positions[len(stages) // 2 - 1], 3.68, "Hidden layers", size=14, bold=True)
    for index, (x, (title, kind, count, dimensions, operation)) in enumerate(zip(positions, stages)):
        details = f"{operation} · {dimensions} · {count} unit"
        if title in ("Flatten", "Output"):
            nodes = graph.column(x, 3.42, 0.82, count, 3, kind, title, details,
                                 "p" if kind == "output" else "z")
            if kind == "output":
                graph.connect(flattened, nodes)
            else:
                flattened = nodes
        else:
            offsets = (-0.32, 0.32) if title == "Pooling" else (-0.63, 0.0, 0.63)
            for dx in offsets:
                for dy in offsets:
                    graph.node(x + dx, 2.17 + dy, kind, title, details, radius=0.20)
            graph.arrow((x + 0.92, 2.17), (positions[index + 1] - 0.55, 2.17),
                        title, stages[index + 1][0])
        graph.layer_label(x, title, dimensions, y=0.04)
    return graph


def rnn_graph(spec, num_classes):
    is_lstm = spec.architecture == "LSTM"
    cell = "LSTM" if is_lstm else "RNN"
    height_offset = (len(spec.widths) - 1) * 1.12
    graph = ArchitectureGraph(10.1, 4.05 + height_offset * 0.70,
                              (-0.15, 13.3), (-1.12, 4.53 + height_offset))
    positions = (1.8, 4.65, 8.05)
    timesteps = (1, 2, IMAGE_SIZE)
    input_y = 3.57 + height_offset
    for x, timestep in zip(positions, timesteps):
        number = str(timestep).translate(SUBSCRIPT)
        graph.label(x, input_y + 0.62, f"Langkah {timestep}")
        graph.node(x, input_y, "input", "Input layer",
                   f"Baris {timestep}, {IMAGE_SIZE} fitur", f"x{number}")
    previous_y, previous_layer = input_y, "Input layer"
    for index, units in enumerate(spec.widths):
        y = 1.73 + height_offset - index * 1.12
        layer = f"{cell} {index + 1}" if is_lstm or len(spec.widths) > 1 else "Hidden layer"
        for x, timestep in zip(positions, timesteps):
            number = str(timestep).translate(SUBSCRIPT)
            details = f"State langkah {timestep}, {units} unit"
            label = f"h{number}"
            if is_lstm:
                details += " · hidden state (h) dan cell state (c) · gerbang sigmoid"
                label += f"/c{number}"
            state = graph.node(x, y, "hidden", layer, details, label, radius=0.37)
            graph.arrow((x, previous_y - 0.41), (x, y + 0.40), previous_layer, layer)
        graph.arrow((positions[0] + 0.41, y), (positions[1] - 0.41, y), layer, layer)
        graph.arrow((positions[1] + 0.41, y), (positions[2] - 0.41, y), layer, layer, dashed=True)
        if len(spec.widths) > 1:
            graph.label(1.05, y, layer, size=11, align="right")
        previous_y, previous_layer = y, layer
    outputs = graph.column(11.70, 3.34, 0.55, num_classes, 3, "output", "Output layer",
                           f"Dense + Softmax dari state terakhir, {num_classes} neuron", "p")
    graph.connect([state], outputs)
    graph.layer_label(1.8, "Input layer", f"{IMAGE_SIZE} fitur × {IMAGE_SIZE} langkah")
    operation = "Gerbang sigmoid · tanh" if is_lstm else spec.activation
    graph.layer_label(6.35, "Layer LSTM" if is_lstm else "Hidden layer",
                      f"{len(spec.widths)} layer × {spec.widths[0]} unit\n{operation}")
    graph.layer_label(11.7, "Output layer", f"{num_classes} neuron\nSoftmax")
    return graph


def architecture_graph(model, num_classes):
    spec = DEFAULT_MODELS[model] if isinstance(model, str) else model
    builders = {"MLP": mlp_graph, "CNN": cnn_graph, "Simple RNN": rnn_graph, "LSTM": rnn_graph}
    return builders[spec.architecture](spec, num_classes)


def architecture_chart(model, num_classes):
    spec = DEFAULT_MODELS[model] if isinstance(model, str) else model
    architecture = spec.architecture
    graph = architecture_graph(spec, num_classes)
    height = {"MLP": 365, "CNN": 292, "Simple RNN": 320, "LSTM": 320}[architecture]
    if architecture in RECURRENT_ARCHITECTURES:
        height += 63 * (len(spec.widths) - 1)
    x = alt.X("x:Q", axis=None, scale=alt.Scale(domain=list(graph.xlim), nice=False, zero=False))
    y = alt.Y("y:Q", axis=None, scale=alt.Scale(domain=list(graph.ylim), nice=False, zero=False))
    zoom = alt.selection_interval(name="tampilan", bind="scales", encodings=["x", "y"])
    if hasattr(alt, "selection_point"):
        selected = alt.selection_point(name="lapisan", fields=["layer"], empty=False, clear="dblclick",
                                       toggle=False)
    else:
        selected = alt.selection_single(name="lapisan", fields=["layer"], empty="none", clear="dblclick")

    edge_data = pd.DataFrame(graph.edges)
    rule_base = alt.Chart(edge_data).encode(
        x=x, y=y, x2="x2:Q", y2="y2:Q",
        strokeDash=alt.StrokeDash("style:N", legend=None,
                                  scale=alt.Scale(domain=["solid", "dashed"], range=[[1, 0], [5, 4]])),
    )
    edges = rule_base.mark_rule(color=WIRE, strokeWidth=1.15, opacity=0.70, clip=True)
    highlighted = rule_base.transform_fold(["source", "destination"], as_=["side", "layer"]).transform_filter(
        selected
    ).mark_rule(color="#274BB6", strokeWidth=2.4, clip=True)
    arrowheads = alt.Chart(edge_data).transform_filter("datum.head !== ''").mark_point(
        filled=True, size=62, color=WIRE, opacity=0.82, clip=True
    ).encode(
        x=alt.X("x2:Q", axis=None), y=alt.Y("y2:Q", axis=None),
        shape=alt.Shape("head:N", scale=None, legend=None),
    )

    step_pixels = height / (graph.ylim[1] - graph.ylim[0])
    node_data = [dict(node, size=(node["radius"] * step_pixels * 2) ** 2) for node in graph.nodes]
    base = alt.Chart(pd.DataFrame(node_data)).encode(
        x=x, y=y,
        tooltip=[alt.Tooltip("label:N", title="Node"), alt.Tooltip("layer:N", title="Lapisan"),
                 alt.Tooltip("details:N", title="Detail")],
    )
    nodes = base.mark_circle(filled=True, opacity=1, clip=True, cursor="pointer").encode(
        fill=alt.Fill("fill:N", scale=None, legend=None),
        stroke=alt.Stroke("border:N", scale=None, legend=None),
        strokeWidth=alt.condition(selected, alt.value(3), alt.value(1.35)),
        size=alt.Size("size:Q", scale=None, legend=None),
    )
    if hasattr(alt, "selection_point"):
        nodes = nodes.add_params(selected, zoom)
    else:
        nodes = nodes.add_selection(selected, zoom)

    columns = {"MLP": len(spec.widths) + 2, "CNN": len(spec.widths) + 4, "Simple RNN": 4, "LSTM": 4}[architecture]
    node_labels = base.mark_text(color=INK, fontSize=alt.ExprRef(expr=f"min(14, max(9, width / {columns * 5}))"),
                                 clip=True, cursor="pointer").encode(text="label:N")
    label_data = pd.DataFrame(graph.labels)
    layer_labels = []
    for alignment in ("left", "center", "right"):
        for weight, size in sorted({(label["weight"], label["size"]) for label in graph.labels
                                    if label["align"] == alignment}):
            layer_labels.append(alt.Chart(label_data).transform_filter(
                (alt.datum.align == alignment) & (alt.datum.weight == weight) & (alt.datum.size == size)
            ).mark_text(align=alignment,
                        fontSize=alt.ExprRef(expr=f"min({size}, max(8, width / {columns * 5.5}))"),
                        fontWeight=weight, color=INK,
                        clip=True).encode(x=x, y=y, text="text:N"))

    return alt.layer(edges, highlighted, arrowheads, nodes, node_labels, *layer_labels).properties(
        height=height, padding={"left": 12, "right": 12, "top": 8, "bottom": 9},
        description=f"Jaringan {architecture} dengan {num_classes} kelas keluaran"
    ).configure_view(stroke=None)
