"""Graphes ONNX « BGR 8 bits » : conversions déplacées sur le GPU (outil de développement).

L'application envoie l'image capturée telle quelle (uint8, H×W×3, BGR) et reçoit
le résultat au même format : conversions de couleurs, de type et de disposition
mémoire, ainsi que l'agrandissement de la chrominance d'ESPCN, s'exécutent dans le
graphe, donc sur le GPU, et les transferts CPU<->GPU sont 4 fois plus petits.

    python scripts/onnx_io.py rgb  modèle.onnx sortie_bgr8.onnx      # U-Net, SPAN, EDSR
    python scripts/onnx_io.py y    ESPCN_x2.onnx sortie_bgr8.onnx    # ESPCN (luminance)
    python scripts/onnx_io.py rec  supeirbnet.onnx sortie_bgr8.onnx  # Sup-EirbNet (récurrent)
"""

from __future__ import annotations

import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET = 17


def _const(name, value, dtype=np.float32):
    return numpy_helper.from_array(np.asarray(value, dtype=dtype), name)


def _bgr8_to_nchw_rgb(prefix, source, target):
    """uint8 (H,W,3) BGR -> float (1,3,H,W) RGB dans [0, 1]."""
    return [
        helper.make_node("Cast", [source], [f"{prefix}_f"], to=TensorProto.FLOAT),
        helper.make_node("Mul", [f"{prefix}_f", "inv255"], [f"{prefix}_s"]),
        helper.make_node("Transpose", [f"{prefix}_s"], [f"{prefix}_chw"], perm=[2, 0, 1]),
        helper.make_node("Slice", [f"{prefix}_chw", "c_start", "c_end", "c_axis", "c_step"],
                         [f"{prefix}_rgb"]),
        helper.make_node("Unsqueeze", [f"{prefix}_rgb", "axis0"], [target]),
    ]


def _nchw_rgb_to_bgr8(source, target):
    """float (1,3,H,W) RGB dans [0, 1] -> uint8 (H,W,3) BGR (arrondi, saturé)."""
    return [
        helper.make_node("Clip", [source, "zero", "one"], ["post_c"]),
        helper.make_node("Mul", ["post_c", "f255"], ["post_255"]),
        helper.make_node("Round", ["post_255"], ["post_r"]),
        helper.make_node("Squeeze", ["post_r", "axis0"], ["post_chw"]),
        helper.make_node("Slice", ["post_chw", "c_start", "c_end", "c_axis", "c_step"], ["post_bgr"]),
        helper.make_node("Transpose", ["post_bgr"], ["post_hwc"], perm=[1, 2, 0]),
        helper.make_node("Cast", ["post_hwc"], [target], to=TensorProto.UINT8),
    ]


def _constants():
    return [_const("inv255", 1 / 255), _const("f255", 255.0), _const("zero", 0.0), _const("one", 1.0),
            _const("c_start", [-1], np.int64), _const("c_end", [-4], np.int64),
            _const("c_axis", [0], np.int64), _const("c_step", [-1], np.int64),
            _const("axis0", [0], np.int64)]


def _image_input(name):
    return helper.make_tensor_value_info(name, TensorProto.UINT8, ["h", "w", 3])


def _image_output(name):
    return helper.make_tensor_value_info(name, TensorProto.UINT8, ["H", "W", 3])


def _finish(model, graph, path):
    out = helper.make_model(graph, opset_imports=[helper.make_opsetid("", max(OPSET, model.opset_import[0].version))])
    out.ir_version = model.ir_version
    onnx.checker.check_model(out)
    onnx.save(out, path)


def wrap_rgb(source, path):
    """Modèle (1,3,h,w) -> (1,3,H,W) en RGB [0,1] : entrée « bgr8 », sortie « out8 »."""
    model = onnx.load(source)
    g = model.graph
    x, y = g.input[0].name, g.output[0].name
    nodes = _bgr8_to_nchw_rgb("pre", "bgr8", x) + list(g.node) + _nchw_rgb_to_bgr8(y, "out8")
    graph = helper.make_graph(nodes, g.name, [_image_input("bgr8")], [_image_output("out8")],
                              list(g.initializer) + _constants())
    _finish(model, graph, path)


def wrap_recurrent(source, path):
    """Sup-EirbNet : entrées bgr8, previous8 (uint8) et state ; sorties out8 et next_state."""
    model = onnx.load(source)
    g = model.graph
    state = next(i for i in g.input if i.name == "state")
    state.name = "h_prev"  # Core ML (ML Program) refuse une entrée nommée « state »
    for node in g.node:
        for k, name in enumerate(node.input):
            if name == "state":
                node.input[k] = "h_prev"
    nodes = (_bgr8_to_nchw_rgb("pre", "bgr8", "x") + _bgr8_to_nchw_rgb("prev", "previous8", "previous")
             + list(g.node) + _nchw_rgb_to_bgr8("y", "out8"))
    next_state = next(o for o in g.output if o.name == "next_state")
    graph = helper.make_graph(nodes, g.name, [_image_input("bgr8"), _image_input("previous8"), state],
                              [_image_output("out8"), next_state], list(g.initializer) + _constants())
    _finish(model, graph, path)


def wrap_luminance(source, path):
    """ESPCN (Y en NHWC) + conversions YCrCb d'OpenCV et chrominance bilinéaire, sur le GPU."""
    model = onnx.load(source)
    g = model.graph
    y_in, y_out = g.input[0].name, g.output[0].name
    c = [_const("w_r", 0.299), _const("w_g", 0.587), _const("w_b", 0.114), _const("k_cr", 0.713),
         _const("k_cb", 0.564), _const("half", 128.0), _const("r_cr", 1.403), _const("g_cr", 0.714),
         _const("g_cb", 0.344), _const("b_cb", 1.773), _const("lo", 0.0), _const("hi", 255.0),
         _const("inv255", 1 / 255), _const("f255", 255.0), _const("axis0", [0], np.int64),
         _const("axis_last", [-1], np.int64), _const("scales", [1.0, 1.0, 2.0, 2.0])]
    n = helper.make_node
    nodes = [
        n("Cast", ["bgr8"], ["f"], to=TensorProto.FLOAT),
        n("Split", ["f"], ["B", "G", "R"], axis=2, num_outputs=3) if False else
        n("Split", ["f"], ["B", "G", "R"], axis=2),
        n("Mul", ["R", "w_r"], ["yr"]), n("Mul", ["G", "w_g"], ["yg"]), n("Mul", ["B", "w_b"], ["yb"]),
        n("Add", ["yr", "yg"], ["yrg"]), n("Add", ["yrg", "yb"], ["Y"]),                 # H,W,1 (0-255)
        n("Sub", ["R", "Y"], ["ry"]), n("Mul", ["ry", "k_cr"], ["cr0"]), n("Add", ["cr0", "half"], ["Cr"]),
        n("Sub", ["B", "Y"], ["by"]), n("Mul", ["by", "k_cb"], ["cb0"]), n("Add", ["cb0", "half"], ["Cb"]),
        # Quantification 8 bits comme cv2.cvtColor (Y, Cr, Cb arrondis et saturés).
        n("Round", ["Y"], ["Yq0"]), n("Clip", ["Yq0", "lo", "hi"], ["Yq"]),
        n("Round", ["Cr"], ["Crq0"]), n("Clip", ["Crq0", "lo", "hi"], ["Crq"]),
        n("Round", ["Cb"], ["Cbq0"]), n("Clip", ["Cbq0", "lo", "hi"], ["Cbq"]),
        n("Mul", ["Yq", "inv255"], ["Yn"]), n("Unsqueeze", ["Yn", "axis0"], [y_in]),       # 1,H,W,1
    ] + list(g.node) + [
        n("Mul", [y_out, "f255"], ["Y2a"]), n("Round", ["Y2a"], ["Y2b"]),
        n("Clip", ["Y2b", "lo", "hi"], ["Y2"]),                                              # 1,1,2H,2W
        n("Concat", ["Crq", "Cbq"], ["crcb"], axis=2),                                        # H,W,2
        n("Transpose", ["crcb"], ["crcb_chw"], perm=[2, 0, 1]),
        n("Unsqueeze", ["crcb_chw", "axis0"], ["crcb_n"]),                                    # 1,2,H,W
        n("Resize", ["crcb_n", "", "scales"], ["crcb2"], mode="linear",
          coordinate_transformation_mode="half_pixel"),
        n("Split", ["crcb2"], ["Cr2", "Cb2"], axis=1),
        n("Sub", ["Cr2", "half"], ["dcr"]), n("Sub", ["Cb2", "half"], ["dcb"]),
        n("Mul", ["dcr", "r_cr"], ["rr"]), n("Add", ["Y2", "rr"], ["R2"]),
        n("Mul", ["dcr", "g_cr"], ["gr"]), n("Mul", ["dcb", "g_cb"], ["gb"]),
        n("Sub", ["Y2", "gr"], ["g1"]), n("Sub", ["g1", "gb"], ["G2"]),
        n("Mul", ["dcb", "b_cb"], ["bb"]), n("Add", ["Y2", "bb"], ["B2"]),
        n("Concat", ["B2", "G2", "R2"], ["bgr_n"], axis=1),                                   # 1,3,2H,2W
        n("Squeeze", ["bgr_n", "axis0"], ["bgr_chw"]),
        n("Transpose", ["bgr_chw"], ["bgr_hwc"], perm=[1, 2, 0]),
        n("Round", ["bgr_hwc"], ["bgr_r"]), n("Clip", ["bgr_r", "lo", "hi"], ["bgr_c"]),
        n("Cast", ["bgr_c"], ["out8"], to=TensorProto.UINT8),
    ]
    graph = helper.make_graph(nodes, g.name, [_image_input("bgr8")], [_image_output("out8")],
                              list(g.initializer) + c)
    _finish(model, graph, path)


if __name__ == "__main__":
    kind, source, target = sys.argv[1:4]
    {"rgb": wrap_rgb, "y": wrap_luminance, "rec": wrap_recurrent}[kind](source, target)
    print("écrit :", target)
