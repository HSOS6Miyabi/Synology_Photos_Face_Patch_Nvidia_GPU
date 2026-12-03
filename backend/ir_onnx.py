# SPDX-License-Identifier: GPL-3.0-only
"""Translate static OpenVINO IR graphs from Synology Photos into ONNX."""
import math
import xml.etree.ElementTree as ET
import numpy as np
import onnx
from onnx import TensorProto, helper as H, numpy_helper

TYPES = {"f16": np.float32, "f32": np.float32, "f64": np.float64,
         "i64": np.int64, "i32": np.int32, "i16": np.int16,
         "i8": np.int8, "u64": np.uint64, "u32": np.uint32,
         "u16": np.uint16, "u8": np.uint8, "boolean": np.bool_}
DISK_TYPES = dict(TYPES, f16=np.float16)
PREC = {"FP16": "f16", "FP32": "f32", "FP64": "f64", "I64": "i64",
        "I32": "i32", "I16": "i16", "I8": "i8", "U8": "u8",
        "U16": "u16", "U32": "u32", "U64": "u64", "BOOL": "boolean"}


def ints(value):
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def flag(value):
    if value.lower() not in ("true", "false", "0", "1"):
        raise ValueError("invalid boolean: " + value)
    return value.lower() in ("true", "1")


def shape(port):
    result = [int(d.text) for d in port.findall("dim")]
    if len(result) > 8 or any(x < 0 for x in result) or math.prod(result) > 64 * 1024 * 1024:
        raise ValueError("unsupported or oversized static tensor")
    return result


def convert(xml, weights):
    root = ET.fromstring(xml)
    if root.tag != "net" or root.attrib.get("version") not in ("10", "11"):
        raise ValueError("unsupported OpenVINO IR")
    layer_list = root.findall("./layers/layer")
    layers = {n.attrib["id"]: n for n in layer_list}
    if not layers or len(layers) != len(layer_list) or len(layers) > 10000:
        raise ValueError("invalid or oversized layer table")
    edges = {}
    for e in root.findall("./edges/edge"):
        a = e.attrib
        key = (a["to-layer"], a["to-port"])
        if key in edges:
            raise ValueError("duplicate graph edge")
        edges[key] = (a["from-layer"], a["from-port"])
    nodes, initializers, inputs, outputs = [], [], [], []
    tensors, constants, dims = {}, {}, {}
    input_alias, output_alias = {}, {}
    serial = 0

    def tmp():
        nonlocal serial
        serial += 1
        return "__spcuda_" + str(serial)

    def constant(value, dtype=None):
        name = tmp()
        value = np.asarray(value, dtype=dtype)
        constants[name] = value
        initializers.append(numpy_helper.from_array(value, name))
        return name

    def emit(op, src, dst, **kw):
        nodes.append(H.make_node(op, src, dst, **kw))

    def alias(mapping, name, value):
        if name in mapping and mapping[name] != value:
            raise ValueError("ambiguous tensor alias: " + name)
        mapping[name] = value

    def index64(name):
        if name in constants:
            return constant(constants[name].astype(np.int64))
        out = tmp()
        emit("Cast", [name], [out], to=TensorProto.INT64)
        return out

    def info(name, port):
        dtype = H.np_dtype_to_tensor_dtype(np.dtype(TYPES[PREC[port.attrib["precision"]]]))
        return H.make_tensor_value_info(name, dtype, shape(port))

    pending = dict(layers)
    while pending:
        progressed = False
        for lid, layer in list(pending.items()):
            in_ports = layer.findall("./input/port")
            out_ports = layer.findall("./output/port")
            source = [edges[(lid, p.attrib["id"])] for p in in_ports]
            if any(s not in tensors for s in source):
                continue
            src = [tensors[s] for s in source]
            dst = [tmp() for p in out_ports]
            for p, name in zip(out_ports, dst):
                tensors[(lid, p.attrib["id"])] = name
                dims[name] = shape(p)
            op, name = layer.attrib["type"], layer.attrib["name"]
            d = layer.find("data")
            a = d.attrib if d is not None else {}
            if op == "Parameter":
                inputs.append(info(dst[0], out_ports[0]))
                alias(input_alias, name, dst[0])
                for label in out_ports[0].attrib.get("names", "").split(","):
                    if label:
                        alias(input_alias, label, dst[0])
            elif op == "Result":
                key = source[0]
                parent = layers[key[0]]
                ports = parent.findall("./output/port")
                index = next(i for i, p in enumerate(ports) if p.attrib["id"] == key[1])
                legacy_name = parent.attrib["name"] + ("." + str(index) if len(ports) > 1 else "")
                output = tmp()
                emit("Identity", src, [output])
                # Result input ports can omit precision in serialized IR.
                outputs.append(info(output, ports[index]))
                alias(output_alias, legacy_name, output)
                alias(output_alias, name, output)
                for label in ports[index].attrib.get("names", "").split(","):
                    if label:
                        alias(output_alias, label, output)
            elif op == "Const":
                kind = a["element_type"]
                offset, length = int(a["offset"]), int(a["size"])
                dimensions = ints(a.get("shape", ""))
                if len(dimensions) > 8 or any(x < 0 for x in dimensions):
                    raise ValueError("invalid constant shape")
                dtype = np.dtype(DISK_TYPES[kind]).newbyteorder("<")
                if offset < 0 or length != math.prod(dimensions) * dtype.itemsize or offset + length > len(weights):
                    raise ValueError("invalid constant weights")
                value = np.frombuffer(weights, dtype=dtype, count=math.prod(dimensions), offset=offset)
                value = value.reshape(dimensions).astype(TYPES[kind])
                initializers.append(numpy_helper.from_array(value, dst[0]))
                constants[dst[0]] = value
            elif op in ("Convolution", "GroupConvolution"):
                group = 1
                if op == "GroupConvolution":
                    w = constants[src[1]]
                    group = w.shape[0]
                    src[1] = constant(w.reshape(w.shape[0]*w.shape[1], *w.shape[2:]))
                kw = dict(strides=ints(a["strides"]), dilations=ints(a["dilations"]), group=group)
                pad = a.get("auto_pad", "explicit").upper()
                if pad == "EXPLICIT":
                    kw["pads"] = ints(a["pads_begin"]) + ints(a["pads_end"])
                else:
                    kw["auto_pad"] = pad
                emit("Conv", src, dst, **kw)
            elif op in ("MaxPool", "AvgPool"):
                kw = dict(kernel_shape=ints(a["kernel"]), strides=ints(a["strides"]),
                          ceil_mode=int(a.get("rounding_type", "floor") == "ceil"))
                pad = a.get("auto_pad", "explicit").upper()
                if pad == "EXPLICIT":
                    kw["pads"] = ints(a["pads_begin"]) + ints(a["pads_end"])
                else:
                    kw["auto_pad"] = pad
                if op == "AvgPool":
                    kw["count_include_pad"] = int(not flag(a.get("exclude-pad", "true")))
                emit("MaxPool" if op == "MaxPool" else "AveragePool", src, dst, **kw)
            elif op == "PReLU":
                slope = constants.get(src[1])
                if slope is not None and slope.ndim == 1 and len(dims[src[0]]) > 2 and slope.size == dims[src[0]][1]:
                    src[1] = constant(slope.reshape(1, slope.size, *([1]*(len(dims[src[0]])-2))))
                emit("PRelu", src, dst)
            elif op == "Reshape":
                emit("Reshape", [src[0], index64(src[1])], dst, allowzero=int(not flag(a.get("special_zero", "false"))))
            elif op == "Transpose":
                emit("Transpose", src[:1], dst, perm=constants[src[1]].astype(int).tolist())
            elif op in ("VariadicSplit", "Split"):
                axis = int(constants[src[1]].item())
                if op == "VariadicSplit":
                    lengths = constants[src[2]].astype(np.int64).copy()
                    if lengths.ndim != 1 or lengths.size != len(dst) or (lengths < -1).any() or (lengths == -1).sum() > 1:
                        raise ValueError("invalid variadic split lengths")
                    if (lengths == -1).sum() == 1:
                        lengths[lengths == -1] = dims[src[0]][axis] - lengths[lengths >= 0].sum()
                    if (lengths < 0).any() or int(lengths.sum()) != dims[src[0]][axis]:
                        raise ValueError("split lengths do not match the dimension")
                    emit("Split", [src[0], constant(lengths)], dst, axis=axis)
                else:
                    dim = dims[src[0]][axis]
                    if dim % len(dst):
                        raise ValueError("unequal split dimension")
                    emit("Split", [src[0], constant([dim // len(dst)] * len(dst), np.int64)], dst, axis=axis)
            elif op == "Concat":
                emit("Concat", src, dst, axis=int(a["axis"]))
            elif op == "MatMul":
                for idx, key in enumerate(("transpose_a", "transpose_b")):
                    if flag(a.get(key, "false")) and len(dims[src[idx]]) >= 2:
                        perm = list(range(len(dims[src[idx]])))
                        perm[-1], perm[-2] = perm[-2], perm[-1]
                        transposed = tmp()
                        emit("Transpose", [src[idx]], [transposed], perm=perm)
                        src[idx] = transposed
                emit("MatMul", src, dst)
            elif op in ("ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd"):
                axes = constants[src[1]].astype(int).reshape(-1).tolist()
                if axes:
                    emit(op, src[:1], dst, axes=axes, keepdims=int(flag(a.get("keep_dims", "false"))))
                else:
                    emit("Identity", src[:1], dst)
            elif op == "ReduceSum":
                emit(op, [src[0], index64(src[1])], dst, noop_with_empty_axes=1,
                     keepdims=int(flag(a.get("keep_dims", "false"))))
            elif op == "Clamp":
                emit("Clip", [src[0], constant(float(a["min"]), np.float32),
                              constant(float(a["max"]), np.float32)], dst)
            elif op == "Convert":
                emit("Cast", src, dst, to=H.np_dtype_to_tensor_dtype(np.dtype(TYPES[a["destination_type"]])))
            elif op == "ShapeOf":
                if a.get("output_type", "i64") == "i64":
                    emit("Shape", src, dst)
                else:
                    mid = tmp()
                    emit("Shape", src, [mid])
                    emit("Cast", [mid], dst, to=TensorProto.INT32)
            elif op == "Gather":
                emit("Gather", src[:2], dst, axis=int(constants[src[2]].item()))
            elif op in ("Squeeze", "Unsqueeze"):
                emit(op, [src[0], index64(src[1])], dst)
            elif op in ("Add", "Multiply", "Subtract", "Divide", "Maximum", "Minimum",
                        "ReLU", "Sigmoid", "Tanh", "Exp", "Sqrt", "Abs", "SoftMax", "Softmax"):
                if a.get("auto_broadcast", "numpy") not in ("numpy", "none"):
                    raise ValueError("unsupported broadcasting mode")
                if a.get("auto_broadcast", "numpy") == "none" and len(src) == 2 and dims[src[0]] != dims[src[1]]:
                    raise ValueError("non-broadcast input shapes differ")
                names = {"ReLU": "Relu", "Multiply": "Mul", "Subtract": "Sub",
                         "Divide": "Div", "Maximum": "Max", "Minimum": "Min",
                         "SoftMax": "Softmax"}
                kw = {"axis": int(a["axis"])} if op.lower() == "softmax" else {}
                emit(names.get(op, op), src, dst, **kw)
            else:
                raise ValueError("unsupported IR operation: " + op)
            del pending[lid]
            progressed = True
        if not progressed:
            raise ValueError("invalid or cyclic IR graph")
    used = {name for node in nodes for name in node.input} | {x.name for x in outputs}
    initializers = [x for x in initializers if x.name in used]
    graph = H.make_graph(nodes, root.attrib.get("name", "Photos"), inputs, outputs, initializers)
    model = H.make_model(graph, opset_imports=[H.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    return model, input_alias, output_alias
