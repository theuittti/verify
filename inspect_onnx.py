#!/usr/bin/env python3
"""Печать содержимого ONNX-модели: все узлы графа и все веса в десятичном виде.

Запуск из my_latest_diplom:
    .venv/bin/python inspect_onnx.py                       # своя модель по умолчанию
    .venv/bin/python inspect_onnx.py путь/к/модели.onnx
    .venv/bin/python inspect_onnx.py > model_dump.txt      # в файл
"""
import struct
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

path = sys.argv[1] if len(sys.argv) > 1 else "model/season_prediction_model.onnx"
m = onnx.load(path)   # ModelProto
g = m.graph           # GraphProto

# печатать массивы целиком, без "...", 6 знаков после запятой, без 1e-03
np.set_printoptions(threshold=sys.maxsize, linewidth=120, precision=6, suppress=True)


def shape_of(value_info):
    """Форма тензора из g.input / g.output; неизвестная ось (батч) — её имя."""
    return [d.dim_value if d.HasField("dim_value") else d.dim_param
            for d in value_info.type.tensor_type.shape.dim]


print(f"Модель: {path}")
print(f"ir_version={m.ir_version}, opset={[o.version for o in m.opset_import]}, "
      f"producer={m.producer_name}")

print("\n=== Входы сети (g.input)")
for vi in g.input:
    print(f"  {vi.name}  форма {shape_of(vi)}")

print("\n=== Выходы сети (g.output)")
for vi in g.output:
    print(f"  {vi.name}  форма {shape_of(vi)}")

# ------------------------------------------------------------------ узлы
print(f"\n=== Узлы (g.node), всего {len(g.node)}, в порядке выполнения")
weight_names = {t.name for t in g.initializer}
for k, node in enumerate(g.node):          # node — NodeProto
    print(f"\n[{k}] {node.op_type}   (имя узла: {node.name})")
    for name in node.input:                # node.input — список строк-имён
        kind = "вес" if name in weight_names else "тензор"
        print(f"    вход  ({kind}): {name}")
    for name in node.output:
        print(f"    выход:         {name}")
    for attr in node.attribute:            # attr — AttributeProto
        # get_attribute_value сам выбирает нужное поле (ints, i, f, ...) по attr.type
        value = helper.get_attribute_value(attr)
        print(f"    атрибут {attr.name} = {value}   (тип {onnx.AttributeProto.AttributeType.Name(attr.type)})")

# ------------------------------------------------------------------ веса
print(f"\n=== Веса (g.initializer), всего {len(g.initializer)}")
for t in g.initializer:                    # t — TensorProto
    dtype = onnx.TensorProto.DataType.Name(t.data_type)
    print(f"\n--- {t.name}")
    print(f"    тип {dtype}, форма {list(t.dims)}, байт в raw_data: {len(t.raw_data)}")

    # raw_data — это просто числа float32 подряд, по 4 байта на число,
    # little-endian (младший байт первым). Расшифровка первого числа вручную:
    if t.data_type == onnx.TensorProto.FLOAT and len(t.raw_data) >= 4:
        b = t.raw_data[:4]
        (first,) = struct.unpack("<f", b)  # "<" = little-endian, "f" = float32
        print(f"    первые 4 байта: {b.hex(' ')}  ->  {first:.9g}")

    # То же для всех чисел сразу: numpy_helper.to_array читает raw_data
    # (или поля float_data/int64_data, если веса записаны там) и раскладывает
    # по форме t.dims. Результат — обычный numpy-массив.
    a = numpy_helper.to_array(t)
    print(a)
