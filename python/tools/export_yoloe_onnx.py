"""把 YOLOE 文本提示分割模型导出为 ONNX（供 Python / C++ 双后端在运行期切换类别）。

设计：YOLOE 的类别数 nc 参与头部张量形状，动态 nc 会让 traced 图里的 reshape 错乱，
因此固定槽位 MAX_CLASSES=16：运行时把 labels 的文本特征写入前 k 个槽，其余槽填零向量；
推理后只解析前 k 个类别通道（零向量槽的得分与检测被忽略）。

输入:
  images     float32 [1,3,640,640]  RGB, 0~1, letterbox
  text_feats float32 [1,16,512]     MobileCLIP text_model.onnx 输出（原始文本特征）
输出:
  output0    float32 [1, 4+16+32, 8400]  cx,cy,w,h + 16 类得分 + 32 掩码系数
  output1    float32 [1, 32, 160, 160]   原型掩码
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MAX_CLASSES = 16


class PromptableYoloESeg(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, images: torch.Tensor, text_feats: torch.Tensor):
        out = self.net.predict(images, tpe=text_feats)
        det, proto = out[0]  # [1, 4+nc+32, anchors], [1, 32, h, w]
        return det, proto


def main():
    import onnx
    import onnxruntime as ort
    from ultralytics import YOLOE

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "models/yoloe/yoloe-11s-seg.pt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "models/yoloe/yoloe-11s-seg.onnx"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--nc", type=int, default=MAX_CLASSES)
    args = ap.parse_args()

    m = YOLOE(args.weights)
    net = m.model.float().cpu().eval()
    net.export = True
    # 预热：让 Detect 头按固定 nc 生成 anchors / 缓存导出态形状
    with torch.no_grad():
        net.predict(torch.zeros(1, 3, args.imgsz, args.imgsz), tpe=torch.zeros(1, args.nc, 512))
    wrapper = PromptableYoloESeg(net).eval()

    images = torch.zeros(1, 3, args.imgsz, args.imgsz)
    text_feats = torch.randn(1, args.nc, 512)
    with torch.no_grad():
        det, proto = wrapper(images, text_feats)
    print("torch out:", tuple(det.shape), tuple(proto.shape), "expect nc slots:", args.nc)

    t0 = time.time()
    torch.onnx.export(
        wrapper,
        (images, text_feats),
        args.out,
        opset_version=args.opset,
        input_names=["images", "text_feats"],
        output_names=["output0", "output1"],
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"exported {args.out} ({os.path.getsize(args.out)/1e6:.1f} MB) in {time.time()-t0:.1f}s")

    model = onnx.load(args.out)
    for vi in model.graph.value_info:
        if "attn" in vi.name.lower() or "score" in vi.name.lower():
            pass
    onnx.checker.check_model(model)
    # 导出图内类别通道数是否符合 4+nc+32
    out_shape = [d.dim_value for d in model.graph.output[0].type.tensor_type.shape.dim]
    print("exported output0 static shape:", out_shape)
    assert out_shape[1] == 4 + args.nc + 32, out_shape

    so = ort.SessionOptions()
    so.intra_op_num_threads = min(8, os.cpu_count() or 4)
    sess = ort.InferenceSession(args.out, sess_options=so, providers=["CPUExecutionProvider"])
    print("onnx inputs:", [(i.name, i.type, i.shape) for i in sess.get_inputs()])
    print("onnx outputs:", [(o.name, o.type, o.shape) for o in sess.get_outputs()])

    np_img = torch.rand(1, 3, args.imgsz, args.imgsz).numpy()
    np_txt = torch.randn(1, args.nc, 512).numpy()
    with torch.no_grad():
        td, tp = wrapper(torch.from_numpy(np_img), torch.from_numpy(np_txt))
    od, op = sess.run(None, {"images": np_img, "text_feats": np_txt})
    print("det max abs diff:", float(abs(td.numpy() - od).max()),
          "proto max abs diff:", float(abs(tp.numpy() - op).max()))
    t0 = time.time()
    for _ in range(5):
        sess.run(None, {"images": np_img, "text_feats": np_txt})
    print(f"onnx runtime CPU: {(time.time()-t0)/5*1000:.1f} ms/frame")


if __name__ == "__main__":
    main()
