"""Shared RetinaFace detection and OpenFace multitask readout."""

import os
from pathlib import Path
import numpy as np


def load_face_models(weights, device):
    import torch
    import cv2
    from openface.face_detection import FaceDetector
    from openface.multitask_model import MultitaskPredictor
    from openface.Pytorch_Retinaface.layers.functions.prior_box import PriorBox
    from openface.Pytorch_Retinaface.utils.box_utils import decode, decode_landm
    from openface.Pytorch_Retinaface.utils.nms.py_cpu_nms import py_cpu_nms

    weights = weights.resolve()
    # RetinaFace may resolve its MobileNet file relative to the current directory.
    cwd = Path.cwd()
    try:
        if weights.name == "weights":
            os.chdir(weights.parent)
        elif weights.parent.name == "weights":
            os.chdir(weights.parent.parent)
        face_detector = FaceDetector(
            model_path=str(weights / "Alignment_RetinaFace.pth"), device=device
        )
        multitask_predictor = MultitaskPredictor(
            model_path=str(weights / "MTL_backbone.pth"), device=device
        )
    finally:
        os.chdir(cwd)

    def _detect_face_in_memory(frame_bgr: np.ndarray, resize: float = 1.0):
        """不写磁盘, 直接在内存中对 numpy 帧做 RetinaFace 人脸检测"""
        cfg = face_detector.cfg
        img_raw = frame_bgr.copy()
        img = np.float32(img_raw)
        if resize != 1.0:
            img = cv2.resize(img, None, fx=resize, fy=resize, interpolation=cv2.INTER_LINEAR)
        img -= (104, 117, 123)
        img = img.transpose(2, 0, 1)
        img_tensor = torch.from_numpy(img).unsqueeze(0).to(device)

        with torch.no_grad():
            loc, conf, landms = face_detector.model(img_tensor)

        im_height, im_width, _ = img_raw.shape
        scale = torch.Tensor(
            [img_tensor.shape[3], img_tensor.shape[2], img_tensor.shape[3], img_tensor.shape[2]]
        ).to(device)

        priorbox = PriorBox(cfg, image_size=(im_height, im_width))
        priors = priorbox.forward().to(device)
        prior_data = priors.data

        boxes = decode(loc.data.squeeze(0), prior_data, cfg["variance"])
        boxes = boxes * scale / resize
        boxes = boxes.cpu().numpy()
        scores = conf.squeeze(0).data.cpu().numpy()[:, 1]
        landms_d = decode_landm(landms.data.squeeze(0), prior_data, cfg["variance"])
        scale1 = torch.Tensor([img_tensor.shape[3], img_tensor.shape[2]] * 5).to(device)
        landms_d = landms_d * scale1 / resize
        landms_d = landms_d.cpu().numpy()

        inds = np.where(scores > face_detector.confidence_threshold)[0]
        boxes, landms_d, scores = boxes[inds], landms_d[inds], scores[inds]

        dets = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32, copy=False)
        keep = py_cpu_nms(dets, face_detector.nms_threshold)
        dets = dets[keep]
        dets = np.concatenate((dets, landms_d[keep]), axis=1)
        return dets, img_raw

    def _crop_face_from_dets(dets, img_raw):
        """从检测结果中裁剪最高置信度的人脸区域"""
        if dets is None or len(dets) == 0:
            return None
        det = dets[0]
        if det[4] < face_detector.vis_threshold:
            return None
        x1, y1, x2, y2 = det[:4].astype(int)
        # 边界保护
        h, w = img_raw.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        return img_raw[y1:y2, x1:x2]

    return face_detector, multitask_predictor, _detect_face_in_memory, _crop_face_from_dets
