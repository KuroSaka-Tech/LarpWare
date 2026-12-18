import base64
import os
import re
import tempfile
import cv2
import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    CLIPModel,
    CLIPProcessor,
)
from app.config import settings

FAKE_WORDS = {"fake", "ai", "artificial", "generated", "synthetic", "deepfake", "spoof", "aigc", "manipulated"}
REAL_WORDS = {"real", "human", "natural", "authentic", "camera", "genuine", "hum"}


def _resolve_fake_ids(id2label: dict) -> list[int]:
    normalized = {int(k): str(v).lower() for k, v in id2label.items()}
    tokens = {i: set(re.split(r"[^a-z0-9]+", lbl)) for i, lbl in normalized.items()}
    fake_ids = [i for i, t in tokens.items() if (t & FAKE_WORDS) and not (t & {"not", "non"})]
    real_ids = [i for i, t in tokens.items() if t & REAL_WORDS]
    if not fake_ids and real_ids and len(normalized) == 2:
        fake_ids = [i for i in normalized if i not in real_ids]
    if not fake_ids:
        raise ValueError(f"Cannot resolve fake class index from id2label={normalized}")
    return sorted(fake_ids)


def _encode_overlay(orig_bgr: np.ndarray, heat_map: np.ndarray) -> str | None:
    h, w = orig_bgr.shape[:2]
    if max(h, w) > 768:
        scale = 768.0 / max(h, w)
        orig_bgr = cv2.resize(orig_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    cam_resized = cv2.resize(np.asarray(heat_map, dtype=np.float32), (orig_bgr.shape[1], orig_bgr.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * np.clip(cam_resized, 0.0, 1.0)), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(orig_bgr, 0.58, heatmap, 0.42, 0)
    ok, buf = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf.tobytes()).decode("utf-8") if ok else None


class MultimodalEngine:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vision_backend: str | None = None
        self.vision_model = None
        self.vision_processor = None
        self.vision_tf = None
        self.vision_fake_ids: list[int] = [0]
        self.fake_idx = 0

        self.text_model = None
        self.text_tokenizer = None
        self.text_ai_ids: list[int] = [1]
        self.text_temp: float = 1.0
        self.text_max_len: int = 512

        self.clip_model = None
        self.clip_processor = None

    def load_models(self) -> None:
        hf_vision_dir = os.getenv("VISION_HF_DIR") or os.path.join(
            os.path.dirname(settings.vision_weights_path), "vision_hf"
        )
        if os.path.isfile(os.path.join(hf_vision_dir, "config.json")):
            self.vision_processor = AutoImageProcessor.from_pretrained(hf_vision_dir, local_files_only=True)
            self.vision_model = AutoModelForImageClassification.from_pretrained(
                hf_vision_dir, local_files_only=True
            ).to(self.device).eval()
            self.vision_fake_ids = _resolve_fake_ids(self.vision_model.config.id2label)
            self.vision_backend = "hf"
            print(
                f"[Engine] Loaded HF vision detector from {hf_vision_dir} "
                f"(id2label={self.vision_model.config.id2label}, fake_ids={self.vision_fake_ids})"
            )
        elif os.path.isfile(settings.vision_weights_path):
            ckpt = torch.load(settings.vision_weights_path, map_location=self.device, weights_only=True)
            model_name = ckpt.get("model_name", "convnext_tiny")
            img_size = ckpt.get("img_size", 224)
            self.fake_idx = ckpt.get("class_to_idx", {"fake": 0, "real": 1}).get("fake", 0)

            self.vision_model = timm.create_model(model_name, pretrained=False, num_classes=2)
            self.vision_model.load_state_dict(ckpt["state_dict"])
            self.vision_model.to(self.device).eval()

            self.vision_tf = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            self.vision_backend = "timm"
            print(f"[Engine] Loaded vision weights from {settings.vision_weights_path}")
        else:
            print(f"[Engine] Warning: no vision weights found at {hf_vision_dir} or {settings.vision_weights_path}.")

        hf_text_dir = os.path.join(os.path.dirname(settings.text_weights_dir) or "weights", "text_hf")
        text_dir = (
            hf_text_dir
            if os.path.isdir(hf_text_dir) and os.listdir(hf_text_dir)
            else (
                settings.text_weights_dir
                if os.path.isdir(settings.text_weights_dir) and os.listdir(settings.text_weights_dir)
                else None
            )
        )
        if text_dir is not None:
            import json
            meta = None
            meta_path = os.path.join(text_dir, "detector-config.json")
            if os.path.isfile(meta_path):
                with open(meta_path, encoding="utf-8") as f:
                    meta = json.load(f)

            self.text_tokenizer = AutoTokenizer.from_pretrained(text_dir, local_files_only=True)
            self.text_model = AutoModelForSequenceClassification.from_pretrained(
                text_dir, local_files_only=True
            ).to(self.device).eval()

            id2label = getattr(self.text_model.config, "id2label", {}) or {}
            if meta and isinstance(meta.get("label_mapping"), dict) and "ai" in meta["label_mapping"]:
                self.text_ai_ids = [int(meta["label_mapping"]["ai"])]
            else:
                ai_ids = [
                    int(k) for k, v in id2label.items()
                    if any(t in str(v).lower() for t in ("ai", "fake", "artificial", "generated", "machine", "chatgpt", "bot", "llm"))
                ]
                human_ids = [
                    int(k) for k, v in id2label.items()
                    if any(t in str(v).lower() for t in ("human", "real", "organic", "authentic"))
                ]
                if ai_ids:
                    self.text_ai_ids = sorted(set(ai_ids))
                elif human_ids and len(id2label) == 2:
                    self.text_ai_ids = [i for i in sorted(int(k) for k in id2label) if i not in human_ids]
                else:
                    self.text_ai_ids = [1] if len(id2label) > 1 else [0]

            self.text_temp = float(meta["temperature"]) if meta and meta.get("temperature") else 1.0
            self.text_max_len = min(int(meta["max_length"]), 512) if meta and meta.get("max_length") else 512
            print(f"[Engine] Loaded text detector from {text_dir} (id2label={id2label}, ai_ids={self.text_ai_ids}, temp={self.text_temp})")
        else:
            print(f"[Engine] Warning: no text weights found at {hf_text_dir} or {settings.text_weights_dir}.")

        self.clip_processor = CLIPProcessor.from_pretrained(settings.clip_model_name)
        self.clip_model = CLIPModel.from_pretrained(settings.clip_model_name).to(self.device).eval()
        print(f"[Engine] Loaded CLIP ({settings.clip_model_name}) on {self.device}")

    def score_image(self, image: Image.Image, generate_cam: bool = True) -> tuple[float, str | None]:
        if self.vision_model is None:
            return 0.5, None

        rgb = image.convert("RGB")

        if self.vision_backend == "hf" and self.vision_processor is not None:
            inp = self.vision_processor(images=rgb, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inp.items() if hasattr(v, "to")}

            if not generate_cam or "pixel_values" not in inputs:
                with torch.no_grad():
                    logits = self.vision_model(**inputs).logits[0]
                    if logits.numel() == 1:
                        fake_prob = float(torch.sigmoid(logits[0]).item())
                    else:
                        probs = torch.softmax(logits, dim=-1)
                        fake_prob = float(sum(probs[i].item() for i in self.vision_fake_ids))
                return round(fake_prob, 4), None

            pixel_values = inputs["pixel_values"].detach().requires_grad_(True)
            model_inputs = {**inputs, "pixel_values": pixel_values}
            cam_b64: str | None = None
            oom_hit = False
            try:
                self.vision_model.zero_grad(set_to_none=True)
                logits = self.vision_model(**model_inputs).logits[0]
                if logits.numel() == 1:
                    fake_prob = float(torch.sigmoid(logits[0]).item())
                    target = logits[0]
                else:
                    probs = torch.softmax(logits, dim=-1)
                    fake_prob = float(sum(probs[i].item() for i in self.vision_fake_ids))
                    target = torch.stack([logits[i] for i in self.vision_fake_ids]).sum()

                try:
                    target.backward()
                    grad = pixel_values.grad
                    if grad is not None and grad.ndim == 4 and grad.shape[1] == 3:
                        sal = grad.detach().float().abs().mean(dim=1)[0].cpu().numpy()
                        sigma = max(1.5, max(sal.shape) / 32.0)
                        sal = cv2.GaussianBlur(sal, (0, 0), sigmaX=sigma)
                        sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)
                        orig_bgr = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
                        cam_b64 = _encode_overlay(orig_bgr, sal)
                except torch.OutOfMemoryError:
                    cam_b64 = None
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    cam_b64 = None

                return round(fake_prob, 4), cam_b64
            except torch.OutOfMemoryError:
                oom_hit = True
            finally:
                del model_inputs, pixel_values
                self.vision_model.zero_grad(set_to_none=True)

            if oom_hit:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                with torch.no_grad():
                    logits = self.vision_model(**inputs).logits[0]
                    if logits.numel() == 1:
                        fake_prob = float(torch.sigmoid(logits[0]).item())
                    else:
                        probs = torch.softmax(logits, dim=-1)
                        fake_prob = float(sum(probs[i].item() for i in self.vision_fake_ids))
                return round(fake_prob, 4), None

        if self.vision_backend == "timm" and self.vision_tf is not None:
            tensor = self.vision_tf(rgb).unsqueeze(0).to(self.device)
            if not generate_cam:
                with torch.no_grad():
                    probs = torch.softmax(self.vision_model(tensor), dim=-1)
                return round(float(probs[0, self.fake_idx].item()), 4), None

            activations, gradients = [], []
            target_layer = self.vision_model.stages[-1]
            h_fwd = target_layer.register_forward_hook(lambda _, __, out: activations.append(out.detach()))
            h_bwd = target_layer.register_full_backward_hook(lambda _, __, grad: gradients.append(grad[0].detach()))
            try:
                self.vision_model.zero_grad(set_to_none=True)
                logits = self.vision_model(tensor)
                probs = torch.softmax(logits, dim=-1)
                fake_prob = float(probs[0, self.fake_idx].item())
                logits[0, self.fake_idx].backward()

                weights = gradients[0].mean(dim=(2, 3), keepdim=True)
                cam = torch.relu((weights * activations[0]).sum(dim=1)).squeeze().cpu().numpy()
                cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
                orig_bgr = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
                return round(fake_prob, 4), _encode_overlay(orig_bgr, cam)
            finally:
                h_fwd.remove()
                h_bwd.remove()

        return 0.5, None

    def score_video(
        self, video_bytes: bytes, num_frames: int = 12, suffix: str = ".mp4"
    ) -> tuple[float, list[float], str | None]:
        ext = suffix if suffix.startswith(".") else f".{suffix}"
        if ext.lower() not in {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}:
            ext = ".mp4"

        num_frames = max(1, int(num_frames))
        max_scan_frames = 3600
        sampled_pil: list[Image.Image] = []

        def _to_pil(frame: np.ndarray) -> Image.Image:
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if max(pil_img.size) > 1280:
                pil_img.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            return pil_img

        with tempfile.NamedTemporaryFile(suffix=ext, delete=True) as tmp:
            tmp.write(video_bytes)
            tmp.flush()
            cap = cv2.VideoCapture(tmp.name)
            if not cap.isOpened():
                cap.release()
                return 0.5, [], None

            try:
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if total_frames > 1500:
                    target_indices = sorted(
                        set(
                            np.linspace(
                                0,
                                total_frames - 1,
                                min(num_frames, total_frames),
                                dtype=int,
                            ).tolist()
                        )
                    )
                    for idx in target_indices:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            sampled_pil.append(_to_pil(frame))
                elif total_frames > 0:
                    target_set = set(
                        np.linspace(
                            0,
                            total_frames - 1,
                            min(num_frames, total_frames),
                            dtype=int,
                        ).tolist()
                    )
                    max_target = max(target_set)
                    frame_idx = 0
                    while frame_idx <= max_target:
                        if not cap.grab():
                            break
                        if frame_idx in target_set:
                            ret, frame = cap.retrieve()
                            if ret and frame is not None:
                                sampled_pil.append(_to_pil(frame))
                        frame_idx += 1
                else:
                    stride = 1
                    buf: list[Image.Image] = []
                    frame_idx = 0
                    while frame_idx < max_scan_frames:
                        if not cap.grab():
                            break
                        if frame_idx % stride == 0:
                            ret, frame = cap.retrieve()
                            if ret and frame is not None:
                                buf.append(_to_pil(frame))
                                if len(buf) >= num_frames * 2:
                                    buf = buf[::2]
                                    stride *= 2
                        frame_idx += 1
                    if len(buf) > num_frames:
                        pick = np.linspace(0, len(buf) - 1, num_frames, dtype=int)
                        sampled_pil = [buf[int(k)] for k in pick]
                    else:
                        sampled_pil = buf
            finally:
                cap.release()

        if not sampled_pil:
            return 0.5, [], None

        scores: list[float] = []
        worst_score = -1.0
        worst_frame: Image.Image | None = None

        for pil_img in sampled_pil:
            prob, _ = self.score_image(pil_img, generate_cam=False)
            scores.append(prob)
            if prob > worst_score:
                worst_score = prob
                worst_frame = pil_img

        worst_cam = None
        if worst_frame is not None:
            _, worst_cam = self.score_image(worst_frame, generate_cam=True)

        top_k = sorted(scores, reverse=True)[: min(3, len(scores))]
        agg_prob = round(float(np.mean(top_k)), 4)
        return agg_prob, scores, worst_cam

    def score_text(self, text: str) -> float | None:
        if self.text_model is None or self.text_tokenizer is None:
            return None

        max_len = getattr(self, "text_max_len", 512)
        temp = getattr(self, "text_temp", 1.0)
        ai_ids = getattr(self, "text_ai_ids", [1])

        inputs = self.text_tokenizer(
            text, truncation=True, padding=True, max_length=max_len, return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            logits = self.text_model(**inputs).logits[0].float() / temp
            if logits.numel() == 1:
                p_ai = float(torch.sigmoid(logits[0]).item())
            else:
                probs = torch.softmax(logits, dim=-1)
                p_ai = float(sum(probs[i].item() for i in ai_ids))
        return round(p_ai, 4)

    def score_mismatch(self, image: Image.Image, text: str) -> float:
        if self.clip_model is None or self.clip_processor is None:
            return 0.0

        inputs = self.clip_processor(
            text=[text[:300]], images=image.convert("RGB"), return_tensors="pt", padding=True, truncation=True
        ).to(self.device)
        with torch.no_grad():
            outputs = self.clip_model(**inputs)
            img_emb = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
            txt_emb = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
            cos_sim = float((img_emb * txt_emb).sum().item())

        mismatch = min(max((0.28 - cos_sim) / 0.16, 0.0), 1.0)
        return round(mismatch, 4)


engine = MultimodalEngine()
