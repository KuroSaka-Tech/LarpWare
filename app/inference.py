import base64
import os
import tempfile
import cv2
import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    CLIPModel,
    CLIPProcessor,
)
from app.config import settings


class MultimodalEngine:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vision_model = None
        self.vision_tf = None
        self.fake_idx = 0

        self.text_model = None
        self.text_tokenizer = None

        self.clip_model = None
        self.clip_processor = None

    def load_models(self) -> None:
        if os.path.isfile(settings.vision_weights_path):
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
            print(f"[Engine] Loaded vision weights from {settings.vision_weights_path}")
        else:
            print(f"[Engine] Warning: {settings.vision_weights_path} not found. Vision in fallback mode.")

        if os.path.isdir(settings.text_weights_dir) and os.listdir(settings.text_weights_dir):
            self.text_tokenizer = AutoTokenizer.from_pretrained(settings.text_weights_dir)
            self.text_model = AutoModelForSequenceClassification.from_pretrained(
                settings.text_weights_dir
            ).to(self.device).eval()
            print(f"[Engine] Loaded text weights from {settings.text_weights_dir}")
        else:
            print(f"[Engine] Warning: {settings.text_weights_dir} empty. Text in fallback mode.")

        self.clip_processor = CLIPProcessor.from_pretrained(settings.clip_model_name)
        self.clip_model = CLIPModel.from_pretrained(settings.clip_model_name).to(self.device).eval()
        print(f"[Engine] Loaded CLIP ({settings.clip_model_name}) on {self.device}")

    def score_image(self, image: Image.Image, generate_cam: bool = True) -> tuple[float, str | None]:
        if self.vision_model is None or self.vision_tf is None:
            return 0.5, None

        rgb = image.convert("RGB")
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
            cam_resized = cv2.resize(cam, (orig_bgr.shape[1], orig_bgr.shape[0]))
            heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
            overlay = cv2.addWeighted(orig_bgr, 0.58, heatmap, 0.42, 0)

            ok, buf = cv2.imencode(".png", overlay)
            cam_b64 = base64.b64encode(buf.tobytes()).decode("utf-8") if ok else None
            return round(fake_prob, 4), cam_b64
        finally:
            h_fwd.remove()
            h_bwd.remove()

    def score_video(self, video_bytes: bytes, num_frames: int = 12) -> tuple[float, list[float], str | None]:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
            tmp.write(video_bytes)
            tmp.flush()
            cap = cv2.VideoCapture(tmp.name)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames <= 0:
                cap.release()
                return 0.5, [], None

            indices = np.linspace(0, max(total_frames - 1, 0), min(num_frames, total_frames), dtype=int)
            frames: list[Image.Image] = []
            scores: list[float] = []

            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ret, frame = cap.read()
                if not ret:
                    continue
                pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                prob, _ = self.score_image(pil_img, generate_cam=False)
                frames.append(pil_img)
                scores.append(prob)
            cap.release()

        if not scores:
            return 0.5, [], None

        worst_idx = int(np.argmax(scores))
        _, worst_cam = self.score_image(frames[worst_idx], generate_cam=True)
        top_k = sorted(scores, reverse=True)[: min(3, len(scores))]
        agg_prob = round(float(np.mean(top_k)), 4)
        return agg_prob, scores, worst_cam

    def score_text(self, text: str) -> float:
        if self.text_model is None or self.text_tokenizer is None:
            return 0.5

        inputs = self.text_tokenizer(
            text, truncation=True, padding=True, max_length=256, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.text_model(**inputs).logits, dim=-1)
        return round(float(probs[0, 1].item()), 4)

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
