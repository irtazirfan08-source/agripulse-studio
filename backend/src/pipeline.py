import io
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2
from src.model import AgriPulseMultimodalNet


DIAGNOSTIC_CLASSES = [
    "Healthy / Optimal Condition",
    "Early Bacterial Lesion",
    "Severe Fungal Blight",
    "Nutritional Deficiency / Water Stress"
]


class AgriPulsePipeline:
    def __init__(self, device: str = None):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        print(f"[AgriPulse] Initializing Multimodal Model on: {self.device}")

        self.model = AgriPulseMultimodalNet(num_classes=4, tabular_dim=4).to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def generate_gradcam_overlay(self, orig_np: np.ndarray, vision_tensor: torch.Tensor, tabular_tensor: torch.Tensor, target_class_idx: int) -> np.ndarray:
        """
        Calculates gradient-weighted class activation map (Grad-CAM)
        and overlays attention heatmap over the source image.
        """
        self.model.zero_grad()
        
        # Forward pass with gradient tracking on features
        v_in = vision_tensor.clone().requires_grad_(True)
        v_feat = self.model.vision_extractor(v_in)
        t_feat = self.model.tabular_mlp(tabular_tensor)
        
        fused = torch.cat((v_feat, t_feat), dim=1)
        logits = self.model.fusion_fc(fused)
        
        # Target score backward pass
        score = logits[0, target_class_idx]
        
        # Capture gradients with respect to the last convolutional feature maps
        features = self.model.vision_extractor.last_conv_feature_map
        grads = torch.autograd.grad(score, features, retain_graph=True)[0]
        
        # Global Average Pooling on gradients
        weights = torch.mean(grads, dim=(2, 3), keepdim=True)
        
        # Weighted combination of activation maps
        cam = torch.sum(weights * features, dim=1).squeeze(0)
        cam = torch.clamp(cam, min=0).detach().cpu().numpy()
        
        # Normalize CAM to [0, 1]
        cam_min, cam_max = np.min(cam), np.max(cam)
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
            
        # Resize heatmap to match original image dimensions
        orig_h, orig_w, _ = orig_np.shape
        heatmap = cv2.resize(cam, (orig_w, orig_h))
        heatmap = np.uint8(255 * heatmap)
        
        # Apply Jet Color Map
        heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Blend Heatmap with Original Image (60% Original + 40% Heatmap)
        overlay = cv2.addWeighted(orig_np, 0.60, heatmap_rgb, 0.40, 0)
        return overlay

    def diagnose(self, image_bytes: bytes, temperature: float, humidity: float, exposure_days: float, symptom_score: float) -> dict:
        """
        Executes multimodal classification across image + tabular parameters.
        """
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        orig_np = np.array(pil_img)

        # 1. Prepare Vision Tensor
        vision_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        # 2. Normalize Tabular Inputs: [Temp(°C), Humidity(%), Exposure(Days), SeverityScore(1-10)]
        norm_temp = (temperature - 20.0) / 25.0
        norm_humid = humidity / 100.0
        norm_days = exposure_days / 30.0
        norm_score = symptom_score / 10.0
        
        tabular_tensor = torch.tensor(
            [[norm_temp, norm_humid, norm_days, norm_score]],
            dtype=torch.float32
        ).to(self.device)

        # 3. Model Inference
        with torch.no_grad():
            logits = self.model(vision_tensor, tabular_tensor)
            probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        pred_idx = int(np.argmax(probabilities))
        pred_label = DIAGNOSTIC_CLASSES[pred_idx]
        confidence_pct = round(float(probabilities[pred_idx] * 100.0), 2)

        # 4. Generate Grad-CAM Visual Heatmap
        cam_overlay_np = self.generate_gradcam_overlay(
            orig_np, vision_tensor, tabular_tensor, pred_idx
        )

        # 5. Format Diagnostic Probabilities for Recharts
        chart_data = []
        for label, prob in zip(DIAGNOSTIC_CLASSES, probabilities):
            chart_data.append({
                "condition": label,
                "confidence": round(float(prob * 100.0), 2)
            })

        # Encode images to byte buffers
        orig_buf = io.BytesIO()
        pil_img.save(orig_buf, format="JPEG", quality=95)

        overlay_buf = io.BytesIO()
        Image.fromarray(cam_overlay_np).save(overlay_buf, format="JPEG", quality=95)

        return {
            "prediction": pred_label,
            "confidence": f"{confidence_pct}%",
            "chart_data": chart_data,
            "original_bytes": orig_buf.getvalue(),
            "gradcam_bytes": overlay_buf.getvalue(),
            "telemetry": {
                "temperature": f"{temperature}°C",
                "humidity": f"{humidity}%",
                "exposure_days": f"{exposure_days} Days",
                "symptom_score": f"{symptom_score}/10"
            }
        }