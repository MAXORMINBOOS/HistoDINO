import torch.nn as nn
from compare_model.conch.open_clip_custom import create_model_from_pretrained

class CONCHModel(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.model, _ = create_model_from_pretrained("conch_ViT-B-16", checkpoint_path="/root/autodl-tmp/Path_dinov3/checkpoints/pytorch_model(CONCH).bin")
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.model.encode_image(x, proj_contrast=False, normalize=False)
        return self.classifier(x)