import os
import torch
import torch.nn as nn

import maskclip_onnx
class MaskCLIPFeaturizer(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device
        print("Loading MaskCLIP (ViT-B/16)...")
        self.model, self.preprocess = maskclip_onnx.clip.load(
            "ViT-B/16",
            download_root=os.getenv('TORCH_HOME', os.path.join(os.path.expanduser('~'), '.cache', 'torch'))
        )
        self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        self.negatives = ("object", "things", "stuff", "texture")
        self.positives = (" ",)
        with torch.no_grad():
            self.neg_embeds = self._internal_encode_text(self.negatives)
        
    def _internal_encode_text(self, text_list):
        tokens = maskclip_onnx.clip.tokenize(text_list).to(self.device)
        feats = self.model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats

    def set_positives(self, text_list):
        self.positives = text_list
        with torch.no_grad():
            self.pos_embeds = self._internal_encode_text(self.positives)

    @torch.no_grad()
    def get_relevancy(self, embed: torch.Tensor, positive_id: int) -> torch.Tensor:
        phrases_embeds = torch.cat([self.pos_embeds, self.neg_embeds], dim=0)
        p = phrases_embeds.to(embed.dtype)
        output = torch.mm(embed, p.T)
        positive_vals = output[..., positive_id : positive_id + 1]
        negative_vals = output[..., len(self.positives) :]
        repeated_pos = positive_vals.repeat(1, len(self.negatives))
        sims = torch.stack((repeated_pos, negative_vals), dim=-1)
        softmax = torch.softmax(10 * sims, dim=-1)
        best_id = softmax[..., 0].argmin(dim=1)
        return torch.gather(softmax, 1, best_id[..., None, None].expand(best_id.shape[0], len(self.negatives), 2))[:, 0, 0]

    def get_max_across_2D(self, feature_map: torch.Tensor):
        # 返回形状: (1, n_prompt, h, w) 模拟单头情况
        h, w, d = feature_map.shape
        flat_feat = feature_map.view(-1, d)
        n_phrases = len(self.positives)
        prompt_sims = []
        for j in range(n_phrases):
            probs = self.get_relevancy(flat_feat, j)
            prompt_sims.append(probs.view(h, w))
        return torch.stack(prompt_sims).unsqueeze(0)