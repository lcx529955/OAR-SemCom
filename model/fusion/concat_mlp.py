"""
Baseline Fusion: Simple Concatenation + MLP

TODO List:
- [ ] Implement feature concatenation
- [ ] Build MLP for dimension reduction
- [ ] Add dropout and normalization
- [ ] Support batch processing
- [ ] Test with different input dimensions
"""

import torch
import torch.nn as nn


class ConcatMLPFusion(nn.Module):
    """
    Baseline fusion: concatenate + MLP
    
    Input:
        - img_features: [N, d_img] object features
        - text_feature: [d_text] text feature
        - audio_feature: [d_audio] audio feature
    
    Output:
        - fused_features: [N, d_out] fused object features
    """
    
    def __init__(self, d_img=1024, d_text=768, d_audio=512, d_out=512, dropout=0.1):
        super(ConcatMLPFusion, self).__init__()
        
        # TODO: Build MLP for fusion
        # Input dimension: d_img + d_text + d_audio
        # Output dimension: d_out
        pass
    
    def forward(self, img_features, text_feature, audio_feature):
        """
        Forward pass
        
        TODO:
        - [ ] Expand text and audio features to match object count
        - [ ] Concatenate all features
        - [ ] Pass through MLP
        - [ ] Return fused features
        """
        pass


# Test code
if __name__ == '__main__':
    print("Testing ConcatMLPFusion...")
    # TODO: Add test code
