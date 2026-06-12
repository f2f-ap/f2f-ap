import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import cv2
import matplotlib.pyplot as plt
from einops import rearrange
from timm.models.vision_transformer import PatchEmbed
from torch import nn

from .utils.flow_utils import ImageUnNormalize, flow_to_purple_gradient_img
from .utils.pos_embed_utils import get_2d_sincos_pos_embed, get_1d_sincos_pos_embed
from .utils.transformer import Transformer

from f2f_ap.trainers.utils.loss import HeatmapFlowLoss


class LocalCorrelation(nn.Module):
    def __init__(self, dim, hp_size, wp_size, radius=2):
        super().__init__()
        self.radius = radius
        self.dim = dim
        self.hp_size = hp_size
        self.wp_size = wp_size
        self.mask_window = self._make_window_coords(radius)

    def _make_window_coords(self, radius):
        r = radius
        y, x = torch.meshgrid(
            torch.linspace(-r, r, 2*r+1),
            torch.linspace(-r, r, 2*r+1),
            indexing='ij'
        )
        coords = torch.stack([x, y], dim=0).reshape(2, -1)
        return coords # (2, (2*r+1)^2)

    def forward(self, q, k):
        B, T, N, D = k.shape
        H = self.hp_size
        W = self.wp_size
        r = self.radius
        K = 2 * r + 1
        self.mask_window = self.mask_window.to(dtype=q.dtype, device=q.device)

        q = q.transpose(1, 2).reshape(B, D, H, W)
        q = q.unsqueeze(1).expand(-1, T, -1, -1, -1).reshape(-1, D, H, W)
        k = k.transpose(2, 3).reshape(-1, D, H, W)
        # (B*T, D*(2r+1)^2, H*W)
        k_unfold = F.unfold(
            k, kernel_size=K, padding=r
        )  
        k_unfold = k_unfold.view(
            -1, D, K**2, H, W
        )
        q = q.unsqueeze(2)
        # (B*T, K^2, H, W)
        corr = (q * k_unfold).sum(dim=1) / (D ** 0.5)
        corr = corr.view(B, T, K**2, H, W)

        corr_prob = torch.softmax(corr, dim=2) 
        expected_shift = torch.einsum('btkhw,ck->btchw', corr_prob, self.mask_window)

        return corr, expected_shift

class HeatmapFlowDecoder(nn.Module):
    def __init__(self, dim, patch_size, img_size, frame_stack, radius, stride=4, num_points=4):
        super().__init__()
        self.patch_size = patch_size
        self.hp = img_size[0] // patch_size
        self.wp = img_size[1] // patch_size
        self.frame_stack = frame_stack
        self.num_points = num_points
        self.dim = dim
        self.stride = stride

        self.query_proj = nn.Linear(dim, dim)
        self.key_proj = nn.Linear(dim, dim)

        self.local_corr = LocalCorrelation(dim, self.hp, self.wp, radius)

        self.pre_conv = nn.Sequential(
            nn.Conv2d(dim+(frame_stack-1)*(2*radius+1)**2, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        self.upsample_hm = self._make_upsample(256, 256//self.stride)
        self.heatmap_head = nn.Sequential(nn.Conv2d(64, 1, 1), nn.Sigmoid())
        self.point_regressor = nn.Sequential(
            nn.Linear(dim+(frame_stack-1)*(2*radius+1)**2+(frame_stack-1)*2, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 4)
        )

    def _make_upsample(self, in_ch, out_ch):
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.GELU(),
            nn.ConvTranspose2d(128, out_ch, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(out_ch), nn.GELU()
        )

    @torch.no_grad()
    def kmeans_sparse_refine(self, hm, k=4, iters=30, threshold=0.20):
        B, _, H, W = hm.shape
        device = hm.device

        hm_max = F.max_pool2d(hm, kernel_size=3, stride=1, padding=1)
        is_peak = (hm == hm_max) & (hm > threshold)
        hm_score = hm + is_peak.float() * 10.0 
        _, topk_indices = torch.topk(hm_score.view(B, -1), k, dim=1)
        centroids = torch.stack([topk_indices % W, torch.div(topk_indices, W, rounding_mode='floor')], dim=-1).float()
        
        y_range, x_range = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
        pixel_coords = torch.stack([x_range, y_range], dim=-1).view(-1, 2).float() 

        weights = hm.view(B, -1, 1)
        weights = torch.where(weights > threshold, weights, torch.zeros_like(weights))

        for _ in range(iters):
            dist_sq = torch.sum(pixel_coords**2, dim=-1).view(1, -1, 1) + \
                    torch.sum(centroids**2, dim=-1).view(B, 1, k) - \
                    2 * torch.matmul(pixel_coords.view(1, -1, 2), centroids.transpose(1, 2))
            labels = torch.argmin(dist_sq, dim=-1) # (B, N)
            assignment = F.one_hot(labels, num_classes=k).float() # (B, N, k)
            effective_assignment = assignment * weights
            
            sum_w = effective_assignment.sum(dim=1, keepdim=True).transpose(1, 2) + 1e-6
            new_centroids = torch.matmul(effective_assignment.transpose(1, 2), pixel_coords)
            centroids = new_centroids / sum_w
            
        return centroids

    def forward(self, x, gt_coords_lr=None):
            b, tn, d = x.shape
            n = self.hp * self.wp
            t = self.frame_stack

            x_video = rearrange(x, 'b (t n) d -> b t n d', t=t, n=n)
            curr_feat = x_video[:, -1]      # (B, N, D)
            past_feats = x_video[:, :-1]    # (B, T-1, N, D)

            q = self.query_proj(curr_feat)          # (B, N, D)
            k = self.key_proj(past_feats)           # (B, T-1, N, D)
            corr, expected_shift = self.local_corr(q,k)             # (B, T, (2*radius+1)^2, H, W)
            corr_spatial = rearrange(corr, 'b t k2 h w -> b (t k2) h w')
            
            q_spatial = rearrange(curr_feat, 'b (h w) d -> b d h w', h=self.hp, w=self.wp)
            combined_2d = torch.cat([q_spatial, corr_spatial], dim=1) # (B, 2*D, H, W)

            feat_static = self.pre_conv(combined_2d)
            feat_hm = self.upsample_hm(feat_static)
            hm = self.heatmap_head(feat_hm)

            if gt_coords_lr is not None:
                sample_coords = gt_coords_lr.float()
            else:
                sample_coords = self.kmeans_sparse_refine(hm, self.num_points)

            orig_type = combined_2d.dtype
            grid_x = sample_coords[..., 0] / (self.wp*self.stride - 1)
            grid_y = sample_coords[..., 1] / (self.hp*self.stride - 1)
            grid = torch.stack([grid_x, grid_y], dim=-1)
            grid = grid.unsqueeze(2) * 2 - 1
            sampled_feat = F.grid_sample(
                combined_2d.to(torch.float32), grid.to(torch.float32), align_corners=True
            ).squeeze(-1).permute(0, 2, 1) # (B, K, 2D)
            shift_sampled = F.grid_sample(
                rearrange(expected_shift.to(torch.float32), 'b t c h w -> b (t c) h w'), 
                grid.to(torch.float32),
                align_corners=True
            ).squeeze(-1).permute(0, 2, 1)
            point_tokens = torch.cat([sampled_feat, shift_sampled], dim=-1).to(orig_type)

            reg_out = self.point_regressor(point_tokens)
            offset = torch.sigmoid(reg_out[:, :, :2])
            flow = reg_out[:, :, 2:]

            return hm, offset, flow, sample_coords

class FlowTransformer(nn.Module):
    """
    flow video model using a BERT transformer

    dim: int, dimension of the model
    depth: int, number of layers
    heads: int, number of heads
    dim_head: int, dimension of each head
    attn_dropout: float, dropout for attention layers
    ff_dropout: float, dropout for feedforward layers
    """

    def __init__(self,
                 transformer_cfg,
                 flow_cfg,
                 vid_cfg,
                 loss_cfg, 
                 mask_path=None,
                 load_path=None):
        super().__init__()
        self.dim = dim = transformer_cfg.dim
        self.num_flow_points = flow_cfg.num_flow_points
        self.transformer = self._init_transformer(**transformer_cfg)
        self.img_proj_encoder, self.img_decoder = self._init_video_modules(**vid_cfg, dim=dim)
        if isinstance(vid_cfg.img_size, int):
            img_size = (vid_cfg.img_size, vid_cfg.img_size)
        else:
            img_size = (vid_cfg.img_size[0], vid_cfg.img_size[1])
    
        self.stride = flow_cfg.stride
        self.sigma = getattr(flow_cfg, 'sigma', 2.0)
        
        self.decoder = HeatmapFlowDecoder(
            dim, 
            vid_cfg.patch_size, 
            img_size, 
            vid_cfg.frame_stack, 
            flow_cfg.radius,
            flow_cfg.stride,
            self.num_flow_points,
        )
        self.loss = HeatmapFlowLoss(**loss_cfg)

        if mask_path:
            m = torch.load(mask_path, map_location='cpu')
            if isinstance(m, dict) and 'mask' in m:
                m = m['mask']
            m = torch.as_tensor(m).float()
            m = m[None, None]
            m = (m >= 0.5).float()
            self.static_mask = 1.0-m
        else:
            self.static_mask = None

        self._init_weights(self.dim)

        if load_path is not None:
            self.load(load_path)
            print(f"loaded model from {load_path}")

    def _init_transformer(self, dim, dim_head, heads, depth, attn_dropout, ff_dropout):
        transformer = Transformer(
            dim=dim,
            dim_head=dim_head,
            heads=heads,
            depth=depth,
            attn_dropout=attn_dropout,
            ff_dropout=ff_dropout)

        return transformer

    def _init_video_modules(self, dim, img_size, patch_size, frame_stack=1, img_mean=[.5, .5, .5], img_std=[.5, .5, .5]):
        self.img_normalizer = T.Normalize(img_mean, img_std)
        self.img_unnormalizer = ImageUnNormalize(img_mean, img_std)
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        else:
            img_size = (img_size[0], img_size[1])
        self.img_size = img_size
        self.frame_stack = frame_stack
        self.patch_size = patch_size
        img_proj_encoder = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=3,
            embed_dim=dim,
        )
        self.num_img_patches = img_proj_encoder.num_patches
        img_decoder = nn.Linear(dim, 3 * patch_size ** 2, bias=True)

        return img_proj_encoder, img_decoder

    def _init_weights(self, dim):
        """
        initialize weights; freeze all positional embeddings
        """
        self.img_embed = nn.Parameter(torch.randn(1, self.num_img_patches, dim), requires_grad=False)
        self.time_embed = nn.Parameter(torch.randn(1, self.frame_stack, 1, dim), requires_grad=False)
        self.mask_token = nn.Parameter(torch.randn(1, 1, dim))

        time_embed = get_1d_sincos_pos_embed(dim, self.frame_stack)
        time_embed = rearrange(time_embed, 'n d -> () n () d')
        self.time_embed.data.copy_(torch.from_numpy(time_embed))

        num_patches_h, num_patches_w = self.img_size[0] // self.patch_size, self.img_size[1] // self.patch_size
        img_embed = get_2d_sincos_pos_embed(dim, (num_patches_h, num_patches_w))
        img_embed = rearrange(img_embed, 'n d -> () n d')
        self.img_embed.data.copy_(torch.from_numpy(img_embed))

        # print(f"num_track_patches: {self.num_track_patches}, num_img_patches: {num_img_patches}, total: {self.num_track_patches + num_img_patches}")

    def _preprocess_vid(self, vid):
        '''
        vid: (b, t, h, w, c)
        '''
        assert torch.max(vid) >= 2

        vid = vid[:, -self.frame_stack:]
        vid = vid.permute(0, 1, 4, 2, 3)
        target_dtype = self.img_proj_encoder.proj.weight.dtype
        vid = self.img_normalizer(vid.to(target_dtype) / 255.)
        return vid

    def _encode_video(self, vid, p):
        """
        vid: (b, t, c, h, w)
        """
        b,t,_,_,_ = vid.shape
        vid = rearrange(vid, "b t c h w -> (b t) c h w")
        patches = self.img_proj_encoder(vid)  # b*t, n, d
        patches = patches + self.img_embed
        patches = rearrange(patches, "(b t) n d -> b t n d", b=b, t=t)
        patches = patches + self.time_embed
        patches = rearrange(patches, "b t n d -> b (t n) d", b=b, t=t)
        patches = self._mask_patches(patches, p=p)

        return patches

    def _mask_patches(self, patches, p):
        """
        mask patches according to p
        """
        b, n, _ = patches.shape
        mask = torch.rand(b, n, device=patches.device) < p
        masked_patches = patches.clone()
        masked_patches[mask] = self.mask_token
        return masked_patches

    def forward(self, vid, p_img=0.0, coords_gt=None):
        """
        vid: (b, t, c, h, w), which means the past time step t0 - t -> t0
        """
        assert torch.max(vid) <=1.
        patches = self._encode_video(vid, p_img)  # (b, n_image * n_patch, d)
        rec_patches_t = self.transformer(patches)
    
        rec_patches = self.img_decoder(rec_patches_t)  # (b, n_image, 3 * t * patch_size ** 2)
        hm, offset, flow, sample_coords = self.decoder(rec_patches_t, coords_gt)
        return hm, offset, flow, rec_patches, sample_coords

    def reconstruct(self, vid, p_img=0.0):
        """
        vid: (b, t, c, h, w), which means the past time step t0 - t -> t0
        p_emb: (b, e)
        """
        H, W = self.img_size
        assert len(vid.shape) == 5  # b, t, c, h, w normalized
        if hasattr(self, 'static_mask') and self.static_mask is not None:
            self.static_mask = self.static_mask.to(vid.device)
            _vid = vid * self.static_mask
        else:
            _vid = vid
        _vid = self.img_normalizer(_vid)
        hm_pred, offset_pred, flow_pred, _, sample_coords = self.forward(_vid, p_img=p_img)  

        (start_x, start_y), (dx, dy) = self.get_flow_topk(
            hm_pred, offset_pred, flow_pred, sample_coords, self.stride
        )

        # (dx, dy) = (dx, dy)
        full_flow = torch.stack([start_x, start_y, dx, dy], dim=-1)
        flow_pred_imgs = flow_to_purple_gradient_img(full_flow, H, W, thickness=3)
        _vid_last_frame = vid[:,-1]
        
        # permute to (B, H, W, C) to match flow_pred_imgs
        if _vid_last_frame.shape[1] == 3:
             _vid_last_frame = rearrange(_vid_last_frame, 'b c h w -> b h w c')

        mask = torch.any(flow_pred_imgs != 0, dim=-1, keepdim=True) # (B, H, W, 1)

        combined_flow_imgs = torch.where(mask, flow_pred_imgs, _vid_last_frame)
        combined_flow_imgs = rearrange(combined_flow_imgs, 'b h w c -> b c h w')
        return combined_flow_imgs

    def reconstruct_heatmap(self, vid, p_img=0.0):
        """
        vid: (b, t, c, h, w), which means the past time step t0 - t -> t0
        p_emb: (b, e)
        """
        H, W = self.img_size
        assert len(vid.shape) == 5  # b, t, c, h, w normalized
        if hasattr(self, 'static_mask') and self.static_mask is not None:
            self.static_mask = self.static_mask.to(vid.device)
            _vid = vid * self.static_mask
        else:
            _vid = vid
        _vid = self.img_normalizer(_vid)
        hm_pred, offset_pred, flow_pred, _, sample_coords = self.forward(_vid, p_img=p_img)  

        (start_x, start_y), (dx, dy) = self.get_flow_topk(
            hm_pred, offset_pred, flow_pred, sample_coords, self.stride
        )

        # (dx, dy) = (dx, dy)
        full_flow = torch.stack([start_x, start_y, dx, dy], dim=-1)
        flow_pred_imgs = flow_to_purple_gradient_img(full_flow, H, W)
        _vid_last_frame = vid[:,-1]
        
        # permute to (B, H, W, C) to match flow_pred_imgs
        if _vid_last_frame.shape[1] == 3:
             _vid_last_frame = rearrange(_vid_last_frame, 'b c h w -> b h w c')

        mask = torch.any(flow_pred_imgs != 0, dim=-1, keepdim=True) # (B, H, W, 1)

        combined_flow_imgs = torch.where(mask, flow_pred_imgs, _vid_last_frame)
        combined_flow_imgs = rearrange(combined_flow_imgs, 'b h w c -> b c h w')
        return combined_flow_imgs, hm_pred

    def generate_heatmap_gt(self, start_coords, flow_values):
        # start_coords: (B, N, 2)
        # flow_values: (B, N, 2)
        start_coords = start_coords.float()
        flow_values = flow_values.float()

        B, N, _ = start_coords.shape
        Hp, Wp = self.img_size[0] // self.stride, self.img_size[1] // self.stride
        stride = self.stride
        
        ctx_cty = start_coords / stride
        gt_coords_lr = torch.clamp(ctx_cty.long(), 0, Hp - 1)
        gt_offset_vals = ctx_cty - gt_coords_lr.float()
        gt_flow_vals = flow_values.float()
        
        # adaptive sigma
        dist_matrix = torch.cdist(ctx_cty, ctx_cty) # (B, N, N)
        # add diagonal large value
        eye = torch.eye(N, device=start_coords.device).unsqueeze(0) * 1025.0
        dist_matrix = dist_matrix + eye
        min_dist = dist_matrix.min(dim=-1).values # (B, N)
        adaptive_sigma = torch.clamp(min_dist * 0.3, min=1.0, max=self.sigma)
        
        # heatmap
        # grid
        y_range = torch.arange(Hp, device=start_coords.device, dtype=torch.float32)
        x_range = torch.arange(Wp, device=start_coords.device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(y_range, x_range, indexing='ij') # (Hp, Wp)
        
        # broadcast
        grid_x = grid_x.view(1, 1, Hp, Wp)
        grid_y = grid_y.view(1, 1, Hp, Wp)
        
        ctx_int = gt_coords_lr[..., 0].float().view(B, N, 1, 1)
        cty_int = gt_coords_lr[..., 1].float().view(B, N, 1, 1)
        
        dist_sq = (grid_x - ctx_int)**2 + (grid_y - cty_int)**2 # (B, N, Hp, Wp)
        adaptive_sigma = adaptive_sigma.view(B, N, 1, 1)
        
        all_hms = torch.exp(-dist_sq / (2 * adaptive_sigma**2))
        gt_hm, _ = torch.max(all_hms, dim=1, keepdim=True) # (B, 1, Hp, Wp)
        
        return gt_hm, gt_coords_lr, gt_offset_vals, gt_flow_vals

    def forward_loss(
        self, vid, hm_gt=None, offset_gt=None, flow_gt=None, coords_gt=None, 
        coords_begin=None, pixel_flow=None,
        lbd_point=1.0, lbd_img=0.1, p_img=0.0, return_outs=False
    ):
        """
        vid: (b, t, h, w, c)
        flow_gt: (b, n, 4)
        """
        if hm_gt is None:
            assert coords_begin is not None and pixel_flow is not None
            hm_gt, coords_gt, offset_gt, flow_gt = self.generate_heatmap_gt(coords_begin, pixel_flow)

        vid = self._preprocess_vid(vid)
        
        hm_pred, offset_pred, flow_pred, rec_patches, _ = self.forward(
            vid, p_img=p_img, coords_gt=coords_gt)
        
        hm_loss, off_loss, flow_loss = self.loss(
            hm_pred, offset_pred, flow_pred, hm_gt, offset_gt, flow_gt
        )
        full_loss = hm_loss + off_loss + flow_loss
        img_loss = F.mse_loss(rec_patches, self._patchify(vid))
        loss = lbd_point * full_loss + lbd_img * img_loss
        
        ret_dict = {
            "loss": loss.item(),
            "full_loss": full_loss.item(),
            "hm_loss": hm_loss.item(),
            "off_loss": off_loss.item(),
            "flow_loss": flow_loss.item(),
            "img_loss": img_loss.item(),
        }
        
        if return_outs:
            return loss.sum(), ret_dict, (hm_pred, offset_pred, flow_pred, rec_patches)
        return loss.sum(), ret_dict

    def forward_vis(self, vid, hm_gt=None, offset_gt=None, flow_gt=None, coords_gt=None, 
                    coords_begin=None, pixel_flow=None, p_img=0.0):
        """
        visualize 
        vid: (b, t, h, w, c)
        flow_gt: (b, n, 4)
        """
        b = vid.shape[0]
        assert b == 1, "only support the batch size of 1 for visualization"

        if hm_gt is None:
            assert coords_begin is not None and pixel_flow is not None
            hm_gt, coords_gt, offset_gt, flow_gt = self.generate_heatmap_gt(coords_begin, pixel_flow)
        
        H, W = self.img_size
        _vid = vid.clone()
        vid = self._preprocess_vid(vid)
        
        hm_pred, offset_pred, flow_pred, rec_patches, sample_coords = self.forward(
            vid, p_img=p_img, coords_gt=None)

        rec_image = self._unpatchify(rec_patches)

        (start_x, start_y), (dx, dy) = self.get_flow_topk(
            hm_pred, offset_pred, flow_pred, sample_coords, stride=self.stride
        )
        start_x_gt = (coords_gt[..., 0].float() + offset_gt[..., 0].float()) * self.stride
        start_y_gt = (coords_gt[..., 1].float() + offset_gt[..., 1].float()) * self.stride
        dx_gt = flow_gt[..., 0].float()
        dy_gt = flow_gt[..., 1].float()

        # place them side by side
        combined_hm = torch.cat([hm_pred[0, 0], hm_gt[0, 0]], dim=-1)
        combined_hm = combined_hm.detach().cpu().float().numpy()
        combined_hm = np.clip(combined_hm * 255, 0, 255).astype(np.uint8)
        combined_hm = cv2.applyColorMap(combined_hm, cv2.COLORMAP_JET)
        combined_hm = cv2.cvtColor(combined_hm, cv2.COLOR_BGR2RGB)
        
        combined_image = torch.cat([vid[:, -1], rec_image[:, -1]], dim=-1)
        combined_image = self.img_unnormalizer(combined_image) * 255
        combined_image = torch.clamp(combined_image, 0, 255)
        combined_image = rearrange(combined_image, '1 c h w -> h w c')

        pre_flow = torch.stack([start_x, start_y, dx, dy], dim=-1)
        gt_flow = torch.stack([start_x_gt, start_y_gt, dx_gt, dy_gt], dim=-1)
        flow_pred_img = flow_to_purple_gradient_img(pre_flow, H, W) * 255
        flow_gt_img = flow_to_purple_gradient_img(gt_flow, H, W) * 255
        combined_flow_img = torch.cat([flow_gt_img, flow_pred_img], dim=-2)

        _vid_last_frame = torch.cat([_vid[:,-1], _vid[:,-1]], dim=-2)
        combined_flow_img = _vid_last_frame * .25 + combined_flow_img * .75

        ret_dict = {
            "combined_hm": combined_hm,
            "combined_image": combined_image.cpu().numpy().astype(np.uint8),
            "combined_flow_img": combined_flow_img.cpu().numpy().astype(np.uint8),
        }        
        return ret_dict

    @torch.no_grad()
    def get_flow_topk(self, hm, offset, flow, sample_coords, stride=4):
        # HACK: stride is fixed
        # (B, K)
        x_idx = sample_coords[..., 0]
        y_idx = sample_coords[..., 1]
        ox = offset[..., 0]
        oy = offset[..., 1]
        dx = flow[..., 0]
        dy = flow[..., 1]
        start_x = (x_idx.float() + ox) * stride
        start_y = (y_idx.float() + oy) * stride

        return (start_x, start_y), (dx, dy)

    def _patchify(self, imgs):
        """
        imgs: (N, T, 3, H, W)
        x: (N, L, patch_size**2 * 3)
        """
        N, T, C, img_H, img_W = imgs.shape
        p = self.img_proj_encoder.patch_size[0]
        assert img_H % p == 0 and img_W % p == 0, "_patchify shape wrong"

        h = img_H // p
        w = img_W // p
        x = imgs.reshape(shape=(imgs.shape[0], T, C, h, p, w, p))
        x = rearrange(x, "n t c h p w q -> n t h w p q c")
        x = rearrange(x, "n t h w p q c -> n (t h w) (p q c)")
        return x

    def _unpatchify(self, x):
        """
        x: (N, L, patch_size**2 * 3)
        imgs: (N, T, 3, H, W)
        """
        p = self.img_proj_encoder.patch_size[0]
        t = self.frame_stack
        h = self.img_size[0] // p
        w = self.img_size[1] // p
        assert h * w * t == x.shape[1], "_unpatchify shape wrong"

        x = rearrange(x, "n (t h w) (p q c) -> n t h w p q c", h=h, w=w, p=p, q=p, t=t, c=3)
        x = rearrange(x, "n t h w p q c -> n t c h p w q")
        imgs = rearrange(x, "n t c h p w q -> n t c (h p) (w q)")
        return imgs

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.load_state_dict(torch.load(path, map_location="cpu"))
