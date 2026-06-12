import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
import matplotlib.pyplot as plt
from matplotlib import cm
import cv2


class ImageUnNormalize(torch.nn.Module):
    def __init__(self, mean, std):
        super(ImageUnNormalize, self).__init__()
        self.mean = torch.as_tensor(mean)
        self.std = torch.as_tensor(std)
        if self.mean.ndim == 1:
            self.mean = self.mean.view(-1, 1, 1)
        if self.std.ndim == 1:
            self.std = self.std.view(-1, 1, 1)

    def forward(self, tensor):
        self.mean = self.mean.to(tensor.device)
        self.std = self.std.to(tensor.device)
        return tensor * self.std + self.mean


def get_track_displacement(tracks):
    """
    track: (B, T, N, 2)
    return: (B, N)

    caluculate the displacement of each track by taking the magnitude of the
    difference between each timestep, then summing over the timesteps.
    """
    b, t, c, n = tracks.shape
    diff_tracks = torch.diff(tracks, dim=1)
    mag_tracks = torch.norm(diff_tracks, dim=-1)
    disp_tracks = torch.sum(mag_tracks, dim=1)
    return disp_tracks


def sample_grid(n, device="cuda", dtype=torch.float32, left=(0.1, 0.1), right=(0.9, 0.9)):
    # sample nxn points as a grid
    u = torch.linspace(left[0], right[0], n, device=device, dtype=dtype)
    v = torch.linspace(left[1], right[1], n, device=device, dtype=dtype)
    u, v = torch.meshgrid(u, v)
    u = u.reshape(-1)
    v = v.reshape(-1)
    points = torch.stack([u, v], dim=-1)
    return points


def sample_double_grid(n, device="cuda", dtype=torch.float32,):
    points1 = sample_grid(n, device, dtype, left=(0.05, 0.05), right=(0.85, 0.85))
    points2 = sample_grid(n, device, dtype, left=(0.15, 0.15), right=(0.95, 0.95))
    points = torch.cat([points1, points2], dim=0)
    return points


def sample_tracks_nearest_to_grids(tracks, vis, num_samples):
    """
    Sample the tracks whose first points are nearest to the grids
    Args:
        tracks: (track_len n 2)
        vis: (track_len n)
        num_samples: number of tracks to sample
    Returns:
        (track_len num_samples 2)
    """
    assert num_samples == 32
    reference_grid_points = sample_double_grid(n=4, device="cpu")  # (32, 2)

    first_points = tracks[0]  # (n, 2)
    dist = torch.norm(first_points[:, None, :] - reference_grid_points[None, :, :], dim=-1)  # (n, 32)
    nearest_idx = torch.argmin(dist, dim=0)  # (32,)
    nearest_tracks = tracks[:, nearest_idx, :]  # (track_len, 32, 2)
    nearest_vis = vis[:, nearest_idx]  # (track_len, 32)
    return nearest_tracks, nearest_vis


def sample_tracks(tracks, num_samples=16, uniform_ratio=0.25, vis=None, motion=False, h=None):
    """
    tracks: (T, N, 2)
    num_samples: int, number of samples to take
    uniform_ratio: float, ratio of samples to take uniformly vs. according to displacement
    return: (T, num_samples, 2)

    sample num_samples tracks from the tracks tensor, using both uniform sampling and sampling according
    to the track displacement.
    """

    t, n, c = tracks.shape

    if motion:
        mask = (tracks > 0) & (tracks < h)
        mask = mask.all(dim=-1) # if any of u, v is out of bounds, then it's false
        mask = mask.all(dim=0) # if any of the points in the track is out of bounds, then it's false

        mask = repeat(mask, 'n -> t n', t=t)
        tracks = tracks[mask]
        tracks = tracks.reshape(t, -1, c)

        if vis is not None:
            t, n = vis.shape
            vis = vis[mask]
            vis = vis.reshape(t, -1)

    num_uniform = int(num_samples * uniform_ratio)
    num_disp = num_samples - num_uniform

    uniform_idx = torch.randint(0, n, (num_uniform,))

    if num_disp == 0:
        idx = uniform_idx
    else:
        disp = get_track_displacement(tracks[None])[0]
        threshold = disp.min() + (disp.max() - disp.min()) * 0.1
        disp[disp < threshold] = 0
        disp[disp >= threshold] = 1
        disp_idx = torch.multinomial(disp, num_disp, replacement=True)

        idx = torch.cat([uniform_idx, disp_idx], dim=-1)

    sampled_tracks = tracks[:, idx]
    if vis is not None:
        t, n = vis.shape
        sampled_vis = vis[:, idx]

        return sampled_tracks, sampled_vis

    return sampled_tracks

def sample_tracks_visible_first(tracks, vis, num_samples=16):
    """
    Only sample points which are visible on the initial frame
    tracks: (T, N, 2)
    vis: (T, N)
    num_samples: int, number of samples to take
    return: (T, num_samples, 2)

    sample num_samples tracks from the tracks tensor, using both uniform sampling and sampling according
    to the track displacement.
    """
    t, n, c = tracks.shape

    vis_idx = torch.where(vis[0] >0)[0]

    idx = torch.randint(0, len(vis_idx), (num_samples,))

    sampled_tracks = tracks[:, vis_idx[idx]]
    sampled_vis = vis[:, vis_idx[idx]]
    return sampled_tracks, sampled_vis


def tracks_to_binary_img(tracks, img_size):
    """
    tracks: (B, T, N, 2), where each track is a sequence of (u, v) coordinates; u is width, v is height
    return: (B, T, C, H, W)
    """
    from einops import repeat
    B, T, N, C = tracks.shape
    generation_size = 128
    H, W = generation_size, generation_size

    tracks = tracks * generation_size
    u, v = tracks[:, :, :, 0].long(), tracks[:, :, :, 1].long()
    u = torch.clamp(u, 0, W - 1)
    v = torch.clamp(v, 0, H - 1)
    uv = u + v * W

    img = torch.zeros(B, T, H * W).to(tracks.device)
    img = img.scatter(2, uv, 1).view(B, T, H, W)

    # img size is b x t x h x w
    img = repeat(img, 'b t h w -> (b t) h w')[:, None, :, :]
    import torch.nn.functional as F
    # Generate 5x5 gaussian kernel
    kernel = [[0.003765, 0.015019, 0.023792, 0.015019, 0.003765],
              [0.015019, 0.059912, 0.094907, 0.059912, 0.015019],
              [0.023792, 0.094907, 0.150342, 0.094907, 0.023792],
              [0.015019, 0.059912, 0.094907, 0.059912, 0.015019],
              [0.003765, 0.015019, 0.023792, 0.015019, 0.003765]]
    kernel /= np.max(kernel)
    kernel = torch.FloatTensor(kernel)[None, None, :, :].to(tracks.device)
    img = F.conv2d(img, kernel, padding=2)[:, 0, :, :]
    img = rearrange(img, '(b t) h w -> b t h w', b=B)
    if generation_size != img_size:
        img = F.interpolate(img, size=(img_size, img_size), mode="bicubic")
    img = torch.clamp(img, 0, 1)
    img = torch.where(img < 0.05, torch.tensor(0.0), img)

    img = repeat(img, 'b t h w -> b t c h w', c=3)

    assert torch.max(img) <= 1
    return img

def flow_to_img(flow, height, width):
    """
    flow: (n, 4) - [start_x, start_y, delta_x, delta_y]
    """
    n, _ = flow.shape
    # create blank image
    img = torch.zeros((height, width, 3), device=flow.device)
    
    # extract start points and deltas
    start_points = flow[:, :2]  # (n, 2) - [start_x, start_y]
    deltas = flow[:, 2:]        # (n, 2) - [delta_x, delta_y]
    
    # scale to image coordinates
    start_scaled = start_points.clone()
    start_scaled[:, 0] = start_scaled[:, 0] * width   # start_x
    start_scaled[:, 1] = start_scaled[:, 1] * height  # start_y
    
    delta_scaled = deltas.clone()
    delta_scaled[:, 0] = delta_scaled[:, 0] * width   # delta_x
    delta_scaled[:, 1] = delta_scaled[:, 1] * height  # delta_y
    
    # calculate end points
    end_scaled = start_scaled + delta_scaled
    
    # convert to integer coordinates
    start_coords = start_scaled.long()
    end_coords = end_scaled.long()
    
    # clamp coordinates to image bounds
    start_coords[:, 0] = torch.clamp(start_coords[:, 0], 0, width-1)
    start_coords[:, 1] = torch.clamp(start_coords[:, 1], 0, height-1)
    end_coords[:, 0] = torch.clamp(end_coords[:, 0], 0, width-1)
    end_coords[:, 1] = torch.clamp(end_coords[:, 1], 0, height-1)
    
    # draw arrows for each flow vector
    for i in range(n):
        color = plt.cm.jet(i / n)[:3]
        color_tensor = torch.tensor(color, device=flow.device)
        
        start_x, start_y = start_coords[i]
        end_x, end_y = end_coords[i]
        
        # draw line from start to end using Bresenham's algorithm
        _draw_line(img, start_x, start_y, end_x, end_y, color_tensor)
        
        # draw arrow head at the end point
        _draw_arrow_head(img, start_x, start_y, end_x, end_y, color_tensor)
    
    img = img * 255
    return img

def _draw_line(img, x0, y0, x1, y1, color):
    """
    Draw a line using Bresenham's algorithm
    img: (3, H, W)
    """
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    
    x, y = x0, y0
    while True:
        # Set pixel
        if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
            img[y, x] = color
        
        if x == x1 and y == y1:
            break
            
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy

def _draw_arrow_head(img, start_x, start_y, end_x, end_y, color):
    """
    Draw arrow head at the end point
    img: (3, H, W)
    """
    start_x, start_y, end_x, end_y = int(start_x), int(start_y), int(end_x), int(end_y)
    
    # Calculate arrow direction
    dx = end_x - start_x
    dy = end_y - start_y
    length = max(1, int((dx**2 + dy**2)**0.5))
    
    if length > 5:  # Only draw arrow head if line is long enough
        # Normalize direction
        dx_norm = dx / length
        dy_norm = dy / length
        
        # Arrow head size
        head_length = min(5, length // 3)
        
        # Calculate arrow head points
        head_x1 = int(end_x - head_length * dx_norm + head_length * 0.5 * dy_norm)
        head_y1 = int(end_y - head_length * dy_norm - head_length * 0.5 * dx_norm)
        head_x2 = int(end_x - head_length * dx_norm - head_length * 0.5 * dy_norm)
        head_y2 = int(end_y - head_length * dy_norm + head_length * 0.5 * dx_norm)
        
        # Draw arrow head lines
        _draw_line(img, end_x, end_y, head_x1, head_y1, color)
        _draw_line(img, end_x, end_y, head_x2, head_y2, color)

def _bresenham_points(x0, y0, x1, y1):
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    x, y = x0, y0
    pts = []
    while True:
        pts.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
    return pts

def _draw_gradient_line(img, x0, y0, x1, y1, start_color, end_color, thickness=1):
    pts = _bresenham_points(x0, y0, x1, y1)
    L = len(pts)
    H, W, _ = img.shape
    half_thick = thickness // 2

    for i, (x, y) in enumerate(pts):
        if 0 <= x < W and 0 <= y < H:
            if L > 1:
                t = i / (L - 1)
            else:
                t = 0.0
            color = start_color * (1.0 - t) + end_color * t

            if thickness == 1:
                img[y, x] = color
            else:
                y_min = max(0, y - half_thick)
                y_max = min(H, y + half_thick + 1)
                x_min = max(0, x - half_thick)
                x_max = min(W, x + half_thick + 1)
                img[y_min:y_max, x_min:x_max] = color

def flow_to_purple_gradient_img(flow, height, width, thickness=1):
    # flow: (B, N, 4)
    if flow.ndim == 2:
        flow = flow.unsqueeze(0)
        
    B, n, _ = flow.shape
    imgs = torch.zeros((B, height, width, 3), device=flow.device)
    
    start_color = torch.tensor([0.29, 0.0, 0.51], device=flow.device)
    end_color = torch.tensor([0.93, 0.79, 1.0], device=flow.device)
    
    for b in range(B):
        batch_flow = flow[b]
        img = imgs[b]
        
        start_points = batch_flow[:, :2]
        deltas = batch_flow[:, 2:]
        
        start_scaled = start_points
        delta_scaled = deltas
        
        end_scaled = start_scaled + delta_scaled
        
        start_coords = start_scaled.long()
        end_coords = end_scaled.long()
        
        start_coords[:, 0] = torch.clamp(start_coords[:, 0], 0, width - 1)
        start_coords[:, 1] = torch.clamp(start_coords[:, 1], 0, height - 1)
        end_coords[:, 0] = torch.clamp(end_coords[:, 0], 0, width - 1)
        end_coords[:, 1] = torch.clamp(end_coords[:, 1], 0, height - 1)
        
        for i in range(n):
            sx, sy = int(start_coords[i, 0].item()), int(start_coords[i, 1].item())
            ex, ey = int(end_coords[i, 0].item()), int(end_coords[i, 1].item())
            _draw_gradient_line(img, sx, sy, ex, ey, start_color, end_color, thickness=thickness)
            
    return imgs
