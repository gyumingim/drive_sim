"""Geometry check of the BEV lifting: lift raw RGB of the 6 cameras at ground height -> should be a top-down road map."""
import numpy as np, torch, torch.nn.functional as F, math
from PIL import Image
import sim_snapshot as sim, render as R, model as M
torch.set_num_threads(2)
w = sim.World(3)
for _ in range(60): w.step(sim.expert_plan(w))
imgs, _ = R.render_world(w)
g, m = M.lift_grid()
x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255
Z = len(M.HEIGHTS); NL = M.NL
s = F.grid_sample(x, g, align_corners=False).view(6, 3, Z, NL, NL)[:, :, 0]   # height 0.15
mk = m[:, 0][:, None]
bev = (s * mk).sum(0) / mk.sum(0).clamp(min=1)
im = (bev.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
# overlay GT car centers (red) in ego frame
ex, ey, eyaw = R.ego_pose(w); c, s_ = math.cos(eyaw), math.sin(eyaw)
for cc in w.cars:
    dx, dy = cc['p'][0] - ex, cc['p'][1] - ey; xx, yy = c*dx + s_*dy, -s_*dx + c*dy
    i, j = int((M.BEV_R - xx) / M.LIFT_CELL), int((M.BEV_R - yy) / M.LIFT_CELL)
    if 0 <= i < NL and 0 <= j < NL: im[max(i-1,0):i+2, max(j-1,0):j+2] = [255, 0, 0]
Image.fromarray(im).resize((480, 480), Image.NEAREST).save('samples/lift_check_rgb_ground.png')
print('coverage frac', float((m.sum(0)[0] > 0).float().mean()))
