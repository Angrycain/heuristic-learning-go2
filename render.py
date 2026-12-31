"""Offline comparison film, reconstructed from sampled MuJoCo poses.

python render.py demo.json demo.mp4

Requires ffmpeg with libx264. The illustrated shell is decorative. Every link
uses the recorded joint angles and the model's forward kinematics. No OpenGL,
motion interpolation, physics resimulation or controller calls are involved.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import arena

W, H, FPS = 1080, 1350, 25
TOP, ROW, CAP = 178, 472, 100
FIELD = ROW - CAP
AA = 2
INK = "#111f2f"
PAPER = "#fafbf9"
SOFT = "#516273"
WARM = "#c8431e"
COOL = "#0066c9"
YELLOW = "#ffcf53"
MINT = "#78e4b1"


@lru_cache(maxsize=None)
def face(size, bold=True):
    choices = [
        ("/System/Library/Fonts/Avenir Next.ttc", 0 if bold else 5),
        ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", 0),
        ("arialbd.ttf" if bold else "arial.ttf", 0),
    ]
    for file, index in choices:
        try:
            return ImageFont.truetype(file, size=size, index=index)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def label(draw, x, y, text, size, color=INK, anchor="lm", bold=True, limit=None):
    font = face(size, bold)
    while limit and font.getlength(text) > limit and size > 12:
        size -= 1
        font = face(size, bold)
    draw.text((x, y), text, fill=color, anchor=anchor, font=font)


def solid(outline, width, y, color, axis_x=False):
    """Convex extrusion of a counterclockwise X-Z outline, dimensions in mm."""
    n = len(outline)
    pts = np.array([(a, y + side * width / 2, b)
                    for side in (-1, 1) for a, b in outline]) / 1000
    if axis_x:
        pts[:, :2] = pts[:, [1, 0]]
        pts[:, 1] *= -1
    faces = [tuple(range(n)), tuple(reversed(range(n, n*2)))]
    for i in range(n):
        j = (i+1) % n
        faces.append((j, i, i+n, j+n))
    xyz = pts[[list(f[:3]) for f in faces]]
    normals = np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return pts, faces, normals, np.array(color)


def disk(x, z, r, length, y, color, axis_x=False):
    angles = np.arange(16) * np.pi / 8
    return solid(list(zip(x + r*np.cos(angles), z + r*np.sin(angles))),
                 length, y, color, axis_x)


def shell(accent):
    """Original low-poly casings around the Go2 link frames."""
    light = (211, 223, 226)
    silver = (139, 157, 166)
    dark = (42, 55, 68)
    tire = (18, 28, 41)
    body = [
        solid([(-237,-31), (-186,-66), (206,-66), (281,-28),
               (283,26), (239,61), (-205,61), (-237,28)], 114, 0, dark),
        solid([(-249,5), (240,5), (265,37), (199,76), (-202,76),
               (-249,41)], 134, 0, light),
        *[solid([(-158,23), (134,23), (160,49), (-133,49)], 3, y, accent)
          for y in (-68, 68)],
        solid([(-141,77), (81,77), (75,84), (-125,84)], 78, 0, dark),
        solid([(254,-49), (298,-30), (298,29), (263,40),
               (251,20)], 102, 0, tire),
        disk(0,-3,32,13,301,dark,True),
        disk(0,-3,18,6,309,(98,222,226),True),
    ]
    parts = {"base": body}
    for prefix in arena.LEGS:
        side = 1 if prefix[1] == "L" else -1
        parts[prefix+"_hip"] = [
            disk(0,0,53,80,side*40,dark),
            disk(0,0,47,21,side*62,silver),
        ]
        parts[prefix+"_thigh"] = [
            solid([(-32,-31), (-22,-205), (15,-218), (32,-39),
                   (28,0), (-23,0)], 42, 0, dark),
            solid([(-28,-23), (-17,-161), (9,-188), (25,-58),
                   (23,-22)], 4, side*23, light),
            disk(0,0,48,58,0,tire),
            disk(0,0,39,8,side*32,light),
            disk(0,0,26,8,side*37,accent),
            disk(0,0,12,5,side*42,dark),
            disk(0,-213,26,44,0,dark),
            disk(0,-213,18,6,side*24,silver),
            disk(0,-213,10,6,side*28,tire),
        ]
        parts[prefix+"_calf"] = [
            solid([(-14,-11), (-10,-192), (10,-208), (26,-96),
                   (17,-12)], 22, 0, dark),
            solid([(-8,-39), (1,-146), (14,-109), (14,-47)], 24, 0, silver),
            disk(-2,-213,23,36,0,tire),
        ]
    return parts


class Field:
    """One common orthographic camera, sized from both recordings."""
    def __init__(self, xy, goal, radius):
        az, el = np.radians([12, 29])
        c, s, u, v = np.cos(az), np.sin(az), np.cos(el), np.sin(el)
        self.view = np.array([[c, s, 0], [s*v, -c*v, -u], [s*u, -c*u, v]])
        bounds = np.vstack((xy, (0, 0), goal)) @ self.view[:2, :2].T
        lo, hi = bounds.min(axis=0), bounds.max(axis=0)
        lo -= (.44, .57)
        hi += (.44, .24)
        self.zoom = min((W-70, FIELD-36)/(hi-lo))
        self.origin = np.array([W, FIELD])/2 - self.zoom * (hi+lo)/2
        self.floor = Image.new("RGB", (W*AA, FIELD*AA), PAPER)
        self.grid(goal, radius)

    def project(self, xy):
        return (self.origin + self.zoom * (np.asarray(xy) @ self.view[:2, :2].T))*AA

    def grid(self, goal, radius):
        draw = ImageDraw.Draw(self.floor)
        # Fade in the grid from the horizon. Major lines are one metre apart.
        for y in range(FIELD*AA):
            t = y / (FIELD*AA)
            color = tuple(round(a-t*b) for a,b in zip((250,251,249),(25,20,15)))
            draw.line((0,y,W*AA,y), fill=color)
        for i in range(-24, 35):
            value = i/4
            color = "#c9d4d8" if i%4 == 0 else "#dce3e3"
            for line in ([(value,-6),(value,6)], [(-6,value),(9,value)]):
                draw.line(self.project(line).flatten().tolist(), fill=color, width=AA)
        for x in np.arange(-.45,goal[0]+.4,.11):
            draw.line(self.project([(x,0), (x+.055,0)]).flatten().tolist(),
                      fill="#8ca1aa", width=3*AA)
        for x in range(3):
            u, v = self.project([x,0])
            draw.line((u,v-8*AA,u,v+8*AA), fill=SOFT, width=2*AA)
            label(draw, u, min(FIELD-23, v/AA+57)*AA, f"{x} m", 24*AA, SOFT, "mm")
        for r, color, line in ((radius, "#bde9d7","#00805c"), (radius*.57,None,"#36a485"),
                               (.021,"#006f53",None)):
            u, v = self.project(goal)
            a, b = r*self.zoom*AA, r*self.zoom*AA*(-self.view[1,1])/self.view[0,0]
            draw.ellipse((u-a,v-b,u+a,v+b), fill=color, outline=line, width=3*AA)

    def robot(self, draw, data, parts):
        light = np.array((.18, -.46, .87))
        layers = []
        for name, solids in parts.items():
            body = data.body(name)
            rot = body.xmat.reshape(3,3)
            camera = self.view @ rot
            eye, sun = camera[2], light @ rot
            location = self.view @ body.xpos
            for points, faces, normals, color in solids:
                world = points @ camera.T + location
                xy = ((world[:, :2] * self.zoom + self.origin) * AA).tolist()
                visible = np.flatnonzero(normals @ eye > .00001)
                surface = (.65+.44*np.maximum(0, normals @ sun))[:,None]*color
                colors = np.clip(surface, 0, 255).astype(int).tolist()
                polys = [([tuple(xy[j]) for j in faces[i]], tuple(colors[i])) for i in visible]
                layers.append((world[:,2].mean(), polys))
        for _, polys in sorted(layers, key=lambda item: item[0]):
            for pts, color in polys:
                draw.polygon(pts, fill=color)

    def render(self, data, parts, path, color, push):
        image = self.floor.copy()
        draw = ImageDraw.Draw(image, "RGBA")
        base = data.qpos[:3]
        # Ground shadow and feet follow the actual world transforms.
        u, v = self.project(base[:2])
        for x, y, alpha in ((.36,.115,11),(.30,.079,18),(.26,.055,17)):
            a, b = x*self.zoom*AA, y*self.zoom*AA
            draw.ellipse((u-a,v-b,u+a,v+b), fill=(19,42,59,alpha))
        for name in arena.LEGS:
            x,y,z = data.geom(name).xpos
            a,b = self.project((x,y))
            r = .043*self.zoom*AA
            draw.ellipse((a-r,b-r*.46,a+r,b+r*.46),
                         fill=(16,26,31,max(0,int(115-850*z))))
        if len(path)>1:
            draw.line(path.flatten().tolist(), fill="#ffffff", width=9*AA, joint="curve")
            draw.line(path.flatten().tolist(), fill=color, width=5*AA, joint="curve")
        r = 7*AA
        draw.ellipse((u-r,v-r,u+r,v+r), fill=color, outline="white", width=2*AA)
        self.robot(draw, data, parts)
        if push:
            # Arrow represents world +/-Y in this camera. It is visible only during the pulse.
            center = self.origin + self.zoom*(self.view[:2] @ base)
            direction = self.view[:2,1]*np.sign(push)
            direction /= np.linalg.norm(direction)
            n = np.array((-direction[1],direction[0]))
            tip = center + 12*direction
            line = [(tip-a*direction+b*n)*AA for a,b in
                    [(0,0),(31,29),(31,12),(114,12),(114,-12),(31,-12),(31,-29)]]
            draw.polygon([tuple(pt) for pt in line], fill=YELLOW, outline=INK, width=3*AA)
        return image.resize((W, FIELD), Image.Resampling.BILINEAR)

class Film:
    """Draw a paired run from the JSON trace, always at real simulation speed."""
    def __init__(self, record):
        self.key = record
        self.goal = np.array(record["goal"])
        self.trials = [record["baseline"],record["final"]]
        self.frames = [np.asarray(t["frames"], dtype=float) for t in self.trials]
        if any(f.shape != (501,19) or not np.isfinite(f).all() for f in self.frames):
            raise ValueError("Expected two complete 10 s, 50 Hz pose recordings")
        if record["dt"] != .02:
            raise ValueError("Expected 20 ms between recorded poses")
        self.model = arena.make_model(arena.draw(record["seed"]))
        self.data = mujoco.MjData(self.model)
        self.camera = Field(np.vstack([f[:,:2] for f in self.frames]),
                            self.goal, record["radius"])
        self.paths = [self.camera.project(f[:,:2]) for f in self.frames]
        self.skins = [shell((250,94,34)), shell((35,144,245))]
        self.background = Image.new("RGB", (W, H), INK)
        draw = ImageDraw.Draw(self.background)
        draw.rectangle((48,34,62,57), fill=MINT)
        label(draw, 79,48,"GO2   /   MUJOCO",29,PAPER)
        label(draw, 527,48,f"Seed {record['seed']}",25,"#c4ced9","mm",False,limit=318)
        label(draw,W-48,48,"SIMULATION ONLY",29,MINT,"rm")
        label(draw,44,114,"Walk 2 m and stop",64,PAPER,limit=715)
        for index, (color, version, name) in enumerate([
                (WARM, "V0", "Baseline"),
                (COOL, str(self.trials[1].get("version", "B")), "Feedback")]):
            top = TOP + ROW*index
            draw.rectangle((0,top,W,top+CAP), fill=PAPER)
            draw.rounded_rectangle((48,top+23,130,top+80),radius=10, fill=color)
            label(draw,89,top+53,version,32,"white","mm",limit=70)
            label(draw,151,top+53,name,44,limit=300)
            label(draw,806,top+55,"to goal",28,SOFT,"rm",False)
        start = TOP+ROW*2
        force = self.key["push_N"]
        side = "left" if force > 0 else "right"
        duration = round(record["push_dur"]*1000)
        label(draw,48,start+44,"PUSH",29,YELLOW)
        label(draw,156,start+44, f"{abs(force):.1f} N {side}  /  {duration} ms",31,PAPER)
        label(draw,W-48,start+44,"HOLD   1 s",29,MINT,"rm")
        label(draw,W/2,H-40,
              f"Final second     ≤ {record['radius']*100:.0f} cm    /    ≤ 12° yaw    /    ≤ 0.10 m/s",
              30,PAPER,"mm",limit=W-80)
        for sec in range(0,11,2):
            x = 54 + (W-108)*sec/10
            label(draw,x,start+135, f"{sec} s",24,"#c4ced9","mm",False)

    def frame(self, k):
        record = self.key
        t = k*record["dt"]
        active = record["push_t"] <= t < record["push_t"] + record["push_dur"]
        image = self.background.copy()
        draw = ImageDraw.Draw(image)
        label(draw,W-48,115,f"{t:.2f} s",55,YELLOW if active else PAPER,"rm")
        for i, color in enumerate([WARM, COOL]):
            top = TOP+ROW*i
            self.data.qpos[:] = self.frames[i][k]
            mujoco.mj_fwdPosition(self.model,self.data)
            field = self.camera.render(self.data, self.skins[i],
                                       self.paths[i][:k+1], color, record["push_N"] if active else 0)
            image.paste(field, (0,top+CAP))
            dist = np.linalg.norm(self.data.qpos[:2]-self.goal)
            label(draw,W-46,top+52,f"{dist:.2f} m",47,color,"rm",limit=210)
            if k == len(self.frames[i])-1:
                ok = self.trials[i]["ok"]
                fill = "#007457" if ok else "#a9321d"
                draw.rounded_rectangle((454,top+23,606,top+80), radius=10, fill=fill)
                label(draw,530,top+54,"PASS" if ok else "FAIL",33,"white","mm")
        y = TOP+ROW*2 + 93
        width = W-108
        dot, mark = 54+width*t/10, 54+width*record["push_t"]/10
        draw.line((54,y,W-54,y), fill="#556778", width=10)
        draw.line((54+.9*width,y,W-54,y), fill="#34866d", width=10)
        draw.line((54,y,dot,y), fill=PAPER, width=10)
        draw.rectangle((mark,y-16,mark+width*record["push_dur"]/10,y+16),fill=YELLOW)
        draw.ellipse((dot-12,y-12,dot+12,y+12), fill=YELLOW if active else MINT)
        return image


def encode(film, path):
    # Use a temporary output so that partial renders never replace a finished movie.
    with tempfile.TemporaryDirectory() as directory:
        movie = Path(directory) / "preview.mp4"
        command = ["ffmpeg","-hide_banner","-loglevel","error","-f","rawvideo",
                   "-video_size",f"{W}x{H}","-pixel_format","rgb24","-framerate",str(FPS),
                   "-i","-","-an","-c:v","libx264","-preset","veryfast","-crf","17",
                   "-pix_fmt","yuv420p","-movflags","+faststart",str(movie)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            with proc.stdin:
                # Drop every other sample to go from 50 Hz to 25 fps. Hold the
                # actual t=10.00 pose with the evaluator's verdicts for 2 s.
                for k in range(0,500,2):
                    proc.stdin.write(film.frame(k).tobytes())
                end = film.frame(500).tobytes()
                for _ in range(2*FPS):
                    proc.stdin.write(end)
            if proc.wait():
                raise RuntimeError("ffmpeg encoding failed")
        shutil.copyfile(movie, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    encode(Film(json.loads(args.record.read_text(encoding="utf-8"))),args.output)


if __name__ == "__main__":
    main()
