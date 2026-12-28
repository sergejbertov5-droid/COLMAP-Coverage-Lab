#!/usr/bin/env python3
"""Read-only, bounded COLMAP sparse-track support audit for triangle meshes.

It estimates proximity to reprojected, geometrically diverse sparse tracks.
It is NOT a multi-view stereo reconstruction or a proof of surface accuracy.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import math
import random
import struct
from pathlib import Path
from typing import Iterator

import numpy as np
from scipy.spatial import cKDTree

MAX_INPUT = 256 * 1024 * 1024
MAX_VERTICES = 2_500_000
MAX_FACES = 2_500_000
MAX_IMAGES = 12_000
MAX_OBS = 2_000_000
MAX_POINT_COUNT = 3_000_000
SUPPORTED = {
    "SIMPLE_PINHOLE": 3,
    "PINHOLE": 4,
    "SIMPLE_RADIAL": 4,
    "RADIAL": 5,
    "OPENCV": 8,
}
# COLMAP binary model IDs/parameter counts. Unsupported projection is
# deliberately ignored, not misinterpreted as pinhole. Unknown binary IDs
# require COLMAP's official text conversion, as record width is not known.
MODELS = {
    0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5),
    4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12), 7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4), 9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


@dataclasses.dataclass
class Camera:
    model: str
    w: int
    h: int
    p: tuple[float, ...]

    def validate(self):
        if self.w <= 0 or self.h <= 0 or not np.isfinite(self.p).all():
            raise ValueError("Invalid camera parameters")
        if self.model in SUPPORTED:
            if len(self.p) != SUPPORTED[self.model] or self.p[0] <= 0:
                raise ValueError("Invalid supported camera intrinsics")
            if self.model in ("PINHOLE", "OPENCV") and self.p[1] <= 0:
                raise ValueError("Non-positive focal length")


@dataclasses.dataclass
class Image:
    camera_id: int
    R: np.ndarray
    t: np.ndarray
    name: str
    xy: np.ndarray
    ids: np.ndarray

    @property
    def center(self):
        return -self.R.T @ self.t


@dataclasses.dataclass
class Point:
    pid: int
    xyz: np.ndarray
    observations: list[tuple[int, int]]


def bounded(path: Path):
    if not path.is_file():
        raise ValueError(f"Missing input: {path.name}")
    if path.stat().st_size > MAX_INPUT:
        raise ValueError(f"{path.name} exceeds {MAX_INPUT // (1024*1024)} MiB; use a smaller published/exported model")
    return path


def quat_matrix(q):
    q = np.asarray(q, dtype=float)
    n = float(np.linalg.norm(q))
    if not np.isfinite(n) or n < 1e-12:
        raise ValueError("Invalid camera pose quaternion")
    w, x, y, z = q / n
    return np.array([
        [1 - 2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y)],
    ])


def text_rows(path):
    with bounded(path).open(encoding="utf-8") as f:
        for raw in f:
            if not raw.lstrip().startswith("#"):
                yield raw.rstrip("\r\n")


def put_unique(mapping, key, value, what):
    if key in mapping:
        raise ValueError(f"Duplicate {what} identifier")
    mapping[key] = value


def reader(f, fmt):
    fmt = "<" + fmt
    raw = f.read(struct.calcsize(fmt))
    if len(raw) != struct.calcsize(fmt):
        raise ValueError("Truncated COLMAP binary record")
    return struct.unpack(fmt, raw)


def take_exact(f, n):
    raw = f.read(n)
    if len(raw) != n:
        raise ValueError("Truncated binary input")
    return raw


def cstring(f):
    b = bytearray()
    for _ in range(4096):
        char = take_exact(f, 1)
        if char == b"\0":
            return b.decode("utf-8", errors="replace")
        b.extend(char)
    raise ValueError("Image name exceeds limit")


def observations_from_tokens(tokens):
    if len(tokens) % 3:
        raise ValueError("Malformed image observations")
    n = len(tokens) // 3
    if n > MAX_OBS:
        raise ValueError("Too many 2D observations")
    xy = np.empty((n, 2), dtype=float)
    ids = np.empty(n, dtype=np.int64)
    for i in range(n):
        xy[i] = float(tokens[3*i]), float(tokens[3*i+1])
        ids[i] = int(tokens[3*i+2])
    if not np.isfinite(xy).all():
        raise ValueError("Invalid 2D observations")
    return xy, ids


def read_text_model(path):
    cams = {}
    for line in text_rows(path / "cameras.txt"):
        if not line.strip():
            continue
        a = line.split()
        cam = Camera(a[1], int(a[2]), int(a[3]), tuple(map(float, a[4:])))
        cam.validate()
        put_unique(cams, int(a[0]), cam, "camera")
    images = {}
    rows = iter(text_rows(path / "images.txt"))
    total_obs = 0
    for line in rows:
        if not line.strip():
            continue
        a = line.split(maxsplit=9)
        if len(a) < 10:
            raise ValueError("Malformed image pose")
        try:
            obsline = next(rows)
        except StopIteration:
            raise ValueError("Missing second image line") from None
        xy, ids = observations_from_tokens(obsline.split())
        total_obs += len(ids)
        if len(images) >= MAX_IMAGES or total_obs > MAX_OBS:
            raise ValueError("Image/observation limit exceeded; use an exported subset")
        img = Image(int(a[8]), quat_matrix(tuple(map(float, a[1:5]))),
                    np.array(tuple(map(float, a[5:8]))), a[9], xy, ids)
        if not np.isfinite(img.t).all() or img.camera_id not in cams:
            raise ValueError("Invalid pose or unknown camera")
        put_unique(images, int(a[0]), img, "image")

    def points():
        for line in text_rows(path / "points3D.txt"):
            if not line.strip():
                continue
            a = line.split()
            if len(a) < 8 or (len(a)-8) % 2:
                raise ValueError("Malformed point track")
            track = [(int(a[i]), int(a[i+1])) for i in range(8, len(a), 2)]
            if len(track) > MAX_IMAGES:
                raise ValueError("Point track exceeds image limit")
            pos = np.array(tuple(map(float, a[1:4])))
            if not np.isfinite(pos).all():
                raise ValueError("Invalid 3D point")
            yield Point(int(a[0]), pos, track)
    return cams, images, points()


def read_binary_model(path):
    cams = {}
    with bounded(path / "cameras.bin").open("rb") as f:
        n, = reader(f, "Q")
        if n > MAX_IMAGES:
            raise ValueError("Too many cameras")
        for _ in range(n):
            cid, mid, w, h = reader(f, "iiQQ")
            if mid not in MODELS:
                raise ValueError("Unknown binary camera model; export COLMAP model as TXT")
            model, pc = MODELS[mid]
            cam = Camera(model, w, h, reader(f, "d"*pc))
            cam.validate()
            put_unique(cams, cid, cam, "camera")
    images = {}
    with bounded(path / "images.bin").open("rb") as f:
        n, = reader(f, "Q")
        if n > MAX_IMAGES:
            raise ValueError("Too many images")
        total = 0
        dt = np.dtype([("xy", "<f8", (2,)), ("id", "<i8")])
        for _ in range(n):
            x = reader(f, "idddddddi")
            name = cstring(f)
            count, = reader(f, "Q")
            total += count
            if total > MAX_OBS:
                raise ValueError("Too many 2D observations; export a subset")
            obs = np.frombuffer(take_exact(f, 24*count), dtype=dt)
            img = Image(x[8], quat_matrix(x[1:5]), np.asarray(x[5:8]), name, obs["xy"].copy(), obs["id"].copy())
            if not np.isfinite(img.t).all() or not np.isfinite(img.xy).all() or img.camera_id not in cams:
                raise ValueError("Invalid pose or unknown camera")
            put_unique(images, x[0], img, "image")

    def points():
        with bounded(path / "points3D.bin").open("rb") as f:
            n, = reader(f, "Q")
            if n > MAX_POINT_COUNT:
                raise ValueError("Too many sparse points")
            for _ in range(n):
                vals = reader(f, "QdddBBBd")
                count, = reader(f, "Q")
                if count > MAX_IMAGES:
                    raise ValueError("Point track exceeds image limit")
                obs = np.frombuffer(take_exact(f, 8*count), dtype="<i4").reshape((-1, 2))
                pos = np.asarray(vals[1:4])
                if not np.isfinite(pos).all():
                    raise ValueError("Invalid 3D point")
                yield Point(vals[0], pos, [(int(i), int(j)) for i, j in obs])
    return cams, images, points()


def read_model(path):
    txts = [path / (x + ".txt") for x in ("cameras", "images", "points3D")]
    bins = [path / (x + ".bin") for x in ("cameras", "images", "points3D")]
    if all(p.is_file() for p in bins):
        return (*read_binary_model(path), "COLMAP binary")
    if all(p.is_file() for p in txts):
        return (*read_text_model(path), "COLMAP text")
    raise ValueError("Sparse model requires all three cameras/images/points3D files (TXT or BIN)")


PLY_TYPE = {
    "char":"i1","int8":"i1","uchar":"u1","uint8":"u1",
    "short":"i2","int16":"i2","ushort":"u2","uint16":"u2",
    "int":"i4","int32":"i4","uint":"u4","uint32":"u4",
    "float":"f4","float32":"f4","double":"f8","float64":"f8",
}


def read_ply(path):
    """COLMAP triangle PLY, ASCII/little/big endian; no arbitrary polygon mesh synthesis."""
    with bounded(path).open("rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError("Invalid PLY magic")
        elements = {}
        order = []
        fmt = None
        current = None
        for _ in range(400):
            line = f.readline(4096)
            if not line:
                raise ValueError("Truncated PLY header")
            x = line.decode("ascii").split()
            if not x:
                continue
            if x[0] == "end_header":
                break
            if x[0] == "format":
                fmt = x[1]
            elif x[0] == "element":
                current = x[1]
                if current in elements:
                    raise ValueError("Duplicate PLY element")
                elements[current] = [int(x[2]), []]
                order.append(current)
            elif x[0] == "property":
                if current is None:
                    raise ValueError("PLY property before element")
                elements[current][1].append(x[1:])
        else:
            raise ValueError("PLY header too long")
        if order != ["vertex", "face"]:
            raise ValueError("Export PLY with vertex then triangular face elements only")
        nv, props = elements["vertex"]
        nf, fp = elements["face"]
        if not (0 < nv <= MAX_VERTICES and 0 < nf <= MAX_FACES):
            raise ValueError("Mesh vertices/faces missing or above safety limit")
        if any(len(p) != 2 or p[0] not in PLY_TYPE for p in props):
            raise ValueError("Unsupported PLY vertex properties")
        names = [p[1] for p in props]
        if len(set(names)) != len(names) or not set("xyz").issubset(names):
            raise ValueError("PLY missing XYZ vertices")
        # A COLMAP PLY contains one integral face index list; reject unknown
        # extra face properties instead of assuming byte layout.
        if len(fp) != 1 or len(fp[0]) != 4 or fp[0][0] != "list" or fp[0][3] not in ("vertex_indices","vertex_index"):
            raise ValueError("PLY face must have one vertex_indices list")
        if any(t not in PLY_TYPE or PLY_TYPE[t][0] not in "iu" for t in fp[0][1:3]):
            raise ValueError("Invalid PLY face index types")
        if fmt == "ascii":
            vs = np.empty((nv,3), dtype=float)
            axes = [names.index(a) for a in "xyz"]
            for i in range(nv):
                vals = f.readline().decode("ascii").split()
                if len(vals) != len(props):
                    raise ValueError("Invalid PLY vertex")
                vs[i] = tuple(float(vals[a]) for a in axes)
            fs = np.empty((nf,3), dtype=np.int64)
            for i in range(nf):
                vals = f.readline().decode("ascii").split()
                if len(vals) != 4 or vals[0] != "3":
                    raise ValueError("Only triangular PLY meshes are accepted")
                fs[i] = tuple(map(int, vals[1:]))
        elif fmt in ("binary_little_endian","binary_big_endian"):
            endian = "<" if fmt == "binary_little_endian" else ">"
            dt = np.dtype([(name, endian+PLY_TYPE[k]) for k,name in props])
            v = np.frombuffer(take_exact(f, nv*dt.itemsize), dtype=dt)
            vs = np.column_stack([v[a] for a in "xyz"]).astype(float,copy=False)
            # Fixed 3-index record, verify all list counts.
            dt = np.dtype([("count",endian+PLY_TYPE[fp[0][1]]),
                           ("index",endian+PLY_TYPE[fp[0][2]],(3,))])
            face = np.frombuffer(take_exact(f, nf*dt.itemsize),dtype=dt)
            if not np.all(face["count"] == 3):
                raise ValueError("Only triangular PLY meshes are accepted")
            fs = face["index"].astype(np.int64)
        else:
            raise ValueError("Unsupported PLY format")
        if not np.isfinite(vs).all() or np.any(fs<0) or np.any(fs>=nv):
            raise ValueError("Non-finite or invalid vertex indices")
        return vs,fs


def read_obj(path):
    v = []
    f = []
    with bounded(path).open(encoding="utf8") as src:
        for line in src:
            a = line.split()
            if not a:
                continue
            if a[0] == "v":
                v.append(tuple(map(float,a[1:4])))
            elif a[0] == "f":
                if len(a) != 4:
                    raise ValueError("Only triangular OBJ meshes are accepted; export PLY or triangulate externally")
                ids = [int(t.split("/")[0]) for t in a[1:]]
                f.append(tuple(x-1 if x>0 else len(v)+x if x<0 else -1 for x in ids))
            if len(v)>MAX_VERTICES or len(f)>MAX_FACES:
                raise ValueError("OBJ exceeds safety limit")
    vs,fs=np.asarray(v,dtype=float),np.asarray(f,dtype=np.int64)
    if not len(vs) or not len(fs) or vs.ndim!=2 or vs.shape[1]!=3 or not np.isfinite(vs).all() or np.any(fs<0) or np.any(fs>=len(vs)):
        raise ValueError("Invalid OBJ triangle mesh")
    return vs,fs


def read_mesh(path):
    if path.suffix.lower()==".ply":
        return read_ply(path)
    if path.suffix.lower()==".obj":
        return read_obj(path)
    raise ValueError("Supported triangle mesh formats: PLY, OBJ")


def project(cam: Camera, image: Image, xyz):
    if cam.model not in SUPPORTED:
        return None
    t = image.R @ xyz + image.t
    if t[2] <= 1e-12:
        return None
    x,y = t[:2]/t[2]
    p=cam.p
    if cam.model=="SIMPLE_PINHOLE":
        fx=fy=p[0]; cx,cy=p[1:3]; xd,yd=x,y
    elif cam.model=="PINHOLE":
        fx,fy,cx,cy=p; xd,yd=x,y
    elif cam.model in ("SIMPLE_RADIAL","RADIAL"):
        fx=fy=p[0];cx,cy=p[1:3]; r=x*x+y*y
        a=1+p[3]*r
        if cam.model=="RADIAL": a+=p[4]*r*r
        xd,yd=x*a,y*a
    else:
        fx,fy,cx,cy,k1,k2,p1,p2=p
        r=x*x+y*y; a=1+k1*r+k2*r*r
        xd=x*a+2*p1*x*y+p2*(r+2*x*x)
        yd=y*a+p1*(r+2*y*y)+2*p2*x*y
    uv=np.array([fx*xd+cx,fy*yd+cy])
    if not np.isfinite(uv).all() or not (0<=uv[0]<cam.w and 0<=uv[1]<cam.h):
        return None
    return uv


def track_quality(pt,cams,images,max_error,min_sep_deg,min_wide_deg):
    """0 no valid observation; 1 weak; 2 strong sparse-track proxy."""
    rays = []
    seen = set()
    for imid,idx in pt.observations:
        im=images.get(imid)
        if imid in seen or im is None or idx<0 or idx>=len(im.ids) or im.ids[idx]!=pt.pid:
            continue
        xy=project(cams[im.camera_id],im,pt.xyz)
        if xy is None or np.linalg.norm(xy-im.xy[idx]) > max_error:
            continue
        seen.add(imid)
        ray=im.center-pt.xyz
        norm=np.linalg.norm(ray)
        if norm>1e-12:
            rays.append(ray/norm)
    if not rays: return 0
    # Greedy angular separation, anchored at extremes: choose a pair with
    # sufficient baseline and seek a third separated from both.
    rays=np.array(rays)
    if len(rays)<3: return 1
    # Cap highly redundant views to bound quadratic work. Worst-case skip
    # useful rays rather than certify unsupported evidence.
    if len(rays)>64:
        rays=rays[np.linspace(0,len(rays)-1,64,dtype=int)]
    dot=np.clip(rays@rays.T,-1,1)
    wide=math.cos(math.radians(min_wide_deg))
    sep=math.cos(math.radians(min_sep_deg))
    for i,j in zip(*np.where(np.triu(dot<=wide,k=1))):
        if np.any((dot[i]<=sep)&(dot[j]<=sep)):
            return 2
    return 1


def sample_tracks(points,limit):
    rng=random.Random(44)
    out=[]
    total=0
    seen=set()
    for pt in points:
        total+=1
        if total>MAX_POINT_COUNT:
            raise ValueError("Sparse point count exceeds safety limit")
        if pt.pid in seen:
            raise ValueError("Duplicate sparse point ID")
        seen.add(pt.pid)
        if len(out)<limit:
            out.append(pt)
        else:
            i=rng.randrange(total)
            if i<limit: out[i]=pt
    return out,total


def mesh_area(v,f):
    # Chunk to limit major temporary arrays on large old-Mac input.
    a=np.empty(len(f))
    for i in range(0,len(f),100_000):
        tri=v[f[i:i+100_000]]
        a[i:i+len(tri)]=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)*0.5
    if not np.isfinite(a).all() or not a.sum()>1e-15:
        raise ValueError("Mesh has no finite positive area")
    return a


def sample_mesh(v,f,area,n):
    """Uniform area-stratified deterministic samples, not equal per-triangle."""
    rng=np.random.default_rng(20261228)
    cs=np.cumsum(area)
    # A randomized position within each equal-area stratum, deterministic seed.
    fi=np.searchsorted(cs,(np.arange(n)+rng.random(n))/n*cs[-1],side="right")
    tri=v[f[fi]]
    u=np.sqrt(rng.random(n)); w=rng.random(n)
    p=tri[:,0]*(1-u[:,None])+tri[:,1]*(u*(1-w))[:,None]+tri[:,2]*(u*w)[:,None]
    return p,fi


def support_at(samples,strong,weak,tol):
    def d_near(a):
        if not len(a):return np.full(len(samples),np.inf)
        d,_=cKDTree(a).query(samples,k=1,workers=1)
        return d
    ds=d_near(strong);dw=d_near(weak)
    status=np.where(ds<=tol,2,np.where(dw<=tol,1,0)).astype(np.int8)
    return status,ds,dw


def mesh_boundaries(v,f):
    if len(f)>500_000:
        return {"computed":False,"reason":"Topology skipped for >500,000 triangles to preserve RAM","edges":[]}
    edges=np.sort(np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1)
    e,c=np.unique(edges,axis=0,return_counts=True)
    b=e[c==1]
    n=len(b)
    length=float(np.linalg.norm(v[b[:,1]]-v[b[:,0]],axis=1).sum()) if n else 0
    bi=np.linspace(0,n-1,min(500,n),dtype=int) if n else []
    return {"computed":True,"boundary_edge_count":n,"boundary_total_length_model_units":length,
            "nonmanifold_edge_count":int((c>2).sum()),"edges":v[b[bi]].round(6).tolist() if n else []}


def name_only(name):
    return name.replace("\\","/").rsplit("/",1)[-1][:120]


def suggested_zones(samples,status,images,cams,diag):
    unm=samples[status==0]
    if not len(unm):return []
    lo=samples.min(axis=0)
    # Compact clusters (including only EXISTING mesh samples).
    key=np.floor((unm-lo)/(diag/5)).astype(int)
    groups=collections.defaultdict(list)
    for i,k in enumerate(key):groups[tuple(k)].append(i)
    out=[]
    for _,ix in sorted(groups.items(),key=lambda z:(-len(z[1]),z[0]))[:6]:
        pos=np.median(unm[ix],axis=0)
        # Camera frustum only serves as a viewpoint clue, NOT confidence.
        opts=[]
        for imid,im in images.items():
            cam=cams[im.camera_id]
            if project(cam,im,pos) is not None:
                opts.append((float(np.linalg.norm(im.center-pos)),imid))
        nearest=min(opts)[1] if opts else None
        rec={"target":pos.round(6).tolist(),"unknown_samples":len(ix),
             "unknown_share_percent":round(100*len(ix)/len(samples),2),
             "frustum_hint":name_only(images[nearest].name) if nearest is not None else None,
             "instruction":"Снять участок с 3 положений, смещаясь вбок и по высоте. Проверить безопасный доступ и отсутствие заслонения; добрать общий перекрывающий кадр."}
        if nearest is not None:
            anchor=images[nearest].center
            rec["anchor_center"]=anchor.round(6).tolist()
            vec=anchor-pos
            norm=float(np.linalg.norm(vec))
            if norm>1e-12:
                # The physical world-up is unknown: use a local orthogonal
                # axis and label these theoretical offsets, never a path.
                axis=np.eye(3)[np.argmin(np.abs(vec/norm))]
                perp=np.cross(axis,vec)
                perp=perp/np.linalg.norm(perp)*norm
                axis2=np.cross(vec,perp)
                axis2=axis2/np.linalg.norm(axis2)*norm
                a=math.radians(15)
                rec["offset_hints"]=[
                    {"position":(pos+vec*math.cos(a)+perp*math.sin(a)).round(6).tolist(),
                     "note":"Теоретическое смещение +15° от опорного кадра"},
                    {"position":(pos+vec*math.cos(a)-perp*math.sin(a)).round(6).tolist(),
                     "note":"Теоретическое смещение −15° от опорного кадра"},
                    {"position":(pos+vec*math.cos(a)+axis2*math.sin(a)).round(6).tolist(),
                     "note":"Теоретическое смещение по второй оси на 15°"},
                ]
        out.append(rec)
    return out


def evaluate(v,f,cams,images,points,*,samples=8000,tol_fraction=0.015,tol=None,
             max_error=2.0,min_sep=2.0,min_wide=5.0,max_tracks=100000,label="Локальный проект"):
    if not 100<=samples<=20000:raise ValueError("samples must be 100–20,000")
    if not 100<=max_tracks<=200000:raise ValueError("max_tracks must be 100–200,000")
    if max_error<=0 or max_error>10 or not 0<min_sep<=min_wide<90:
        raise ValueError("Invalid track-quality thresholds")
    diag=float(np.linalg.norm(v.max(axis=0)-v.min(axis=0)))
    if not math.isfinite(diag) or diag<=1e-12:raise ValueError("Mesh has zero or invalid bounding box")
    tolerance=diag*tol_fraction if tol is None else tol
    if not math.isfinite(tolerance) or not 0<tolerance<=diag*0.1:raise ValueError("Distance tolerance must be positive and ≤10% mesh diagonal")
    ar=mesh_area(v,f)
    ps,face_ids=sample_mesh(v,f,ar,samples)
    tracks,total=sample_tracks(points,max_tracks)
    classes=[[],[],[]]
    for pt in tracks:
        quality=track_quality(pt,cams,images,max_error,min_sep,min_wide)
        classes[quality].append(pt.xyz)
    strong=np.asarray(classes[2]).reshape((-1,3)); weak=np.asarray(classes[1]).reshape((-1,3))
    status,ds,dw=support_at(ps,strong,weak,tolerance)
    counts=np.bincount(status,minlength=3)
    close=np.minimum(ds,dw)
    warnings=[
        "Проценты описывают только выборку существующей сетки; объём отсутствующей геометрии и полное здание не измерены.",
        "Зелёный показывает близость к проверенному sparse track (прокси), не доказательство точности/видимости каждой поверхности.",
        "Сетка и COLMAP должны быть в одной системе координат. Масштаб без эталона условный; пороги задаются в единицах модели.",
        "Не использованы depth maps, stereo consistency graphs, эталонный скан или проверка окклюзий по плотной геометрии. Никакая геометрия не была достроена.",
    ]
    if total>len(tracks):warnings.append("Треки подвергнуты равномерной reservoir-выборке; часть реальных наблюдений могла не попасть в оценку.")
    if not len(strong) and not len(weak):
        warnings.append("Нет проверяемых sparse-наблюдений. Проекция камеры сама по себе не считается доказательством.")
    elif np.median(close)>10*tolerance:
        warnings.append("Медианное расстояние до проверенных треков велико: проверьте общую систему координат или радиус сопоставления.")
    supported_camera_count=sum(c.model in SUPPORTED for c in cams.values())
    if supported_camera_count<len(cams):
        warnings.append("Некоторые модели камер не поддержаны; их треки не засчитаны.")
    boundary=mesh_boundaries(v,f)
    if boundary.get("computed") and boundary.get("boundary_edge_count"):
        warnings.append("Открытые границы могут быть концом области сканирования, дырой или разрывом шва. Это не доказанные пропуски поверхности.")
    # Draw only sampled mesh faces. Color dots represent the sampled support,
    # never solidify an entire triangle based on one evidence point.
    pick=np.linspace(0,len(f)-1,min(len(f),6000),dtype=int)
    pv=v[f[pick]].round(6)
    return {
        "schema":"cardinal-coverage-v1","label":label[:140],
        "metrics":{"vertices":len(v),"faces":len(f),"degenerate_faces":int((ar==0).sum()),
            "mesh_area_model_units2":float(ar.sum()),"mesh_diagonal":diag,"samples":samples,
            "track_total":total,"track_examined":len(tracks),"track_no_valid":len(classes[0]),
            "weak_tracks":len(weak),"strong_tracks":len(strong),
            "camera_count":len(cams),"supported_camera_count":supported_camera_count,"registered_images":len(images),
            "unknown_samples":int(counts[0]),"weak_samples":int(counts[1]),"strong_samples":int(counts[2]),
            "unknown_pct":round(100*counts[0]/samples,2),
            "weak_pct":round(100*counts[1]/samples,2),
            "strong_pct":round(100*counts[2]/samples,2),
            "tolerance_model_units":tolerance,"tolerance_percent_diagonal":100*tolerance/diag,
            "max_reprojection_px":max_error,"min_view_separation_deg":min_sep,"min_wide_baseline_deg":min_wide},
        "warnings":warnings,
        "boundary":boundary,
        "zones":suggested_zones(ps,status,images,cams,diag),
        "preview":{"triangles":pv.tolist(),"samples":np.column_stack([ps,status]).round(6).tolist(),
                   "camera_centers":[im.center.round(6).tolist() for i,im in enumerate(images.values()) if i<200],
                   "bounds":[v.min(axis=0).round(6).tolist(),v.max(axis=0).round(6).tolist()]},
    }


def render_report(report,template):
    data=json.dumps(report,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    # Prevent </script> closure in user-supplied filenames/label.
    return template.replace("__REPORT_JSON__",data.replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh",type=Path,required=True)
    parser.add_argument("--model",type=Path,required=True,help="Directory containing COLMAP cameras/images/points3D files")
    parser.add_argument("--out",type=Path,required=True,help="NEW dedicated output directory")
    parser.add_argument("--label",default="Локальный проект")
    parser.add_argument("--samples",type=int,default=8000)
    parser.add_argument("--max-tracks",type=int,default=100000)
    parser.add_argument("--radius-percent",type=float,default=1.5,help="Percent of mesh diagonal, not metres")
    parser.add_argument("--radius-units",type=float,help="Explicit model units (overrides percent)")
    parser.add_argument("--max-error",type=float,default=2.0)
    a=parser.parse_args()
    if a.out.exists():parser.error("Output directory already exists; choose a fresh directory")
    try:
        vs,fs=read_mesh(a.mesh)
        ca,im,pts,fmt=read_model(a.model)
        r=evaluate(vs,fs,ca,im,pts,samples=a.samples,tol_fraction=a.radius_percent/100,
                   tol=a.radius_units,max_error=a.max_error,max_tracks=a.max_tracks,label=a.label)
        r["input_format"]=fmt
        template=(Path(__file__).with_name("viewer.template.html")).read_text(encoding="utf8")
        page=render_report(r,template)
        a.out.mkdir(parents=True,exist_ok=False)
        (a.out/"coverage.json").write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")
        (a.out/"CARDINAL-Coverage.html").write_text(page,encoding="utf8")
        print(json.dumps(r["metrics"],ensure_ascii=False,indent=2))
    except (ValueError,OSError,IndexError,struct.error) as exc:
        parser.exit(2,f"Ошибка: {exc}\n")

if __name__=="__main__":
    main()
