"""Regression tests. All fixtures created by this code, not user data."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

import coverage as c


def scene():
    """Rectangle in z=0. Track evidence in left half or both halves."""
    vs=np.array([[-1,-1,0],[0,-1,0],[1,-1,0],[-1,1,0],[0,1,0],[1,1,0]],float)
    fs=np.array([[0,1,4],[0,4,3],[1,2,5],[1,5,4]],np.int64)
    return vs,fs


def fixture(mode="left"):
    cams={1:c.Camera("PINHOLE",1024,1024,(700,700,512,512))}
    ctr=[np.array([-0.8,0,-3.]),np.array([0.,0,-3.]),np.array([0.8,0,-3.])]
    if mode=="duplicate":
        ctr=[ctr[0],ctr[0],ctr[0]]
    if mode in ("left","wrong","bad-pixel","duplicate"):
        xs=np.linspace(-.97,-.03,20)
    else:
        xs=np.linspace(-.97,.97,40)
    ys=np.linspace(-.97,.97,40)
    positions=[np.array([x,y,0.]) for x in xs for y in ys]
    ids=np.arange(1,len(positions)+1,dtype=np.int64)
    images={}
    for i,center in enumerate(ctr,1):
        im=c.Image(1,np.eye(3),-center,f"cam{i}.png",np.zeros((len(ids),2)),ids.copy())
        im.xy[:]=[c.project(cams[1],im,p) for p in positions]
        if mode=="wrong":im.ids[:]=-1
        if mode=="bad-pixel":im.xy[:]+=25
        images[i]=im
    points=[c.Point(int(pid),p,[(1,i),(2,i),(3,i)] if mode!="no-tracks" else []) for i,(p,pid) in enumerate(zip(positions,ids))]
    return cams,images,points


def write_obj(file,vs,fs):
    with file.open("w") as w:
        for v in vs:w.write("v "+" ".join(map(str,v))+"\n")
        for f in fs:w.write("f "+" ".join(map(str,f+1))+"\n")


def write_ply(file,vs,fs,*,binary=False,endian="<"):
    fmt="binary_little_endian" if endian=="<" else "binary_big_endian"
    h=f"ply\nformat {fmt if binary else 'ascii'} 1.0\nelement vertex {len(vs)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(fs)}\nproperty list uchar int vertex_indices\nend_header\n"
    if binary:
        with file.open("wb") as w:
            w.write(h.encode())
            for v in vs:w.write(struct.pack(endian+"fff",*v))
            for f in fs:w.write(struct.pack(endian+"Biii",3,*f))
    else:
        file.write_text(h+"".join(" ".join(map(str,v))+"\n" for v in vs)+"".join("3 "+" ".join(map(str,f))+"\n" for f in fs))


def write_text_model(folder,cams,ims,pts):
    folder.mkdir()
    with (folder/"cameras.txt").open("w") as w:
        w.write("# camera intrinsics\n")
        for key,cam in cams.items():
            w.write(f"{key} {cam.model} {cam.w} {cam.h} "+" ".join(map(str,cam.p))+"\n")
    with (folder/"images.txt").open("w") as w:
        w.write("# 2 lines each\n")
        for key,im in ims.items():
            w.write(f"{key} 1 0 0 0 "+" ".join(map(str,im.t))+f" {im.camera_id} {im.name}\n")
            w.write(" ".join(f"{p[0]} {p[1]} {pid}" for p,pid in zip(im.xy,im.ids))+"\n")
    with (folder/"points3D.txt").open("w") as w:
        w.write("# sparse points\n")
        for pt in pts:
            w.write(f"{pt.pid} "+" ".join(map(str,pt.xyz))+" 128 128 128 0 "+" ".join(f"{a} {b}" for a,b in pt.observations)+"\n")


def write_bin_model(folder,cams,ims,pts):
    folder.mkdir()
    with (folder/"cameras.bin").open("wb") as w:
        w.write(struct.pack("<Q",len(cams)))
        for key,cam in cams.items():
            w.write(struct.pack("<iiQQdddd",key,1,cam.w,cam.h,*cam.p))
    with (folder/"images.bin").open("wb") as w:
        w.write(struct.pack("<Q",len(ims)))
        for key,im in ims.items():
            w.write(struct.pack("<idddddddi",key,1.,0.,0.,0.,*im.t,im.camera_id))
            w.write(im.name.encode()+b"\x00")
            w.write(struct.pack("<Q",len(im.ids)))
            for p,pid in zip(im.xy,im.ids):w.write(struct.pack("<ddq",*p,pid))
    with (folder/"points3D.bin").open("wb") as w:
        w.write(struct.pack("<Q",len(pts)))
        for pt in pts:
            w.write(struct.pack("<QdddBBBdQ",pt.pid,*pt.xyz,128,128,128,0.,len(pt.observations)))
            for imid,idx in pt.observations:w.write(struct.pack("<ii",imid,idx))


def evaluate(mode,**kwargs):
    v,f=scene()
    cams,images,points=fixture(mode)
    return c.evaluate(v,f,cams,images,iter(points),samples=2000,tol=.045,**kwargs)


class CoverageTests(unittest.TestCase):
    def test_area_coverage_growth(self):
        a,b=evaluate("left"),evaluate("both")
        self.assertTrue(44<a["metrics"]["strong_pct"]<58,a["metrics"])
        self.assertGreater(b["metrics"]["strong_pct"],90)
        self.assertGreater(b["metrics"]["strong_pct"]-a["metrics"]["strong_pct"],35)
        self.assertGreater(len(a["zones"]),0)
        self.assertEqual(a["metrics"]["strong_samples"]+a["metrics"]["weak_samples"]+a["metrics"]["unknown_samples"],2000)

    def test_projection_only_is_not_evidence(self):
        a=evaluate("no-tracks")
        self.assertEqual(a["metrics"]["unknown_pct"],100)
        self.assertEqual(a["metrics"]["strong_pct"],0)
        self.assertEqual(a["metrics"]["weak_pct"],0)

    def test_bad_correspondence_rejected(self):
        a=evaluate("wrong")
        self.assertEqual(a["metrics"]["unknown_pct"],100)

    def test_large_reprojection_rejected(self):
        self.assertEqual(evaluate("bad-pixel")["metrics"]["unknown_pct"],100)

    def test_duplicate_camera_centers_not_strong(self):
        a=evaluate("duplicate")
        self.assertEqual(a["metrics"]["strong_pct"],0)
        self.assertGreater(a["metrics"]["weak_pct"],40)

    def test_unsupported_camera_not_pinhole(self):
        v,f=scene();cams,images,points=fixture("left")
        cams[1].model="FOV"
        a=c.evaluate(v,f,cams,images,iter(points),samples=1000,tol=.045)
        self.assertEqual(a["metrics"]["strong_pct"],0)
        self.assertEqual(a["metrics"]["unknown_pct"],100)

    def test_nearest_distance_bounded(self):
        s=np.array([[0,0,0],[5,0,0],[10,0,0]],float)
        status,_,_=c.support_at(s,np.array([[0,0,.001]]),np.array([[5,0,.002]]),.01)
        np.testing.assert_array_equal(status,[2,1,0])

    def test_unequal_triangle_area_sampling(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[10,0,0],[13,0,0],[10,3,0]],float)
        f=np.array([[0,1,2],[3,4,5]])
        a=c.mesh_area(v,f)
        _,fi=c.sample_mesh(v,f,a,1000)
        self.assertTrue(98<=int((fi==0).sum())<=102)

    def test_centers_and_quaternion(self):
        R=c.quat_matrix([0,0,0,1]); np.testing.assert_allclose(R,np.diag([-1,-1,1]),atol=1e-10)
        im=c.Image(1,R,np.array([1.,2.,3.]),"a",np.empty((0,2)),np.empty(0,dtype=int))
        np.testing.assert_allclose(im.center,[1,2,-3])

    def test_open_edges(self):
        v,f=scene(); b=c.mesh_boundaries(v,f)
        self.assertEqual(b["boundary_edge_count"],6)
        self.assertAlmostEqual(b["boundary_total_length_model_units"],8)
        self.assertEqual(b["nonmanifold_edge_count"],0)

    def test_mesh_formats(self):
        v,f=scene()
        with tempfile.TemporaryDirectory() as td:
            for binary,endian in ((False,"<"),(True,"<"),(True,">")):
                p=Path(td)/"test.ply";write_ply(p,v,f,binary=binary,endian=endian)
                vv,ff=c.read_mesh(p);np.testing.assert_allclose(vv,v);np.testing.assert_array_equal(ff,f)
            p=Path(td)/"test.obj";write_obj(p,v,f)
            vv,ff=c.read_mesh(p);np.testing.assert_allclose(vv,v);np.testing.assert_array_equal(ff,f)
            p.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n")
            with self.assertRaises(ValueError):c.read_mesh(p)

    def test_text_binary_agree(self):
        v,f=scene();cams,ims,pts=fixture("left")
        with tempfile.TemporaryDirectory() as td:
            a=Path(td)/"text";b=Path(td)/"bin"
            write_text_model(a,cams,ims,pts);write_bin_model(b,cams,ims,pts)
            results=[]
            for p in (a,b):
                cc,ii,pp,fmt=c.read_model(p)
                r=c.evaluate(v,f,cc,ii,pp,samples=2000,tol=.045)
                results.append(r["metrics"])
            self.assertEqual(results[0],results[1])

    def test_file_name_is_basename(self):
        self.assertEqual(c.name_only("private/sub/secret.jpg"),"secret.jpg")
        self.assertEqual(c.name_only("C:\\private\\secret.jpg"),"secret.jpg")

    def test_html_script_escape(self):
        a=evaluate("left",label="</script><script>window.pwned=1</script>")
        t='<script type="application/json">__REPORT_JSON__</script>'
        page=c.render_report(a,t)
        self.assertNotIn("<script>window.pwned",page)
        raw=page.split(">",1)[1].rsplit("</script>",1)[0]
        self.assertEqual(json.loads(raw)["label"],a["label"])


def generate_demo(folder):
    folder.mkdir(parents=True,exist_ok=False)
    v,f=scene()
    write_ply(folder/"demo.ply",v,f,binary=True)
    for mode in ("left","both"):
        cams,ims,pts=fixture(mode)
        write_text_model(folder/mode,cams,ims,pts)


if __name__=="__main__":
    unittest.main()
