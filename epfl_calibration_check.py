"""Optional public EPFL fountain-P11 calibration sanity check.

Archive is supplied locally, never extracted or redistributed. This does
not verify mesh coverage or actual COLMAP SfM reprojection.
"""
from pathlib import Path
import argparse,hashlib,json,tarfile
import numpy as np

def check(path):
    if path.stat().st_size>1024*1024:raise ValueError("Unexpected calibration archive size")
    expected={f"fountain_dense/urd/{i:04d}.png.camera" for i in range(11)}
    results={}
    with tarfile.open(path,"r:gz") as t:
        members=t.getmembers()
        if len(members)!=11 or {m.name for m in members}!=expected or not all(m.isfile() and m.size<4096 for m in members):
            raise ValueError("Unexpected archive members")
        for m in sorted(members,key=lambda m:m.name):
            raw=t.extractfile(m).read()
            vals=np.fromstring(raw.decode("ascii"),sep=" ")
            if len(vals)!=26 or not np.isfinite(vals).all():
                raise ValueError(f"{m.name}: expected 26 finite values")
            K=vals[:9].reshape((3,3));R=vals[12:21].reshape((3,3))
            if not np.allclose(R.T@R,np.eye(3),atol=2e-5) or abs(np.linalg.det(R)-1)>2e-5:
                raise ValueError("Invalid rotation matrix")
            if not np.allclose(K[2],[0,0,1]) or not K[0,0]>0 or not K[1,1]>0 or tuple(vals[-2:])!=(3072,2048):
                raise ValueError("Invalid calibration intrinsics")
            results[Path(m.name).name]={"width":int(vals[-2]),"height":int(vals[-1]),"rotation_det":float(np.linalg.det(R)),
                                        "ortho_error":float(np.max(np.abs(R.T@R-np.eye(3))))}
    return {"dataset":"EPFL fountain-P11","purpose":"calibration-only sanity check, no real geometry or track test",
            "archive_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"camera_files":len(results),
            "source":"https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/multiview/denseMVS.html",
            "results":results}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path);a=p.parse_args()
    print(json.dumps(check(a.archive),indent=2))
