"""Give LadderMan's benchmark-bodied G1 a hand whose FINGERS cannot bear load.

The open-Dex3 URDF (make_dex3_urdf.py) makes each hand one rigid piece: palm, two fingers and a
thumb, all colliding. In the benchmark only the palm is rigid on the wrist. The finger drives are
stiffness 1.5 with an effort cap of 0.1 N m, and a finger loaded by the robot's weight folds to its
90 deg limit (measured in S10: the left middle finger, from the moment the hand reaches the ladder).
A teacher trained on the rigid hand leans on its fingers and loses that support in the benchmark.

This writes a sibling URDF in which the finger and thumb parts keep their visuals and their mass but
have NO collision shape: only the palm (and the wrist) can touch the ladder. Joints, names and
inertials are unchanged, so checkpoints, clips and the action space carry over. It is a new robot
type; nothing that names the existing URDFs is affected.

Use it with clips whose holds sit on the palm (holds moved from the fingers onto the palm).

    python make_palm_urdf.py --urdf <.../g1_29dof_dex3open-complexfeet-fxbody.urdf>
"""

from __future__ import annotations

import argparse
import pathlib
import xml.etree.ElementTree as ET

ap = argparse.ArgumentParser()
ap.add_argument("--urdf", required=True)
ap.add_argument("--name", default="g1_29dof_dex3open-palmonly-complexfeet-fxbody")
a = ap.parse_args()

src = pathlib.Path(a.urdf)
tree = ET.parse(src)
root = tree.getroot()
root.set("name", a.name)
removed = {}
for link in root.findall("link"):
    if not link.get("name", "").endswith("_rubber_hand"):
        continue
    kept = 0
    for col in list(link.findall("collision")):
        mesh = col.find("geometry/mesh")
        fn = mesh.get("filename") if mesh is not None else ""
        if any(part in fn for part in ("_index_", "_middle_", "_thumb_")):
            link.remove(col)
            removed[link.get("name")] = removed.get(link.get("name"), 0) + 1
        else:
            kept += 1
    print(f"[palm] {link.get('name')}: removed {removed.get(link.get('name'), 0)} finger/thumb colliders, kept {kept}")
assert len(removed) == 2 and all(v == 7 for v in removed.values()), removed
out = src.with_name(a.name + ".urdf")
ET.indent(tree, space="  ")
tree.write(out, encoding="utf-8", xml_declaration=True)
print(f"[palm] wrote {out}")
