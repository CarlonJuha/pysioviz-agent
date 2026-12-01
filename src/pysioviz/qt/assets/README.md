# Assets

`lower_body_mesh.npz` comes from the MakeHuman base mesh (`makehuman/data/3dobjs/base.obj`,
https://github.com/makehumancommunity/makehuman). That mesh was released under CC0 1.0 in 2020.

It holds the pelvis and both legs, cut at the waist, in Xsens coordinates (metres), with linear-blend skinning weights
for the 9 Xsens lower-body segments. Rebuild it with:

    python scripts/build_lower_body_mesh.py <base.obj> src/pysioviz/qt/assets/lower_body_mesh.npz
