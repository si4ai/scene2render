"""headless blender render script emitted by scene2render (target blender_bpy).

Run from the bundle's blender/ directory:
  blender --background --python render_scene.py -- --payload scene_payload.json --out ../renders --device auto

Reads scene_payload.json (blender Z-up, right-handed, meters), builds proxy
meshes, cameras, and lights, and renders <shot>_render.png (lit) and
<shot>_id.png (flat instance colors) per shot. Uses only blender's bundled
Python modules.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

SAMPLES = 64
ID_PREFIX = "id_"


def parse_args(argv):
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    p = argparse.ArgumentParser(prog="render_scene.py")
    p.add_argument("--payload", default="scene_payload.json")
    p.add_argument("--out", default="../renders")
    p.add_argument("--device", default=None, choices=["auto", "cpu", "cuda", "optix"])
    return p.parse_args(argv)


def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.cameras, bpy.data.lights, bpy.data.materials):
        for block in list(coll):
            coll.remove(block)


def cycles_devices():
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except (KeyError, AttributeError):
        return None, []
    try:
        prefs.get_devices()
    except Exception:
        pass
    found = []
    for dev in prefs.devices:
        found.append(dev)
    return prefs, found


def configure_device(scene, requested):
    """Pick OPTIX or CUDA when blender reports such a device, else CPU."""
    prefs, devices = cycles_devices()
    order = {"auto": ["OPTIX", "CUDA"], "optix": ["OPTIX", "CUDA"], "cuda": ["CUDA"], "cpu": []}[requested]
    chosen = None
    for kind in order:
        if prefs is None:
            break
        if not any(d.type == kind for d in devices):
            continue
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
        except Exception:
            continue
        usable = [d for d in prefs.devices if d.type == kind]
        if not usable:
            continue
        for d in prefs.devices:
            d.use = d.type == kind
        chosen = kind
        break
    if chosen is None:
        scene.cycles.device = "CPU"
        return "CPU", requested
    scene.cycles.device = "GPU"
    return chosen, requested


def srgb_to_linear(c):
    c = c / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def make_material(name, rgb, emission):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    lin = tuple(srgb_to_linear(c) for c in rgb) + (1.0,)
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    if emission:
        for n in list(nodes):
            nodes.remove(n)
        out = nodes.new("ShaderNodeOutputMaterial")
        em = nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = lin
        em.inputs["Strength"].default_value = 1.0
        links.new(em.outputs["Emission"], out.inputs["Surface"])
    else:
        bsdf = nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = lin
            bsdf.inputs["Roughness"].default_value = 0.8
    mat.diffuse_color = lin
    return mat


def add_subject(sub):
    shape = sub["shape"]
    cx, cy, cz = sub["center"]
    if shape == "capsule":
        r = sub["radius"]
        h = sub["height"]
        body = max(h - 2.0 * r, 0.0)
        bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=body if body > 0 else h, location=(cx, cy, cz))
        body_obj = bpy.context.object
        body_obj.name = sub["id"]
        parts = [body_obj]
        if body > 0:
            for sign in (-1.0, 1.0):
                bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=(cx, cy, cz + sign * body / 2.0))
                cap = bpy.context.object
                cap.name = sub["id"] + ("_top" if sign > 0 else "_bottom")
                parts.append(cap)
        objs = parts
    else:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, cz))
        obj = bpy.context.object
        obj.name = sub["id"]
        obj.scale = tuple(sub["dimensions"])
        objs = [obj]
    lit = make_material("lit_" + sub["id"], sub["color"], emission=False)
    idm = make_material(ID_PREFIX + sub["id"], sub["color"], emission=True)
    for o in objs:
        o.data.materials.append(lit)
        o["s2r_lit"] = lit.name
        o["s2r_id"] = idm.name
        o["s2r_subject"] = sub["id"]
    return objs


def add_gaze(marker):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=marker["radius"], location=tuple(marker["position"]))
    obj = bpy.context.object
    obj.name = "gaze_" + marker["actor"]
    mat = make_material("gaze_" + marker["actor"], marker["color"], emission=False)
    obj.data.materials.append(mat)
    obj["s2r_lit"] = mat.name
    obj["s2r_gaze"] = True
    return obj


def add_camera(cam):
    data = bpy.data.cameras.new("cam_" + cam["shot_id"])
    data.lens = cam["focal_length_mm"]
    data.sensor_fit = cam["sensor_fit"]
    data.sensor_width = cam["sensor_width_mm"]
    data.sensor_height = cam["sensor_height_mm"]
    data.clip_start = cam["clip_start"]
    data.clip_end = cam["clip_end"]
    obj = bpy.data.objects.new("cam_" + cam["shot_id"], data)
    bpy.context.scene.collection.objects.link(obj)
    m = cam["rotation_matrix"]
    rot = Matrix(((m[0][0], m[0][1], m[0][2]), (m[1][0], m[1][1], m[1][2]), (m[2][0], m[2][1], m[2][2])))
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = rot.to_quaternion()
    obj.location = Vector(tuple(cam["location"]))
    dof = cam.get("dof")
    if dof and dof.get("use_dof"):
        data.dof.use_dof = True
        data.dof.focus_distance = float(dof["focus_distance"])
        data.dof.aperture_fstop = float(dof["aperture_fstop"])
    elif hasattr(data, "dof"):
        data.dof.use_dof = False
    return obj


def add_lights(rig):
    for light in rig:
        data = bpy.data.lights.new(light["name"], type=light["type"])
        data.energy = light["energy"]
        if light["type"] == "SUN":
            data.angle = math.radians(light.get("angle_deg", 5.0))
        obj = bpy.data.objects.new(light["name"], data)
        bpy.context.scene.collection.objects.link(obj)
        obj.location = Vector(tuple(light["location"]))
        d = Vector(tuple(light["direction"]))
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = d.to_track_quat("-Z", "Y")


def set_world(scene, rgb, strength):
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("s2r_world")
        scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = tuple(srgb_to_linear(c) for c in rgb) + (1.0,)
        bg.inputs["Strength"].default_value = strength


def use_pass(id_pass):
    for obj in bpy.data.objects:
        if "s2r_subject" in obj:
            name = obj["s2r_id"] if id_pass else obj["s2r_lit"]
            obj.data.materials[0] = bpy.data.materials[name]
        elif obj.get("s2r_gaze"):
            obj.hide_render = bool(id_pass)


def main(argv=None):
    args = parse_args(sys.argv if argv is None else argv)
    here = Path(__file__).resolve().parent
    payload_path = Path(args.payload)
    if not payload_path.is_absolute() and not payload_path.is_file():
        payload_path = here / payload_path
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    out = Path(args.out)
    if not out.is_absolute():
        out = here / out
    out.mkdir(parents=True, exist_ok=True)
    requested = args.device or payload["render"].get("device", "auto")

    clear_scene()
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    used, _ = configure_device(scene, requested)
    r = payload["render"]
    scene.cycles.seed = int(r.get("seed", 0))
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.samples = int(r.get("samples", SAMPLES))
    scene.cycles.use_denoising = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.resolution_percentage = 100
    fps = r.get("fps", 24)
    scene.render.fps = int(round(float(fps)))
    if hasattr(scene.render, "fps_base"):
        scene.render.fps_base = float(fps) / scene.render.fps if scene.render.fps else 1.0
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    for sub in payload["subjects"]:
        add_subject(sub)
    for marker in payload["gaze_markers"]:
        add_gaze(marker)
    add_lights(payload["lights"])
    cams = {}
    for shot in payload["shots"]:
        cams[shot["shot_id"]] = add_camera(shot["camera"])

    bg = payload["background"]
    written = []
    for shot in payload["shots"]:
        scene.camera = cams[shot["shot_id"]]
        scene.render.resolution_x = int(shot["resolution"]["width"])
        scene.render.resolution_y = int(shot["resolution"]["height"])
        use_pass(False)
        set_world(scene, bg["lit_rgb"], 1.0)
        scene.render.filepath = str(out / shot["outputs"]["render"])
        bpy.ops.render.render(write_still=True)
        written.append(shot["outputs"]["render"])
        use_pass(True)
        set_world(scene, bg["id_rgb"], 1.0)
        scene.render.filepath = str(out / shot["outputs"]["id"])
        bpy.ops.render.render(write_still=True)
        written.append(shot["outputs"]["id"])

    receipt = {"requested_device": requested, "used_device": used, "engine": scene.render.engine, "files": written}
    (out / "render_device.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("scene2render blender_bpy: device " + used + ", wrote " + str(len(written)) + " frames")
    return receipt


if __name__ == "__main__":
    main()
