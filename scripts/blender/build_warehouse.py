"""Build original editable warehouse assets, bake the shared timeline and render with Blender 4.1.1."""

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[2]
MESH_CACHE = {}
sys.path.insert(0, str(ROOT / "src"))
from factoryshield.twin_timeline import DURATION_S, FPS, FRAME_COUNT, RACKS, SCENARIOS, sample


def material(name, color, roughness=.55, metallic=0, emission=0):
    """Create locally authored physically based materials without texture downloads."""
    result = bpy.data.materials.new(name)
    result.diffuse_color = (*color, 1)
    result.use_nodes = True
    shader = result.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Metallic"].default_value = metallic
    if emission:
        shader.inputs["Emission Color"].default_value = (*color, 1)
        shader.inputs["Emission Strength"].default_value = emission
    return result


def finish(obj, name, surface, parent=None, bevel=0):
    """Name, shade and organize a model part, retaining editable geometry and modifiers."""
    obj.name = name
    if surface and not obj.data.materials:
        obj.data.materials.append(surface)
    if parent:
        obj.parent = parent
    if bevel:
        modifier = obj.modifiers.new("Manufactured edge radius", "BEVEL")
        modifier.width, modifier.segments = bevel, 2
        modifier = obj.modifiers.new("Weighted surface normals", "WEIGHTED_NORMAL")
    return obj


def block(name, location, dimensions, surface, parent=None, bevel=.025):
    """Form a scaled, bevelled manufactured component; never use a primitive as an entire actor."""
    key = (tuple(dimensions), surface.name)
    if key not in MESH_CACHE:
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(horizontal * dimensions[0] / 2, vertical * dimensions[1] / 2, height * dimensions[2] / 2)
                          for horizontal, vertical, height in ((-1,-1,-1), (-1,-1,1), (-1,1,-1), (-1,1,1),
                                                              (1,-1,-1), (1,-1,1), (1,1,-1), (1,1,1))], [],
                         [(0,4,6,2), (1,3,7,5), (0,1,5,4), (2,6,7,3), (0,2,3,1), (4,5,7,6)])
        mesh.update()
        MESH_CACHE[key] = mesh
    obj = bpy.data.objects.new(name, MESH_CACHE[key])
    bpy.context.collection.objects.link(obj)
    obj.location = location
    return finish(obj, name, surface, parent, min(bevel, min(dimensions) / 4))


def ellipsoid(name, location, scale, surface, parent=None):
    """Shape rounded anatomical or mechanical detail with smooth, non-uniform silhouettes."""
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, location=location)
    obj = bpy.context.object
    obj.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    for face in obj.data.polygons:
        face.use_smooth = True
    return finish(obj, name, surface, parent)


def rod(name, start, end, radius, surface, parent=None):
    """Build a support, hydraulic rod or pipe aligned between measured endpoints."""
    delta = Vector(end) - Vector(start)
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=radius, depth=delta.length, location=(Vector(start) + Vector(end)) / 2)
    obj = bpy.context.object
    obj.rotation_euler = delta.to_track_quat('Z', 'Y').to_euler()
    return finish(obj, name, surface, parent, .008)


def lettering(text, location, size, surface, rotation=(0, 0, 0), parent=None):
    """Add original operational signage and labels as editable Blender text."""
    curve = bpy.data.curves.new(text, "FONT")
    curve.body, curve.size, curve.extrude = text, size, .0005
    obj = bpy.data.objects.new(text, curve)
    bpy.context.collection.objects.link(obj)
    obj.location, obj.rotation_euler, obj.parent = location, rotation, parent
    obj.data.materials.append(surface)
    return obj


def loft(name, rings, surface, parent=None):
    """Create original tailored anatomy or bodywork from elliptical cross-sections, with closed caps."""
    vertices = [(center[0] + radius_x * math.cos(index * math.tau / 12),
                 center[1] + radius_y * math.sin(index * math.tau / 12), center[2])
                for center, radius_x, radius_y in rings for index in range(12)]
    faces = [tuple(reversed(range(12)))]
    for ring in range(len(rings) - 1):
        for index in range(12):
            faces.append((ring * 12 + index, ring * 12 + (index + 1) % 12,
                          (ring + 1) * 12 + (index + 1) % 12, (ring + 1) * 12 + index))
    faces.append(tuple(range((len(rings) - 1) * 12, len(rings) * 12)))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    for face in mesh.polygons:
        face.use_smooth = True
    return finish(obj, name, surface, parent)


def pallet(location, materials):
    """Construct wooden pallet runners and separated deck slats at industrial scale."""
    horizontal, vertical, height = location
    for offset in (-.44, 0, .44):
        block("Pallet runner", (horizontal + offset, vertical, height + .07), (.1, .95, .12), materials["wood"], bevel=.008)
    for index in range(5):
        block("Pallet deck slat", (horizontal, vertical + (index - 2) * .2, height + .15), (1.15, .17, .045), materials["wood"], bevel=.004)


def warehouse(materials):
    """Build the floorplan, storage system, loading bays, barriers, lighting and CCTV hardware."""
    generator = random.Random(42)
    floor = block("Sealed concrete slab", (12, 9, -.12), (27, 21, .24), materials["concrete"], bevel=.01)
    nodes = materials["concrete"].node_tree
    noise = nodes.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value, noise.inputs["Detail"].default_value = 32, 3
    bump = nodes.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = .16, .035
    nodes.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nodes.links.new(bump.outputs["Normal"], nodes.nodes.get("Principled BSDF").inputs["Normal"])
    for horizontal in range(0, 25, 4):
        block("Concrete expansion joint", (horizontal, 9, .001), (.012, 20, .002), materials["joint"], bevel=0)
    for vertical in range(0, 19, 4):
        block("Concrete expansion joint", (12, vertical, .001), (26, .012, .002), materials["joint"], bevel=0)
    block("Rear masonry", (12, 19, 4), (27, .25, 8), materials["wall"])
    block("West masonry", (-1.4, 9, 4), (.25, 20, 8), materials["wall"])
    for horizontal in (4, 12, 20):
        block("Structural I beam", (horizontal, 9, 7.8), (.22, 20, .4), materials["steel"])
        for vertical in (1, 18):
            block("Structural column", (horizontal, vertical, 3.9), (.24, .24, 7.8), materials["steel"])
    for rack in RACKS:
        horizontal, vertical = rack["x"], rack["y"]
        for lateral in (-1.8, 1.8):
            for depth in (-.65, .65):
                block(f"{rack['id']} upright", (horizontal + lateral, vertical + depth, 2.35), (.10, .10, 4.7), materials["rack"])
                block("Rack foot plate", (horizontal + lateral, vertical + depth, .04), (.25, .25, .08), materials["steel"])
            for height in (.5, 1.6, 2.7, 3.8):
                rod("Rack diagonal brace", (horizontal + lateral, vertical - .65, height),
                    (horizontal + lateral, vertical + .65, height + .85), .025, materials["rack"])
        for height in (.3, 1.8, 3.3):
            for depth in (-.65, .65):
                block("Orange load beam", (horizontal, vertical + depth, height), (3.7, .12, .15), materials["orange"])
            block("Steel mesh shelf", (horizontal, vertical, height + .05), (3.6, 1.3, .035), materials["steel"], bevel=0)
            for lateral in (-1.12, .2, 1.25):
                pallet((horizontal + lateral, vertical, height + .08), materials)
                box_height = generator.uniform(.65, 1.1)
                block("Strapped inventory carton", (horizontal + lateral, vertical, height + .27 + box_height / 2),
                      (.91, 1.0, box_height), materials[generator.choice(("carton", "carton_light"))])
                block("Inventory binding tape", (horizontal + lateral, vertical - .506, height + .27 + box_height / 2),
                      (.045, .008, box_height), materials["tape"], bevel=0)
                block("Inventory shipping label", (horizontal + lateral + .21, vertical - .513, height + .4 + box_height / 2),
                      (.23, .008, .14), materials["white"], bevel=0)
        lettering(rack["id"], (horizontal - 1.6, vertical - .73, 2.6), .19, materials["white"], (math.pi / 2, 0, 0))
    for vertical in (6.5, 10):
        block("Vehicle lane yellow edge", (12, vertical, .007), (23, .09, .012), materials["yellow"], bevel=.001)
    for horizontal in range(1, 24, 3):
        block("Vehicle centre dash", (horizontal, 8.25, .008), (1.2, .055, .013), materials["yellow"], bevel=.001)
    for index in range(9):
        block("Pedestrian crossing stripe", (12, 6.65 + index * .39, .014), (2.35, .19, .015), materials["white"], bevel=.001)
    for vertical in (2.8, 4.2):
        block("Pedestrian route line", (12, vertical, .008), (23, .065, .012), materials["white"], bevel=.001)
    lettering("PEDESTRIAN ROUTE", (2.1, 3.05, .025), .30, materials["white"])
    lettering("CROSSING", (10.6, 5.5, .025), .28, materials["yellow"])
    for horizontal in (2, 21):
        for vertical in (4.8, 5.3, 5.8):
            rod("Impact bollard", (horizontal, vertical, .04), (horizontal, vertical, 1.1), .09, materials["yellow"])
            block("Bollard black band", (horizontal, vertical, .72), (.185, .185, .16), materials["rubber"])
        rod("Safety barrier top", (horizontal, 4.8, .9), (horizontal, 5.8, .9), .065, materials["yellow"])
    for horizontal, text in ((2.5, "LOADING 01"), (19, "UNLOADING 02")):
        for vertical in (.5, 2.4):
            block("Loading zone edge", (horizontal + 1, vertical, .009), (3.8, .065, .015), materials["yellow"])
        lettering(text, (horizontal - .65, .9, .03), .25, materials["yellow"])
        pallet((horizontal + .8, 1.75, .015), materials)
    for horizontal in (10, 15):
        block("Loading door frame", (horizontal, 18.82, 2), (3.5, .15, 4), materials["steel"])
        block("Loading door", (horizontal, 18.71, 1.9), (3.15, .12, 3.7), materials["door"])
        for height in range(1, 15):
            block("Roller shutter seam", (horizontal, 18.64, height * .24), (3.13, .012, .018), materials["steel"], bevel=0)
    for horizontal in (3, 11, 19):
        for vertical in (5, 12, 17):
            block("Ceiling luminaire housing", (horizontal, vertical, 7.55), (1.8, .45, .12), materials["steel"])
            block("Ceiling luminaire diffuser", (horizontal, vertical, 7.47), (1.65, .38, .025), materials["lamp"])
            data = bpy.data.lights.new("Industrial high bay", "AREA")
            data.energy, data.shape, data.size = 1150, 'RECTANGLE', 4
            data.size_y = 2
            light = bpy.data.objects.new(data.name, data)
            bpy.context.collection.objects.link(light)
            light.location = (horizontal, vertical, 7.4)
    rod("CCTV mounting arm", (21, -.8, 7.8), (21, -.8, 8.5), .04, materials["steel"])
    housing = block("Fixed security camera housing", (21, -.8, 8.5), (.28, .5, .2), materials["white"])
    housing.rotation_euler.x = math.radians(-28)
    return floor


def bind(obj, rig, bone):
    """Bind each tailored mesh section to a real editable armature using explicit vertex weights."""
    group = obj.vertex_groups.new(name=bone)
    group.add(list(range(len(obj.data.vertices))), 1, 'REPLACE')
    modifier = obj.modifiers.new("Worker skeletal deformation", "ARMATURE")
    modifier.object = rig
    obj.parent = rig
    return obj


def human(name, materials, parent=None, seated=False):
    """Model and rig a clothed worker with shaped limbs, boots, face, hands, vest and hard hat."""
    bpy.ops.object.armature_add()
    rig = bpy.context.object
    rig.name = name
    rig.parent = parent
    bpy.ops.object.mode_set(mode='EDIT')
    rig.data.edit_bones.remove(rig.data.edit_bones[0])
    endpoints = {"torso": ((0, 0, .95), (0, 0, 1.48)), "head": ((0, 0, 1.48), (0, 0, 1.77))}
    for side, lateral in (("L", -.12), ("R", .12)):
        endpoints[f"thigh.{side}"] = ((0, lateral, .95), (.03, lateral, .53))
        endpoints[f"shin.{side}"] = ((.03, lateral, .53), (0, lateral, .13))
        endpoints[f"foot.{side}"] = ((0, lateral, .13), (.19, lateral, .13))
        shoulder = -.24 if side == "L" else .24
        endpoints[f"upperarm.{side}"] = ((0, shoulder, 1.45), (.04, shoulder * 1.12, 1.17))
        endpoints[f"forearm.{side}"] = ((.04, shoulder * 1.12, 1.17), (.08, shoulder * 1.1, .94))
    for bone_name, (head, tail) in endpoints.items():
        bone = rig.data.edit_bones.new(bone_name)
        bone.head, bone.tail = head, tail
    bpy.ops.object.mode_set(mode='OBJECT')
    torso = loft("Tailored high visibility vest", [((0, 0, .91), .14, .17), ((0, 0, 1.02), .16, .18),
                 ((0, 0, 1.28), .19, .235), ((0, 0, 1.43), .17, .24), ((0, 0, 1.48), .10, .13)], materials["vest"])
    bind(torso, rig, "torso")
    for height in (1.09, 1.18):
        band = loft("Reflective vest horizontal tape", [((0, 0, height), .176, .218), ((0, 0, height + .045), .179, .223)], materials["reflective"])
        bind(band, rig, "torso")
    for lateral in (-.15, .15):
        tape = block("Reflective shoulder strip", (.176, lateral, 1.34), (.018, .038, .24), materials["reflective"])
        bind(tape, rig, "torso")
    bind(block("Vest front fastening", (.176, 0, 1.25), (.018, .018, .37), materials["rubber"]), rig, "torso")
    bind(ellipsoid("Neck", (0, 0, 1.52), (.075, .075, .1), materials["skin"]), rig, "head")
    bind(ellipsoid("Worker face", (.015, 0, 1.66), (.105, .085, .14), materials["skin"]), rig, "head")
    bind(ellipsoid("Nose", (.119, 0, 1.66), (.028, .022, .035), materials["skin"]), rig, "head")
    for lateral in (-.083, .083):
        bind(ellipsoid("Ear", (.0, lateral, 1.65), (.025, .016, .04), materials["skin"]), rig, "head")
        bind(ellipsoid("Eye", (.106, lateral * .49, 1.7), (.007, .009, .007), materials["rubber"]), rig, "head")
    bind(ellipsoid("Moulded safety helmet", (0, 0, 1.79), (.125, .112, .075), materials["helmet"]), rig, "head")
    bind(ellipsoid("Safety helmet brim", (.02, 0, 1.755), (.155, .135, .014), materials["helmet"]), rig, "head")
    for side in ("L", "R"):
        for part, widths in (("thigh", (.11, .105, .085)), ("shin", (.083, .079, .066)),
                             ("upperarm", (.075, .082, .065)), ("forearm", (.065, .058, .047))):
            head, tail = map(Vector, endpoints[f"{part}.{side}"])
            surface = materials["trousers"] if part in ("thigh", "shin") else materials["shirt"]
            obj = loft(f"Shaped {part} {side}", [(head.lerp(tail, fraction), radius, radius * .9)
                       for fraction, radius in zip((0, .45, 1), widths)], surface)
            bind(obj, rig, f"{part}.{side}")
        ankle = Vector(endpoints[f"foot.{side}"][0])
        bind(ellipsoid(f"Leather safety boot {side}", ankle + Vector((.06, 0, -.038)), (.17, .082, .09), materials["boots"]), rig, f"foot.{side}")
        bind(block(f"Treaded boot sole {side}", ankle + Vector((.055, 0, -.095)), (.29, .15, .035), materials["rubber"], bevel=.015), rig, f"foot.{side}")
        hand = Vector(endpoints[f"forearm.{side}"][1])
        bind(ellipsoid(f"Work glove {side}", hand + Vector((.01, 0, -.025)), (.055, .043, .065), materials["gloves"]), rig, f"forearm.{side}")
    return {"rig": rig, "rest": endpoints, "seated": seated}


def pose_bone(worker, bone_name, head, tail):
    """Set one skeletal segment in armature space; bake Blender 4.1 legacy action channels."""
    bone = worker["rig"].pose.bones[bone_name]
    delta = Vector(tail) - Vector(head)
    rest_length = (Vector(worker["rest"][bone_name][1]) - Vector(worker["rest"][bone_name][0])).length
    bone.matrix = Matrix.Translation(Vector(head)) @ delta.to_track_quat('Y', 'Z').to_matrix().to_4x4() @ Matrix.Diagonal((1, delta.length / rest_length, 1, 1))


def pose_worker(worker, distance_m, speed):
    """Solve grounded stance/swing legs with a two-link knee, adding reciprocal arms and a subtle body bob."""
    seated = worker["seated"]
    phase = distance_m / 1.32
    bob = .012 * math.cos(phase * math.tau * 2) if speed > .08 and not seated else 0
    body_offset = -.25 if seated else bob
    pose_bone(worker, "torso", (0, 0, .95 + body_offset), (0, 0, 1.48 + body_offset))
    pose_bone(worker, "head", (0, 0, 1.48 + body_offset), (0, 0, 1.77 + body_offset))
    for side, lateral, offset in (("L", -.12, 0), ("R", .12, .5)):
        cycle = (phase + offset) % 1
        swing = math.sin((phase + offset) * math.tau)
        if seated:
            hip, knee, ankle = (0, lateral, .7), (.40, lateral, .54), (.55, lateral, .13)
        else:
            if cycle < .62:
                forward, lift = (.31 - cycle) * 1.32, 0
            else:
                fraction = (cycle - .62) / .38
                forward, lift = -.4092 + .8184 * (1 - math.cos(fraction * math.pi)) / 2, .16 * math.sin(fraction * math.pi)
            if speed < .08:
                forward, lift = 0, 0
            hip, ankle = Vector((0, lateral, .95 + bob)), Vector((forward, lateral, .13 + lift))
            delta = ankle - hip
            length = min(delta.length, .939)
            direction = delta.normalized()
            knee = hip + direction * (length / 2) + Vector((-direction.z, 0, direction.x)) * math.sqrt(max(0, .47 ** 2 - (length / 2) ** 2))
        pose_bone(worker, f"thigh.{side}", hip, knee)
        pose_bone(worker, f"shin.{side}", knee, ankle)
        pose_bone(worker, f"foot.{side}", ankle, Vector(ankle) + Vector((.19, 0, 0)))
        shoulder_y = -.24 if side == "L" else .24
        shoulder = (0, shoulder_y, 1.45 + body_offset)
        elbow = (.22 if seated else .06 - .1 * swing, shoulder_y * 1.12, 1.17 + body_offset)
        hand = (.44 if seated else .08 - .22 * swing, shoulder_y * 1.1, 1.13 + body_offset if seated else .94 + body_offset)
        pose_bone(worker, f"upperarm.{side}", shoulder, elbow)
        pose_bone(worker, f"forearm.{side}", elbow, hand)


def forklift(name, materials):
    """Build a detailed original counterbalance forklift: curved bodywork, four wheels, mast, tines, cab and driver."""
    root = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(root)
    loft("Cast counterweight", [((-.4, 0, .42), .80, .61), ((-.4, 0, .66), .82, .64),
         ((-.43, 0, 1.08), .75, .62), ((-.45, 0, 1.2), .62, .52)], materials["yellow"], root)
    block("Forklift chassis", (0, 0, .48), (2.2, 1.22, .27), materials["steel"], root, .08)
    block("Engine hood", (-.55, 0, 1.16), (1, 1.12, .23), materials["yellow"], root, .10)
    for index in range(7):
        block("Counterweight cooling grille", (-1.19, (index - 3) * .12, .88), (.025, .07, .22), materials["rubber"], root, .008)
    block("Operator footwell", (.3, 0, .75), (.95, 1.2, .13), materials["rubber"], root)
    block("Suspension seat", (-.25, 0, 1.14), (.53, .63, .16), materials["boots"], root, .06)
    seatback = block("Seat backrest", (-.52, 0, 1.46), (.14, .60, .6), materials["boots"], root, .06)
    seatback.rotation_euler.y = -.12
    wheels = []
    for horizontal in (-.78, .72):
        for lateral in (-.68, .68):
            pivot = bpy.data.objects.new("Steered wheel pivot", None)
            bpy.context.collection.objects.link(pivot)
            pivot.parent, pivot.location = root, (horizontal, lateral, .37)
            bpy.ops.mesh.primitive_torus_add(major_radius=.265, minor_radius=.105, major_segments=24, minor_segments=10)
            tire = finish(bpy.context.object, "Industrial rubber tyre", materials["rubber"], pivot)
            tire.rotation_euler.x = math.pi / 2
            for face in tire.data.polygons:
                face.use_smooth = True
            rim = rod("Wheel rim", (0, -.095, 0), (0, .095, 0), .19, materials["steel"], pivot)
            for index in range(6):
                angle = index * math.tau / 6
                rod("Wheel lug", (.12 * math.cos(angle), -.11, .12 * math.sin(angle)),
                    (.12 * math.cos(angle), .11, .12 * math.sin(angle)), .018, materials["chrome"], pivot)
            wheels.append((pivot, tire, horizontal < 0))
    for lateral in (-.57, .57):
        for horizontal in (-.75, .65):
            rod("Overhead guard pillar", (horizontal, lateral, .85), (horizontal, lateral, 2.47), .043, materials["steel"], root)
        rod("Overhead guard roof rail", (-.83, lateral, 2.47), (.76, lateral, 2.47), .055, materials["steel"], root)
    for horizontal in (-.7, -.35, 0, .35, .7):
        block("Overhead guard crossbar", (horizontal, 0, 2.5), (.065, 1.2, .065), materials["steel"], root)
    for lateral in (-.43, .43):
        block("Mast outer channel", (.93, lateral, 1.65), (.18, .12, 2.7), materials["steel"], root)
        block("Mast inner carriage", (1.03, lateral, 1.13), (.13, .09, 1.75), materials["chrome"], root)
        rod("Tilt hydraulic cylinder", (.55, lateral, .42), (.99, lateral, 1.15), .055, materials["steel"], root)
        rod("Lift hydraulic piston", (1.03, lateral, .32), (1.03, lateral, 1.65), .025, materials["chrome"], root)
        block("Fork vertical heel", (1.14, lateral, .56), (.11, .13, .9), materials["steel"], root)
        block("Forged load tine", (1.62, lateral, .14), (1.06, .13, .065), materials["steel"], root, .018)
    for height in (.35, 1.1, 2.7):
        block("Mast crossmember", (.94, 0, height), (.12, .95, .12), materials["steel"], root)
    for index in range(7):
        block("Load backrest vertical", (1.14, (index - 3) * .14, .93), (.07, .035, 1.05), materials["steel"], root, .008)
    rod("Steering column", (.25, 0, .85), (.43, 0, 1.54), .035, materials["steel"], root)
    bpy.ops.mesh.primitive_torus_add(major_radius=.17, minor_radius=.018, major_segments=20, minor_segments=8, location=(.43, 0, 1.54))
    finish(bpy.context.object, "Steering wheel", materials["rubber"], root)
    for lateral in (-.45, .45):
        block("Front work lamp", (.73, lateral, 2.27), (.12, .16, .1), materials["lamp"], root)
    block("Rear identification plate", (-1.235, 0, .68), (.02, .45, .17), materials["white"], root)
    for lateral in (-.48, .48):
        block("Rear brake lamp", (-1.21, lateral, 1.02), (.035, .14, .1), materials["red"], root)
        lettering("FS", (-.54, lateral * 1.3, 1.13), .17, materials["rubber"], (math.pi / 2, 0, 0), root)
    driver = human(f"{name} seated operator", materials, root, seated=True)
    driver["rig"].location = (-.19, 0, .55)
    pose_worker(driver, 0, 0)
    return {"root": root, "wheels": wheels, "driver": driver}


def camera(name, location, target, lens=36, orthographic=False):
    """Create named CCTV, plan and inspection cameras in the same metre-based scene."""
    data = bpy.data.cameras.new(name)
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat('-Z', 'Y').to_euler()
    data.lens, data.clip_end = lens, 200
    if orthographic:
        data.type, data.ortho_scale = 'ORTHO', 27
    return obj


def actor_meshes(root):
    """Collect descendant geometry, including rigged clothes, for evaluated amodal bounding boxes."""
    return [obj for obj in root.children_recursive if obj.type == 'MESH']


def bake(scene, actors, scenario):
    """Bake every authored pose at delivery FPS, recording world distance for foot planting and wheel rotation."""
    distances = {identifier: 0 for identifier in actors}
    previous = {}
    for frame_number in range(1, FRAME_COUNT + 1):
        scene.frame_set(frame_number)
        timestamp = (frame_number - 1) / FPS
        for state in sample(scenario, timestamp):
            identifier = state["id"]
            position = state["position_m"]
            if identifier in previous:
                distances[identifier] += math.dist(position, previous[identifier])
            previous[identifier] = position
            actor = actors[identifier]
            root = actor.get("root", actor.get("rig"))
            root.location, root.rotation_euler.z = (*position, 0), state["yaw_rad"]
            root.keyframe_insert("location", frame=frame_number)
            root.keyframe_insert("rotation_euler", frame=frame_number)
            if state["label"] == "pedestrian":
                pose_worker(actor, distances[identifier], state["speed_m_s"])
                for bone in root.pose.bones:
                    bone.rotation_mode = 'QUATERNION'
                    for channel in ("location", "rotation_quaternion", "scale"):
                        bone.keyframe_insert(channel, frame=frame_number)
            else:
                _, ahead = sample_velocity(scenario, identifier, min(DURATION_S, timestamp + .1))
                curvature = 0
                if state["speed_m_s"] > .15 and math.hypot(*ahead) > .15:
                    yaw_ahead = math.atan2(ahead[1], ahead[0])
                    curvature = math.atan2(math.sin(yaw_ahead - state["yaw_rad"]), math.cos(yaw_ahead - state["yaw_rad"])) / .1
                for pivot, tire, rear in actor["wheels"]:
                    pivot.rotation_euler.z = -math.atan(1.5 * curvature / max(.15, state["speed_m_s"])) if rear else 0
                    pivot.keyframe_insert("rotation_euler", frame=frame_number)
                    tire.rotation_euler.y = distances[identifier] / .37
                    tire.keyframe_insert("rotation_euler", frame=frame_number)
    for obj in bpy.data.objects:
        if obj.animation_data and obj.animation_data.action:
            for curve in obj.animation_data.action.fcurves:
                for key in curve.keyframe_points:
                    key.interpolation = 'LINEAR'


def sample_velocity(scenario, identifier, timestamp):
    """Read another timestamp only for animation steering, never for engine predictions."""
    actor = next(item for item in sample(scenario, timestamp) if item["id"] == identifier)
    return actor["position_m"], actor["velocity_m_s"]


def export_metadata(scene, actors, scenario, output):
    """Export evaluated camera projection, exact actor poses, amodal boxes and multi-ray visibility per frame."""
    started = time.perf_counter()
    width, height = scene.render.resolution_x, scene.render.resolution_y
    shot = scene.camera
    matrices = {name: [list(row) for row in obj.matrix_world] for name, obj in (("cctv", shot),
                ("bird_eye", bpy.data.objects["Bird's-eye camera"]), ("inspection", bpy.data.objects["Inspection camera"]))}
    matrix = shot.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=width, y=height, scale_x=1, scale_y=1) @ shot.matrix_world.inverted()
    camera_record = {"id": "warehouse-cctv-01", "image_size": [width, height], "lens_mm": shot.data.lens,
        "sensor_width_mm": shot.data.sensor_width, "camera_to_world": matrices["cctv"],
        "world_to_clip": [list(row) for row in matrix], "camera_poses": matrices,
        "convention": "Blender right handed Z-up; image origin top-left; positions in metres"}
    controls = [[horizontal, vertical] for vertical in (1, 6, 12, 17) for horizontal in (1, 8, 16, 23)]
    def project(position):
        """Project world coordinates using the evaluated fixed Blender camera."""
        clip = matrix @ Vector((*position, 1))
        return [(clip.x / clip.w + 1) * width / 2, (1 - clip.y / clip.w) * height / 2]
    camera_record["floor_controls_m"] = controls
    camera_record["image_controls_px"] = [project((*point, 0)) for point in controls]
    frames = []
    for frame_number in range(1, FRAME_COUNT + 1):
        scene.frame_set(frame_number)
        graph = bpy.context.evaluated_depsgraph_get()
        graph.update()
        timestamp = (frame_number - 1) / FPS
        states = sample(scenario, timestamp)
        for state in states:
            actor = actors[state["id"]]
            root = actor.get("root", actor.get("rig"))
            meshes = actor_meshes(root)
            projected = []
            for obj in meshes:
                evaluated = obj.evaluated_get(graph)
                projected.extend(project(evaluated.matrix_world @ Vector(corner)) for corner in evaluated.bound_box)
            state["box_px"] = [min(point[0] for point in projected), min(point[1] for point in projected),
                               max(point[0] for point in projected), max(point[1] for point in projected)]
            state["box_kind"] = "amodal evaluated-mesh bounding box; not detector output"
            state["ground_contact_px"] = project(state["ground_contact_m"])
            visible = 0
            for height_above in (.55, 1.1, 1.65) if state["label"] == "pedestrian" else (.6, 1.2, 2.1):
                target = Vector((*state["position_m"], height_above))
                direction = target - shot.location
                hit, _, _, _, obj, _ = scene.ray_cast(graph, shot.location, direction.normalized(), distance=direction.length)
                if not hit or obj.original in meshes:
                    visible += 1
            state["visibility_fraction"] = visible / 3
            state["visibility_kind"] = "three body-height camera rays; not pixel segmentation"
        frames.append({"frame_number": frame_number, "timestamp_s": timestamp, "objects": states})
    payload = {"schema_version": 1, "scenario": scenario, "label": SCENARIOS[scenario][0], "description": SCENARIOS[scenario][1],
        "fps": FPS, "frame_count": FRAME_COUNT, "duration_s": DURATION_S, "image_size": [width, height],
        "floor_size_m": [24, 18], "racks": RACKS, "camera": camera_record, "frames": frames,
        "provenance": "Original procedural Blender 4.1.1 warehouse / exact synthetic identities / no YOLO inference",
        "limitations": ["No real-world safety validation", "Amodal boxes and three-ray visibility are not segmentation",
                        "No impact or injury physics", "Authored paths are not calibrated warehouse behaviour"]}
    (output / "ground_truth.json").write_text(json.dumps(payload, separators=(',', ':'), allow_nan=False), encoding='utf8')
    return time.perf_counter() - started


def main():
    """Build one reproducible scenario, save its editable scene, and run only the explicitly requested render budget."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=SCENARIOS, default="conflict")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/phase8/scenarios/conflict")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--render", choices=("stills", "benchmark", "clip", "none"), default="stills")
    arguments = parser.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.unit_settings.system, scene.unit_settings.scale_length = 'METRIC', 1
    scene.render.engine = 'BLENDER_EEVEE'
    scene.eevee.taa_render_samples = arguments.samples
    scene.eevee.use_gtao, scene.eevee.gtao_distance, scene.eevee.gtao_factor = True, 3, 1.3
    scene.eevee.use_soft_shadows = True
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = arguments.width, round(arguments.width * 9 / 16), 100
    scene.render.fps, scene.frame_start, scene.frame_end = FPS, 1, FRAME_COUNT
    scene.render.threads_mode, scene.render.threads = 'FIXED', 6
    scene.view_settings.view_transform = 'AgX'
    scene.world.use_nodes = True
    scene.world.node_tree.nodes['Background'].inputs['Color'].default_value = (.55, .65, .8, 1)
    scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value = .35
    palette = {"concrete": ((.31, .32, .31), .8, 0), "joint": ((.15, .16, .16), .9, 0),
        "wall": ((.63, .66, .65), .85, 0), "steel": ((.09, .12, .14), .35, .7),
        "rack": ((.09, .20, .31), .4, .65), "orange": ((.9, .22, .045), .4, .2),
        "wood": ((.41, .27, .12), .85, 0), "carton": ((.48, .34, .19), .9, 0),
        "carton_light": ((.65, .51, .32), .85, 0), "tape": ((.72, .59, .38), .5, 0),
        "white": ((.88, .89, .86), .6, 0), "yellow": ((1, .58, .025), .34, .2),
        "rubber": ((.025, .028, .029), .86, 0), "chrome": ((.57, .61, .65), .25, .85),
        "vest": ((.67, .94, .025), .7, 0), "reflective": ((.73, .76, .76), .28, .4),
        "skin": ((.47, .27, .16), .65, 0), "shirt": ((.07, .13, .19), .85, 0),
        "trousers": ((.045, .07, .10), .9, 0), "boots": ((.055, .04, .026), .65, 0),
        "helmet": ((.91, .92, .89), .32, .05), "gloves": ((.22, .20, .16), .9, 0),
        "red": ((.7, .025, .015), .3, 0), "door": ((.38, .43, .46), .45, .6)}
    materials = {name: material(name, *values) for name, values in palette.items()}
    materials["lamp"] = material("Luminous opal diffuser", (.9, .95, 1), .3, emission=3)
    print("FACTORYSHIELD_BUILD materials ready", flush=True)
    warehouse(materials)
    print("FACTORYSHIELD_BUILD warehouse ready", flush=True)
    scene.camera = camera("CCTV camera", (21, -3, 9), (11.5, 8.5, .65), lens=36)
    camera("Bird's-eye camera", (12, 9, 28), (12, 9, 0), orthographic=True)
    camera("Inspection camera", (17, 1, 4), (10, 8.5, 1), lens=45)
    actors = {}
    for state in sample(arguments.scenario, 0):
        actors[state["id"]] = forklift(state["id"], materials) if state["label"] == "forklift" else human(state["id"], materials)
    if arguments.scenario == "low_light":
        scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value = .055
        for light in bpy.data.lights:
            light.energy *= .12
    print("FACTORYSHIELD_BUILD actors ready", flush=True)
    bake(scene, actors, arguments.scenario)
    print("FACTORYSHIELD_BUILD animation baked", flush=True)
    metadata_seconds = export_metadata(scene, actors, arguments.scenario, output)
    scene.frame_set(145)
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "warehouse.blend"))
    build_seconds = time.perf_counter() - started
    renders = []
    frames = (1, 121, 169, 216) if arguments.render == "stills" else range(145, 157) if arguments.render == "benchmark" else range(1, FRAME_COUNT + 1) if arguments.render == "clip" else ()
    scene.render.image_settings.file_format = 'JPEG'
    scene.render.image_settings.quality = 90
    directory = output / "frames"
    directory.mkdir(exist_ok=True)
    for frame_number in frames:
        scene.frame_set(frame_number)
        scene.render.filepath = str(directory / f"{frame_number:06d}.jpg")
        render_started = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        renders.append({"frame_number": frame_number, "seconds": time.perf_counter() - render_started,
                        "bytes": Path(scene.render.filepath).stat().st_size})
        print(f"FACTORYSHIELD_RENDER {json.dumps(renders[-1])}", flush=True)
    if arguments.render == "stills":
        scene.camera = bpy.data.objects["Inspection camera"]
        scene.frame_set(145)
        scene.render.filepath = str(output / "inspection.jpg")
        bpy.ops.render.render(write_still=True)
        scene.camera = bpy.data.objects["Bird's-eye camera"]
        scene.render.filepath = str(output / "bird_eye.jpg")
        bpy.ops.render.render(write_still=True)
    report = {"blender_version": bpy.app.version_string, "scenario": arguments.scenario, "width": arguments.width,
        "samples": arguments.samples, "build_seconds": build_seconds, "metadata_seconds": metadata_seconds,
        "render_mode": arguments.render, "renders": renders, "total_seconds": time.perf_counter() - started,
        "object_count": len(bpy.data.objects), "frame_count": FRAME_COUNT}
    (output / f"render-{arguments.render}.json").write_text(json.dumps(report, indent=2), encoding='utf8')
    print("FACTORYSHIELD_COMPLETE " + json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
