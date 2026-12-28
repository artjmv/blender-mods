"""Generate texture_nodes_essentials.blend (Bevel / Mask to SDF / Constants / Is It Odd Or Even / If (Float) / If (Color) / Polygon node groups).

The Essentials .blend assets are normally versioned through Git LFS, but GitHub
rejects new LFS objects on public forks, so this file is generated instead of
committed. Run with the Blender binary built from this tree:

    blender --background --factory-startup \
        --python assets/nodes/generate_texture_nodes_essentials.py

It writes assets/nodes/texture_nodes_essentials.blend next to this script
(git-ignored). Delete that file and re-run to regenerate it from scratch.
"""

import bpy
import os
import sys

CATALOG_ID_TEXTURES_FILTER = "f287d24e-a294-47ac-8f5a-e5d1dcd8538f"

BEVEL = {'name': 'Bevel',
 'tree_type': 'TextureNodeTree',
 'catalog_id': 'f287d24e-a294-47ac-8f5a-e5d1dcd8538f',
 'interface': [{'name': 'Height',
                'in_out': 'OUTPUT',
                'socket_type': 'NodeSocketFloat',
                'default': 0.0,
                'min': -3.4028234663852886e+38,
                'max': 3.4028234663852886e+38},
               {'name': 'Mode', 'in_out': 'INPUT', 'socket_type': 'NodeSocketMenu', 'default': 'Signed'},
               {'name': 'Input Mode',
                'in_out': 'INPUT',
                'socket_type': 'NodeSocketMenu',
                'default': 'Mask 0 - 1',
                'description': 'Mask'},
               {'name': 'Input',
                'in_out': 'INPUT',
                'socket_type': 'NodeSocketFloat',
                'default': 0.0,
                'min': -10000.0,
                'max': 10000.0},
               {'name': 'Width',
                'in_out': 'INPUT',
                'socket_type': 'NodeSocketFloat',
                'default': 0.0,
                'min': -10000.0,
                'max': 10000.0},
               {'name': 'Smooth',
                'in_out': 'INPUT',
                'socket_type': 'NodeSocketFloat',
                'default': 0.0,
                'min': -10000.0,
                'max': 10000.0}],
 'nodes': [{'name': 'Group Output',
            'bl_idname': 'NodeGroupOutput',
            'label': '',
            'location': [438.9001159667969, -14.2412109375],
            'input_defaults': {'0': 0.0}},
           {'name': 'Group Input',
            'bl_idname': 'NodeGroupInput',
            'label': '',
            'location': [30.035400390625, -36.02130126953125],
            'parent': 'Frame Input'},
           {'name': 'Safe Width',
            'bl_idname': 'TextureNodeMath',
            'label': 'Safe width',
            'location': [309.4405517578125, -243.55987548828125],
            'parent': 'Frame Ramp',
            'operation': 'MAXIMUM',
            'use_clamp': False,
            'input_defaults': {'0': 0.5, '1': 9.999999974752427e-07, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'SDF over Width',
            'bl_idname': 'TextureNodeMath',
            'label': 'SDF over width',
            'location': [508.5380859375, -330.262451171875],
            'parent': 'Frame Ramp',
            'operation': 'DIVIDE',
            'use_clamp': False,
            'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Inside Ramp',
            'bl_idname': 'TextureNodeMath',
            'label': 'Inside ramp',
            'location': [809.4405517578125, -133.55987548828125],
            'parent': 'Frame Ramp',
            'operation': 'ADD',
            'use_clamp': True,
            'input_defaults': {'0': 0.5, '1': 0.0, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Outside Ramp',
            'bl_idname': 'TextureNodeMath',
            'label': 'Outside ramp',
            'location': [809.4405517578125, -353.55987548828125],
            'parent': 'Frame Ramp',
            'operation': 'ADD',
            'use_clamp': True,
            'input_defaults': {'0': 1.0, '1': 0.5, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Half Slope',
            'bl_idname': 'TextureNodeMath',
            'label': 'Half slope',
            'location': [809.4405517578125, -573.5598754882812],
            'parent': 'Frame Ramp',
            'operation': 'MULTIPLY',
            'use_clamp': False,
            'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Both Ramp',
            'bl_idname': 'TextureNodeMath',
            'label': 'Centered ramp',
            'location': [809.4405517578125, -793.5598754882812],
            'parent': 'Frame Ramp',
            'operation': 'ADD',
            'use_clamp': True,
            'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Absolute Width',
            'bl_idname': 'TextureNodeMath',
            'label': 'Absolute width',
            'location': [370.5396728515625, -843.5598754882812],
            'parent': 'Frame Ramp',
            'operation': 'ABSOLUTE',
            'use_clamp': False,
            'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Safe Absolute Width',
            'bl_idname': 'TextureNodeMath',
            'label': 'Safe absolute width',
            'location': [620.5396728515625, -843.5598754882812],
            'parent': 'Frame Ramp',
            'operation': 'MAXIMUM',
            'use_clamp': False,
            'input_defaults': {'0': 0.5, '1': 9.999999974752427e-07, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'SDF over Absolute Width',
            'bl_idname': 'TextureNodeMath',
            'label': 'SDF over |width|',
            'location': [620.5396728515625, -1043.559814453125],
            'parent': 'Frame Ramp',
            'operation': 'DIVIDE',
            'use_clamp': False,
            'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Positive Width',
            'bl_idname': 'TextureNodeMath',
            'label': 'Positive is outside',
            'location': [409.1285400390625, -1021.041748046875],
            'parent': 'Frame Ramp',
            'operation': 'GREATER_THAN',
            'use_clamp': False,
            'input_defaults': {'0': 0.5, '1': 0.0, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Signed Ramp',
            'bl_idname': 'TextureNodeMath',
            'label': 'Signed ramp',
            'location': [809.4405517578125, -953.5598754882812],
            'parent': 'Frame Ramp',
            'operation': 'ADD',
            'use_clamp': True,
            'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Mode Selector',
            'bl_idname': 'GeometryNodeMenuSwitch',
            'label': 'Mode',
            'location': [1059.4405517578125, -573.5598754882812],
            'parent': 'Frame Ramp',
            'data_type': 'FLOAT',
            'enum_items': ['Signed', 'Inside', 'Outside', 'Both'],
            'input_defaults': {'1': 0.0, '2': 0.0, '3': 0.0, '4': 0.0},
            'output_defaults': {'0': 0.0, '1': False, '2': False, '3': False, '4': False}},
           {'name': 't Squared',
            'bl_idname': 'TextureNodeMath',
            'label': 't squared',
            'location': [30.0, -266.0],
            'parent': 'Frame Smooth',
            'operation': 'MULTIPLY',
            'use_clamp': False,
            'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Two t',
            'bl_idname': 'TextureNodeMath',
            'label': '2t',
            'location': [30.0, -496.0],
            'parent': 'Frame Smooth',
            'operation': 'MULTIPLY',
            'use_clamp': False,
            'input_defaults': {'0': 0.5, '1': 2.0, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Three minus Two t',
            'bl_idname': 'TextureNodeMath',
            'label': '3 - 2t',
            'location': [300.0, -376.0],
            'parent': 'Frame Smooth',
            'operation': 'SUBTRACT',
            'use_clamp': False,
            'input_defaults': {'0': 3.0, '1': 0.5, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Smooth Step',
            'bl_idname': 'TextureNodeMath',
            'label': 'Smooth step',
            'location': [560.0, -266.0],
            'parent': 'Frame Smooth',
            'operation': 'MULTIPLY',
            'use_clamp': False,
            'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Smooth minus Linear',
            'bl_idname': 'TextureNodeMath',
            'label': 'Smooth minus linear',
            'location': [560.0, -496.0],
            'parent': 'Frame Smooth',
            'operation': 'SUBTRACT',
            'use_clamp': False,
            'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Smooth Amount',
            'bl_idname': 'TextureNodeMath',
            'label': 'Smooth amount',
            'location': [820.0, -376.0],
            'parent': 'Frame Smooth',
            'operation': 'MULTIPLY',
            'use_clamp': False,
            'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Height',
            'bl_idname': 'TextureNodeMath',
            'label': 'Height',
            'location': [1060.0, -376.0],
            'parent': 'Frame Smooth',
            'operation': 'ADD',
            'use_clamp': False,
            'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Reroute.002',
            'bl_idname': 'NodeReroute',
            'label': '',
            'location': [300.0308837890625, -956.7767333984375],
            'parent': 'Frame Ramp',
            'input_defaults': {'0': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Binary mask (Mask to SDF)',
            'bl_idname': 'TextureNodeMath',
            'label': 'Binary mask',
            'location': [39.600341796875, -229.3188934326172],
            'parent': 'Frame Input',
            'operation': 'GREATER_THAN',
            'use_clamp': False,
            'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Invert switch (Mask to SDF)',
            'bl_idname': 'TextureNodeMath',
            'label': 'Invert switch',
            'location': [39.600341796875, -459.31890869140625],
            'parent': 'Frame Input',
            'operation': 'GREATER_THAN',
            'use_clamp': False,
            'input_defaults': {'0': 0.0, '1': 0.5, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Mask minus switch (Mask to SDF)',
            'bl_idname': 'TextureNodeMath',
            'label': 'Mask minus switch',
            'location': [39.600341796875, -679.3189086914062],
            'parent': 'Frame Input',
            'operation': 'SUBTRACT',
            'use_clamp': False,
            'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Interior (Mask to SDF)',
            'bl_idname': 'TextureNodeMath',
            'label': 'Interior',
            'location': [39.600341796875, -899.3189086914062],
            'parent': 'Frame Input',
            'operation': 'ABSOLUTE',
            'use_clamp': False,
            'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Signed distance (Mask to SDF)',
            'bl_idname': 'TextureNodeDistanceTransform',
            'label': 'Signed distance (px)',
            'location': [39.600341796875, -1119.31884765625],
            'parent': 'Frame Input',
            'tileable': True,
            'signed': True,
            'props': {'width': 180.0, 'units': 'PIXELS'},
            'input_defaults': {'0': 0.0, '1': 0.5},
            'output_defaults': {'0': 0.0}},
           {'name': 'Offset px (Mask to SDF)',
            'bl_idname': 'TextureNodeMath',
            'label': 'Offset (px)',
            'location': [319.600341796875, -1119.31884765625],
            'parent': 'Frame Input',
            'operation': 'SUBTRACT',
            'use_clamp': False,
            'input_defaults': {'0': 0.0, '1': 0.0, '2': 0.0},
            'output_defaults': {'0': 0.0}},
           {'name': 'Input Mode Selector',
            'bl_idname': 'GeometryNodeMenuSwitch',
            'label': 'Input Mode',
            'location': [331.6865234375, -262.5673828125],
            'parent': 'Frame Input',
            'data_type': 'FLOAT',
            'enum_items': ['Mask 0 - 1', 'SDF'],
            'input_defaults': {'1': 0.0, '2': 0.0},
            'output_defaults': {'0': 0.0, '1': False, '2': False}},
           {'name': 'Frame Input',
            'bl_idname': 'NodeFrame',
            'label': 'Input Conversion',
            'location': [-2754.0, 471.0],
            'props': {'label_size': 20, 'shrink': True}},
           {'name': 'Frame Ramp',
            'bl_idname': 'NodeFrame',
            'label': 'Bevel Ramp',
            'location': [-2224.0, 493.0],
            'props': {'label_size': 20, 'shrink': True}},
           {'name': 'Frame Smooth',
            'bl_idname': 'NodeFrame',
            'label': 'Smooth + Height',
            'location': [-880.0, 416.0],
            'props': {'label_size': 20, 'shrink': True}},
           {'name': 'Group Input.001',
            'bl_idname': 'NodeGroupInput',
            'label': 'Inputs (Width / Mode)',
            'location': [29.669677734375, -35.9630126953125],
            'parent': 'Frame Ramp'},
           {'name': 'Group Input.002',
            'bl_idname': 'NodeGroupInput',
            'label': 'Inputs (Smooth)',
            'location': [30.0, -36.0],
            'parent': 'Frame Smooth'}],
 'links': [['Safe Width', 0, 'SDF over Width', 1],
           ['SDF over Width', 0, 'Inside Ramp', 0],
           ['SDF over Width', 0, 'Outside Ramp', 1],
           ['SDF over Width', 0, 'Half Slope', 0],
           ['Half Slope', 0, 'Both Ramp', 1],
           ['Absolute Width', 0, 'Safe Absolute Width', 0],
           ['Safe Absolute Width', 0, 'SDF over Absolute Width', 1],
           ['Reroute.002', 0, 'Positive Width', 0],
           ['Positive Width', 0, 'Signed Ramp', 0],
           ['SDF over Absolute Width', 0, 'Signed Ramp', 1],
           ['Signed Ramp', 0, 'Mode Selector', 1],
           ['Inside Ramp', 0, 'Mode Selector', 2],
           ['Outside Ramp', 0, 'Mode Selector', 3],
           ['Both Ramp', 0, 'Mode Selector', 4],
           ['Mode Selector', 0, 't Squared', 0],
           ['Mode Selector', 0, 't Squared', 1],
           ['Mode Selector', 0, 'Two t', 0],
           ['Two t', 0, 'Three minus Two t', 1],
           ['t Squared', 0, 'Smooth Step', 0],
           ['Three minus Two t', 0, 'Smooth Step', 1],
           ['Smooth Step', 0, 'Smooth minus Linear', 0],
           ['Mode Selector', 0, 'Smooth minus Linear', 1],
           ['Smooth minus Linear', 0, 'Smooth Amount', 0],
           ['Mode Selector', 0, 'Height', 0],
           ['Smooth Amount', 0, 'Height', 1],
           ['Height', 0, 'Group Output', 0],
           ['Reroute.002', 0, 'Absolute Width', 0],
           ['Group Input', 2, 'Binary mask (Mask to SDF)', 0],
           ['Binary mask (Mask to SDF)', 0, 'Mask minus switch (Mask to SDF)', 0],
           ['Invert switch (Mask to SDF)', 0, 'Mask minus switch (Mask to SDF)', 1],
           ['Mask minus switch (Mask to SDF)', 0, 'Interior (Mask to SDF)', 0],
           ['Interior (Mask to SDF)', 0, 'Signed distance (Mask to SDF)', 0],
           ['Group Input', 1, 'Input Mode Selector', 0],
           ['Input Mode Selector', 0, 'SDF over Width', 0],
           ['Input Mode Selector', 0, 'SDF over Absolute Width', 0],
           ['Offset px (Mask to SDF)', 0, 'Input Mode Selector', 1],
           ['Group Input', 2, 'Input Mode Selector', 2],
           ['Signed distance (Mask to SDF)', 0, 'Offset px (Mask to SDF)', 1],
           ['Group Input.001', 0, 'Mode Selector', 0],
           ['Group Input.002', 4, 'Smooth Amount', 1],
           ['Group Input.001', 3, 'Reroute.002', 0],
           ['Group Input.001', 3, 'Safe Width', 0]]}

GROUPS = [BEVEL, {'name': 'Mask to SDF', 'tree_type': 'TextureNodeTree', 'catalog_id': 'f287d24e-a294-47ac-8f5a-e5d1dcd8538f', 'interface': [{'name': 'SDF', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -1000000.0, 'max': 1000000.0}, {'name': 'Soft Mask', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': 0.0, 'max': 1.0}, {'name': 'Distance', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': 0.0, 'max': 1000000.0}, {'name': 'Mask', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': 0.0, 'max': 1.0}, {'name': 'Threshold', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.5, 'min': 0.0, 'max': 1.0}, {'name': 'Softness', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 20.0, 'min': 0.0010000000474974513, 'max': 100000.0}, {'name': 'Offset', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -100000.0, 'max': 100000.0}, {'name': 'Invert', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': 0.0, 'max': 1.0}], 'nodes': [{'name': 'Distance Transform', 'bl_idname': 'TextureNodeDistanceTransform', 'label': 'Signed distance (px)', 'location': [-245.0, 160.0], 'tileable': True, 'signed': True, 'input_defaults': {'0': 0.0, '1': 0.5}}, {'name': 'Map Range', 'bl_idname': 'TextureNodeMapRange', 'label': 'Soft Mask', 'location': [445.0, -75.0], 'data_type': 'FLOAT', 'input_defaults': {'0': 1.0, '1': -20.0, '2': 20.0, '3': 0.0, '4': 1.0, '5': 4.0, '6': [0.0, 0.0, 0.0], '7': [0.0, 0.0, 0.0], '8': [1.0, 1.0, 1.0], '9': [0.0, 0.0, 0.0], '10': [1.0, 1.0, 1.0], '11': [4.0, 4.0, 4.0]}}, {'name': 'Group Output', 'bl_idname': 'NodeGroupOutput', 'label': '', 'location': [690.0, 80.0], 'input_defaults': {'0': 0.0, '1': 0.0, '2': 0.0}}, {'name': 'Group Input', 'bl_idname': 'NodeGroupInput', 'label': '', 'location': [-1090.0, 140.0]}, {'name': 'Math.002', 'bl_idname': 'TextureNodeMath', 'label': 'Binary mask', 'location': [-880.0, 180.0], 'operation': 'GREATER_THAN', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Math.003', 'bl_idname': 'TextureNodeMath', 'label': 'Invert switch', 'location': [-880.0, -20.0], 'operation': 'GREATER_THAN', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Math.004', 'bl_idname': 'TextureNodeMath', 'label': 'Mask minus switch', 'location': [-675.0, 120.0], 'operation': 'SUBTRACT', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Math.005', 'bl_idname': 'TextureNodeMath', 'label': 'Interior', 'location': [-470.0, 120.0], 'operation': 'ABSOLUTE', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Group Input.001', 'bl_idname': 'NodeGroupInput', 'label': '', 'location': [-143.26268005371094, -63.96403503417969]}, {'name': 'Math.006', 'bl_idname': 'TextureNodeMath', 'label': 'Offset (px)', 'location': [220.0, 120.0], 'operation': 'SUBTRACT', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Group Input.002', 'bl_idname': 'NodeGroupInput', 'label': '', 'location': [10.0, -300.0]}, {'name': 'Math.007', 'bl_idname': 'TextureNodeMath', 'label': 'Lower limit', 'location': [220.0, -210.0], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': -1.0, '2': 0.0}}, {'name': 'Math.008', 'bl_idname': 'TextureNodeMath', 'label': 'Distance (px)', 'location': [445.0, 125.0], 'operation': 'ABSOLUTE', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}], 'links': [['Map Range', 0, 'Group Output', 1], ['Group Input', 0, 'Math.002', 0], ['Group Input', 1, 'Math.002', 1], ['Group Input', 4, 'Math.003', 0], ['Math.002', 0, 'Math.004', 0], ['Math.003', 0, 'Math.004', 1], ['Math.004', 0, 'Math.005', 0], ['Math.005', 0, 'Distance Transform', 0], ['Group Input.002', 2, 'Math.007', 0], ['Math.006', 0, 'Map Range', 0], ['Math.007', 0, 'Map Range', 1], ['Group Input.002', 2, 'Map Range', 2], ['Math.006', 0, 'Math.008', 0], ['Math.006', 0, 'Group Output', 0], ['Math.008', 0, 'Group Output', 2], ['Group Input.001', 3, 'Math.006', 0], ['Distance Transform', 0, 'Math.006', 1]]}, {'name': 'Constants', 'tree_type': 'TextureNodeTree', 'catalog_id': '73603a96-711f-45fd-b020-9e7f02c0c7af', 'interface': [{'name': 'PI', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -3.4028234663852886e+38, 'max': 3.4028234663852886e+38}, {'name': 'TAU', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -3.4028234663852886e+38, 'max': 3.4028234663852886e+38}, {'name': 'PHI', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -3.4028234663852886e+38, 'max': 3.4028234663852886e+38}, {'name': 'E', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -3.4028234663852886e+38, 'max': 3.4028234663852886e+38}, {'name': 'SQRT2', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -3.4028234663852886e+38, 'max': 3.4028234663852886e+38}], 'nodes': [{'name': 'Group Input', 'bl_idname': 'NodeGroupInput', 'label': '', 'location': [209.48004150390625, 41.150489807128906]}, {'name': 'Group Output', 'bl_idname': 'NodeGroupOutput', 'label': '', 'location': [199.0550079345703, -32.15225601196289], 'input_defaults': {'0': 0.0, '1': 0.0, '2': 0.0, '3': 0.0, '4': 0.0}}, {'name': 'PI', 'bl_idname': 'TextureNodeValue', 'label': 'PI', 'location': [-260.0, 0.0], 'output_defaults': {'0': 3.1415927410125732}}, {'name': 'TAU', 'bl_idname': 'TextureNodeValue', 'label': 'TAU = 2pi', 'location': [-260.0, -70.0], 'output_defaults': {'0': 6.2831854820251465}}, {'name': 'PHI', 'bl_idname': 'TextureNodeValue', 'label': 'PHI', 'location': [-260.0, -140.0], 'output_defaults': {'0': 1.6180340051651}}, {'name': 'E', 'bl_idname': 'TextureNodeValue', 'label': 'E', 'location': [-260.0, -210.0], 'output_defaults': {'0': 2.7182817459106445}}, {'name': 'SQRT2', 'bl_idname': 'TextureNodeValue', 'label': 'SQRT2', 'location': [-260.0, -280.0], 'output_defaults': {'0': 1.4142135381698608}}], 'links': [['PI', 0, 'Group Output', 0], ['TAU', 0, 'Group Output', 1], ['PHI', 0, 'Group Output', 2], ['E', 0, 'Group Output', 3], ['SQRT2', 0, 'Group Output', 4]]}, {'name': 'Is It Odd Or Even', 'tree_type': 'TextureNodeTree', 'catalog_id': 'b89f39ba-2e59-5303-ab86-c980f3871932', 'interface': [{'name': 'Odd', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0}, {'name': 'Integer', 'in_out': 'INPUT', 'socket_type': 'NodeSocketInt', 'default': 8}], 'nodes': [{'name': 'Group Output', 'bl_idname': 'NodeGroupOutput', 'label': '', 'location': [260.0, 0.0]}, {'name': 'Group Input', 'bl_idname': 'NodeGroupInput', 'label': '', 'location': [-540.0, 0.0]}, {'name': 'Math', 'bl_idname': 'TextureNodeMath', 'label': 'Modulo 2', 'location': [-280.0, 0.0], 'operation': 'FLOORED_MODULO', 'input_defaults': {'0': 0.5, '1': 2.0, '2': 0.0}}, {'name': 'Math.001', 'bl_idname': 'TextureNodeMath', 'label': '== 1 (odd)', 'location': [0.0, 0.0], 'operation': 'COMPARE', 'input_defaults': {'0': 0.5, '1': 1.0, '2': 0.0}}], 'links': [['Group Input', 0, 'Math', 0], ['Math', 0, 'Math.001', 0], ['Math.001', 0, 'Group Output', 0]]}
, {'name': 'If (Float)', 'tree_type': 'TextureNodeTree', 'catalog_id': 'b89f39ba-2e59-5303-ab86-c980f3871932', 'interface': [{'name': 'Result', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0}, {'name': 'A', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0}, {'name': 'B', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0}, {'name': 'A > B', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0}, {'name': 'A == B', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0}, {'name': 'A < B', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0}], 'nodes': [{'name': 'Group Input', 'bl_idname': 'NodeGroupInput', 'label': '', 'location': [-640.0, 0.0]}, {'name': 'Group Output', 'bl_idname': 'NodeGroupOutput', 'label': '', 'location': [520.0, 60.0]}, {'name': 'Math', 'bl_idname': 'TextureNodeMath', 'label': 'A > B', 'location': [-420.0, 200.0], 'operation': 'GREATER_THAN', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Math.001', 'bl_idname': 'TextureNodeMath', 'label': 'A < B', 'location': [-420.0, -220.0], 'operation': 'LESS_THAN', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Switch', 'bl_idname': 'TextureNodeSwitch', 'label': 'A < B', 'location': [-140.0, -180.0], 'input_type': 'FLOAT', 'input_defaults': {'0': 0.0, '1': 0.0, '2': 0.0}}, {'name': 'Switch.001', 'bl_idname': 'TextureNodeSwitch', 'label': 'A > B', 'location': [160.0, -20.0], 'input_type': 'FLOAT', 'input_defaults': {'0': 0.0, '1': 0.0, '2': 0.0}}], 'links': [['Group Input', 0, 'Math', 0], ['Group Input', 1, 'Math', 1], ['Group Input', 0, 'Math.001', 0], ['Group Input', 1, 'Math.001', 1], ['Math.001', 0, 'Switch', 0], ['Group Input', 3, 'Switch', 1], ['Group Input', 4, 'Switch', 2], ['Math', 0, 'Switch.001', 0], ['Switch', 0, 'Switch.001', 1], ['Group Input', 2, 'Switch.001', 2], ['Switch.001', 0, 'Group Output', 0]]}
, {'name': 'If (Color)', 'tree_type': 'TextureNodeTree', 'catalog_id': 'b89f39ba-2e59-5303-ab86-c980f3871932', 'interface': [{'name': 'Result', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketColor', 'default': [0.0, 0.0, 0.0, 1.0]}, {'name': 'A', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0}, {'name': 'B', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0}, {'name': 'A > B', 'in_out': 'INPUT', 'socket_type': 'NodeSocketColor', 'default': [0.0, 0.0, 0.0, 1.0]}, {'name': 'A == B', 'in_out': 'INPUT', 'socket_type': 'NodeSocketColor', 'default': [0.0, 0.0, 0.0, 1.0]}, {'name': 'A < B', 'in_out': 'INPUT', 'socket_type': 'NodeSocketColor', 'default': [0.0, 0.0, 0.0, 1.0]}], 'nodes': [{'name': 'Group Input', 'bl_idname': 'NodeGroupInput', 'label': '', 'location': [-640.0, 0.0]}, {'name': 'Group Output', 'bl_idname': 'NodeGroupOutput', 'label': '', 'location': [520.0, 60.0]}, {'name': 'Math', 'bl_idname': 'TextureNodeMath', 'label': 'A > B', 'location': [-420.0, 200.0], 'operation': 'GREATER_THAN', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Math.001', 'bl_idname': 'TextureNodeMath', 'label': 'A < B', 'location': [-420.0, -220.0], 'operation': 'LESS_THAN', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Switch', 'bl_idname': 'TextureNodeSwitch', 'label': 'A < B', 'location': [-140.0, -180.0], 'input_type': 'RGBA', 'input_defaults': {'0': 0.0, '1': [0.800000011920929, 0.800000011920929, 0.800000011920929, 1.0], '2': [0.800000011920929, 0.800000011920929, 0.800000011920929, 1.0]}}, {'name': 'Switch.001', 'bl_idname': 'TextureNodeSwitch', 'label': 'A > B', 'location': [160.0, -20.0], 'input_type': 'RGBA', 'input_defaults': {'0': 0.0, '1': [0.800000011920929, 0.800000011920929, 0.800000011920929, 1.0], '2': [0.800000011920929, 0.800000011920929, 0.800000011920929, 1.0]}}], 'links': [['Group Input', 0, 'Math', 0], ['Group Input', 1, 'Math', 1], ['Group Input', 0, 'Math.001', 0], ['Group Input', 1, 'Math.001', 1], ['Math.001', 0, 'Switch', 0], ['Group Input', 3, 'Switch', 1], ['Group Input', 4, 'Switch', 2], ['Math', 0, 'Switch.001', 0], ['Switch', 0, 'Switch.001', 1], ['Group Input', 2, 'Switch.001', 2], ['Switch.001', 0, 'Group Output', 0]]}
, {'name': 'Polygon', 'tree_type': 'TextureNodeTree', 'catalog_id': 'e3a62748-f765-512c-a4ca-d2120a1a1c85', 'description': 'Texture Node Editor recreation of the shader group Regular Polygon_S SDF', 'interface': [{'name': 'Mask [0,1]', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -3.4028234663852886e+38, 'max': 3.4028234663852886e+38}, {'name': 'SDF [-.5,.5]', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -3.4028234663852886e+38, 'max': 3.4028234663852886e+38}, {'name': 'Number of sides', 'in_out': 'INPUT', 'socket_type': 'NodeSocketInt', 'default': 3, 'min': 3, 'max': 2147483647}, {'name': 'Exponent', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -3.4028234663852886e+38, 'max': 3.4028234663852886e+38}, {'name': 'Scale', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 1.0, 'min': -10000.0, 'max': 10000.0}, {'name': 'Size X', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 1.0, 'min': -10000.0, 'max': 10000.0}, {'name': 'Size Y', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 1.0, 'min': -10000.0, 'max': 10000.0}, {'name': 'Degrees', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -100.0, 'max': 100.0}, {'name': 'Explode', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': 0.0, 'max': 2.0}, {'name': 'Triangle Size X', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 1.0, 'min': 0.0, 'max': 10.0}, {'name': 'Triangle Size Y', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 1.0, 'min': 0.0, 'max': 10.0}], 'nodes': [{'name': 'Group Input', 'bl_idname': 'NodeGroupInput', 'label': 'Inputs', 'location': [5377.67822265625, -1628.7259521484375], 'input_defaults': {}}, {'name': 'Group Output', 'bl_idname': 'NodeGroupOutput', 'label': 'SDF', 'location': [13385.9921875, -1509.8914794921875], 'input_defaults': {'0': 0.0, '1': 0.0}}, {'name': 'Scale Vector', 'bl_idname': 'TextureNodeVectorMath', 'label': 'size xy', 'location': [1931.223388671875, -2306.894775390625], 'operation': 'DIVIDE', 'input_defaults': {'0': [0.0, 0.0, 0.0], '1': [0.5, 0.5, 0.5], '2': [0.0, 0.0, 0.0], '3': 1.0}}, {'name': 'Separate XY', 'bl_idname': 'TextureNodeSeparateXYZ', 'label': 'x, y', 'location': [8840.55859375, -1926.826904296875], 'input_defaults': {'0': [0.0, 0.0, 0.0]}}, {'name': 'Radius', 'bl_idname': 'TextureNodeVectorMath', 'label': 'r = length(p)', 'location': [8840.55859375, -1746.826904296875], 'operation': 'LENGTH', 'input_defaults': {'0': [0.0, 0.0, 0.0], '1': [0.0, 0.0, 0.0], '2': [0.0, 0.0, 0.0], '3': 1.0}}, {'name': 'Theta', 'bl_idname': 'TextureNodeMath', 'label': 'theta = atan2(y, x)', 'location': [9238.8115234375, -1753.769775390625], 'operation': 'ARCTAN2', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Sides Trunc', 'bl_idname': 'TextureNodeMath', 'label': 'N = trunc(sides)', 'location': [-845.4664306640625, -1173.959716796875], 'operation': 'TRUNC', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Theta * N', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [9556.21875, -2030.8248291015625], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Angle / 2pi', 'bl_idname': 'TextureNodeMath', 'label': 'theta * N / 2pi', 'location': [9721.0087890625, -2174.200439453125], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 0.15915493667125702, '2': 0.0}}, {'name': 'Fold', 'bl_idname': 'TextureNodeMath', 'label': 'fold into one side sector', 'location': [9907.5126953125, -2102.17626953125], 'operation': 'FRACT', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Fold * 2pi', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [10166.0146484375, -2093.17333984375], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 6.2831854820251465, '2': 0.0}}, {'name': 'Phi', 'bl_idname': 'TextureNodeMath', 'label': 'local angle in [0, 2pi/N)', 'location': [10568.513671875, -1904.11083984375], 'operation': 'DIVIDE', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'pi / N', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [-483.2137756347656, -1038.0107421875], 'operation': 'DIVIDE', 'input_defaults': {'0': 3.1415927410125732, '1': 3.1415927410125732, '2': 0.0}}, {'name': 'pi/2 - pi/N', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [-182.12770080566406, -1022.6992797851562], 'operation': 'SUBTRACT', 'input_defaults': {'0': 1.5707963705062866, '1': 1.5707963705062866, '2': 0.0}}, {'name': 'Phi + Offset', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [10867.5146484375, -1503.47607421875], 'operation': 'ADD', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Sin(Phi - pi/N)', 'bl_idname': 'TextureNodeMath', 'label': 'cos(Phi - pi/N)', 'location': [11247.5146484375, -1503.47607421875], 'operation': 'SINE', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Sin(pi/2 - pi/N)', 'bl_idname': 'TextureNodeMath', 'label': 'cos(pi/N)', 'location': [79.78071594238281, -905.1109008789062], 'operation': 'SINE', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Boundary Ratio', 'bl_idname': 'TextureNodeMath', 'label': 'cos(phi-pi/N) / cos(pi/N)', 'location': [11627.5146484375, -1503.47607421875], 'operation': 'DIVIDE', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Pow Exponent', 'bl_idname': 'TextureNodeMath', 'label': 'ratio ^ Exponent', 'location': [12007.5146484375, -1503.47607421875], 'operation': 'POWER', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Value', 'bl_idname': 'TextureNodeMath', 'label': 'clamp(boundary - r, 0, 1)', 'location': [12387.5146484375, -1503.47607421875], 'operation': 'SUBTRACT', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Mask', 'bl_idname': 'TextureNodeMath', 'label': 'Value > 0', 'location': [13005.9921875, -1509.8914794921875], 'operation': 'GREATER_THAN', 'input_defaults': {'0': 0.5, '1': 0.0, '2': 0.0}}, {'name': 'UV Map', 'bl_idname': 'TextureNodeUVMap', 'label': 'UV [0,1]', 'location': [521.0626220703125, -1922.8494873046875], 'input_defaults': {}}, {'name': 'Combine XYZ', 'bl_idname': 'TextureNodeCombineXYZ', 'label': '', 'location': [1379.150634765625, -2388.65478515625], 'input_defaults': {'0': 0.0, '1': 0.0, '2': 1.0}}, {'name': 'Scale Vector.001', 'bl_idname': 'TextureNodeVectorMath', 'label': 'scale', 'location': [1653.25830078125, -2106.0634765625], 'operation': 'DIVIDE', 'input_defaults': {'0': [0.0, 0.0, 0.0], '1': [0.5, 0.5, 0.5], '2': [0.0, 0.0, 0.0], '3': 1.0}}, {'name': 'Math', 'bl_idname': 'TextureNodeMath', 'label': 'scale', 'location': [1154.8818359375, -2170.2890625], 'operation': 'ABSOLUTE', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Math.001', 'bl_idname': 'TextureNodeMath', 'label': 'size x', 'location': [1161.284423828125, -2309.623291015625], 'operation': 'ABSOLUTE', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Math.002', 'bl_idname': 'TextureNodeMath', 'label': 'size y', 'location': [1161.284423828125, -2489.623291015625], 'operation': 'ABSOLUTE', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Scale Vector.002', 'bl_idname': 'TextureNodeVectorMath', 'label': 'size xy', 'location': [1651.673828125, -2341.91552734375], 'operation': 'DIVIDE', 'input_defaults': {'0': [0.0, 0.0, 0.0], '1': [2.0, 2.0, 2.0], '2': [0.0, 0.0, 0.0], '3': 1.0}}, {'name': 'Math.003', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [-1428.1507568359375, -1127.9312744140625], 'operation': 'FLOOR', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Clamp', 'bl_idname': 'TextureNodeClamp', 'label': '', 'location': [-1214.02978515625, -1030.431396484375], 'props': {'clamp_type': 'MINMAX'}, 'input_defaults': {'0': 1.0, '1': 3.0, '2': 1000.0}}, {'name': 'Math.005', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [11636.3251953125, -1693.1298828125], 'operation': 'SUBTRACT', 'input_defaults': {'0': 1.0, '1': -1.0, '2': 0.0}}, {'name': 'Mapping', 'bl_idname': 'TextureNodeMapping', 'label': '', 'location': [723.4683837890625, -1957.8944091796875], 'props': {'vector_type': 'TEXTURE'}, 'input_defaults': {'0': [0.0, 0.0, 0.0], '1': [0.5, 0.5, 0.0], '2': [0.0, 0.0, 0.0], '3': [0.5, 0.5, 0.5]}}, {'name': 'Combine XYZ.001', 'bl_idname': 'TextureNodeCombineXYZ', 'label': '', 'location': [539.076904296875, -2039.3167724609375], 'input_defaults': {'0': 0.0, '1': 0.0, '2': 45.0}}, {'name': 'Math.004', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [314.0395202636719, -2128.372314453125], 'operation': 'RADIANS', 'input_defaults': {'0': 45.0, '1': 0.5, '2': 0.0}}, {'name': 'Math.006', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [-831.3775024414062, -1994.0355224609375], 'operation': 'DIVIDE', 'input_defaults': {'0': 360.0, '1': 4.0, '2': 0.0}}, {'name': 'Math.007', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [-552.448486328125, -1858.9544677734375], 'operation': 'DIVIDE', 'input_defaults': {'0': 60.0, '1': 2.0, '2': 0.0}}, {'name': 'Math.008', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [-299.70245361328125, -1867.06591796875], 'operation': 'MULTIPLY', 'input_defaults': {'0': 360.0, '1': -1.0, '2': 0.0}}, {'name': 'Math.009', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [-86.23919677734375, -1876.237548828125], 'operation': 'ADD', 'input_defaults': {'0': 360.0, '1': -1.0, '2': 0.0}}, {'name': 'UE If (Float)', 'bl_idname': 'TextureNodeGroup', 'label': '', 'location': [-820.7423095703125, -1803.35009765625], 'node_tree': 'If (Float)', 'input_defaults': {'0': 0.0, '1': 0.0, '2': 4.0, '3': 2.0, '4': 2.0}}, {'name': 'Sep (Explode/Triangle)', 'bl_idname': 'TextureNodeSeparateXYZ', 'label': '', 'location': [2167.47607421875, -2223.922607421875], 'input_defaults': {'0': [0.0, 0.0, 0.0]}}, {'name': 'Theta (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [2451.780029296875, -1973.3922119140625], 'operation': 'ARCTAN2', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Theta * N (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [2762.477294921875, -1542.0223388671875], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Angle / 2pi (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [3142.477294921875, -1542.0223388671875], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 0.15915493667125702, '2': 0.0}}, {'name': 'Sector Index (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [3329.969482421875, -1518.9132080078125], 'operation': 'FLOOR', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Sector + 0.5 (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [3563.66357421875, -1276.267578125], 'operation': 'ADD', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': '2pi / N (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [-809.965576171875, -762.3839721679688], 'operation': 'DIVIDE', 'input_defaults': {'0': 6.2831854820251465, '1': 6.2831854820251465, '2': 0.0}}, {'name': 'Bisector Alpha (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [3943.66357421875, -1276.267578125], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'cos Alpha (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [4290.98828125, -1125.184326171875], 'operation': 'COSINE', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'sin Alpha (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [4290.98828125, -1305.184326171875], 'operation': 'SINE', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'X*cosA (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [4908.2412109375, -1821.4964599609375], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Y*sinA (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [4908.2412109375, -2001.4964599609375], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Local X (radial) (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [5171.69189453125, -1995.42919921875], 'operation': 'ADD', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Y*cosA (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [4908.2412109375, -2181.49658203125], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'X*sinA (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [4908.2412109375, -2361.49658203125], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Local Y (tangential) (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [5171.69189453125, -2175.42919921875], 'operation': 'SUBTRACT', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': '3*cos(pi/N) (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [341.6662902832031, -1002.5573120117188], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 3.0, '2': 0.0}}, {'name': 'Centroid X (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [539.1543579101562, -1004.6171264648438], 'operation': 'DIVIDE', 'input_defaults': {'0': 2.0, '1': 2.0, '2': 0.0}}, {'name': 'Triangle Size X Safe (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [5671.05126953125, -2321.509033203125], 'operation': 'MAXIMUM', 'input_defaults': {'0': 0.5, '1': 0.0010000000474974513, '2': 0.0}}, {'name': 'Triangle Size Y Safe (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [5671.05126953125, -2501.509033203125], 'operation': 'MAXIMUM', 'input_defaults': {'0': 0.5, '1': 0.0010000000474974513, '2': 0.0}}, {'name': 'LocalX - Explode (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [5772.29638671875, -1616.520751953125], 'operation': 'SUBTRACT', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'LocalX - Cx (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [6373.01318359375, -1552.82470703125], 'operation': 'SUBTRACT', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'LocalX Scaled (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [6882.037109375, -2143.27197265625], 'operation': 'DIVIDE', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Local X Sample (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [7336.8271484375, -1695.137451171875], 'operation': 'ADD', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Local Y Sample (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [5772.29638671875, -1796.520751953125], 'operation': 'DIVIDE', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Lx*cosA (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [7864.3857421875, -1869.8194580078125], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Ly*sinA (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [6373.01318359375, -1912.82470703125], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'World X (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [8244.3857421875, -1869.8194580078125], 'operation': 'SUBTRACT', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Lx*sinA (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [7864.3857421875, -1689.8194580078125], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Ly*cosA (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [6373.01318359375, -1732.82470703125], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'World Y (E)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [8244.3857421875, -1689.8194580078125], 'operation': 'ADD', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Combine (Explode/Triangle)', 'bl_idname': 'TextureNodeCombineXYZ', 'label': '', 'location': [8570.9638671875, -1799.3353271484375], 'input_defaults': {'0': 0.0, '1': 0.0, '2': 0.0}}, {'name': 'sin(pi/N) (W)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [-182.8414306640625, -1307.9381103515625], 'operation': 'SINE', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Abs LocalY Sample (W)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [6373.01318359375, -1372.82470703125], 'operation': 'ABSOLUTE', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'sin(pi/N)*LxS (W)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [7864.3857421875, -1509.8194580078125], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'cos(pi/N)*AbsLyS (W)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [6882.037109375, -1963.2720947265625], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Wedge Distance (W)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [8244.3857421875, -1509.8194580078125], 'operation': 'SUBTRACT', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Inside Wedge (W)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [8570.9638671875, -1619.3353271484375], 'operation': 'GREATER_THAN', 'input_defaults': {'0': 0.5, '1': 0.0, '2': 0.0}}, {'name': 'Inside*10 (W)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [8840.55859375, -1566.826904296875], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 10.0, '2': 0.0}}, {'name': 'Gated Wedge Dist (W)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [9238.8115234375, -1393.769775390625], 'operation': 'ADD', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Final Value (W)', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [12625.9921875, -1509.8914794921875], 'operation': 'MINIMUM', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'PI / 2', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [-508.56134033203125, -1317.9427490234375], 'operation': 'DIVIDE', 'input_defaults': {'0': 0.5, '1': 2.0, '2': 0.0}}, {'name': '1 / TAU', 'bl_idname': 'TextureNodeMath', 'label': '', 'location': [2760.73388671875, -1813.4327392578125], 'operation': 'DIVIDE', 'input_defaults': {'0': 1.0, '1': 0.5, '2': 0.0}}, {'name': 'Constants', 'bl_idname': 'TextureNodeGroup', 'label': '', 'location': [2757.29443359375, -1754.2139892578125], 'node_tree': 'Constants', 'input_defaults': {}}, {'name': 'Constants.001', 'bl_idname': 'TextureNodeGroup', 'label': '', 'location': [-832.8424072265625, -1103.991943359375], 'node_tree': 'Constants', 'input_defaults': {}}, {'name': 'Constants.002', 'bl_idname': 'TextureNodeGroup', 'label': '', 'location': [9920.1494140625, -2277.0341796875], 'node_tree': 'Constants', 'input_defaults': {}}, {'name': 'Constants.003', 'bl_idname': 'TextureNodeGroup', 'label': '', 'location': [-1054.7203369140625, -795.8151245117188], 'node_tree': 'Constants', 'input_defaults': {}}, {'name': 'Constants.004', 'bl_idname': 'TextureNodeGroup', 'label': '', 'location': [-726.3342895507812, -1375.8116455078125], 'node_tree': 'Constants', 'input_defaults': {}}, {'name': 'Group Input.001', 'bl_idname': 'NodeGroupInput', 'label': 'Inputs', 'location': [5433.71337890625, -2466.151123046875], 'input_defaults': {}}, {'name': 'Group Input.002', 'bl_idname': 'NodeGroupInput', 'label': 'Inputs', 'location': [-1052.6661376953125, -1821.7239990234375], 'input_defaults': {}}, {'name': 'Is It Odd Or Even.001', 'bl_idname': 'TextureNodeGroup', 'label': '', 'location': [-1050.4312744140625, -1884.88818359375], 'node_tree': 'Is It Odd Or Even', 'input_defaults': {'0': 8}}, {'name': 'Group Input.003', 'bl_idname': 'NodeGroupInput', 'label': 'Inputs', 'location': [-301.0999755859375, -2026.6356201171875], 'input_defaults': {}}, {'name': 'Group Input.004', 'bl_idname': 'NodeGroupInput', 'label': 'Inputs', 'location': [883.11328125, -2328.91259765625], 'input_defaults': {}}, {'name': 'Group Input.005', 'bl_idname': 'NodeGroupInput', 'label': 'Inputs', 'location': [-1612.1627197265625, -1176.648681640625], 'input_defaults': {}}, {'name': 'Group Input.006', 'bl_idname': 'NodeGroupInput', 'label': 'Inputs', 'location': [11459.36328125, -1801.58056640625], 'input_defaults': {}}], 'links': [['Separate XY', 0, 'Theta', 1], ['Separate XY', 1, 'Theta', 0], ['Theta', 0, 'Theta * N', 0], ['Sides Trunc', 0, 'Theta * N', 1], ['Theta * N', 0, 'Angle / 2pi', 0], ['Angle / 2pi', 0, 'Fold', 0], ['Fold', 0, 'Fold * 2pi', 0], ['Fold * 2pi', 0, 'Phi', 0], ['Sides Trunc', 0, 'Phi', 1], ['Sides Trunc', 0, 'pi / N', 1], ['pi / N', 0, 'pi/2 - pi/N', 1], ['Phi', 0, 'Phi + Offset', 0], ['pi/2 - pi/N', 0, 'Phi + Offset', 1], ['Phi + Offset', 0, 'Sin(Phi - pi/N)', 0], ['pi/2 - pi/N', 0, 'Sin(pi/2 - pi/N)', 0], ['Boundary Ratio', 0, 'Pow Exponent', 0], ['Pow Exponent', 0, 'Value', 0], ['Radius', 1, 'Value', 1], ['Mask', 0, 'Group Output', 0], ['Sin(pi/2 - pi/N)', 0, 'Boundary Ratio', 0], ['Sin(Phi - pi/N)', 0, 'Boundary Ratio', 1], ['Math.001', 0, 'Combine XYZ', 0], ['Math.002', 0, 'Combine XYZ', 1], ['Scale Vector.002', 0, 'Scale Vector', 1], ['Mapping', 0, 'Scale Vector.001', 0], ['Scale Vector.001', 0, 'Scale Vector', 0], ['Math', 0, 'Scale Vector.001', 1], ['Combine XYZ', 0, 'Scale Vector.002', 0], ['Clamp', 0, 'Sides Trunc', 0], ['Math.003', 0, 'Clamp', 0], ['Math.005', 0, 'Pow Exponent', 1], ['UV Map', 0, 'Mapping', 0], ['Math.004', 0, 'Combine XYZ.001', 2], ['Combine XYZ.001', 0, 'Mapping', 2], ['Math.009', 0, 'Math.004', 0], ['Math.007', 0, 'Math.008', 0], ['Is It Odd Or Even.001', 0, 'Math.006', 1], ['Math.008', 0, 'Math.009', 0], ['Math.006', 0, 'Math.007', 0], ['UE If (Float)', 0, 'Math.007', 1], ['Scale Vector', 0, 'Sep (Explode/Triangle)', 0], ['Sep (Explode/Triangle)', 1, 'Theta (E)', 0], ['Sep (Explode/Triangle)', 0, 'Theta (E)', 1], ['Theta (E)', 0, 'Theta * N (E)', 0], ['Clamp', 0, 'Theta * N (E)', 1], ['Theta * N (E)', 0, 'Angle / 2pi (E)', 0], ['Angle / 2pi (E)', 0, 'Sector Index (E)', 0], ['Sector Index (E)', 0, 'Sector + 0.5 (E)', 0], ['Clamp', 0, '2pi / N (E)', 1], ['Sector + 0.5 (E)', 0, 'Bisector Alpha (E)', 0], ['2pi / N (E)', 0, 'Bisector Alpha (E)', 1], ['Bisector Alpha (E)', 0, 'cos Alpha (E)', 0], ['Bisector Alpha (E)', 0, 'sin Alpha (E)', 0], ['Sep (Explode/Triangle)', 0, 'X*cosA (E)', 0], ['cos Alpha (E)', 0, 'X*cosA (E)', 1], ['Sep (Explode/Triangle)', 1, 'Y*sinA (E)', 0], ['sin Alpha (E)', 0, 'Y*sinA (E)', 1], ['X*cosA (E)', 0, 'Local X (radial) (E)', 0], ['Y*sinA (E)', 0, 'Local X (radial) (E)', 1], ['Sep (Explode/Triangle)', 1, 'Y*cosA (E)', 0], ['cos Alpha (E)', 0, 'Y*cosA (E)', 1], ['Sep (Explode/Triangle)', 0, 'X*sinA (E)', 0], ['sin Alpha (E)', 0, 'X*sinA (E)', 1], ['Y*cosA (E)', 0, 'Local Y (tangential) (E)', 0], ['X*sinA (E)', 0, 'Local Y (tangential) (E)', 1], ['Sin(pi/2 - pi/N)', 0, '3*cos(pi/N) (E)', 0], ['3*cos(pi/N) (E)', 0, 'Centroid X (E)', 1], ['Local X (radial) (E)', 0, 'LocalX - Explode (E)', 0], ['Group Input', 6, 'LocalX - Explode (E)', 1], ['LocalX - Explode (E)', 0, 'LocalX - Cx (E)', 0], ['Centroid X (E)', 0, 'LocalX - Cx (E)', 1], ['LocalX - Cx (E)', 0, 'LocalX Scaled (E)', 0], ['Triangle Size Y Safe (E)', 0, 'LocalX Scaled (E)', 1], ['Centroid X (E)', 0, 'Local X Sample (E)', 0], ['LocalX Scaled (E)', 0, 'Local X Sample (E)', 1], ['Local Y (tangential) (E)', 0, 'Local Y Sample (E)', 0], ['Triangle Size X Safe (E)', 0, 'Local Y Sample (E)', 1], ['Local X Sample (E)', 0, 'Lx*cosA (E)', 0], ['cos Alpha (E)', 0, 'Lx*cosA (E)', 1], ['Local Y Sample (E)', 0, 'Ly*sinA (E)', 0], ['sin Alpha (E)', 0, 'Ly*sinA (E)', 1], ['Lx*cosA (E)', 0, 'World X (E)', 0], ['Ly*sinA (E)', 0, 'World X (E)', 1], ['Local X Sample (E)', 0, 'Lx*sinA (E)', 0], ['sin Alpha (E)', 0, 'Lx*sinA (E)', 1], ['Local Y Sample (E)', 0, 'Ly*cosA (E)', 0], ['cos Alpha (E)', 0, 'Ly*cosA (E)', 1], ['Lx*sinA (E)', 0, 'World Y (E)', 0], ['Ly*cosA (E)', 0, 'World Y (E)', 1], ['World X (E)', 0, 'Combine (Explode/Triangle)', 0], ['World Y (E)', 0, 'Combine (Explode/Triangle)', 1], ['Combine (Explode/Triangle)', 0, 'Separate XY', 0], ['Combine (Explode/Triangle)', 0, 'Radius', 0], ['pi / N', 0, 'sin(pi/N) (W)', 0], ['Local Y Sample (E)', 0, 'Abs LocalY Sample (W)', 0], ['sin(pi/N) (W)', 0, 'sin(pi/N)*LxS (W)', 0], ['Local X Sample (E)', 0, 'sin(pi/N)*LxS (W)', 1], ['Sin(pi/2 - pi/N)', 0, 'cos(pi/N)*AbsLyS (W)', 0], ['Abs LocalY Sample (W)', 0, 'cos(pi/N)*AbsLyS (W)', 1], ['sin(pi/N)*LxS (W)', 0, 'Wedge Distance (W)', 0], ['cos(pi/N)*AbsLyS (W)', 0, 'Wedge Distance (W)', 1], ['Wedge Distance (W)', 0, 'Inside Wedge (W)', 0], ['Inside Wedge (W)', 0, 'Inside*10 (W)', 0], ['Wedge Distance (W)', 0, 'Gated Wedge Dist (W)', 0], ['Inside*10 (W)', 0, 'Gated Wedge Dist (W)', 1], ['Value', 0, 'Final Value (W)', 0], ['Gated Wedge Dist (W)', 0, 'Final Value (W)', 1], ['Final Value (W)', 0, 'Mask', 0], ['Final Value (W)', 0, 'Group Output', 1], ['Constants.001', 0, 'pi / N', 0], ['PI / 2', 0, 'pi/2 - pi/N', 0], ['1 / TAU', 0, 'Angle / 2pi', 1], ['1 / TAU', 0, 'Angle / 2pi (E)', 1], ['Constants.002', 1, 'Fold * 2pi', 1], ['Constants.003', 1, '2pi / N (E)', 0], ['Constants', 1, '1 / TAU', 1], ['Constants.004', 0, 'PI / 2', 0], ['Group Input.001', 7, 'Triangle Size X Safe (E)', 0], ['Group Input.001', 8, 'Triangle Size Y Safe (E)', 0], ['Group Input.002', 0, 'Is It Odd Or Even.001', 0], ['Is It Odd Or Even.001', 0, 'UE If (Float)', 0], ['Group Input.003', 5, 'Math.009', 1], ['Group Input.004', 2, 'Math', 0], ['Group Input.004', 3, 'Math.001', 0], ['Group Input.004', 4, 'Math.002', 0], ['Group Input.005', 0, 'Math.003', 0], ['Group Input.006', 1, 'Math.005', 1]]}]


def build_group(spec):
    group = bpy.data.node_groups.new(spec["name"], spec["tree_type"])
    group.use_fake_user = True
    if "description" in spec:
        group.description = spec["description"]

    nodes = {}
    for node_spec in spec["nodes"]:
        node = group.nodes.new(node_spec["bl_idname"])
        node.name = node_spec["name"]
        node.label = node_spec["label"]
        node.location = node_spec["location"]
        if "operation" in node_spec:
            node.operation = node_spec["operation"]
        if "data_type" in node_spec:
            node.data_type = node_spec["data_type"]
        if "node_tree" in node_spec:
            node.node_tree = bpy.data.node_groups[node_spec["node_tree"]]
        for prop_name, prop_value in node_spec.get("props", {}).items():
            setattr(node, prop_name, prop_value)
        if "input_type" in node_spec:
            node.input_type = node_spec["input_type"]
        if "use_clamp" in node_spec:
            node.use_clamp = node_spec["use_clamp"]
        if "tileable" in node_spec:
            node.tileable = node_spec["tileable"]
        if "signed" in node_spec:
            node.signed = node_spec["signed"]
        if "enum_items" in node_spec:
            node.enum_definition.enum_items.clear()
            for item_name in node_spec["enum_items"]:
                node.enum_definition.enum_items.new(item_name)
        for index, value in node_spec.get("input_defaults", {}).items():
            try:
                socket = node.inputs[int(index)]
            except IndexError:
                continue
            if hasattr(socket, "default_value"):
                try:
                    socket.default_value = value
                except (TypeError, IndexError):
                    # Virtual/menu sockets reject defaults, and data_type
                    # switches can change the socket layout; linked sockets
                    # ignore defaults anyway.
                    pass
        for index, value in node_spec.get("output_defaults", {}).items():
            try:
                socket = node.outputs[int(index)]
            except IndexError:
                continue
            if hasattr(socket, "default_value"):
                try:
                    socket.default_value = value
                except (TypeError, IndexError):
                    pass
        nodes[node_spec["name"]] = node

    # Parents can occur after their children. Restore frame-relative positions last.
    for node_spec in spec["nodes"]:
        if "parent" in node_spec:
            node = nodes[node_spec["name"]]
            node.parent = nodes[node_spec["parent"]]
            node.location = node_spec["location"]

    menus = []
    for item in spec["interface"]:
        socket = group.interface.new_socket(
            name=item["name"],
            socket_type=item["socket_type"],
            in_out=item["in_out"],
        )
        if "description" in item:
            socket.description = item["description"]
        if "min" in item:
            socket.min_value = item["min"]
            socket.max_value = item["max"]
        if item["socket_type"] == "NodeSocketMenu":
            menus.append((socket, item["default"]))
        else:
            socket.default_value = item["default"]


    # Link by socket index: several nodes have multiple sockets with the same
    # name (e.g. the two Value inputs of a Math node).
    for from_name, from_index, to_name, to_index in spec["links"]:
        group.links.new(
            nodes[from_name].outputs[from_index],
            nodes[to_name].inputs[to_index],
        )

    # A menu receives its items from the linked switch.
    for socket, default in menus:
        socket.default_value = default

    if group.asset_data is None:
        group.asset_mark()
    group.asset_data.catalog_id = spec["catalog_id"]
    return group


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if argv:
        output = argv[0]
    else:
        output = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "texture_nodes_essentials.blend",
        )

    # Start from an empty file so no factory scene data leaks into the asset file.
    bpy.ops.wm.read_factory_settings(use_empty=True)

    for spec in GROUPS:
        build_group(spec)

    bpy.ops.wm.save_as_mainfile(filepath=output, compress=True)
    print("Wrote", output)



if __name__ == "__main__":
    main()
