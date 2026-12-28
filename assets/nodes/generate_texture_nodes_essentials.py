"""Generate texture_nodes_essentials.blend (Bevel SDF / Mask to SDF / Constants / Is It Odd Or Even / If (Float) / If (Color) node groups).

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

GROUPS = [{'name': 'Bevel SDF', 'tree_type': 'TextureNodeTree', 'catalog_id': 'f287d24e-a294-47ac-8f5a-e5d1dcd8538f', 'interface': [{'name': 'Height', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -3.4028234663852886e+38, 'max': 3.4028234663852886e+38}, {'name': 'SDF', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -10000.0, 'max': 10000.0}, {'name': 'Width', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -10000.0, 'max': 10000.0}, {'name': 'Smooth', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -10000.0, 'max': 10000.0}, {'name': 'Mode', 'in_out': 'INPUT', 'socket_type': 'NodeSocketMenu', 'default': []}], 'nodes': [{'name': 'Group Output', 'bl_idname': 'NodeGroupOutput', 'label': '', 'location': [1260.0, 330.0], 'input_defaults': {'0': 0.0}}, {'name': 'Group Input', 'bl_idname': 'NodeGroupInput', 'label': '', 'location': [-1300.0, 350.0]}, {'name': 'Safe Width', 'bl_idname': 'TextureNodeMath', 'label': 'Safe width', 'location': [-1038.3240966796875, 119.27291870117188], 'operation': 'MAXIMUM', 'input_defaults': {'0': 0.5, '1': 9.999999974752427e-07, '2': 0.0}}, {'name': 'SDF over Width', 'bl_idname': 'TextureNodeMath', 'label': 'SDF over width', 'location': [-840.0, 220.0], 'operation': 'DIVIDE', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Inside Ramp', 'bl_idname': 'TextureNodeMath', 'label': 'Inside ramp', 'location': [-620.0, 450.0], 'operation': 'ADD', 'use_clamp': True, 'input_defaults': {'0': 0.5, '1': 0.0, '2': 0.0}}, {'name': 'Outside Ramp', 'bl_idname': 'TextureNodeMath', 'label': 'Outside ramp', 'location': [-620.0, 260.0], 'operation': 'ADD', 'use_clamp': True, 'input_defaults': {'0': 1.0, '1': 0.5, '2': 0.0}}, {'name': 'Half Slope', 'bl_idname': 'TextureNodeMath', 'label': 'Half slope', 'location': [-620.0, 60.0], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Both Ramp', 'bl_idname': 'TextureNodeMath', 'label': 'Centered ramp', 'location': [-420.0, 60.0], 'operation': 'ADD', 'use_clamp': True, 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Absolute Width', 'bl_idname': 'TextureNodeMath', 'label': 'Absolute width', 'location': [-1041.9586181640625, 568.986572265625], 'operation': 'ABSOLUTE', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Safe Absolute Width', 'bl_idname': 'TextureNodeMath', 'label': 'Safe absolute width', 'location': [-834.1240844726562, 504.23870849609375], 'operation': 'MAXIMUM', 'input_defaults': {'0': 0.5, '1': 9.999999974752427e-07, '2': 0.0}}, {'name': 'SDF over Absolute Width', 'bl_idname': 'TextureNodeMath', 'label': 'SDF over |width|', 'location': [-641.9586181640625, 633.734375], 'operation': 'DIVIDE', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Positive Width', 'bl_idname': 'TextureNodeMath', 'label': 'Positive is outside', 'location': [-1047.6162109375, 718.986572265625], 'operation': 'GREATER_THAN', 'input_defaults': {'0': 0.5, '1': 0.0, '2': 0.0}}, {'name': 'Signed Ramp', 'bl_idname': 'TextureNodeMath', 'label': 'Signed ramp', 'location': [-384.74444580078125, 777.0136108398438], 'operation': 'ADD', 'use_clamp': True, 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Mode Selector', 'bl_idname': 'GeometryNodeMenuSwitch', 'label': 'Mode', 'location': [-154.86216735839844, 259.4927978515625], 'data_type': 'FLOAT', 'enum_items': ['Signed', 'Inside', 'Outside', 'Both'], 'input_defaults': {'1': 0.0, '2': 0.0, '3': 0.0, '4': 0.0, '5': 0.0, '6': 0.0}}, {'name': 't Squared', 'bl_idname': 'TextureNodeMath', 'label': 't squared', 'location': [76.31934356689453, 498.80859375], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Two t', 'bl_idname': 'TextureNodeMath', 'label': '2t', 'location': [92.26884460449219, 169.00123596191406], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 2.0, '2': 0.0}}, {'name': 'Three minus Two t', 'bl_idname': 'TextureNodeMath', 'label': '3 - 2t', 'location': [283.6806640625, 274.695068359375], 'operation': 'SUBTRACT', 'input_defaults': {'0': 3.0, '1': 0.5, '2': 0.0}}, {'name': 'Smooth Step', 'bl_idname': 'TextureNodeMath', 'label': 'Smooth step', 'location': [464.33087158203125, 557.7233276367188], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Smooth minus Linear', 'bl_idname': 'TextureNodeMath', 'label': 'Smooth minus linear', 'location': [674.1240844726562, 506.7098693847656], 'operation': 'SUBTRACT', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Smooth Amount', 'bl_idname': 'TextureNodeMath', 'label': 'Smooth amount', 'location': [880.0, 440.0], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Height', 'bl_idname': 'TextureNodeMath', 'label': 'Height', 'location': [1080.0, 350.0], 'operation': 'ADD', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Reroute', 'bl_idname': 'NodeReroute', 'label': '', 'location': [-848.855224609375, 539.0897827148438], 'input_defaults': {'0': 0.0}}, {'name': 'Reroute.001', 'bl_idname': 'NodeReroute', 'label': '', 'location': [-905.6558837890625, 348.7703857421875], 'input_defaults': {'0': 0.0}}, {'name': 'Reroute.002', 'bl_idname': 'NodeReroute', 'label': '', 'location': [-1098.0001220703125, 523.393310546875], 'input_defaults': {'0': 0.0}}], 'links': [['Group Input', 1, 'Safe Width', 0], ['Group Input', 0, 'SDF over Width', 0], ['Safe Width', 0, 'SDF over Width', 1], ['SDF over Width', 0, 'Inside Ramp', 0], ['SDF over Width', 0, 'Outside Ramp', 1], ['SDF over Width', 0, 'Half Slope', 0], ['Half Slope', 0, 'Both Ramp', 1], ['Absolute Width', 0, 'Safe Absolute Width', 0], ['Reroute', 0, 'SDF over Absolute Width', 0], ['Safe Absolute Width', 0, 'SDF over Absolute Width', 1], ['Reroute.002', 0, 'Positive Width', 0], ['Positive Width', 0, 'Signed Ramp', 0], ['SDF over Absolute Width', 0, 'Signed Ramp', 1], ['Group Input', 3, 'Mode Selector', 0], ['Signed Ramp', 0, 'Mode Selector', 1], ['Inside Ramp', 0, 'Mode Selector', 2], ['Outside Ramp', 0, 'Mode Selector', 3], ['Both Ramp', 0, 'Mode Selector', 4], ['Mode Selector', 0, 't Squared', 0], ['Mode Selector', 0, 't Squared', 1], ['Mode Selector', 0, 'Two t', 0], ['Two t', 0, 'Three minus Two t', 1], ['t Squared', 0, 'Smooth Step', 0], ['Three minus Two t', 0, 'Smooth Step', 1], ['Smooth Step', 0, 'Smooth minus Linear', 0], ['Mode Selector', 0, 'Smooth minus Linear', 1], ['Smooth minus Linear', 0, 'Smooth Amount', 0], ['Group Input', 2, 'Smooth Amount', 1], ['Mode Selector', 0, 'Height', 0], ['Smooth Amount', 0, 'Height', 1], ['Height', 0, 'Group Output', 0], ['Reroute.001', 0, 'Reroute', 0], ['Group Input', 0, 'Reroute.001', 0], ['Group Input', 1, 'Reroute.002', 0], ['Reroute.002', 0, 'Absolute Width', 0]]}, {'name': 'Mask to SDF', 'tree_type': 'TextureNodeTree', 'catalog_id': 'f287d24e-a294-47ac-8f5a-e5d1dcd8538f', 'interface': [{'name': 'SDF', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -1000000.0, 'max': 1000000.0}, {'name': 'Soft Mask', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': 0.0, 'max': 1.0}, {'name': 'Distance', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': 0.0, 'max': 1000000.0}, {'name': 'Mask', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': 0.0, 'max': 1.0}, {'name': 'Threshold', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.5, 'min': 0.0, 'max': 1.0}, {'name': 'Softness', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 20.0, 'min': 0.0010000000474974513, 'max': 100000.0}, {'name': 'Offset', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -100000.0, 'max': 100000.0}, {'name': 'Invert', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': 0.0, 'max': 1.0}], 'nodes': [{'name': 'Distance Transform', 'bl_idname': 'TextureNodeDistanceTransform', 'label': 'Signed distance (px)', 'location': [-245.0, 160.0], 'tileable': True, 'input_defaults': {'0': 0.0, '1': 0.5}}, {'name': 'Map Range', 'bl_idname': 'TextureNodeMapRange', 'label': 'Soft Mask', 'location': [445.0, -75.0], 'data_type': 'FLOAT', 'input_defaults': {'0': 1.0, '1': -20.0, '2': 20.0, '3': 0.0, '4': 1.0, '5': 4.0, '6': [0.0, 0.0, 0.0], '7': [0.0, 0.0, 0.0], '8': [1.0, 1.0, 1.0], '9': [0.0, 0.0, 0.0], '10': [1.0, 1.0, 1.0], '11': [4.0, 4.0, 4.0]}}, {'name': 'Group Output', 'bl_idname': 'NodeGroupOutput', 'label': '', 'location': [690.0, 80.0], 'input_defaults': {'0': 0.0, '1': 0.0, '2': 0.0}}, {'name': 'Group Input', 'bl_idname': 'NodeGroupInput', 'label': '', 'location': [-1090.0, 140.0]}, {'name': 'Math.002', 'bl_idname': 'TextureNodeMath', 'label': 'Binary mask', 'location': [-880.0, 180.0], 'operation': 'GREATER_THAN', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Math.003', 'bl_idname': 'TextureNodeMath', 'label': 'Invert switch', 'location': [-880.0, -20.0], 'operation': 'GREATER_THAN', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Math.004', 'bl_idname': 'TextureNodeMath', 'label': 'Mask minus switch', 'location': [-675.0, 120.0], 'operation': 'SUBTRACT', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Math.005', 'bl_idname': 'TextureNodeMath', 'label': 'Interior', 'location': [-470.0, 120.0], 'operation': 'ABSOLUTE', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Group Input.001', 'bl_idname': 'NodeGroupInput', 'label': '', 'location': [-143.26268005371094, -63.96403503417969]}, {'name': 'Math.006', 'bl_idname': 'TextureNodeMath', 'label': 'Offset (px)', 'location': [220.0, 120.0], 'operation': 'SUBTRACT', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Group Input.002', 'bl_idname': 'NodeGroupInput', 'label': '', 'location': [10.0, -300.0]}, {'name': 'Math.007', 'bl_idname': 'TextureNodeMath', 'label': 'Lower limit', 'location': [220.0, -210.0], 'operation': 'MULTIPLY', 'input_defaults': {'0': 0.5, '1': -1.0, '2': 0.0}}, {'name': 'Math.008', 'bl_idname': 'TextureNodeMath', 'label': 'Distance (px)', 'location': [445.0, 125.0], 'operation': 'ABSOLUTE', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}], 'links': [['Map Range', 0, 'Group Output', 1], ['Group Input', 0, 'Math.002', 0], ['Group Input', 1, 'Math.002', 1], ['Group Input', 4, 'Math.003', 0], ['Math.002', 0, 'Math.004', 0], ['Math.003', 0, 'Math.004', 1], ['Math.004', 0, 'Math.005', 0], ['Math.005', 0, 'Distance Transform', 0], ['Group Input.002', 2, 'Math.007', 0], ['Math.006', 0, 'Map Range', 0], ['Math.007', 0, 'Map Range', 1], ['Group Input.002', 2, 'Map Range', 2], ['Math.006', 0, 'Math.008', 0], ['Math.006', 0, 'Group Output', 0], ['Math.008', 0, 'Group Output', 2], ['Group Input.001', 3, 'Math.006', 0], ['Distance Transform', 0, 'Math.006', 1]]}, {'name': 'Constants', 'tree_type': 'TextureNodeTree', 'catalog_id': 'b89f39ba-2e59-5303-ab86-c980f3871932', 'interface': [{'name': 'PI', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -3.4028234663852886e+38, 'max': 3.4028234663852886e+38}, {'name': 'TAU', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -3.4028234663852886e+38, 'max': 3.4028234663852886e+38}, {'name': 'PHI', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -3.4028234663852886e+38, 'max': 3.4028234663852886e+38}, {'name': 'E', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -3.4028234663852886e+38, 'max': 3.4028234663852886e+38}, {'name': 'SQRT2', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0, 'min': -3.4028234663852886e+38, 'max': 3.4028234663852886e+38}], 'nodes': [{'name': 'Group Input', 'bl_idname': 'NodeGroupInput', 'label': '', 'location': [209.48004150390625, 41.150489807128906]}, {'name': 'Group Output', 'bl_idname': 'NodeGroupOutput', 'label': '', 'location': [199.0550079345703, -32.15225601196289], 'input_defaults': {'0': 0.0, '1': 0.0, '2': 0.0, '3': 0.0, '4': 0.0}}, {'name': 'PI', 'bl_idname': 'TextureNodeValue', 'label': 'PI', 'location': [-260.0, 0.0], 'output_defaults': {'0': 3.1415927410125732}}, {'name': 'TAU', 'bl_idname': 'TextureNodeValue', 'label': 'TAU = 2pi', 'location': [-260.0, -70.0], 'output_defaults': {'0': 6.2831854820251465}}, {'name': 'PHI', 'bl_idname': 'TextureNodeValue', 'label': 'PHI', 'location': [-260.0, -140.0], 'output_defaults': {'0': 1.6180340051651}}, {'name': 'E', 'bl_idname': 'TextureNodeValue', 'label': 'E', 'location': [-260.0, -210.0], 'output_defaults': {'0': 2.7182817459106445}}, {'name': 'SQRT2', 'bl_idname': 'TextureNodeValue', 'label': 'SQRT2', 'location': [-260.0, -280.0], 'output_defaults': {'0': 1.4142135381698608}}], 'links': [['PI', 0, 'Group Output', 0], ['TAU', 0, 'Group Output', 1], ['PHI', 0, 'Group Output', 2], ['E', 0, 'Group Output', 3], ['SQRT2', 0, 'Group Output', 4]]}, {'name': 'Is It Odd Or Even', 'tree_type': 'TextureNodeTree', 'catalog_id': 'b89f39ba-2e59-5303-ab86-c980f3871932', 'interface': [{'name': 'Odd', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0}, {'name': 'Integer', 'in_out': 'INPUT', 'socket_type': 'NodeSocketInt', 'default': 8}], 'nodes': [{'name': 'Group Output', 'bl_idname': 'NodeGroupOutput', 'label': '', 'location': [260.0, 0.0]}, {'name': 'Group Input', 'bl_idname': 'NodeGroupInput', 'label': '', 'location': [-540.0, 0.0]}, {'name': 'Math', 'bl_idname': 'TextureNodeMath', 'label': 'Modulo 2', 'location': [-280.0, 0.0], 'operation': 'FLOORED_MODULO', 'input_defaults': {'0': 0.5, '1': 2.0, '2': 0.0}}, {'name': 'Math.001', 'bl_idname': 'TextureNodeMath', 'label': '== 1 (odd)', 'location': [0.0, 0.0], 'operation': 'COMPARE', 'input_defaults': {'0': 0.5, '1': 1.0, '2': 0.0}}], 'links': [['Group Input', 0, 'Math', 0], ['Math', 0, 'Math.001', 0], ['Math.001', 0, 'Group Output', 0]]}
, {'name': 'If (Float)', 'tree_type': 'TextureNodeTree', 'catalog_id': 'b89f39ba-2e59-5303-ab86-c980f3871932', 'interface': [{'name': 'Result', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0}, {'name': 'A', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0}, {'name': 'B', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0}, {'name': 'A > B', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0}, {'name': 'A == B', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0}, {'name': 'A < B', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0}], 'nodes': [{'name': 'Group Input', 'bl_idname': 'NodeGroupInput', 'label': '', 'location': [-640.0, 0.0]}, {'name': 'Group Output', 'bl_idname': 'NodeGroupOutput', 'label': '', 'location': [520.0, 60.0]}, {'name': 'Math', 'bl_idname': 'TextureNodeMath', 'label': 'A > B', 'location': [-420.0, 200.0], 'operation': 'GREATER_THAN', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Math.001', 'bl_idname': 'TextureNodeMath', 'label': 'A < B', 'location': [-420.0, -220.0], 'operation': 'LESS_THAN', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Switch', 'bl_idname': 'TextureNodeSwitch', 'label': 'A < B', 'location': [-140.0, -180.0], 'input_type': 'FLOAT', 'input_defaults': {'0': 0.0, '1': 0.0, '2': 0.0}}, {'name': 'Switch.001', 'bl_idname': 'TextureNodeSwitch', 'label': 'A > B', 'location': [160.0, -20.0], 'input_type': 'FLOAT', 'input_defaults': {'0': 0.0, '1': 0.0, '2': 0.0}}], 'links': [['Group Input', 0, 'Math', 0], ['Group Input', 1, 'Math', 1], ['Group Input', 0, 'Math.001', 0], ['Group Input', 1, 'Math.001', 1], ['Math.001', 0, 'Switch', 0], ['Group Input', 3, 'Switch', 1], ['Group Input', 4, 'Switch', 2], ['Math', 0, 'Switch.001', 0], ['Switch', 0, 'Switch.001', 1], ['Group Input', 2, 'Switch.001', 2], ['Switch.001', 0, 'Group Output', 0]]}
, {'name': 'If (Color)', 'tree_type': 'TextureNodeTree', 'catalog_id': 'b89f39ba-2e59-5303-ab86-c980f3871932', 'interface': [{'name': 'Result', 'in_out': 'OUTPUT', 'socket_type': 'NodeSocketColor', 'default': [0.0, 0.0, 0.0, 1.0]}, {'name': 'A', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0}, {'name': 'B', 'in_out': 'INPUT', 'socket_type': 'NodeSocketFloat', 'default': 0.0}, {'name': 'A > B', 'in_out': 'INPUT', 'socket_type': 'NodeSocketColor', 'default': [0.0, 0.0, 0.0, 1.0]}, {'name': 'A == B', 'in_out': 'INPUT', 'socket_type': 'NodeSocketColor', 'default': [0.0, 0.0, 0.0, 1.0]}, {'name': 'A < B', 'in_out': 'INPUT', 'socket_type': 'NodeSocketColor', 'default': [0.0, 0.0, 0.0, 1.0]}], 'nodes': [{'name': 'Group Input', 'bl_idname': 'NodeGroupInput', 'label': '', 'location': [-640.0, 0.0]}, {'name': 'Group Output', 'bl_idname': 'NodeGroupOutput', 'label': '', 'location': [520.0, 60.0]}, {'name': 'Math', 'bl_idname': 'TextureNodeMath', 'label': 'A > B', 'location': [-420.0, 200.0], 'operation': 'GREATER_THAN', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Math.001', 'bl_idname': 'TextureNodeMath', 'label': 'A < B', 'location': [-420.0, -220.0], 'operation': 'LESS_THAN', 'input_defaults': {'0': 0.5, '1': 0.5, '2': 0.0}}, {'name': 'Switch', 'bl_idname': 'TextureNodeSwitch', 'label': 'A < B', 'location': [-140.0, -180.0], 'input_type': 'RGBA', 'input_defaults': {'0': 0.0, '1': [0.800000011920929, 0.800000011920929, 0.800000011920929, 1.0], '2': [0.800000011920929, 0.800000011920929, 0.800000011920929, 1.0]}}, {'name': 'Switch.001', 'bl_idname': 'TextureNodeSwitch', 'label': 'A > B', 'location': [160.0, -20.0], 'input_type': 'RGBA', 'input_defaults': {'0': 0.0, '1': [0.800000011920929, 0.800000011920929, 0.800000011920929, 1.0], '2': [0.800000011920929, 0.800000011920929, 0.800000011920929, 1.0]}}], 'links': [['Group Input', 0, 'Math', 0], ['Group Input', 1, 'Math', 1], ['Group Input', 0, 'Math.001', 0], ['Group Input', 1, 'Math.001', 1], ['Math.001', 0, 'Switch', 0], ['Group Input', 3, 'Switch', 1], ['Group Input', 4, 'Switch', 2], ['Math', 0, 'Switch.001', 0], ['Switch', 0, 'Switch.001', 1], ['Group Input', 2, 'Switch.001', 2], ['Switch.001', 0, 'Group Output', 0]]}
]


def build_group(spec):
    group = bpy.data.node_groups.new(spec["name"], spec["tree_type"])
    group.use_fake_user = True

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
        if "input_type" in node_spec:
            node.input_type = node_spec["input_type"]
        if "use_clamp" in node_spec:
            node.use_clamp = node_spec["use_clamp"]
        if "tileable" in node_spec:
            node.tileable = node_spec["tileable"]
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

    for item in spec["interface"]:
        socket = group.interface.new_socket(
            name=item["name"],
            socket_type=item["socket_type"],
            in_out=item["in_out"],
        )
        if "min" in item:
            socket.min_value = item["min"]
            socket.max_value = item["max"]
        if item["socket_type"] == "NodeSocketMenu":
            try:
                socket.default_value = "".join(item["default"])
            except TypeError:
                pass  # Menu items register once the switch node exists; set below.
        else:
            socket.default_value = item["default"]


    # Link by socket index: several nodes have multiple sockets with the same
    # name (e.g. the two Value inputs of a Math node).
    for from_name, from_index, to_name, to_index in spec["links"]:
        group.links.new(
            nodes[from_name].outputs[from_index],
            nodes[to_name].inputs[to_index],
        )

    # Menu sockets only accept their items once a Menu Switch node exists in
    # the group, so assign their defaults in a second pass.
    for sock in group.interface.items_tree:
        if sock.item_type == "SOCKET" and sock.socket_type == "NodeSocketMenu":
            sock.default_value = "Signed"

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
