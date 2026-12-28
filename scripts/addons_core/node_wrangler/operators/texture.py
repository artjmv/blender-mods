# SPDX-License-Identifier: GPL-2.0-or-later

import bpy
from bpy.props import BoolProperty, StringProperty
from bpy.types import Operator

from ..utils.nodes import is_visible_socket, node_at_pos, dpi_fac


def texture_editor(context):
    space = context.space_data
    return (space and space.type == 'NODE_EDITOR' and space.tree_type == 'TextureNodeTree'
            and space.edit_tree and space.edit_tree.is_editable)


def add_after(tree, source, identifier, offset=0):
    node = tree.nodes.new(identifier)
    node.parent = source.parent
    node.location = source.location.x + source.width + 60, source.location.y - offset
    return node


def visible_outputs(node):
    return [socket for socket in node.outputs if is_visible_socket(socket)] if node else []


class NODE_OT_nw_texture_preview(Operator):
    """Connect the clicked branch to a Viewer and cycle through its visible outputs"""
    bl_idname = "node.nw_texture_preview"
    bl_label = "Preview Texture"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        # Entering a texture from a shader keeps the space's root tree type.
        space = context.space_data
        tree = space.edit_tree if space and space.type == 'NODE_EDITOR' else None
        return bool(tree and tree.bl_idname == 'TextureNodeTree' and tree.is_editable
                    and context.region and context.region.type == 'WINDOW')

    def invoke(self, context, event):
        space = context.space_data
        tree = space.edit_tree
        if not any(n.type != 'FRAME' for n in tree.nodes):
            return {'PASS_THROUGH'}
        source = node_at_pos(tree.nodes, context, event)
        if not source:
            return {'PASS_THROUGH'}
        dx, dy = space.cursor_location - source.location_absolute
        width, height = source.dimensions / dpi_fac()
        if not (0 <= dx <= width and -height <= dy <= 0):
            return {'PASS_THROUGH'}
        sockets = visible_outputs(source)
        if not sockets:
            return {'PASS_THROUGH'}
        viewers = [n for n in tree.nodes if n.type == 'VIEWER']
        viewer = next((n for n in viewers if n.select), None)
        if not viewer:
            viewer = viewers[0] if viewers else add_after(tree, source, 'TextureNodeViewer', 260)
        links = viewer.inputs[0].links
        index = 0
        if links and links[0].from_socket in sockets:
            index = (sockets.index(links[0].from_socket) + 1) % len(sockets)
        tree.links.new(sockets[index], viewer.inputs[0])
        for node in tree.nodes:
            node.select = node == viewer
        tree.nodes.active = viewer
        context.area.tag_redraw()
        return {'FINISHED'}


class NODE_OT_nw_texture_output(Operator):
    """Connect the active node to a specific texture or image output"""
    bl_idname = "node.nw_texture_output"
    bl_label = "Connect Texture Output"
    bl_options = {'UNDO'}

    image: BoolProperty(default=False, options={'SKIP_SAVE'})
    target: StringProperty(options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return bool(texture_editor(context) and visible_outputs(context.space_data.edit_tree.nodes.active))

    def invoke(self, context, event):
        kind = 'IMAGE_OUTPUT' if self.image else 'OUTPUT'
        targets = [n for n in context.space_data.edit_tree.nodes if n.type == kind]
        if not targets:
            return self.execute(context)

        image = self.image
        operator = self.bl_idname

        def draw(menu, ctx):
            menu.layout.operator_context = 'EXEC_DEFAULT'
            for node in targets:
                label = node.label or (node.name if image else node.filepath) or node.name
                op = menu.layout.operator(operator, text=label)
                op.image = image
                op.target = node.name
            menu.layout.operator(operator, text="New Output", icon='ADD').image = image

        context.window_manager.popup_menu(draw, title="Image Output" if self.image else "Output")
        return {'FINISHED'}

    def execute(self, context):
        tree = context.space_data.edit_tree
        source = tree.nodes.active
        identifier = 'TextureNodeImageOutput' if self.image else 'TextureNodeOutput'
        target = tree.nodes.get(self.target) if self.target else None
        if self.target and (not target or target.bl_idname != identifier):
            return {'CANCELLED'}
        if not target:
            count = sum(n.type in {'OUTPUT', 'IMAGE_OUTPUT'} for n in tree.nodes)
            target = add_after(tree, source, identifier, count * 180)
        tree.links.new(visible_outputs(source)[0], target.inputs[0])
        return {'FINISHED'}


class NODE_OT_nw_bake_selected(Operator):
    """Bake each selected Image Output once"""
    bl_idname = "node.nw_bake_selected"
    bl_label = "Bake Selected Image Outputs"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return bool(texture_editor(context) and any(
            n.select and n.type == 'IMAGE_OUTPUT' for n in context.space_data.edit_tree.nodes))

    def execute(self, context):
        targets = [n for n in context.space_data.edit_tree.nodes if n.select and n.type == 'IMAGE_OUTPUT']
        baked = 0
        for node in targets:
            try:
                if node.bake():
                    baked += 1
                else:
                    self.report({'WARNING'}, f"{node.name} failed")
            except RuntimeError as error:
                self.report({'WARNING'}, f"{node.name} — {error}")
        context.area.tag_redraw()
        self.report({'INFO'}, f"Baked {baked} of {len(targets)} image outputs")
        return {'FINISHED'} if baked else {'CANCELLED'}


class NODE_OT_nw_texture_mapping(Operator):
    """Transform the implicit texture coordinates of the active color branch"""
    bl_idname = "node.nw_texture_mapping"
    bl_label = "Add Texture Transforms"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return bool(texture_editor(context) and any(
            s.type == 'RGBA' for s in visible_outputs(context.space_data.edit_tree.nodes.active)))

    def execute(self, context):
        tree = context.space_data.edit_tree
        source = tree.nodes.active
        socket = next(s for s in visible_outputs(source) if s.type == 'RGBA')
        targets = [link.to_socket for link in socket.links]
        # Texture nodes transform sample coordinates through their Color inputs.
        downstream = set()
        pending = [target.node for target in targets]
        while pending:
            node = pending.pop()
            if node in downstream or node == source:
                continue
            downstream.add(node)
            pending.extend(link.to_node for output in node.outputs for link in output.links)
        for node in downstream:
            if node.parent == source.parent:
                node.location.x += 600
        for kind in ('Scale', 'Rotate', 'Translate'):
            node = add_after(tree, source, 'TextureNode' + kind)
            tree.links.new(socket, node.inputs[0])
            source, socket = node, node.outputs[0]
        for target in targets:
            tree.links.new(socket, target)
        tree.nodes.active = source
        return {'FINISHED'}
