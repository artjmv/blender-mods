# SPDX-FileCopyrightText: 2022-2023 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

from bpy.app.translations import (
    contexts as i18n_contexts,
)
from bl_ui import node_add_menu


class NODE_MT_texture_node_input_base(node_add_menu.NodeMenu):
    bl_label = "Input"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "TextureNodeParameter")
        self.draw_menu(layout, "Input/Constant")
        self.node_operator(layout, "TextureNodeUVMap")
        self.node_operator(layout, "TextureNodeCurveTime")
        self.node_operator(layout, "TextureNodeImage")
        self.node_operator(layout, "TextureNodeTexture")
        self.node_operator(layout, "TextureNodeTextureResolution")
        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_texture_node_input_constant_base(node_add_menu.NodeMenu):
    bl_label = "Constant"
    menu_path = "Input/Constant"
    bl_translation_context = i18n_contexts.id_nodetree

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "TextureNodeBoolean")
        self.node_operator(layout, "TextureNodeColor")
        self.node_operator(layout, "TextureNodeInteger")
        self.node_operator(layout, "TextureNodeMenu")
        self.node_operator(layout, "TextureNodeString")
        self.node_operator(layout, "TextureNodeValue")
        self.node_operator(layout, "TextureNodeVector")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_texture_node_output_base(node_add_menu.NodeMenu):
    bl_label = "Output"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "TextureNodeOutput")
        self.node_operator(layout, "TextureNodeImageOutput")
        self.node_operator(layout, "TextureNodeViewer")
        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_texture_node_color_base(node_add_menu.NodeMenu):
    bl_label = "Color"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "TextureNodeBrightContrast")
        self.node_operator(layout, "TextureNodeValToRGB")
        self.node_operator(layout, "TextureNodeGamma")
        self.node_operator(layout, "TextureNodeLevels")
        self.node_operator(layout, "TextureNodeAutoLevels")
        self.node_operator(layout, "TextureNodeValueScan")
        self.node_operator(layout, "TextureNodeValueRange")
        self.node_operator(layout, "TextureNodeHueSaturation")
        self.node_operator(layout, "TextureNodeInvert")
        self.node_operator(layout, "TextureNodeMix")
        self.node_operator(layout, "TextureNodeHeightBlend")
        self.node_operator(layout, "TextureNodeCurveRGB")
        layout.separator()
        self.node_operator(layout, "TextureNodeCombineColor")
        self.node_operator(layout, "TextureNodeSeparateColor")
        layout.separator()
        self.node_operator(layout, "TextureNodeRGBToBW")
        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_texture_node_math_base(node_add_menu.NodeMenu):
    bl_label = "Math"
    menu_path = "Utilities/Math"

    def draw(self, context):
        layout = self.layout
        self.node_operator(layout, "TextureNodeClamp")
        self.node_operator(layout, "TextureNodeFloatCurve")
        self.node_operator(layout, "TextureNodeMapRange")
        self.node_operator_with_searchable_enum(
            context,
            layout,
            "TextureNodeMath",
            "operation",
            defaults_callback=node_add_menu.set_math_node_default_props,
        )
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_texture_node_vector_base(node_add_menu.NodeMenu):
    bl_label = "Vector"
    menu_path = "Utilities/Vector"

    def draw(self, context):
        layout = self.layout
        self.node_operator(layout, "TextureNodeCombineXYZ")
        self.node_operator(layout, "TextureNodeSeparateXYZ")
        layout.separator()
        self.node_operator(layout, "TextureNodeMapping")
        self.node_operator(layout, "TextureNodeVectorCurve")
        self.node_operator_with_searchable_enum(
            context,
            layout,
            "TextureNodeVectorMath",
            "operation",
            defaults_callback=node_add_menu.set_vector_math_node_defaults,
        )
        self.node_operator(layout, "TextureNodeVectorRotate")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_texture_node_normal_base(node_add_menu.NodeMenu):
    bl_label = "Normal"
    menu_path = "Utilities/Normal"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "TextureNodeNormalBlend")
        self.node_operator(layout, "TextureNodeNormalCombine")
        self.node_operator(layout, "TextureNodeNormalIntensity")
        self.node_operator(layout, "TextureNodeNormalFormatConvert")
        self.node_operator(layout, "TextureNodeHeightToNormal")
        self.node_operator(layout, "TextureNodeValueToNormal")
        self.node_operator(layout, "TextureNodeValueToAO")
        self.node_operator(layout, "TextureNodeNormalToAO")
        self.node_operator(layout, "TextureNodeNormalToHeight")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_texture_node_transform_base(node_add_menu.NodeMenu):
    bl_label = "Transform"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "TextureNodeAt")
        self.node_operator(layout, "TextureNodeRotate")
        self.node_operator(layout, "TextureNodeScale")
        self.node_operator(layout, "TextureNodeTranslate")
        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_texture_node_utilities_base(node_add_menu.NodeMenu):
    bl_label = "Utilities"

    def draw(self, context):
        layout = self.layout
        self.draw_menu(layout, "Utilities/Math")
        self.draw_menu(layout, "Utilities/Vector")
        self.draw_menu(layout, "Utilities/Normal")
        layout.separator()
        self.draw_menu(layout, "Utilities/Bundle")
        self.draw_menu(layout, "Utilities/Closure")
        layout.separator()
        self.node_operator(layout, "NodeImplicitConversion")
        self.repeat_zone(layout, label="Repeat")
        layout.separator()
        self.node_operator(layout, "GeometryNodeIndexSwitch")
        self.node_operator(layout, "GeometryNodeMenuSwitch")
        self.node_operator(layout, "TextureNodeSwitch")
        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_texture_node_utilities_bundle_base(node_add_menu.NodeMenu):
    bl_label = "Bundle"
    menu_path = "Utilities/Bundle"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "NodeCombineBundle")
        self.node_operator(layout, "NodeJoinBundle")
        self.node_operator(layout, "NodeSeparateBundle")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_texture_node_utilities_closure_base(node_add_menu.NodeMenu):
    bl_label = "Closure"
    menu_path = "Utilities/Closure"

    def draw(self, context):
        layout = self.layout
        self.closure_zone(layout, label="Closure")
        self.evaluate_closure_node(context, layout)
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_texture_node_filter_blur_base(node_add_menu.NodeMenu):
    bl_label = "Blur"
    menu_path = "Filter/Blur"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "TextureNodeBlur")
        self.node_operator(layout, "TextureNodeBilateralBlur")
        self.node_operator(layout, "TextureNodeSlopeBlur")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_texture_node_filter_base(node_add_menu.NodeMenu):
    bl_label = "Filter"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, "Filter/Blur")
        layout.separator()
        self.node_operator(layout, "TextureNodeDilateErode")
        self.node_operator(layout, "TextureNodeDistanceTransform")
        self.draw_assets_for_catalog(layout, self.bl_label)
        self.node_operator(layout, "TextureNodeEdgeDetect")
        layout.separator()
        self.node_operator(layout, "TextureNodeDirt")
        self.node_operator(layout, "TextureNodeEdgeWear")
        self.node_operator(layout, "TextureNodeCurvature")
        self.node_operator(layout, "TextureNodeNormalToCurvature")
        layout.separator()
        self.node_operator(layout, "TextureNodeFloodFill")
        self.node_operator(layout, "TextureNodeFloodFillRandomColor")
        self.node_operator(layout, "TextureNodeFloodFillGradient")
        layout.separator()
        self.node_operator(layout, "TextureNodeFilter")
        self.node_operator(layout, "TextureNodeWarp")
        self.node_operator(layout, "TextureNodeDirectionalWarp")
        self.node_operator(layout, "TextureNodeMultiDirectionalWarp")


class NODE_MT_texture_node_generator_base(node_add_menu.NodeMenu):
    bl_label = "Generator"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "TextureNodeShape")
        self.node_operator(layout, "TextureNodePolygon")
        self.node_operator(layout, "TextureNodeRandomTransform")
        self.node_operator(layout, "TextureNodePattern")
        self.node_operator(layout, "TextureNodePatternMaker")
        self.node_operator(layout, "TextureNodeScatter")
        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_texture_node_texture_legacy_base(node_add_menu.NodeMenu):
    bl_label = "Legacy"
    menu_path = "Texture/Legacy"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "TextureNodeTexBlend")
        self.node_operator(layout, "TextureNodeBricks")
        self.node_operator(layout, "TextureNodeChecker")
        self.node_operator(layout, "TextureNodeTexClouds")
        self.node_operator(layout, "TextureNodeTexDistNoise")
        self.node_operator(layout, "TextureNodeTexMagic")
        self.node_operator(layout, "TextureNodeTexMarble")
        self.node_operator(layout, "TextureNodeTexMusgrave")
        self.node_operator(layout, "TextureNodeTexNoise")
        self.node_operator(layout, "TextureNodeTexStucci")
        self.node_operator(layout, "TextureNodeTexVoronoi")
        self.node_operator(layout, "TextureNodeTexWood")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_texture_node_texture_base(node_add_menu.NodeMenu):
    bl_label = "Texture"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "TextureNodeBrick")
        self.node_operator(layout, "TextureNodeCheckerModern")
        self.node_operator(layout, "TextureNodeGabor")
        self.node_operator(layout, "TextureNodeGradient")
        self.node_operator(layout, "TextureNodeMagic")
        self.node_operator(layout, "TextureNodeNoise")
        self.node_operator(layout, "TextureNodeVoronoi")
        self.node_operator(layout, "TextureNodeWave")
        self.node_operator(layout, "TextureNodeWhiteNoise")
        layout.separator()
        self.draw_menu(layout, "Texture/Legacy")
        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_texture_node_all_base(node_add_menu.NodeMenu):
    bl_label = ""
    menu_path = "Root"
    bl_translation_context = i18n_contexts.operator_default

    # NOTE: Menus are looked up via their label, this is so that both the Add
    # & Swap menus can share the same layout while each using their
    # corresponding menus
    def draw(self, context):
        layout = self.layout
        self.draw_menu(layout, "Input")
        self.draw_menu(layout, "Output")
        layout.separator()
        self.draw_menu(layout, "Color")
        self.draw_menu(layout, "Filter")
        layout.separator()
        self.draw_menu(layout, "Texture")
        self.draw_menu(layout, "Generator")
        self.draw_menu(layout, "Transform")
        self.draw_menu(layout, "Utilities")
        layout.separator()
        self.draw_root_assets(layout)
        layout.separator()
        if self.draw_group_categories(context, layout):
            layout.separator()
        self.draw_menu(layout, "Group")
        self.draw_menu(layout, "Layout")


add_menus = {
    # menu `bl_idname`: base-class.
    "NODE_MT_category_texture_input": NODE_MT_texture_node_input_base,
    "NODE_MT_category_texture_input_constant": NODE_MT_texture_node_input_constant_base,
    "NODE_MT_category_texture_output": NODE_MT_texture_node_output_base,
    "NODE_MT_category_texture_color": NODE_MT_texture_node_color_base,
    "NODE_MT_category_texture_math": NODE_MT_texture_node_math_base,
    "NODE_MT_category_texture_vector": NODE_MT_texture_node_vector_base,
    "NODE_MT_category_texture_normal": NODE_MT_texture_node_normal_base,
    "NODE_MT_category_texture_transform": NODE_MT_texture_node_transform_base,
    "NODE_MT_category_texture_filter": NODE_MT_texture_node_filter_base,
    "NODE_MT_category_texture_filter_blur": NODE_MT_texture_node_filter_blur_base,
    "NODE_MT_category_texture_utilities": NODE_MT_texture_node_utilities_base,
    "NODE_MT_category_texture_utilities_bundle": NODE_MT_texture_node_utilities_bundle_base,
    "NODE_MT_category_texture_utilities_closure": NODE_MT_texture_node_utilities_closure_base,
    "NODE_MT_category_texture_generator": NODE_MT_texture_node_generator_base,
    "NODE_MT_category_texture_texture": NODE_MT_texture_node_texture_base,
    "NODE_MT_category_texture_texture_legacy": NODE_MT_texture_node_texture_legacy_base,
    "NODE_MT_texture_node_add_all": NODE_MT_texture_node_all_base,
}
add_menus = node_add_menu.generate_menus(
    add_menus,
    template=node_add_menu.AddNodeMenu,
    base_dict=node_add_menu.add_base_pathing_dict
)


swap_menus = {
    # menu `bl_idname`: base-class.
    "NODE_MT_texture_node_input_swap": NODE_MT_texture_node_input_base,
    "NODE_MT_texture_node_input_constant_swap": NODE_MT_texture_node_input_constant_base,
    "NODE_MT_texture_node_output_swap": NODE_MT_texture_node_output_base,
    "NODE_MT_texture_node_color_swap": NODE_MT_texture_node_color_base,
    "NODE_MT_texture_node_math_swap": NODE_MT_texture_node_math_base,
    "NODE_MT_texture_node_vector_swap": NODE_MT_texture_node_vector_base,
    "NODE_MT_texture_node_normal_swap": NODE_MT_texture_node_normal_base,
    "NODE_MT_texture_node_transform_swap": NODE_MT_texture_node_transform_base,
    "NODE_MT_texture_node_filter_swap": NODE_MT_texture_node_filter_base,
    "NODE_MT_texture_node_filter_blur_swap": NODE_MT_texture_node_filter_blur_base,
    "NODE_MT_texture_node_utilities_swap": NODE_MT_texture_node_utilities_base,
    "NODE_MT_texture_node_utilities_bundle_swap": NODE_MT_texture_node_utilities_bundle_base,
    "NODE_MT_texture_node_utilities_closure_swap": NODE_MT_texture_node_utilities_closure_base,
    "NODE_MT_texture_node_generator_swap": NODE_MT_texture_node_generator_base,
    "NODE_MT_texture_node_texture_swap": NODE_MT_texture_node_texture_base,
    "NODE_MT_texture_node_texture_legacy_swap": NODE_MT_texture_node_texture_legacy_base,
    "NODE_MT_texture_node_swap_all": NODE_MT_texture_node_all_base,
}
swap_menus = node_add_menu.generate_menus(
    swap_menus,
    template=node_add_menu.SwapNodeMenu,
    base_dict=node_add_menu.swap_base_pathing_dict
)


classes = (
    *add_menus,
    *swap_menus,
)


if __name__ == "__main__":  # only for live edit.
    from bpy.utils import register_class
    for cls in classes:
        register_class(cls)
