"""ComfyUI-ForceEdit: ForceEdit's Progressive Anchor Blending and DSF LoRAs as native ComfyUI nodes."""
from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

from .forceedit_nodes.chain_node import ForceEditMultiTurnSampler
from .forceedit_nodes.lora_node import ForceEditLoraLoader
from .forceedit_nodes.pab_nodes import (
    ForceEditPABBlend,
    ForceEditPABCommit,
    ForceEditPABInit,
    ForceEditPABPreview,
    ForceEditSetReferenceLatent,
)


class ForceEditExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            ForceEditPABInit,
            ForceEditPABBlend,
            ForceEditSetReferenceLatent,
            ForceEditPABCommit,
            ForceEditPABPreview,
            ForceEditMultiTurnSampler,
            ForceEditLoraLoader,
        ]


async def comfy_entrypoint() -> ForceEditExtension:
    return ForceEditExtension()
