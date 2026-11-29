from __future__ import annotations

import os

import numpy as np
import torch
from PIL import Image, ImageOps, ImageSequence

from ..host import IO, UI, InputImpl, folder_paths
from ..media import links

_LINK_TOOLTIP = "Optional. A direct link to the file, or a Google Drive or Dropbox share link. When filled in, it is used instead of the chosen file."


def _files(kind: str) -> list[str]:
    directory = folder_paths.get_input_directory()
    names = [f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))]
    return sorted(folder_paths.filter_files_content_types(names, [kind]))


def _check_choice(name: str, link: str, kind: str):
    if (link or "").strip():
        try:
            links.check_url(links.direct_url(link))
        except links.LinkError as e:
            return str(e)
        return True
    if not name or not folder_paths.exists_annotated_filepath(name):
        return f"Choose an {kind} file or enter a link."
    return True


def _fingerprint(name: str, link: str) -> str:
    if (link or "").strip():
        return f"link:{links.direct_url(link)}"
    path = folder_paths.get_annotated_filepath(name)
    return f"file:{path}:{os.path.getmtime(path)}"


def load_image_file(path: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Like ComfyUI's Load Image: honours EXIF rotation, reads every frame, alpha becomes MASK."""
    try:
        picture = Image.open(path)
    except Exception as e:
        raise links.LinkError(f"This file could not be read as an image: {e}") from e
    images, masks = [], []
    size = None
    for frame in ImageSequence.Iterator(picture):
        frame = ImageOps.exif_transpose(frame)
        if frame.mode == "I":
            frame = frame.point(lambda value: value * (1 / 255))
        rgb = frame.convert("RGB")
        if size is None:
            size = rgb.size
        if rgb.size != size:
            continue
        images.append(torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255.0))
        if "A" in frame.getbands():
            masks.append(1.0 - torch.from_numpy(np.asarray(frame.getchannel("A"), dtype=np.float32) / 255.0))
        else:
            masks.append(torch.zeros((64, 64), dtype=torch.float32))
    if not images:
        raise links.LinkError("The image has no readable frames.")
    return torch.stack(images), torch.stack(masks)


class ORSLoadImage(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="ORS_LoadImage",
            display_name="ORS Load Image",
            category="OpenRouter/Load",
            description="Load an image from a file or a link. An image loaded from a public link is sent to OpenRouter as that link.",
            search_aliases=["load image from url", "image link"],
            inputs=[
                IO.Combo.Input("image", options=_files("image"), upload=IO.UploadType.image),
                IO.String.Input("link", default="", tooltip=_LINK_TOOLTIP),
            ],
            outputs=[IO.Image.Output("image", display_name="image"), IO.Mask.Output("mask", display_name="mask")],
        )

    @classmethod
    def validate_inputs(cls, image="", link=""):
        return _check_choice(image, link, "image")

    @classmethod
    def fingerprint_inputs(cls, image="", link=""):
        return _fingerprint(image, link)

    @classmethod
    async def execute(cls, image: str = "", link: str = "") -> IO.NodeOutput:
        if (link or "").strip():
            path, source = await links.download(link, "image")
            try:
                images, masks = load_image_file(path)
            except links.LinkError:
                os.unlink(path)  # don't keep a bad download in the cache
                raise
            links.tag(images, source)
            return IO.NodeOutput(images, masks, ui=UI.PreviewImage(images))
        images, masks = load_image_file(folder_paths.get_annotated_filepath(image))
        return IO.NodeOutput(images, masks)


class ORSLoadVideo(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="ORS_LoadVideo",
            display_name="ORS Load Video",
            category="OpenRouter/Load",
            description="Load a video from a file or a link. A video loaded from a public link is sent to OpenRouter as that link, with no re-upload.",
            search_aliases=["load video from url", "video link"],
            inputs=[
                IO.Combo.Input("video", options=_files("video"), upload=IO.UploadType.video),
                IO.String.Input("link", default="", tooltip=_LINK_TOOLTIP),
            ],
            outputs=[IO.Video.Output("video", display_name="video")],
        )

    @classmethod
    def validate_inputs(cls, video="", link=""):
        return _check_choice(video, link, "video")

    @classmethod
    def fingerprint_inputs(cls, video="", link=""):
        return _fingerprint(video, link)

    @classmethod
    async def execute(cls, video: str = "", link: str = "") -> IO.NodeOutput:
        if (link or "").strip():
            path, source = await links.download(link, "video")
            loaded = InputImpl.VideoFromFile(path)
            try:
                loaded.get_dimensions()
            except Exception as e:
                os.unlink(path)
                raise links.LinkError("The link is not a readable video file.") from e
            links.tag(loaded, source)
            preview = UI.PreviewVideo([UI.SavedResult(os.path.basename(path), "openrouter_links", IO.FolderType.input)])
            return IO.NodeOutput(loaded, ui=preview)
        return IO.NodeOutput(InputImpl.VideoFromFile(folder_paths.get_annotated_filepath(video)))
