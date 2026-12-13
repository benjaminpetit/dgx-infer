"""Image input of qwen4_moe, CPU side (docs/qwen4_vision_plan.md, phase V): decode, preprocess, limits. Only imported by the q4m code paths
(server/vision_api_q4m.py, tests, tools/q4m_vision); torch / torchvision / PIL are imported when the first image arrives, never at server start.

Decode = vLLM's media loader (vllm/multimodal/media/image.py:ImageMediaIO.load_bytes with image_mode "RGB", the `pil` backend, and
vllm/multimodal/image.py), copied function by function (vllm itself is not imported: the server image has a different vLLM than the reference
image, and its import pulls in the whole engine):
  * Image.open(formats=ALLOWED_IMAGE_FORMATS) (a list of still-image readers; EPS, ICNS, WMF, BUFR / GRIB / HDF5, MPEG are not opened)
  * the size is checked right after open (header only): w * h > the source-pixel limit is a 400 before any pixel is decoded
  * ImageOps.exif_transpose (errors suppressed), image.load(), then convert_image_mode(..., "RGB", white):
      - RGBA / LA / PA, and any mode with an `info["transparency"]` (P / L / RGB with a tRNS chunk) -> convert("RGBA"), then pasted with its alpha
        onto a white (255, 255, 255) background; this is not the same arithmetic as transformers' alpha_composite (Pillow rounds both, but they can
        differ by 1), so decode first, as vLLM does, and the processor never sees an alpha channel
      - everything else (L, P without transparency, CMYK, 1, I;16, I, F, YCbCr, ...) -> Pillow's own convert("RGB")
  * animated images (GIF, APNG, animated WEBP): the first frame only; vLLM does the same (no check, no error)
Not done by vLLM and not done here either: ICC profile conversion (CMYK goes through Pillow's naive CMYK -> RGB), gamma, 16-bit tone mapping (Pillow's convert).
Deviation (stricter than vLLM, only turns what would be a 500 there into a 400 here): ValueError, EOFError, struct.error, MemoryError and
TypeError raised while decoding are image errors as well.

Preprocess = transformers Qwen2VLImageProcessor (torchvision backend) as configured by the checkpoint's preprocessor_config.json, on the same
torch / torchvision calls: smart_resize (factor patch * merge = 32, min / max pixels from `size`), tvF.resize(uint8, bicubic, antialias) on the
stacked (1, 3, H, W) tensor, fused rescale + normalise (tvF.normalize with mean * (1 / rescale_factor)), the frame repeated to temporal_patch_size,
the 2 x 2 merge order patchify. tools/q4m_vision/preproc_gate.py compares it bit for bit with the reference processor."""
import dataclasses
import hashlib
import json
import math
import os
import struct
import threading
from io import BytesIO

import numpy as np

from server.convert import BadRequest

IMAGE_PAD, VISION_START, VISION_END = 248056, 248053, 248054  # ids of <|image_pad|>, <|vision_start|>, <|vision_end|> (config.json)
PATCH_DIM = 1536  # 3 channels * temporal 2 * 16 * 16

# formats accepted by Image.open for untrusted media: vllm/multimodal/image.py:ALLOWED_IMAGE_FORMATS (EPS / ICNS / WMF / stub drivers excluded)
ALLOWED_IMAGE_FORMATS = (
    "AVIF", "BLP", "BMP", "CUR", "DCX", "DDS", "DIB", "FITS", "FLI", "FTEX", "GBR", "GIF", "ICO", "IM", "IMT", "IPTC", "JPEG", "JPEG2000",
    "MCIDAS", "MSP", "PCD", "PCX", "PIXAR", "PNG", "PPM", "PSD", "QOI", "SGI", "SPIDER", "SUN", "TGA", "TIFF", "WEBP", "XBM", "XPM", "XVTHUMB",
)

DEFAULT_MAX_COUNT = 16
DEFAULT_MAX_BYTES_MIB = 20.0
DEFAULT_MAX_SOURCE_MP = 64.0


class ImageError(BadRequest):
    """A request problem with one image (HTTP 400, invalid_request_error)."""

    def __init__(self, msg, code="invalid_image", param=None):
        super().__init__(msg, code=code, param=param)


@dataclasses.dataclass
class VisionLimits:
    """Per-request limits and switches (launcher flags --image-max-count, --image-max-bytes-mib, --image-max-source-mp, --image-max-pixels, --image-fetch,
    --image-fetch-timeout)."""
    max_count: int = DEFAULT_MAX_COUNT          # images per request; 0 turns image input off
    max_bytes: int = int(DEFAULT_MAX_BYTES_MIB * (1 << 20))  # encoded bytes of one image
    max_source_pixels: int = int(DEFAULT_MAX_SOURCE_MP * 1_000_000)  # w * h of the decoded source, before any resize; 0 = no limit
    max_tokens: int = 0                         # image tokens of one request (all images together); 0 = only the context length limits it
    max_pixels: int = 0                         # processor longest_edge override (<= the checkpoint's); 0 = the checkpoint's value
    fetch: bool = False                         # http(s) image URLs (SSRF-guarded fetch, server/fetch_q4m.py); off: data: URLs and base64 sources only
    fetch_timeout: float = 10.0                 # seconds, whole fetch of one image
    fetch_redirects: int = 3


LIMITS = VisionLimits()  # process-wide defaults; server/launch_q4m.py replaces the fields from the command line before the host is built


def configure(**kw):
    """Launcher hook: set fields of the process-wide LIMITS."""
    for k, v in kw.items():
        if not hasattr(LIMITS, k):
            raise KeyError(k)
        setattr(LIMITS, k, v)
    return LIMITS


# ---- processor configuration ----------------------------------------------------------------------------------------------------------------
# keys of preprocessor_config.json this implementation knows; a key outside this set is refused (an unknown knob may change the pixels)
_KNOWN_KEYS = {"size", "patch_size", "temporal_patch_size", "merge_size", "image_mean", "image_std", "processor_class", "image_processor_type",
               "auto_map", "do_resize", "resample", "do_rescale", "rescale_factor", "do_normalize", "do_convert_rgb", "feature_extractor_type"}
_ACCEPTED_TYPES = ("Qwen2VLImageProcessorFast", "Qwen2VLImageProcessor")
RESAMPLE_BICUBIC = 3


@dataclasses.dataclass(frozen=True)
class ProcConfig:
    shortest_edge: int
    longest_edge: int
    patch_size: int = 16
    temporal_patch_size: int = 2
    merge_size: int = 2
    image_mean: tuple = (0.5, 0.5, 0.5)
    image_std: tuple = (0.5, 0.5, 0.5)
    rescale_factor: float = 1 / 255   # BaseImageProcessor default; the checkpoint does not set it
    checkpoint_longest_edge: int = 0  # the checkpoint's own value (longest_edge may be lowered by --image-max-pixels)

    @property
    def factor(self):
        return self.patch_size * self.merge_size


def load_proc_config(model_dir, max_pixels=0):
    """preprocessor_config.json of the model directory -> ProcConfig. Raises ValueError for a file that is missing or that this implementation
    does not reproduce (the message says why). max_pixels (> 0): lower the longest_edge budget (never above the checkpoint's)."""
    path = os.path.join(model_dir, "preprocessor_config.json")
    try:
        with open(path) as f:
            c = json.load(f)
    except OSError as ex:
        raise ValueError(f"no preprocessor_config.json in {model_dir} ({ex})")
    except ValueError as ex:
        raise ValueError(f"{path} is not valid JSON ({ex})")
    if not isinstance(c, dict):
        raise ValueError(f"{path}: not an object")
    unknown = sorted(set(c) - _KNOWN_KEYS)
    if unknown:
        raise ValueError(f"{path}: keys this server does not implement: {unknown}")
    if c.get("image_processor_type") not in _ACCEPTED_TYPES:
        raise ValueError(f"{path}: image_processor_type {c.get('image_processor_type')!r} is not one of {_ACCEPTED_TYPES}")
    for k, want in (("do_resize", True), ("do_rescale", True), ("do_normalize", True), ("do_convert_rgb", True), ("resample", RESAMPLE_BICUBIC)):
        if c.get(k, want) != want:
            raise ValueError(f"{path}: {k} = {c.get(k)!r} is not implemented (only {want!r})")
    size = c.get("size")
    if not isinstance(size, dict) or set(size) != {"shortest_edge", "longest_edge"} or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in size.values()):
        raise ValueError(f"{path}: size must be {{shortest_edge, longest_edge}} (ints), got {size!r}")
    for k, want in (("patch_size", 16), ("temporal_patch_size", 2), ("merge_size", 2)):
        if c.get(k) != want:
            raise ValueError(f"{path}: {k} = {c.get(k)!r}; the engine's vision tower reads {want}")
    mean, std = c.get("image_mean"), c.get("image_std")
    for name, v in (("image_mean", mean), ("image_std", std)):
        if not isinstance(v, list) or len(v) != 3 or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            raise ValueError(f"{path}: {name} must be a list of 3 numbers, got {v!r}")
    if any(x == 0 for x in std):
        raise ValueError(f"{path}: image_std has a zero")
    rf = c.get("rescale_factor", 1 / 255)
    if not isinstance(rf, (int, float)) or isinstance(rf, bool) or rf <= 0:
        raise ValueError(f"{path}: rescale_factor {rf!r}")
    longest = size["longest_edge"]
    if max_pixels:
        if not size["shortest_edge"] <= max_pixels <= longest:
            raise ValueError(f"--image-max-pixels {max_pixels} is outside [{size['shortest_edge']}, {longest}] (the checkpoint's min / max pixels)")
        longest = int(max_pixels)
    return ProcConfig(size["shortest_edge"], longest, 16, 2, 2, tuple(float(x) for x in mean), tuple(float(x) for x in std), float(rf), size["longest_edge"])


def smart_resize(height, width, factor, min_pixels, max_pixels):
    """transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize, verbatim."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def grid_of(height, width, pc):
    """(grid_h, grid_w) in patches (t = 1) and the token count of an image of this decoded size; ValueError for an aspect ratio above 200."""
    rh, rw = smart_resize(height, width, pc.factor, pc.shortest_edge, pc.longest_edge)
    gh, gw = rh // pc.patch_size, rw // pc.patch_size
    return gh, gw, gh * gw // (pc.merge_size ** 2)


# ---- decode ---------------------------------------------------------------------------------------------------------------------------------
def _pil():
    from PIL import Image, ImageOps
    return Image, ImageOps


def _has_transparency(image):
    """vllm/multimodal/image.py:_has_transparency."""
    if image.mode in ("RGBA", "LA", "PA"):
        return True
    return "transparency" in getattr(image, "info", {})


def convert_image_mode(image, to_mode="RGB", background_color=(255, 255, 255)):
    """vllm/multimodal/image.py:convert_image_mode (with rgba_to_rgb)."""
    Image, _ = _pil()
    if to_mode == "RGB" and _has_transparency(image):
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        converted = Image.new("RGB", image.size, background_color)
        converted.paste(image, mask=image.split()[3])  # 3 is the alpha channel
        return converted
    if image.mode == to_mode:
        return image
    return image.convert(to_mode)


def decode_image(data, limits=None):
    """Encoded image bytes -> a PIL RGB image, as vLLM's ImageMediaIO.load_bytes. ImageError (400) for anything that does not decode."""
    limits = limits or LIMITS
    Image, ImageOps = _pil()
    try:
        image = Image.open(BytesIO(data), formats=ALLOWED_IMAGE_FORMATS)
        w, h = image.size
        if limits.max_source_pixels and w * h > limits.max_source_pixels:
            raise ImageError(f"image dimensions {w}x{h} ({w * h} pixels) exceed the maximum of {limits.max_source_pixels} pixels "
                             f"(--image-max-source-mp)", code="image_too_large")
        try:  # vllm normalize_image: EXIF orientation, errors suppressed
            image = ImageOps.exif_transpose(image)
        except Exception:  # noqa: BLE001
            pass
        image.load()
        return convert_image_mode(image, "RGB", (255, 255, 255))
    except ImageError:
        raise
    except (OSError, ValueError, SyntaxError, RuntimeError, EOFError, TypeError, MemoryError, struct.error, Image.DecompressionBombError) as ex:
        # Image.UnidentifiedImageError is an OSError. Pillow raises SyntaxError for broken PNG chunks, RuntimeError for undecodable data
        raise ImageError(f"Failed to load image: {ex}") from ex
    except Image.DecompressionBombWarning as ex:  # only if the process turned the warning into an error
        raise ImageError(f"Failed to load image: {ex}") from ex


# ---- preprocess -----------------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class ProcessedImage:
    pixels: np.ndarray   # float32, C-contiguous [grid_h * grid_w, 1536]: the processor's pixel_values rows of this image
    grid_h: int          # patch grid (t = 1)
    grid_w: int
    n_tokens: int        # grid_h * grid_w // 4 = the number of <|image_pad|> in the prompt
    key: int             # < 2**64: blake2b-64 of the float32 pixel bytes + grid_h + grid_w
    src_size: tuple = (0, 0)      # (height, width) of the decoded image
    resized: tuple = (0, 0)       # (height, width) after smart_resize

    def as_engine_tuple(self, offset):
        return (int(offset), int(self.grid_h), int(self.grid_w), int(self.key), self.pixels)


def pixel_key(pixels, grid_h, grid_w):
    h = hashlib.blake2b(digest_size=8)
    h.update(memoryview(pixels).cast("B"))
    h.update(struct.pack("<II", int(grid_h), int(grid_w)))
    return int.from_bytes(h.digest(), "little")


_THREADS_SET = []
_THREADS_LOCK = threading.Lock()


def _torch_threads(torch):
    """Cap torch's intra-op threads once (the server process has no other torch work): DGXI_IMAGE_THREADS, default min(8, torch's default). The result does not depend
    on the thread count (tests/server/test_q4m_vision_preproc.py)."""
    with _THREADS_LOCK:  # review 4 (L10): preprocess runs on several worker threads; the first caller sets, the others wait for it
        if not _THREADS_SET:
            _THREADS_SET.append(1)
            try:
                cur = torch.get_num_threads()
                n = int(os.environ.get("DGXI_IMAGE_THREADS", "0")) or min(8, cur)
                if n != cur:
                    torch.set_num_threads(max(1, n))
            except (ValueError, RuntimeError):
                pass


def preprocess(pil_rgb, pc, with_pixels=True):
    """PIL RGB image -> ProcessedImage. with_pixels=False (token counting) stops after the grid: no resize, no pixels, key 0."""
    w, h = pil_rgb.size
    try:
        gh, gw, n = grid_of(h, w, pc)
    except ValueError as ex:
        raise ImageError(str(ex), code="invalid_image_aspect") from ex
    rh, rw = gh * pc.patch_size, gw * pc.patch_size
    if not with_pixels:
        return ProcessedImage(np.empty((0, PATCH_DIM), np.float32), gh, gw, n, 0, (h, w), (rh, rw))
    import torch
    from torchvision.transforms.v2 import functional as tvF
    _torch_threads(torch)
    arr = np.array(pil_rgb)  # HWC uint8, as transformers' convert_to_rgb(..., return_numpy=True)
    t = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    del arr
    x = torch.stack([t])  # group_images_by_shape: a (1, 3, H, W) batch
    del t
    x = tvF.resize(x, [rh, rw], interpolation=tvF.InterpolationMode.BICUBIC, antialias=True)
    # rescale_and_normalize: _fuse_mean_std_and_rescale_factor, then tvF.normalize on the float32 tensor
    mean = torch.tensor(pc.image_mean) * (1.0 / pc.rescale_factor)
    std = torch.tensor(pc.image_std) * (1.0 / pc.rescale_factor)
    x = tvF.normalize(x.to(torch.float32), mean, std, inplace=x.dtype != torch.float32)
    # patchify (Qwen2VLImageProcessor.patchify): [1, 3, gh/m, m, p, gw/m, m, p] -> [1, gh/m, gw/m, m, m, 3, p, p], the frame repeated T times
    m, p, T = pc.merge_size, pc.patch_size, pc.temporal_patch_size
    patches = x.reshape(1, 3, gh // m, m, p, gw // m, m, p).permute(0, 2, 5, 3, 6, 1, 4, 7)
    flat = patches.unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, T, -1, -1).reshape(1, gh * gw, 3 * T * p * p)
    pixels = np.ascontiguousarray(flat[0].numpy(), dtype=np.float32)
    del x, patches, flat
    return ProcessedImage(pixels, gh, gw, n, pixel_key(pixels, gh, gw), (h, w), (rh, rw))


class VisionService:
    """Decode + preprocess + limits for one model directory; thread-safe (stateless after __init__)."""

    def __init__(self, model_dir, limits=None, fetcher=None):
        self.model_dir = model_dir
        self.limits = limits or dataclasses.replace(LIMITS)
        self.error = None   # why image input is unavailable (a missing / unsupported preprocessor_config.json), else None
        self.pc = None
        self.fetcher = fetcher
        try:
            self.pc = load_proc_config(model_dir, self.limits.max_pixels)
        except ValueError as ex:
            self.error = str(ex)

    @property
    def enabled(self):
        return self.limits.max_count > 0 and self.pc is not None

    def refusal(self):
        """The 400 text when image input cannot be served, else None."""
        if self.limits.max_count <= 0:
            return "image input is turned off on this server (--image-max-count 0)"
        if self.pc is None:
            return f"image input is not available: {self.error}"
        return None

    def fetch(self, url):
        """http(s) URL -> encoded bytes, only with --image-fetch (400 otherwise, with the way to turn it on)."""
        if not self.limits.fetch:
            raise ImageError("remote image URLs are not fetched by this server (the fetch is off by default: SSRF risk). Send the image as a data: URL "
                             "(data:image/png;base64,...) or, for Anthropic, a base64 source; the operator can enable http(s) fetching with --image-fetch.",
                             code="image_url_fetch_disabled")
        if self.fetcher is None:
            from server.fetch_q4m import Fetcher
            self.fetcher = Fetcher(self.limits.max_bytes, self.limits.fetch_timeout, self.limits.fetch_redirects)
        return self.fetcher.fetch(url)

    def load_source(self, kind, value):
        """One image reference -> encoded bytes. kind: "data" (a data: URL), "base64" (media_type, data) or "url" (http / https)."""
        lim = self.limits
        if kind == "base64":
            b64 = value
        elif kind == "data":
            if not isinstance(value, str):
                raise ImageError("image url must be a string")
            if value[:5].lower() != "data:":
                return self.fetch_checked(value)
            head, sep, b64 = value.partition(",")
            if not sep or ";base64" not in head.lower():
                raise ImageError("only base64 data: URLs are supported (data:image/png;base64,...)", code="invalid_image_url")
        else:
            return self.fetch_checked(value)
        if not isinstance(b64, str):
            raise ImageError("image data must be a base64 string")
        if len(b64) > lim.max_bytes * 4 // 3 + 16:
            raise ImageError(f"image is larger than the {lim.max_bytes} byte limit (--image-max-bytes-mib)", code="image_too_large")
        import base64
        import binascii
        try:
            data = base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError) as ex:
            raise ImageError(f"image data is not valid base64: {ex}", code="invalid_image_url")
        if len(data) > lim.max_bytes:
            raise ImageError(f"image is larger than the {lim.max_bytes} byte limit (--image-max-bytes-mib)", code="image_too_large")
        return data

    def fetch_checked(self, url):
        if not isinstance(url, str) or url.split(":", 1)[0].lower() not in ("http", "https"):
            raise ImageError("image url must be a data: URL (data:image/png;base64,...) or, with --image-fetch, an http(s) URL", code="invalid_image_url")
        return self.fetch(url)

    def process_bytes(self, data, with_pixels=True):
        if len(data) > self.limits.max_bytes:
            raise ImageError(f"image is larger than the {self.limits.max_bytes} byte limit (--image-max-bytes-mib)", code="image_too_large")
        return preprocess(decode_image(data, self.limits), self.pc, with_pixels)
