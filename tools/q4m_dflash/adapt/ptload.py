# minimal torch-free reader for torch.save zip files (numpy views)
import zipfile, pickle, numpy as np, collections
DT = {"BFloat16Storage": "bf16", "FloatStorage": np.float32, "LongStorage": np.int64, "IntStorage": np.int32,
      "HalfStorage": np.float16, "BoolStorage": np.bool_, "ByteStorage": np.uint8, "DoubleStorage": np.float64}
class _ST:
    def __init__(self, name): self.name = name
def _rebuild(storage, offset, size, stride, *a):
    arr, = storage
    n = 1
    if len(size) == 0:
        return arr[offset]
    st = [s * arr.itemsize for s in stride]
    return np.lib.stride_tricks.as_strided(arr[offset:], shape=tuple(size), strides=tuple(st)).copy()
def load(path):
    z = zipfile.ZipFile(path)
    names = z.namelist()
    root = names[0].split("/")[0]
    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod == "torch._utils" and name == "_rebuild_tensor_v2": return _rebuild
            if mod == "torch" and name.endswith("Storage"): return _ST(name)
            if mod == "collections" and name == "OrderedDict": return collections.OrderedDict
            if mod == "torch" and name == "Size": return tuple
            if mod == "torch" and name in ("bfloat16","float32","int64","int32"): return name
            return super().find_class(mod, name)
        def persistent_load(self, pid):
            _, st, key, loc, numel = pid
            raw = z.read(f"{root}/data/{key}")
            dt = DT[st.name]
            if dt == "bf16":
                a = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                a = np.frombuffer(raw, dt)
            return (a,)
    return U(z.open(f"{root}/data.pkl")).load()
