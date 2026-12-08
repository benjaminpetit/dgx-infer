import json,struct,os,sys
S="/models/qwen4-35b-a3b-nvfp4-lil"; N="/models/qwen4-mtp1207"; D="/models/qwen4-35b-a3b-nvfp4-lil-mtp1207"
os.makedirs(D,exist_ok=True)
for f in os.listdir(S):
    if f.startswith(".cache") or f=="model.safetensors.index.json": continue
    t=os.path.join(D,f)
    if not os.path.lexists(t): os.symlink(os.path.join("/home/user/models/qwen4-35b-a3b-nvfp4-lil",f),t)
# gather new mtp tensors
src={}
for i in (31,32,33):
    p="%s/model-000%d-of-00033.safetensors"%(N,i); f=open(p,"rb"); n=struct.unpack("<Q",f.read(8))[0]; h=json.loads(f.read(n)); h.pop("__metadata__",None)
    for k,v in h.items():
        if k.startswith("mtp."): src[k]=(p,8+n,v)
names=sorted(src); hdr={"__metadata__":{"format":"pt"}}; off=0
for k in names:
    v=src[k][2]; ln=v["data_offsets"][1]-v["data_offsets"][0]
    hdr[k]={"dtype":v["dtype"],"shape":v["shape"],"data_offsets":[off,off+ln]}; off+=ln
hb=json.dumps(hdr,separators=(",",":")).encode(); hb+=b" "*((8-len(hb)%8)%8)
out=D+"/model-mtp1207.safetensors"
with open(out,"wb") as o:
    o.write(struct.pack("<Q",len(hb))); o.write(hb)
    for k in names:
        p,base,v=src[k]; a,b=v["data_offsets"]
        with open(p,"rb") as f: f.seek(base+a); o.write(f.read(b-a))
idx=json.load(open(S+"/model.safetensors.index.json"))
n=0
for k in list(idx["weight_map"]):
    if k.startswith("mtp."): idx["weight_map"][k]="model-mtp1207.safetensors"; n+=1
json.dump(idx,open(D+"/model.safetensors.index.json","w"))
print("remapped",n,"file bytes",os.path.getsize(out))
