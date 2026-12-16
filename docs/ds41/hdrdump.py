import sys,json,struct,glob,os
d=sys.argv[1]; out={}
for f in sorted(glob.glob(d+'/*.safetensors')):
    with open(f,'rb') as fh:
        n=struct.unpack('<Q',fh.read(8))[0]; h=json.loads(fh.read(n))
    h.pop('__metadata__',None)
    for k,v in h.items(): out[k]=(os.path.basename(f),v['dtype'],v['shape'])
json.dump(out,open(sys.argv[2],'w'))
print(len(out))
