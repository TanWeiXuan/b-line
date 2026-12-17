import struct,re,sys
f=open(sys.argv[1],"rb")
rd=lambda fmt: struct.unpack("<"+fmt,f.read(struct.calcsize(fmt)))
def rs():
    n,=rd("Q"); return f.read(n).decode("utf8","replace")
def val(t):
    if t==8: return rs()
    if t==9:
        et,=rd("I"); n,=rd("Q"); out=[val(et) for _ in range(min(n,6))] if et!=8 else None
        if et==8:
            out=[val(8) for _ in range(min(n,6))]
        # skip rest
        for _ in range(n-min(n,6)): val(et)
        return ("arr",n,out)
    fm={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}[t]
    return rd(fm)[0]
assert f.read(4)==b"GGUF"
ver,=rd("I"); nt,nk=rd("QQ")
kv={}
for _ in range(nk):
    k=rs(); t,=rd("I"); kv[k]=val(t)
for k,v in kv.items():
    if k.startswith("deepseek41") or k.startswith("general.") : print(k, str(v)[:230])
seen={}
for _ in range(nt):
    n=rs(); nd,=rd("I"); dims=rd("Q"*nd); ty,=rd("I"); off,=rd("Q")
    key=re.sub(r"\.\d+\.",".N.",n)
    if key not in seen: seen[key]=(ty,dims,0)
    a=seen[key]; seen[key]=(a[0],a[1],a[2]+1)
print(nt)
for k,(ty,d,c) in seen.items(): print(k,ty,list(d),"x",c)
