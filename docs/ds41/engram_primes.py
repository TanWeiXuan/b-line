def isprime(n):
    if n<2: return False
    for p in (2,3,5,7,11,13,17,19,23,29,31,37):
        if n%p==0: return n==p
    d=n-1;s=0
    while d%2==0: d//=2;s+=1
    for a in (2,3,5,7,11,13,17,19,23,29,31,37):
        x=pow(a,d,n)
        if x in(1,n-1): continue
        for _ in range(s-1):
            x=x*x%n
            if x==n-1: break
        else: return False
    return True
seen=set(); out=[]
for L in (1,14):
    per=[]
    for g in range(3):
        cur=16000000-1; sizes=[]
        for h in range(8):
            c=cur+1
            while not isprime(c) or c in seen: c+=1
            cur=c; seen.add(c); sizes.append(c)
        per.append(sizes)
    out.append(per)
    print(L,sum(sum(p) for p in per), per[0][:3])
try:
    import numpy as np
    for L in (1,14):
        g=np.random.default_rng(10007*L); b=max(1,(np.iinfo(np.int64).max//99092)//2)
        print(L,(g.integers(0,b,size=(4,),dtype=np.int64)*2+1).tolist())
except Exception as e: print("no numpy",e)
