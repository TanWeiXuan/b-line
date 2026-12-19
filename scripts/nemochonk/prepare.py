"""Prepare a metadata-only model directory for the pinned NemoChonk text bake."""
import argparse
import hashlib
import json
from pathlib import Path
import gguf

MODEL = '3ab2a4c131d728ff6e4f20505a727510b805766bec7771d92d83584a42f71da1'
SIZE = 58024733888
HOST = {3,4,5,7,20,22,23,24}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('base','int4','hashes','tekken','output'):
        ap.add_argument('--'+name, required=True, type=Path)
    args = ap.parse_args()
    require(hashlib.sha256(args.tekken.read_bytes()).hexdigest() == '27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c', 'unsupported Tekken release')
    args.output.mkdir(exist_ok=True,parents=True)
    require(args.base.stat().st_size == SIZE, 'unexpected text GGUF size')
    with args.base.open('rb') as f:
        require(hashlib.file_digest(f,'sha256').hexdigest() == MODEL, 'unsupported checkpoint')
    model = gguf.GGUFReader(str(args.base))
    hashes = dict(line.split() for line in args.hashes.read_text().splitlines())
    lines = []
    for tensor in sorted(model.tensors,key=lambda t:t.data_offset):
        name=tensor.name
        shape=list(map(int,tensor.shape))
        k,n,e=(shape+[1,1])[:3]
        h='-'
        if e!=1:
            require(tensor.tensor_type.name=='MXFP4' and e==512, name)
            if int(name.split('.')[1]) not in HOST:
                h=hashes.pop(name)
                require(len(h)==64 and (args.int4/(name+'.i4')).stat().st_size==792*2**20,name)
        lines.append(f'{name} {tensor.tensor_type.name} {k} {n} {e} {tensor.data_offset} {tensor.n_bytes} {h}\n')
    require(len(lines)==1048 and not hashes, 'unexpected tensor set')
    index=''.join(lines)
    for name,target in [('base.gguf',args.base),('int4',args.int4),('tekken.json',args.tekken)]:
        f=args.output/name
        if not f.is_symlink():
            f.symlink_to(target.resolve())
        require(f.resolve()==target.resolve(), f'conflicting link {f}')
    (args.output/'tensors.tsv').write_text(index)
    (args.output/'config.json').write_text(json.dumps(dict(model_type='nemochonk',architectures=['NemoChonkForCausalLM'],
        vocab_size=262144,hidden_size=3072,num_hidden_layers=40,num_experts=512,num_experts_per_tok=10,
        base_sha256=MODEL,bos_token_id=1,eos_token_id=2),indent=2)+'\n')
    (args.output/'generation_config.json').write_text('{"eos_token_id":2,"bos_token_id":1}\n')
    print('base',MODEL,'index',hashlib.sha256(index.encode()).hexdigest(),flush=True)
if __name__=='__main__':
    main()
