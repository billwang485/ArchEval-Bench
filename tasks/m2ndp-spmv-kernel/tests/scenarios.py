"""Deterministic runtime FP32 vectors from an evaluator-owned seed."""
from array import array
import hashlib
import struct

RULE='blake2b-u64-mod2047-dyadic-v1'

def vector(columns,seed):
    if type(columns) is not int or not 1<=columns<=2_000_000:raise ValueError('Vector column bound')
    raw=bytes.fromhex(seed)
    if len(raw)!=16:raise ValueError('Vector seed length')
    result=array('f')
    for j in range(columns):
        word=int.from_bytes(hashlib.blake2b(raw+struct.pack('<Q',j),digest_size=8).digest(),'little')
        result.append(((word%2047)-1023)/1024)
    return result

def matrix_seed(root_seed,matrix_id,scenario):
    raw=bytes.fromhex(root_seed)
    if len(raw)!=16 or type(matrix_id) is not int or matrix_id<1 or scenario not in (0,1):raise ValueError('Scenario identity')
    return hashlib.blake2b(raw+struct.pack('<II',matrix_id,scenario),digest_size=16).hexdigest()
