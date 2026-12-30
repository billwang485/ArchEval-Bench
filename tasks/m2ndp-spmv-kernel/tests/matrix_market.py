"""Bounded lossless coordinate-to-CSR conversion; duplicate entries remain separate."""
from array import array
import gzip
import hashlib
import math
from pathlib import Path
import struct
import sys

MAX_RAW = 256*1024**2
MAX_ROWS = 2_000_000
MAX_NNZ = 10_000_000

def lines(path):
    total=0
    with gzip.open(path, 'rb') as source:
        while True:
            raw=source.readline(16385)
            if not raw: break
            total+=len(raw)
            if total>MAX_RAW or len(raw)>16384: raise ValueError('Matrix Market byte/line bound')
            yield raw.decode('ascii').strip()

def load(path):
    source=iter(lines(path))
    header=next(source, '').lower().split()
    if len(header)!=5 or header[:3]!=['%%matrixmarket','matrix','coordinate'] or header[3] not in {'real','integer','pattern'} or header[4] not in {'general','symmetric','skew-symmetric'}:
        raise ValueError('Unsupported Matrix Market header')
    comments=[]
    for line in source:
        if line.startswith('%'):
            comments.append(line)
            if sum(map(len,comments))>1024**2: raise ValueError('Matrix Market header bound')
        elif line:
            fields=line.split()
            if len(fields)!=3: raise ValueError('Matrix Market dimensions')
            m,n,stored=map(int,fields)
            break
    else: raise ValueError('Missing Matrix Market dimensions')
    if not (0<m<=MAX_ROWS and 0<n<=MAX_ROWS and 0<=stored<=MAX_NNZ): raise ValueError('Matrix Market dimensions/nnz bound')
    if header[4]!='general' and m!=n: raise ValueError('Nonsquare symmetric matrix')
    rows,cols,values=array('I'),array('I'),array('f')
    counts=array('I',[0])*m
    observed=0;underflows=0;zeros=0;raw_zeros=0;expanded_raw_zeros=0;maxabs=0.;minabs=math.inf
    def append(i,j,v):
        if len(values)>=MAX_NNZ: raise ValueError('Expanded Matrix Market nnz bound')
        rows.append(i);cols.append(j);values.append(v);counts[i]+=1
    for line in source:
        if not line or line.startswith('%'): continue
        fields=line.split()
        if len(fields)!=(2 if header[3]=='pattern' else 3): raise ValueError('Matrix Market coordinate fields')
        i,j=int(fields[0])-1,int(fields[1])-1
        raw=1. if header[3]=='pattern' else float(int(fields[2])) if header[3]=='integer' else float(fields[2].replace('D','e').replace('d','e'))
        if not (0<=i<m and 0<=j<n) or not math.isfinite(raw): raise ValueError('Matrix Market coordinate/value')
        try: v=struct.unpack('<f',struct.pack('<f',raw))[0]
        except OverflowError: raise ValueError('Matrix Market FP32 overflow') from None
        if not math.isfinite(v): raise ValueError('Matrix Market FP32 nonfinite')
        underflows+=raw!=0 and v==0;zeros+=v==0
        raw_zeros+=raw==0
        expanded_raw_zeros+=(2 if header[4]!='general' and i!=j else 1) if raw==0 else 0
        maxabs=max(maxabs,abs(v))
        if v: minabs=min(minabs,abs(v))
        if header[4]=='skew-symmetric' and i==j and v!=0: raise ValueError('Nonzero skew diagonal')
        append(i,j,v)
        if header[4]!='general' and i!=j: append(j,i,-v if header[4]=='skew-symmetric' else v)
        observed+=1
        if observed>stored: raise ValueError('Extra Matrix Market coordinates')
    if observed!=stored: raise ValueError('Short Matrix Market coordinates')
    row=array('I',[0])
    for count in counts: row.append(row[-1]+count)
    cursor=array('I',row[:-1]);column=array('I',[0])*len(values);value=array('f',[0])*len(values)
    for i,j,v in zip(rows,cols,values):
        offset=cursor[i];column[offset]=j;value[offset]=v;cursor[i]+=1
    del rows,cols,values,cursor
    packet_count=0
    for i in range(m):
        a,b=row[i],row[i+1]
        pairs=sorted(zip(column[a:b],value[a:b]),key=lambda p:p[0])
        previous=-1
        for k,(j,v) in enumerate(pairs,a):
            column[k],value[k]=j,v
            if j//8!=previous: packet_count+=1;previous=j//8
    assert sys.byteorder=='little' and row.itemsize==4 and value.itemsize==4
    structural=hashlib.sha256(struct.pack('<III',m,n,len(value))+row.tobytes()+column.tobytes()).hexdigest()
    normalized=hashlib.sha256(bytes.fromhex(structural)+value.tobytes()).hexdigest()
    mean=len(value)/m
    variance=max(0.,math.fsum(float(c)*c for c in counts)/m-mean*mean)
    return {'rows':m,'cols':n,'stored_nnz':stored,'expanded_nnz':len(value),
            'row_ptr':row,'col_idx':column,'values':value,
            'header':header,'comments':comments,
            'metrics':{'row_mean':mean,'row_cv':math.sqrt(variance)/mean if mean else 0.,
                       'empty_fraction':sum(c==0 for c in counts)/m,'max_row':max(counts,default=0),
                       'mean_unique_vector_packets_per_row':packet_count/m,
                       'stored_raw_zeros':raw_zeros,'expanded_raw_zeros':expanded_raw_zeros,
                       'source_nonzero_expanded':len(value)-expanded_raw_zeros,
                       'stored_fp32_zeros':zeros,'stored_fp32_underflows':underflows,
                       'max_abs_fp32':maxabs,'min_nonzero_abs_fp32':minabs if minabs!=math.inf else None,
                       'structure_sha256':structural,'normalized_sha256':normalized}}
