"""Trusted fixed-ABI permissions; lengths come only from verified CSR inputs."""
BASES = (0x800000000000, 0x810000000000, 0x820000000000,
         0x840000000000, 0x850000000000)
META = 0x7fffffffffe0
SCRATCH = 0x1000000000000000


def permissions_text(rows, cols, nnz):
    if any(type(n) is not int or not 0 <= n <= 10_000_000 for n in (rows, cols, nnz)) or not rows or not cols:
        raise ValueError('invalid trusted dimensions')
    result = ['TASK_PERMISSIONS_V1']
    # INT32=3, INT64=4, FLOAT32=1 in the pinned simulator enum.
    for base, count, kind, write in zip(BASES, (rows+1, nnz, nnz, cols, rows),
                                         (3, 3, 1, 1, 1), (False, False, False, False, True)):
        end = base + max(32, ((4*count+31)//32)*32)
        result.append(f'{base:x} {end:x} {base+4*count if write else base:x} {kind}')
    result.append(f'{META:x} {META+32:x} {META:x} 4')
    result.append(f'{SCRATCH:x} {SCRATCH+64:x} {SCRATCH:x} 4')
    return '\n'.join(result)+'\n'
