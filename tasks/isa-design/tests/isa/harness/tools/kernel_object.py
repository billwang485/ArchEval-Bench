#!/usr/bin/env python3
"""The design's kernel object, as the harness program links it (app/app.mk).

    kernel_object.py <kernel object as compiled> <harness program object> <kernel object to link>

Refuses (exit 1, the reason on stderr) a kernel object that has constructors or destructors
(.init_array, .fini_array, .preinit_array, .ctors, .dtors), that does not define mx_kernel, or that
refers to a symbol the harness program defines (its buffers, flags and functions are not the
kernel's). Otherwise writes the object with every symbol but mx_kernel made local, so that no
function or variable of the kernel takes the place of one of the harness's or the runtime's at link
time (the kernel's own copies of inline runtime functions stay its own). Uses the Snitch LLVM tools
in SN_LLVM_BINROOT."""
import os
import re
import subprocess
import sys

BIN = os.environ.get('SN_LLVM_BINROOT', '/tools/snitch-llvm/bin')


def tool(name, *args):
    return subprocess.run([os.path.join(BIN, name)] + list(args), check=True, capture_output=True,
                          text=True).stdout


def symbols(obj, *flags):
    out = {}
    for line in tool('llvm-nm', '-P', *flags, obj).splitlines():
        f = line.split()
        if len(f) >= 2:
            out[f[0]] = f[1]
    return out


def demangle(names):
    if not names:
        return {}
    res = subprocess.run([os.path.join(BIN, 'llvm-cxxfilt')], input='\n'.join(names), capture_output=True,
                         text=True, check=True).stdout.splitlines()
    return dict(zip(names, res))


def main():
    raw, harness, out = sys.argv[1:4]
    errors = []
    for line in tool('llvm-readelf', '-S', '-W', raw).splitlines():
        m = re.search(r'\]\s+(\S+)', line)
        if m and re.search(r'(^|\.)(init_array|fini_array|preinit_array|ctors|dtors)(\.|$)', m.group(1)):
            errors.append(f'the kernel has a constructor or destructor section ({m.group(1)})')
    defined = symbols(raw, '--defined-only', '-g')
    undefined = set(symbols(raw, '-u'))
    harness_defined = set(symbols(harness, '--defined-only', '-g'))
    used = sorted(undefined & harness_defined)
    if used:
        errors.append('the kernel refers to the harness program\'s ' + ', '.join(demangle(used).values()))
    names = demangle(sorted(defined))
    keep = [s for s, d in names.items() if d == 'mx_kernel' or d.startswith('mx_kernel(')]
    if not keep:
        errors.append('the kernel does not define mx_kernel(const mx_args_t *)')
    if errors:
        print('kernel object refused: ' + '; '.join(errors), file=sys.stderr)
        sys.exit(1)
    tool('llvm-objcopy', *[f'--keep-global-symbol={s}' for s in keep], raw, out)
    left = sorted(set(symbols(out, '--defined-only', '-g')) - set(keep))
    if left:
        os.remove(out)
        print('kernel object refused: symbols stayed global: ' + ', '.join(left[:10]), file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
