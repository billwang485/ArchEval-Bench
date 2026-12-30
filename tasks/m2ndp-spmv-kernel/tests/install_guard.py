"""Apply enforcement hooks to a fresh simulator source copy; no ISA arithmetic edits."""
from pathlib import Path
import shutil


def install(source):
    source = Path(source)
    # Keep existing instruction reads counted by default. Guard-only reads use
    # the same register/type/bounds logic, with counter updates disabled.
    path = source/'src/register_unit.h'
    text = path.read_text()
    for declaration in ('int64_t ReadXreg(int xreg_id, Context& context)',
                        'VectorData ReadVreg(int vreg_id, Context& context)'):
        assert text.count(declaration) == 1
        text = text.replace(declaration, declaration[:-1]+', bool count_access = true)')
    path.write_text(text)
    path = source/'src/register_unit.cc'
    text = path.read_text()
    for method, result, counter in (('ReadXreg', 'int64_t', 'X_READ'),
                                    ('ReadVreg', 'VectorData', 'V_READ')):
        declaration = f'{result} RegisterUnit::{method}(int reg, Context& context) {{'
        start = text.index(declaration)
        end = text.index('\n}\n', start)+3
        body = text[start:end]
        increment = f'm_register_stats.register_stats[RegisterStats::{counter}]++;'
        assert body.count(increment) == (1 if method == 'ReadXreg' else 2)
        body = body.replace(declaration, declaration.replace('context)', 'context, bool count_access)'))
        body = body.replace(increment, 'if (count_access) '+increment)
        text = text[:start]+body+text[end:]
    path.write_text(text)
    shutil.copyfile(Path(__file__).with_name('runtime_guard.h'), source/'src/runtime_guard.h')
    path = source/'src/ndp_instruction.cc'
    text = path.read_text()
    assert 'runtime_guard.h' not in text
    text = text.replace('#include "register_unit.h"', '#include "register_unit.h"\n#include "runtime_guard.h"')
    needle = 'void NdpInstruction::Execute(Context& context) {'
    assert text.count(needle) == 1
    text = text.replace(needle, needle+'\n  GuardInstruction(*this, context);')
    path.write_text(text)
    path = source/'src/execution_unit.cc'
    text = path.read_text()
    assert 'runtime_guard.h' not in text
    text = '#include "runtime_guard.h"\n'+text
    needle = '  if (resource_status != SUCCESS) return resource_status;'
    assert text.count(needle) == 1
    # Called only once operands are ready, before any packet alignment/address-set work.
    text = text.replace(needle, needle+'\n  GuardInstruction(inst, context);')
    path.write_text(text)
    # Upstream truncates a multidigit scatter index register to its first digit.
    # Match the gather parser's token boundaries; preserve all execution semantics.
    path = source/'src/ndp_device_parser.cc'
    text = path.read_text()
    before = '''    src = src.substr(src.find(','));
    std::string vs2 = src.substr(src.find(',') + 1, src.find(',') + 2);
    src = src.substr(src.find(',') + 1);
    std::string vs3 = src.substr(src.find(',') + 1);'''
    after = '''    src = src.substr(src.find(',') + 1);
    std::string vs2 = src.substr(0, src.find(','));
    std::string vs3 = src.substr(src.find(',') + 1);'''
    assert text.count(before) == 1
    path.write_text(text.replace(before, after))
