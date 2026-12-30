"""Shared INI rendering and accuracy geometry; no paper profile is selected.

hardware_config_for_accuracy(simconfig_path, historical_pim_type=None) -> QuantizeLayer
hardware dictionary. Imports ADC/DAC precision lookups from the caller's trusted
installed MNSIM. Backend revision verification remains the caller's responsibility.
Historical INIs without PIM_Type require historical_pim_type=0 explicitly (the
historical analog format).
"""
from __future__ import annotations

import configparser
import io
import math
from pathlib import Path


class ConfigError(ValueError):
    pass


def _parse(ini: bytes | str) -> configparser.ConfigParser:
    if not isinstance(ini, (bytes, str)):
        raise ConfigError('INI must be UTF-8 bytes or text, not a path or config defaults')
    config = configparser.ConfigParser()
    config.optionxform = str
    try:
        config.read_string(ini.decode('utf-8') if isinstance(ini, bytes) else ini)
    except (UnicodeError, configparser.Error) as exc:
        raise ConfigError('invalid UTF-8 INI') from exc
    return config


def render_paper_config(hardware: dict, historical_base_bytes: bytes) -> bytes:
    """Apply the disclosed paper-era profile to an explicit historical INI.

    Intended base: MNSIM 7642c52c80c26a8e02a665dca9ada2db1a15d220.
    Profile settings: eight-bit ADC uses historical choice 3; other ADC precisions use choices
    7/4/1 for 4/6/10 bits. DAC choices 1/2 represent 1/2 bits. Two-bit
    cells retain all four supplied resistance values; one-bit cells use their
    first/last endpoints (an explicit modeling assumption). ADC_Num is fixed
    at 4 and DAC_Num at xbar_size/4 (historical defaults 4/64 at 256x256).
    No new resistance interpolation, tile budget, subarray, or PIM_Type is
    inserted. Accuracy callers pass historical_pim_type=0.
    Unselected fields, including ignored named-choice precision fields, survive.
    """
    keys = {'xbar_size', 'adc_bits', 'dac_bits', 'cell_bits'}
    if (not isinstance(hardware, dict) or set(hardware) != keys
            or any(type(value) is not int for value in hardware.values())):
        raise ConfigError('paper hardware requires four explicit integer fields')
    xbar = hardware['xbar_size']
    if (xbar not in (32, 64, 128, 256) or hardware['adc_bits'] not in (4, 6, 8, 10)
            or hardware['dac_bits'] not in (1, 2) or hardware['cell_bits'] not in (1, 2)):
        raise ConfigError('invalid paper hardware crossbar size or precision')
    if not isinstance(historical_base_bytes, bytes):
        raise ConfigError('historical_base_bytes must be bytes')
    config = _parse(historical_base_bytes)
    try:
        device = config['Device level']
        resistances = device['Device_Resistance'].split(',')
        if int(device['Device_Level']) != 4 or len(resistances) != 4:
            raise ConfigError('historical base must supply four resistance levels')
        if any(not math.isfinite(float(r)) or float(r) <= 0 for r in resistances):
            raise ConfigError('historical resistance values must be finite and positive')
        config['Crossbar level']['Xbar_Size'] = f'{xbar},{xbar}'
        config['Interface level']['ADC_Choice'] = str(
            {4: 7, 6: 4, 8: 3, 10: 1}[hardware['adc_bits']])
        config['Interface level']['DAC_Choice'] = str({1: 1, 2: 2}[hardware['dac_bits']])
        device['Device_Level'] = str(1 << hardware['cell_bits'])
        if hardware['cell_bits'] == 1:
            device['Device_Resistance'] = ','.join((resistances[0], resistances[-1]))
        # Evaluator-fixed converters: four ADCs, one DAC per four rows.
        config['Process element level']['ADC_Num'] = '4'
        config['Process element level']['DAC_Num'] = str(xbar // 4)
        output = io.StringIO()
        config.write(output)
    except (KeyError, TypeError, ValueError, configparser.Error) as exc:
        raise ConfigError('complete historical INI with four resistance levels is required') from exc
    return output.getvalue().encode('utf-8')


def hardware_config_for_accuracy(simconfig_path: str | Path, *,
                                 historical_pim_type: int | None = None) -> dict[str, int]:
    """Resolve actual hardware choices, not independent precision defaults.

    A nonnegative converter choice overrides *_Precision; choice -1 uses that
    explicit precision. Digital PIM overrides non-user ADC/DAC choices to 8/1,
    matching current hardware classes. Unlike current TrainTestInterface, this
    also resolves ADC choice 9 to the hardware class's 8 bits (interface says 6).
    No source code, INI, or installed backend is modified.
    """
    try:
        config = _parse(Path(simconfig_path).read_bytes())
    except OSError as exc:
        raise ConfigError('cannot read supplied SimConfig') from exc
    try:
        rows, columns = [int(x) for x in config['Crossbar level']['Xbar_Size'].split(',')]
        pe = config['Process element level']
        if 'PIM_Type' in pe:
            if historical_pim_type is not None:
                raise ConfigError('historical_pim_type is only for INIs without PIM_Type')
            pim_type = int(pe['PIM_Type'])
        else:
            if type(historical_pim_type) is not int or historical_pim_type != 0:
                raise ConfigError('missing PIM_Type; historical analog INI requires historical_pim_type=0')
            pim_type = historical_pim_type
        polarity, dac_num = int(pe['Xbar_Polarity']), int(pe['DAC_Num'])
        levels = int(config['Device level']['Device_Level'])
        if (rows <= 0 or columns <= 0 or pim_type not in (0, 1)
                or polarity not in (1, 2) or dac_num <= 0 or levels < 2):
            raise ConfigError('invalid crossbar/device/PIM settings; DAC_Num must be explicit and positive')
        interface = config['Interface level']
        adc_choice, dac_choice = int(interface['ADC_Choice']), int(interface['DAC_Choice'])
        adc_precision = int(interface['ADC_Precision'])
        dac_precision = int(interface['DAC_Precision'])
    except (KeyError, ValueError, configparser.Error) as exc:
        if isinstance(exc, ConfigError):
            raise
        raise ConfigError('missing or invalid explicit INI hardware setting') from exc

    from MNSIM.Hardware_Model.ADC import ADC
    from MNSIM.Hardware_Model.DAC import DAC

    # These precision methods only consume choice and precision. Avoid their
    # file-reading constructors: all values must come from the parsed same INI.
    adc, dac = ADC.__new__(ADC), DAC.__new__(DAC)
    adc.ADC_choice = 8 if pim_type == 1 and adc_choice != -1 else adc_choice
    dac.DAC_choice = 1 if pim_type == 1 and dac_choice != -1 else dac_choice
    adc.ADC_precision, dac.DAC_precision = adc_precision, dac_precision
    try:
        adc.calculate_ADC_precision()
        dac.calculate_DAC_precision()
    except (AssertionError, KeyError) as exc:
        raise ConfigError('converter choice unsupported by installed MNSIM') from exc
    if adc.ADC_precision <= 0 or dac.DAC_precision <= 0:
        raise ConfigError('resolved converter precision must be positive')
    return {'xbar_size': rows, 'type': pim_type, 'xbar_polarity': polarity,
            'DAC_num': dac_num, 'weight_bit': math.floor(math.log2(levels)),
            'input_bit': dac.DAC_precision, 'ADC_quantize_bit': adc.ADC_precision}
