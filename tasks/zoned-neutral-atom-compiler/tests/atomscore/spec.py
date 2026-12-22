"""Architecture specification: reading and geometry (FORMAT.md, "Architecture specification")."""

import math

POSITION_TOLERANCE_UM = 1e-6


def position_key(x, y):
    """Key under which two positions closer than the tolerance (per coordinate) coincide."""
    return (round(x / POSITION_TOLERANCE_UM), round(y / POSITION_TOLERANCE_UM))


def _number(value, what, positive=False, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('specification: %s must be a finite number' % what)
    if positive and value <= 0:
        raise ValueError('specification: %s must be positive' % what)
    if nonnegative and value < 0:
        raise ValueError('specification: %s must not be negative' % what)
    return float(value)


def _count(value, what):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError('specification: %s must be a positive integer' % what)
    return value


class Array:
    """A rectangular array of trap sites; site (row, col) is at origin + (col * pitch_x, row * pitch_y)."""

    def __init__(self, data, kind, zone):
        self.id = data['id']
        if isinstance(self.id, bool) or not isinstance(self.id, int):
            raise ValueError('specification: array id must be an integer')
        self.kind = kind
        self.zone = zone
        self.x0 = _number(data['origin_um'][0], 'origin_um')
        self.y0 = _number(data['origin_um'][1], 'origin_um')
        self.px = _number(data['pitch_um'][0], 'pitch_um', positive=True)
        self.py = _number(data['pitch_um'][1], 'pitch_um', positive=True)
        self.rows = _count(data['rows'], 'rows')
        self.cols = _count(data['cols'], 'cols')

    def position(self, row, col):
        return (self.x0 + col * self.px, self.y0 + row * self.py)


class EntanglementZone:
    def __init__(self, data):
        self.id = data['id']
        if isinstance(self.id, bool) or not isinstance(self.id, int):
            raise ValueError('specification: zone id must be an integer')
        arrays = data['arrays']
        if len(arrays) != 2:
            raise ValueError('specification: an entanglement zone has exactly two arrays')
        self.arrays = [Array(a, 'entanglement', self.id) for a in arrays]
        a, b = self.arrays
        if (a.rows, a.cols) != (b.rows, b.cols):
            raise ValueError('specification: the two arrays of an entanglement zone have the same shape')
        (x1, y1), (x2, y2) = data['rydberg_region_um']
        self.region = (_number(x1, 'rydberg_region_um'), _number(y1, 'rydberg_region_um'),
                       _number(x2, 'rydberg_region_um'), _number(y2, 'rydberg_region_um'))
        if not (self.region[0] <= self.region[2] and self.region[1] <= self.region[3]):
            raise ValueError('specification: rydberg_region_um is [[x_min, y_min], [x_max, y_max]]')

    def contains(self, x, y, margin=0.0):
        """Whether (x, y) lies in the region expanded by `margin` um on every side (closed rectangle)."""
        t = POSITION_TOLERANCE_UM + margin
        x1, y1, x2, y2 = self.region
        return x1 - t <= x <= x2 + t and y1 - t <= y <= y2 + t

    def segment_meets(self, p, q, margin=0.0):
        """Whether the straight segment p -> q meets the region expanded by `margin` um (closed rectangle)."""
        t = POSITION_TOLERANCE_UM + margin
        x1, y1, x2, y2 = self.region[0] - t, self.region[1] - t, self.region[2] + t, self.region[3] + t
        lo, hi = 0.0, 1.0
        for p0, d, a, b in ((p[0], q[0] - p[0], x1, x2), (p[1], q[1] - p[1], y1, y2)):
            if d == 0:
                if p0 < a or p0 > b:
                    return False
                continue
            ta, tb = (a - p0) / d, (b - p0) / d
            if ta > tb:
                ta, tb = tb, ta
            lo, hi = max(lo, ta), min(hi, tb)
            if lo > hi:
                return False
        return True


class AOD:
    def __init__(self, data):
        self.id = data['id']
        if isinstance(self.id, bool) or not isinstance(self.id, int):
            raise ValueError('specification: AOD id must be an integer')
        self.min_separation = _number(data['min_separation_um'], 'min_separation_um', nonnegative=True)
        self.max_rows = _count(data['max_rows'], 'max_rows')
        self.max_cols = _count(data['max_cols'], 'max_cols')


class Architecture:
    """The machine described by a specification dict (FORMAT.md)."""

    def __init__(self, spec):
        if not isinstance(spec, dict):
            raise ValueError('specification: not a JSON object')
        try:
            self._read(spec)
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError('specification: missing or malformed field (%r)' % (exc,))

    def _read(self, spec):
        self.name = spec.get('name')
        d = spec['durations_us']
        self.t_pulse = _number(d['rydberg_pulse'], 'durations_us.rydberg_pulse', nonnegative=True)
        self.t_1q = _number(d['single_qubit_gate'], 'durations_us.single_qubit_gate', nonnegative=True)
        self.t_transfer = _number(d['atom_transfer'], 'durations_us.atom_transfer', nonnegative=True)
        self.acceleration = _number(spec['movement']['acceleration_um_per_us2'], 'acceleration', positive=True)
        f = spec['fidelities']
        self.f_cz = _number(f['cz'], 'fidelities.cz')
        self.f_1q = _number(f['single_qubit_gate'], 'fidelities.single_qubit_gate')
        self.f_transfer = _number(f['atom_transfer'], 'fidelities.atom_transfer')
        self.f_idle = _number(f['idle_in_pulse'], 'fidelities.idle_in_pulse')
        self.coherence_time = _number(spec['coherence_time_us'], 'coherence_time_us', positive=True)
        self.arrays = {}
        self.zones = {}
        for z in spec['storage_zones']:
            for a in z['arrays']:
                self._add_array(Array(a, 'storage', z['id']))
        for z in spec['entanglement_zones']:
            zone = EntanglementZone(z)
            if zone.id in self.zones:
                raise ValueError('specification: duplicate entanglement zone id %r' % zone.id)
            self.zones[zone.id] = zone
            for a in zone.arrays:
                self._add_array(a)
        self.aods = {}
        for a in spec['aods']:
            aod = AOD(a)
            if aod.id in self.aods:
                raise ValueError('specification: duplicate AOD id %r' % aod.id)
            self.aods[aod.id] = aod
        # partner site of each entanglement site: (array, row, col) -> (zone id, partner site, side)
        self.partner = {}
        for zone in self.zones.values():
            a, b = zone.arrays
            for r in range(a.rows):
                for c in range(a.cols):
                    self.partner[(a.id, r, c)] = (zone.id, (b.id, r, c), 0)
                    self.partner[(b.id, r, c)] = (zone.id, (a.id, r, c), 1)
        self.site_at = {}
        for arr in self.arrays.values():
            for r in range(arr.rows):
                for c in range(arr.cols):
                    k = position_key(*arr.position(r, c))
                    if k in self.site_at:
                        raise ValueError('specification: two sites at the same position')
                    self.site_at[k] = (arr.id, r, c)

    def _add_array(self, arr):
        if arr.id in self.arrays:
            raise ValueError('specification: duplicate array id %r' % arr.id)
        self.arrays[arr.id] = arr

    def is_site(self, site):
        arr = self.arrays.get(site[0])
        return arr is not None and 0 <= site[1] < arr.rows and 0 <= site[2] < arr.cols

    def site_position(self, site):
        return self.arrays[site[0]].position(site[1], site[2])

    def site_near(self, x, y):
        return self.site_at.get(position_key(x, y))

    def move_duration(self, distance):
        """Time to move AOD lines whose farthest grid point travels `distance` um (constant-acceleration model)."""
        return math.sqrt(distance / self.acceleration) if distance > 0 else 0.0
