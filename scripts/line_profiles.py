"""line_profiles.py: idealized air for squall lines (Weisman and Klemp 1982 temperature and moisture), written as CM1 soundings into cases/.
Prints CAPE (undilute, surface parcel), CIN, relative humidity aloft and shear for each. x = across the line (it moves east), y = along it."""
import numpy as np, os
G, CP, RD, RV, LV = 9.81, 1004.5, 287.04, 461.5, 2.501e6
z = np.arange(0, 22001, 250.0); ZT, TT, THT = 12000.0, 213.0, 343.0
th = np.where(z <= ZT, 300 + (THT - 300) * (z / ZT) ** 1.25, THT * np.exp(G * (z - ZT) / (CP * TT)))
esw = lambda T: 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65)); esi = lambda T: 611.2 * np.exp(21.8746 * (T - 273.16) / (T - 7.66)); qs = lambda e, p: 0.622 * e / (p - e)
def air(q0, aloft):
    """q0 g/kg near the ground; aloft: least relative humidity between 3 and 11 km (kept just below ice saturation)"""
    qv = np.full(z.size, 1e-6)
    for _ in range(6):
        thv = th * (1 + 0.61 * qv); pi = np.ones(z.size); pi[0] = 1.0
        for k in range(1, z.size): pi[k] = pi[k - 1] - G * 250 / (CP * 0.5 * (thv[k] + thv[k - 1]))
        T, p = th * pi, 1e5 * pi ** (CP / RD); rh = np.where(z <= ZT, 1 - 0.75 * (z / ZT) ** 1.25, 0.25)
        w = np.clip((z - 2500) / 1500, 0, 1) * np.clip((12000 - z) / 1500, 0, 1); most = np.minimum(1, 0.95 * esi(T) / esw(T)); rh = np.minimum(np.maximum(rh, aloft * w), np.where(T < 273.15, np.maximum(most, 0), 1)) if aloft else rh
        qv = np.minimum(q0 / 1000, np.minimum(rh, 0.95) * qs(esw(T), p)); qv = np.where(z > 15000, 1e-6, qv)
    return T, p, qv
def cape(T, p, qv):
    Tp, q, pos, neg, lfc = T[0], qv[0], 0.0, 0.0, None
    for k in range(1, z.size):
        n = 25; dz = 250 / n
        for i in range(n):
            pp = p[k - 1] + (p[k] - p[k - 1]) * i / n; s = qs(esw(Tp), pp)
            if q > s: g = G * (1 + LV * s / (RD * Tp)) / (CP + LV * LV * s * 0.622 / (RD * Tp * Tp)); q = s
            else: g = G / CP
            Tp -= g * dz
        b = G * (Tp * (1 + 0.61 * min(q, qs(esw(Tp), p[k]))) / (T[k] * (1 + 0.61 * qv[k])) - 1) * 250
        if b > 0: pos += b
        elif pos < 50: neg += b
    return pos, neg
def bend(*pts): a = np.array(pts, float); return np.interp(z, a[:, 0], a[:, 1])
CASES = {   # name: q0, humidity aloft, wind across the line, wind along the line
    'qlcs_t2_long':   (14, 0,    bend((0, 0), (2500, 18)), bend((0, 0))),                                       # the present line's air: only longer, with the earth's rotation
    'qlcs_t2_strong': (15.5, 0,  bend((0, -2), (3000, 21), (7000, 24)), bend((0, 0), (3000, 4), (9000, 10))),       # more fuel, more shear: a stronger surge
    'qlcs_t2_lean':   (15, 0.85, bend((0, 0), (2500, 18), (5000, 17), (10000, 9)), bend((0, 4), (3000, 8), (10000, 16))),   # wind aloft slower than the line: its ice streams backward
    'qlcs_t2_both':   (15.5, 0.85, bend((0, -2), (3000, 21), (6000, 20), (11000, 14)), bend((0, 3), (3000, 8), (10000, 16))),
}
if __name__ == '__main__':
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'cases')
    for n, (q0, aloft, u, v) in CASES.items():
        T, p, qv = air(q0, aloft); c, i = cape(T, p, qv); rh = qv / qs(esw(T), p); k = lambda h: int(h / 250)
        with open(os.path.join(here, n + '.input_sounding'), 'w', newline='\n') as f:
            f.write(f'{1000:10.3f}{th[0]:11.4f}{qv[0]*1000:11.5f}\n'); [f.write(f'{z[j]:10.2f}{th[j]:11.4f}{max(qv[j]*1000, .001):11.5f}{u[j]:10.3f}{v[j]:10.3f}\n') for j in range(1, z.size)]
        print(f"{n:16s} CAPE {c:5.0f} CIN {i:5.0f}  RH 2/4/6/8/10 km {' '.join('%.2f' % rh[k(h)] for h in (2000, 4000, 6000, 8000, 10000))}  shear 0-3 km {np.hypot(u[k(3000)]-u[0], v[k(3000)]-v[0]):.0f}, 0-6 km {np.hypot(u[k(6000)]-u[0], v[k(6000)]-v[0]):.0f} m/s  PW {np.sum(qv * p / (RD * T)) * 250:.0f} mm")
