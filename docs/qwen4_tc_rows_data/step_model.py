T = [1, 8, 12, 16]
d = {'moe': ([111.1, 505.6, 742.0, 749.5], [105.6, 439.2, 517.3, 576.2], 40),
     'gin': ([116.5, 124.7, 252.7, 244.7], [119.6, 119.6, 120.6, 121.7], 30),
     'gout': ([42.8, 59.2, 125.8, 114.6], [45.0, 44.9, 50.0, 50.0], 30),
     'ain': ([88.7, 98.1, 197.4, 190.3], [89.9, 89.9, 90.9, 90.9], 10),
     'oproj': ([42.8, 60.2, 126.8, 114.5], [45.9, 45.9, 50.0, 50.1], 10),
     'hc': ([48.8, 81.6, 101.1, 121.4], [48.8, 61.0, 69.3, 75.5], 81),
     'head': ([4463.5, 4465.6, 8820.5, 9020.2], [4356.9, 4369.5, 4437.8, 4404.2], 1)}
res = {}
for i, t in enumerate(T):
    c = sum(v[0][i] * v[2] for v in d.values()) / 1000
    tc = sum(v[1][i] * v[2] for v in d.values()) / 1000
    res[t] = (c, tc)
    print(t, round(c, 2), round(tc, 2), {k: (round(v[0][i] * v[2] / 1000, 2), round(v[1][i] * v[2] / 1000, 2)) for k, v in d.items()})
# step model: other = measured 4x2 cycle 40.71 ms - covered current(8) is not usable (microbench cold-L2 + launch overhead); use the
# profile2-based "other" for a 4-sequence 8-row batched cycle
for other8, perrow in [(6.0, 0.15), (8.0, 0.25)]:
    o = {8: other8, 12: other8 + 4 * perrow + 0.5, 16: other8 + 8 * perrow + 1.0}
    print('other8', other8, 'perrow', perrow)
    for t in (8, 12, 16):
        print(' T', t, 'cur step', round(res[t][0] + o[t], 2), 'tc step', round(res[t][1] + o[t], 2))
    print(' ratio tc 12/8', round((res[12][1] + o[12]) / (res[8][1] + o[8]), 3), '16/8', round((res[16][1] + o[16]) / (res[8][1] + o[8]), 3),
          ' cur 12/8', round((res[12][0] + o[12]) / (res[8][0] + o[8]), 3))
