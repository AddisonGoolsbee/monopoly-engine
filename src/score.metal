#include <metal_stdlib>
using namespace metal;

// One position for each group of 32 threads. A thread is one deed while reading
// the board, then one hidden unit in the net.

constant float CENTS = 65536.0;

struct Pos {
    int cash[6];
    int pot;
    uint rolls;
    uchar at[40];     // owner + 1, level << 3, mortgaged << 6
    uchar pos[6];
    uchar jail[6];
    uchar cards[2];
    uchar next;
    uchar np;
    uchar alive;
    uchar pad;
    ushort net;
    ushort pad2;
};

struct Space {
    int kind, group, price, mortgage, house, rent[6];
    float landing;
};

struct Table {
    Space space[40];
    int size[10];
    int first[10];
    int parking, groups;
    int deeds, pad;
    uchar deed[40];
    uchar slot[40];   // where a space is in `deed`, or 255
    uchar mates[40];  // spaces in each group, 4 apiece
};

// Rows of 32 weights, see `pack` in net.rs.
constant int PLACE = 28, DEED = 68, HELD = 348, GAP = 468, REST = 500, BIAS = 532, OUT = 533, NUMT = 534, GAPT = 566, RESTT = 598, ROWS = 630;

kernel void score(device const Pos* in [[buffer(0)]], device const float* weights [[buffer(1)]], device float* out [[buffer(2)]],
                  constant Table& T [[buffer(3)]], uint id [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], threadgroup float* H [[threadgroup(0)]]) {
    device const Pos& s = in[id];
    device const float* net = weights + uint(s.net) * ROWS * 32;
    device const float* W = net + lane;
    int np = s.np;
    uint alive = s.alive;

    // This thread's deed.
    int o = -2, row = 0, also = 0, up = 0, value = 0;
    float due = 0;
    if (int(lane) < T.deeds) {
        int sp = T.deed[lane], b = s.at[sp];
        o = (b & 7) - 1;
        constant Space& x = T.space[sp];
        if (o >= 0) {
            int level = (b >> 3) & 7, mine = 0, size = T.size[x.group];
            bool mort = b >> 6, free = false, first = true;
            for (int i = 0; i < size; i++) {
                int m = T.mates[x.group * 4 + i], q = (s.at[m] & 7) - 1;
                free |= q < 0;
                first &= !(q == o && m < sp);
                mine += q == o;
            }
            if (!mort) {
                int d = x.kind == 1 ? (level == 0 && mine == size ? 2 * x.rent[0] : x.rent[level]) : x.rent[mine - 1] * (x.kind == 3 ? 7 : 1);
                due = float(d);
            }
            up = level * x.house / 2 + (mort ? 0 : x.mortgage);
            value = x.price + level * x.house;
            row = DEED + sp * 7 + (mort ? 6 : level);
            also = first ? HELD + x.group * 12 + (mine - 1) * 3 + (mine == size ? 0 : free ? 2 : 1) : 0;
        }
    }
    int earns = o >= 0 ? int(due * T.space[T.deed[lane]].landing * CENTS) : 0;
    int left = simd_sum(int(o == -1));
    int income[6], deeds[6], raise[6], worth[6];
    int all = 0;
    #pragma unroll
    for (int p = 0; p < 6; p++) {
        if (p >= np) { income[p] = deeds[p] = raise[p] = worth[p] = 0; continue; }
        int4 t = simd_sum(select(int4(0), int4(earns, 1, up, value), bool4(o == p)));
        income[p] = t.x; deeds[p] = t.y; raise[p] = t.z; worth[p] = t.w + s.cash[p];
        all += alive >> p & 1 ? t.x : 0;
    }
    int count = popcount(alive);

    // Every deed's rows of the first layer, for whoever owns it.
    float h[6] = {0, 0, 0, 0, 0, 0};
    int tag = o >= 0 ? row | also << 10 | o << 20 : -1;
    for (int i = 0; i < T.deeds; i++) {
        int t = simd_shuffle(tag, ushort(i));
        if (t < 0) continue;
        int a = t & 1023, b = (t >> 10) & 1023, q = t >> 20;
        float v = W[a * 32];
        if (b) v += W[b * 32];
        #pragma unroll
        for (int p = 0; p < 6; p++) h[p] += q == p ? v : 0;
    }

    float4 w4[7];
    #pragma unroll
    for (int i = 0; i < 7; i++) w4[i] = ((device const float4*)(net + (NUMT + lane) * 32))[i];
    float owed[6] = {0, 0, 0, 0, 0, 0};
    float roll = lane < 11 ? float(6 - abs(5 - int(lane))) / 36.0 : 0;
    #pragma unroll
    for (int p = 0; p < 6; p++) {
        if (p >= np || !(alive >> p & 1)) continue;
        float cash = s.cash[p], most = s.cash[p] + raise[p];
        bool jailed = s.jail[p] > 0;
        float leave = jailed ? 1.0 / 6.0 : 1.0;
        int from = s.pos[p] + 2;
        // Here a thread is one space a roll could reach.
        int sp = from + int(lane); sp -= sp >= 40 ? 40 : 0;
        int k = lane < 11 ? T.slot[sp] : 255;
        float r = simd_shuffle(due, ushort(k & 31));
        int q = simd_shuffle(o, ushort(k & 31));
        if (k == 255 || q < 0 || q == p) { r = 0; q = -1; }
        float rent = roll * r * leave;
        #pragma unroll
        for (int j = 0; j < 6; j++) owed[j] += q == j ? rent : 0;
        float worst = simd_max(r);
        float3 t = simd_sum(float3(rent, r > cash ? roll : 0, r > most ? roll : 0));
        int best = 0;
        #pragma unroll
        for (int j = 0; j < 6; j++) best = j != p && (alive >> j & 1) ? max(best, worth[j]) : best;
        int park = (T.parking + 80 - from) % 40;
        int turn = (p + np - s.next) % np;
        float pot = s.pot;
        float y = w4[0][0];
        y += w4[0][1] * min(cash / 1000.0, 6.0) + w4[0][2] * min(cash / 100.0, 1.0) + w4[0][3] * min(cash / 300.0, 1.0) + w4[1][0] * min(cash / 800.0, 1.0);
        y += w4[1][1] * (park < 11 ? float(6 - abs(5 - park)) / 36.0 * leave * pot / 50.0 : 0);
        y += w4[1][2] * min(float(s.rolls) / 600.0, 1.5);
        y += w4[1][3] * float(worth[p]) / 3000.0 + w4[2][0] * float(raise[p]) / 1500.0 + w4[2][1] * float(worth[p] - best) / 2000.0;
        y += w4[2][2] * t.x / 150.0 + w4[2][3] * worst / 1000.0 + w4[3][0] * t.y * leave + w4[3][1] * t.z * leave * 3.0;
        y += w4[3][2] * float(income[p]) / CENTS / 100.0 * float(count - 1) + w4[3][3] * float(all - income[p]) / CENTS / 100.0;
        y += w4[4][0] * float(deeds[p]) / 8.0 + w4[4][1] * float(left) / 28.0;
        y += jailed ? w4[4][2] + w4[4][3] * float(s.jail[p]) / 3.0 : 0;
        y += w4[5][0] * (float(s.cards[0] == p) + float(s.cards[1] == p)) + w4[5][1] * pot / 500.0;
        y += turn == 0 ? w4[5][2] : turn == 1 ? w4[5][3] : turn == 2 ? w4[6][0] : turn == 3 ? w4[6][1] : w4[6][2];
        h[p] += y + W[(PLACE + s.pos[p]) * 32];
    }
    float sum = 0;
    #pragma unroll
    for (int p = 0; p < 6; p++) {
        if (p >= np || !(alive >> p & 1)) { h[p] = 0; continue; }
        h[p] = max(h[p] + w4[6][3] * simd_sum(owed[p]) / 150.0, 0.0);
        sum += h[p];
    }
    #pragma unroll
    for (int p = 0; p < 6; p++) if (p < np) H[p * 32 + lane] = h[p];
    H[6 * 32 + lane] = sum;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const float4* X = (threadgroup const float4*)H;
    device const float4* gap = (device const float4*)(net + (GAPT + lane) * 32);
    device const float4* rest = (device const float4*)(net + (RESTT + lane) * 32);
    float base = W[BIAS * 32];
    float y[6] = {0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        float4 g = gap[k];
        base += dot(rest[k], X[48 + k]);
        #pragma unroll
        for (int p = 0; p < 6; p++) if (p < np) y[p] += dot(g, X[p * 8 + k]);
    }
    float3 ya = float3(y[0], y[1], y[2]), yb = float3(y[3], y[4], y[5]);
    float last = W[OUT * 32];
    float3 za = simd_sum(max(ya + base, 0.0) * last), zb = simd_sum(max(yb + base, 0.0) * last);
    float z[6] = {za.x, za.y, za.z, zb.x, zb.y, zb.z};
    float top = -INFINITY, total = 0;
    #pragma unroll
    for (int p = 0; p < 6; p++) if (p < np && (alive >> p & 1)) top = max(top, z[p]);
    #pragma unroll
    for (int p = 0; p < 6; p++) { z[p] = p < np && (alive >> p & 1) ? exp(z[p] - top) : 0; total += z[p]; }
    if (lane < 6) out[id * 6 + lane] = z[lane] / total;
}
