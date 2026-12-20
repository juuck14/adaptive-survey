#pragma OPENCL EXTENSION cl_khr_fp64 : enable

#define WG 128
#define NDRAWS 8192
#define SEGMENTS 8
#define TERMS 9

inline double random_utility(uint m, double x0, double x1, double x2, double x3, double x4)
{
    return ((m & 1) ? x0 : 0.0) + ((m & 2) ? x1 : 0.0) + ((m & 4) ? x2 : 0.0)
        + ((m & 8) ? x3 : 0.0) + ((m & 16) ? x4 : 0.0);
}

__kernel void probabilities(__global const double *fixed, __global const uint *mask,
                            __global const double *tastes, __global double *logp,
                            __global double *prob)
{
    size_t idx = get_global_id(0);
    int d = idx % NDRAWS;
    size_t g = idx / NDRAWS;
    size_t off = 4 * g;
    double z0 = tastes[d];
    double z1 = tastes[NDRAWS + d];
    double z2 = tastes[2*NDRAWS + d];
    double z3 = tastes[3*NDRAWS + d];
    double z4 = tastes[4*NDRAWS + d];
    double a = fixed[off]   + random_utility(mask[off],   z0,z1,z2,z3,z4);
    double b = fixed[off+1] + random_utility(mask[off+1], z0,z1,z2,z3,z4);
    double c = fixed[off+2] + random_utility(mask[off+2], z0,z1,z2,z3,z4);
    double e = fixed[off+3] + random_utility(mask[off+3], z0,z1,z2,z3,z4);
    double mx = fmax(fmax(a,b), fmax(c,e));
    a -= mx;
    b -= mx;
    c -= mx;
    e -= mx;
    double pa = exp(a);
    double pb = exp(b);
    double pc = exp(c);
    double pe = exp(e);
    double denom = pa+pb+pc+pe;
    double ld = log(denom);
    size_t out = off * NDRAWS + d;
    double inv = 1.0 / denom;
    logp[out] = a-ld;
    logp[out+NDRAWS] = b-ld;
    logp[out+2*NDRAWS] = c-ld;
    logp[out+3*NDRAWS] = e-ld;
    prob[out] = pa*inv;
    prob[out+NDRAWS] = pb*inv;
    prob[out+2*NDRAWS] = pc*inv;
    prob[out+3*NDRAWS] = pe*inv;
}

__kernel void panels(__global const int *observed, __global const double *logp,
                     int tasks, __global double *posterior)
{
    size_t idx = get_global_id(0);
    int d = idx % NDRAWS;
    size_t person = idx / NDRAWS;
    double likelihood = 0.0;
    for (int task = 0; task < tasks; task++) {
        size_t row = observed[person*tasks+task];
        likelihood += logp[row*NDRAWS+d];
    }
    posterior[idx] = likelihood;
}

__kernel void normalize(__global double *posterior, __global double *marginal)
{
    int lane = get_local_id(0);
    size_t person = get_group_id(0);
    __global double *row = posterior + person*NDRAWS;
    __local double shared[WG];
    double local_max = -INFINITY;
    for (int d = lane; d < NDRAWS; d += WG) {
        local_max = fmax(local_max,row[d]);
    }
    shared[lane] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = WG/2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            shared[lane] = fmax(shared[lane],shared[lane+stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    double maximum = shared[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    double sum = 0.0;
    for (int d = lane; d < NDRAWS; d += WG) {
        double weight = exp(row[d]-maximum);
        row[d] = weight;
        sum += weight;
    }
    shared[lane] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = WG/2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            shared[lane] += shared[lane+stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    double denominator = shared[0];
    if (lane == 0) {
        marginal[person] = maximum + log(denominator);
    }
    double inv = 1.0 / denominator;
    for (int d = lane; d < NDRAWS; d += WG) {
        row[d] *= inv;
    }
}

__kernel void gradient(
        __global const int *starts, __global const int *respondents, __global const double *posterior,
        __global const double *prob, __global const uint *flags, __global const double *draws,
        __global double *partials)
{
    int lane = get_local_id(0);
    int block = get_group_id(0);
    size_t group = block / SEGMENTS;
    int segment = block % SEGMENTS;
    int first = segment * (NDRAWS/SEGMENTS);
    int last = first + NDRAWS/SEGMENTS;
    size_t off = 4*group;
    __local double scratch[TERMS*WG];
    double sums[TERMS];
    uint masks[4];
    int begin[4], end[4];
    #pragma unroll
    for (int a = 0; a < 4; a++) {
        masks[a] = flags[off+a];
        begin[a] = starts[off+a];
        end[a] = starts[off+a+1];
    }
    #pragma unroll
    for (int j = 0; j < TERMS; j++) {
        sums[j] = 0.0;
    }
    for (int d = first+lane; d < last; d += WG) {
        double counts[4];
        double total = 0.0;
        #pragma unroll
        for (int a = 0; a < 4; a++) {
            double v = 0.0;
            for (int p = begin[a]; p < end[a]; p++) {
                size_t person = respondents[p];
                v += posterior[person*NDRAWS+d];
            }
            counts[a] = v;
            total += v;
        }
        double sigma[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        #pragma unroll
        for (int a = 0; a < 4; a++) {
            double r = counts[a] - total*prob[(off+a)*NDRAWS+d];
            sums[a] += r;
            #pragma unroll
            for (int j = 0; j < 5; j++) {
                sigma[j] += (masks[a] & (1u << j)) ? r : 0.0;
            }
        }
        #pragma unroll
        for (int j = 0; j < 5; j++) {
            sums[4+j] += sigma[j]*draws[j*NDRAWS+d];
        }
    }
    #pragma unroll
    for (int j = 0; j < TERMS; j++) {
        scratch[j*WG+lane] = sums[j];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = WG/2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            #pragma unroll
            for (int j = 0; j < TERMS; j++) {
                scratch[j*WG+lane] += scratch[j*WG+lane+stride];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane < TERMS) {
        partials[block*TERMS+lane] = scratch[lane*WG];
    }
}
