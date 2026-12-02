// Two passes, fixed-point weights generated on the host. Each work item writes
// one three-channel output pixel; the in-order queue keeps pass 2 after pass 1.
#define OUT_WIDTH 448
#define ROUND (1 << 21)

__kernel void resample_horizontal(__global const uchar* input,
        __global uchar* output, __global const int* bounds,
        __global const int* weights, int stride, int width) {
    const int x = get_global_id(0), y = get_global_id(1);
    const int first = bounds[2*x], count = bounds[2*x+1];
    int3 sum = (int3)(ROUND);
    for (int j = 0; j < count; ++j)
        sum += convert_int3(vload3(y*width+first+j, input))*weights[x*stride+j];
    vstore3(convert_uchar3(clamp(sum >> 22, (int3)(0), (int3)(255))), y*OUT_WIDTH+x, output);
}

__kernel void resample_vertical(__global const uchar* input,
        __global uchar* output, __global const int* bounds,
        __global const int* weights, int stride, int width) {
    const int x = get_global_id(0), y = get_global_id(1);
    const int first = bounds[2*y], count = bounds[2*y+1];
    int3 sum = (int3)(ROUND);
    for (int j = 0; j < count; ++j)
        sum += convert_int3(vload3((first+j)*width+x, input))*weights[y*stride+j];
    const uchar3 bgr = convert_uchar3(clamp(sum >> 22, (int3)(0), (int3)(255)));
    vstore3(bgr.zyx, y*OUT_WIDTH+x, output);
}
