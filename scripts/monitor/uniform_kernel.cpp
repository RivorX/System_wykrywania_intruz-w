// Fused YOLO26 mask projection and clothing evidence for compact 4x masks.
// Each call owns its scratch storage. No frame pointers survive the call.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace std;
using Pixel = unsigned char;

struct Tables {
    int sat[256]{}, hue[256]{};
    Tables() {
        for (int i=1; i<256; ++i) {
            sat[i] = int(nearbyint(255.0 * 4096 / i));
            hue[i] = int(nearbyint(180.0 * 4096 / (6*i)));
        }
    }
};
static const Tables tables;

extern "C" __declspec(dllexport) int uniform_kernel_abi_version() noexcept {
    return 7;
}

static bool matches(const Pixel* pixel, const int* ranges, int64_t& highlights) {
    int b=pixel[0], g=pixel[1], r=pixel[2];
    int v=max({r,g,b}), d=v-min({r,g,b});
    // The second interval handles red wraparound or the black noise floor.
    if (v<ranges[2] || (v>ranges[5] && v<ranges[13])) return false;
    int s=(d*tables.sat[v]+2048)>>12;
    bool first=v<=ranges[5] && s>=ranges[1] && s<=ranges[4];
    bool second=v>=ranges[8] && v<=ranges[11] && s>=ranges[7] && s<=ranges[10];
    bool bright=v>=ranges[13] && s>=ranges[14] && s<=ranges[15];
    if (!first && !second && !bright) return false;
    int h=(v==r ? g-b : (v==g ? b-r+2*d : r-g+4*d));
    h=(h*tables.hue[d]+2048)>>12;
    if (h<0) h+=180;
    const bool hue1=h>=ranges[0] && h<=ranges[3], hue2=h>=ranges[6] && h<=ranges[9];
    if (bright && (hue1 || hue2)) ++highlights;
    return (first && hue1) || (second && hue2);
}

static bool near_fabric_mean(const Pixel* pixel, int stride, const Pixel* mask,
                             int w, int limit, Pixel* mean) {
    for (int dy : {-w, 0, w})
        if (!mask[dy-1] || !mask[dy] || !mask[dy+1]) return false;
    for (int c=0; c<3; ++c) {
        int sum=0;
        for (int dy : {-stride, 0, stride}) {
            const Pixel* row=pixel+dy+c;
            sum+=row[-3]+row[0]+row[3];
        }
        mean[c]=Pixel((sum+4)/9);
        if (abs(int(mean[c])-pixel[c])>limit) return false;
    }
    return true;
}

static void region(const Pixel* image, int stride, const Pixel* mask, int w, int h,
                   int start, int end, double fraction, int minimum,
                   const int* ranges, int64_t* result) {
    vector<int> counts(w);
    for(int y=start;y<min(h,end);++y)
        for(int x=0;x<w;++x) counts[x]+=mask[y*w+x];
    for(int x=1;x<w;++x) counts[x]+=counts[x-1];
    int total=counts.back();
    result[0]=total;
    if(total<minimum) return;
    int left=0, right=w;
    if(fraction<0.999) {
        double trim=(1-fraction)*total*0.5;
        left=int(lower_bound(counts.begin(),counts.end(),trim)-counts.begin());
        right=int(lower_bound(counts.begin(),counts.end(),total-trim)-counts.begin())+1;
    }
    int n=counts[right-1]-(left ? counts[left-1] : 0);
    result[0]=n;
    if(n<minimum) return;
    // Per-strip foreground and match counts, matched BGR sums, highlight count.
    // Python applies the same decision rule to native and OpenCV evidence.
    result[0]=0;
    int cut1=start+(end-start)/3, cut2=start+2*(end-start)/3;
    for(int y=start;y<end;++y) {
        const int band=(y>=cut1)+(y>=cut2);
        for(int x=left;x<right;++x) {
            if(!mask[y*w+x]) continue;
            ++result[band];
            const Pixel* pixel=image+y*stride+x*3;
            Pixel mean[3];
            const bool filtered=ranges[12] && x>left && x+1<right && y>start && y+1<end &&
                near_fabric_mean(pixel,stride,mask+y*w+x,w,ranges[12],mean);
            if(!matches(filtered ? mean : pixel,ranges,result[9])) continue;
            ++result[3+band];
            for(int c=0;c<3;++c) result[6+c]+=pixel[c];
        }
    }
}

struct Axis {
    int lo, hi;
    float t;
};
static Axis sample(int coord, int length) {
    float v=(coord+0.5f)*0.25f-0.5f;
    int i=int(floor(v));
    return {max(0,i),min(length-1,i+1),v-i};
}

extern "C" __declspec(dllexport) int analyze(
    const Pixel* image, int width, int height, const float* proto, int proto_size, int px, int py,
    int pw, int ph, const float* coefficients, const int* boxes, int n,
    const int* ranges, double fraction, int minimum, int64_t* output,
    Pixel* silhouettes, int capacity, int* shapes, const int* references) noexcept {
    if(width<1 || height<1 || width>16384 || height>16384 ||
       (proto_size!=128 && proto_size!=160) || px<0 || py<0 ||
       pw<1 || ph<1 || px+pw>proto_size || py+ph>proto_size || n<0 || n>300 ||
       !(fraction>=0.2 && fraction<=1) || minimum<1) return 0;
    try {
        vector<float> field(pw*ph);
        vector<Pixel> mask;
        vector<Axis> uaxis, vaxis;
        int used=0;
        vector<int> rows, xmap;
        for(int a=0;a<n;++a) {
            const int* box=boxes+a*4;
            int x=clamp(box[0],0,width), y=clamp(box[1],0,height);
            int x2=clamp(box[2],0,width), y2=clamp(box[3],0,height);
            int w=x2-x,h=y2-y;
            int64_t* out=output+a*23;
            fill(out,out+23,0);
            if(w<=0 || h<=0) continue;
            const double sx=4.0*pw/width, sy=4.0*ph/height;
            int l=int(floor(x*sx)), r=min(4*pw,int(ceil(x2*sx)));
            int t=int(floor(y*sy)), b=min(4*ph,int(ceil(y2*sy)));
            int mw=r-l,mh=b-t;
            if(mw<=0 || mh<=0) continue;
            uaxis.resize(mw);
            vaxis.resize(mh);
            for(int i=0;i<mw;++i) uaxis[i]=sample(i+l,pw);
            for(int j=0;j<mh;++j) vaxis[j]=sample(j+t,ph);
            // Only project the rows and columns the crop's bilinear taps can reach.
            int first=uaxis.front().lo, last=uaxis.back().hi;
            for(int j=vaxis.front().lo;j<=vaxis.back().hi;++j) {
                float* dst=field.data()+j*pw;
                fill(dst+first,dst+last+1,0.f);
                for(int c=0;c<32;++c) {
                    const float* src=proto+c*proto_size*proto_size+(py+j)*proto_size+px;
                    float weight=coefficients[a*32+c];
                    for(int i=first;i<=last;++i) dst[i]+=weight*src[i];
                }
            }
            if (mw*mh>capacity-used) return 0;
            Pixel* compact=silhouettes+used;
            shapes[2*a]=mh;
            shapes[2*a+1]=mw;
            used+=mw*mh;
            for(int j=0;j<mh;++j) {
                const Axis& v=vaxis[j];
                for(int i=0;i<mw;++i) {
                    const Axis& u=uaxis[i];
                    const float* f=field.data()+v.lo*pw;
                    const float* g=field.data()+v.hi*pw;
                    float z0=f[u.lo]*(1-u.t)+f[u.hi]*u.t;
                    float z1=g[u.lo]*(1-u.t)+g[u.hi]*u.t;
                    compact[j*mw+i]=(z0*(1-v.t)+z1*v.t)>0.f;
                }
            }
            // INTER_NEAREST uses the reciprocal of the destination/source ratio.
            double ix=1.0/(double(w)/mw), iy=1.0/(double(h)/mh);
            mask.resize(w*h); rows.resize(h); xmap.resize(w);
            for(int i=0;i<w;++i) xmap[i]=min(mw-1,int(i*ix));
            int total=0;
            for(int j=0;j<h;++j) {
                const Pixel* line=compact+min(mh-1,int(j*iy))*mw;
                for(int i=0;i<w;++i) total+=(mask[j*w+i]=line[xmap[i]]);
                rows[j]=total;
            }
            if(!total) continue;
            // Match _mask_row_percentile_bounds, including rounded endpoints.
            int first_row=int(lower_bound(rows.begin(),rows.end(),total/100+1)-rows.begin());
            int last_row=int(lower_bound(rows.begin(),rows.end(),total-total/100)-rows.begin());
            int observed_start=y+first_row, observed_end=y+last_row+1;
            out[1]=observed_start;
            out[2]=observed_end;
            const int* reference=references+a*2;
            bool partial=false;
            int span_start=observed_start, span_end=observed_end;
            if(reference[0]>=0 && reference[1]>reference[0] && reference[1]<=height &&
               int64_t(observed_end-observed_start)*100 < int64_t(reference[1]-reference[0])*84) {
                partial=true;
                if(abs(observed_start-reference[0])<=abs(observed_end-reference[1])) {
                    span_start=observed_start;
                    span_end=span_start+(reference[1]-reference[0]);
                } else {
                    span_end=observed_end;
                    span_start=span_end-(reference[1]-reference[0]);
                }
            }
            auto band=[&](int pct) { return span_start+(span_end-span_start)*pct/100; };
            auto clipped=[&](int pct) {
                return clamp(band(pct)-y, first_row, last_row+1);
            };
            auto row=[&](int pct) { return first_row+(last_row-first_row+1)*pct/100; };
            int top_start=partial ? clipped(19) : row(19);
            int top_end=partial ? clipped(46) : row(46);
            int bottom_start=partial ? clipped(55) : row(55);
            int bottom_end=partial ? clipped(87) : row(87);
            const Pixel* img=image+(y*width+x)*3;
            out[0]=1;
            region(img,width*3,mask.data(),w,h,top_start,top_end,fraction,minimum,ranges,out+3);
            region(img,width*3,mask.data(),w,h,bottom_start,bottom_end,fraction,minimum,ranges+16,out+13);
        }
        return 1;
    } catch(...) {return 0;}
}
