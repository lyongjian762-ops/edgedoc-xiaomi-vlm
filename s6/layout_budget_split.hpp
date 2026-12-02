// Experimental S6 v4 partition policy. Included by layout-budget.cpp after
// the original image-analysis helpers and Tile declaration. No annotations
// are consulted by the planner. The v3 default still uses its original split.
#include <limits>
#include <set>

struct CutCandidate { int y=0, overlap=0, ink=0; bool safe=true; };
struct Segment {
    Rect trimmed;
    double line_px=0, weight=0, cost=0;
    bool valid=false;
};

static std::vector<Tile> split_region_budget(const Analysis& a, Rect r, int column, int budget) {
    const double lh=line_height(a.text,r,a.line_h);
    const int min_gap=std::max(2,int(std::ceil(.35*lh)));
    const int guard=std::max(1,int(std::ceil(.15*lh)));
    const int safe_ink=std::max(1,int(.001*r.width));
    const int pad=std::max(3,int(a.line_h*.35)); // same crop safety margin as v3
    const double target_px=12.0, per_request_cost=.025, unsafe_cut_cost=.0125;
    const auto ink=row_projection(a.ink,r);
    const auto text=row_projection(a.text,r);

    // Row statistics enable cheap evaluation of many candidate segments.
    // Bounds use the full ink mask (including figures, not just text).
    std::vector<int> x0(r.height,r.width),x1(r.height,-1);
    std::vector<double> mass(r.height+1,0.0);
    for(int y=0;y<r.height;++y){
        const auto* p=a.ink.ptr<unsigned char>(r.y+y)+r.x;
        if(ink[y]){
            for(int x=0;x<r.width;++x)if(p[x]){x0[y]=x;break;}
            for(int x=r.width-1;x>=0;--x)if(p[x]){x1[y]=x;break;}
        }
        // A weak non-text mass keeps figures and other ink in the objective.
        mass[y+1]=mass[y]+text[y]+.10*ink[y];
    }
    if(mass.back()<=0)return {{r,column,0,0,0,448.*lh/std::max(r.width,r.height)}};

    auto max_ink_near=[&](int y){
        int v=0;for(int j=std::max(0,y-guard);j<std::min(r.height,y+guard+1);++j)v=std::max(v,ink[j]);return v;
    };
    std::set<int> ys={0,r.height};
    // Candidate whitespace gaps can be far from equal-height partitions.
    for(int y=0;y<r.height;){
        if(ink[y]>safe_ink){++y;continue;}
        int start=y;while(y<r.height&&ink[y]<=safe_ink)++y;
        if(y-start>=min_gap){const int mid=(start+y)/2;if(mid>0&&mid<r.height)ys.insert(mid);}
    }
    // In dense layouts there may be no legal whitespace gap near an ideal
    // cut. Retain deterministic low-ink candidates, but penalize and overlap
    // those whose guard band intersects visible ink.
    for(int count=2;count<=budget;++count)for(int i=1;i<count;++i){
        const int target=r.height*i/count;
        const int radius=std::max(4,int(3*lh));
        int lo=std::max(1,target-radius),hi=std::min(r.height-1,target+radius);
        if(lo>hi)continue;
        int best=lo;
        auto score=[&](int y){return max_ink_near(y)+.035*std::abs(y-target);};
        for(int y=lo;y<=hi;++y)if(score(y)<score(best))best=y;
        ys.insert(best);
    }
    std::vector<CutCandidate> cuts;
    for(int y:ys){
        const bool edge=y==0||y==r.height;
        const int risk=edge?0:max_ink_near(y);
        const bool safe=edge||risk<=safe_ink;
        cuts.push_back({y,safe?0:std::max(2,int(std::ceil(.90*lh))),edge?0:ink[y],safe});
    }
    const int n=int(cuts.size());
    std::vector<std::vector<Segment>> segs(n,std::vector<Segment>(n));
    for(int i=0;i<n-1;++i)for(int j=i+1;j<n;++j){
        const auto& c=cuts[i];const auto& d=cuts[j];
        const int top=std::max(0,c.y-c.overlap),bottom=std::min(r.height,d.y+d.overlap);
        const double w=(mass[d.y]-mass[c.y])/mass.back();
        // Empty core ranges do not justify a separate request. Never discard
        // ink: every accepted partition still covers the entire source range.
        if(w<=0||bottom<=top)continue;
        Rect planned(r.x,r.y+top,r.width,bottom-top);
        int l=r.width,rr=-1,t=bottom,b=top;
        for(int y=top;y<bottom;++y)if(x1[y]>=0){l=std::min(l,x0[y]);rr=std::max(rr,x1[y]);t=std::min(t,y);b=std::max(b,y+1);}
        if(rr<l)continue;
        Rect trimmed=expand(Rect(r.x+l,r.y+t,rr-l+1,b-t),pad,planned);
        // Actual submitted canvas is square, with the same 3% padding as v3.
        // Estimate in analysis coordinates; manifest also records post-trim
        // scale in the exact original-coordinate canvas.
        const double side=double(std::max(trimmed.width,trimmed.height))*1.03;
        const double px=448.*lh/std::max(1.0,side);
        const double deficit=std::max(0.0,1.-px/target_px);
        // Weighted scale deficit + per-request cost + non-whitespace cut risk.
        segs[i][j]={trimmed,px,w,w*deficit*deficit+per_request_cost+(d.safe?0.:unsafe_cut_cost),true};
    }
    const double inf=std::numeric_limits<double>::infinity();
    std::vector<std::vector<double>> best(budget+1,std::vector<double>(n,inf));
    std::vector<std::vector<int>> prev(budget+1,std::vector<int>(n,-1));
    best[0][0]=0;
    for(int k=1;k<=budget;++k)for(int j=1;j<n;++j)for(int i=0;i<j;++i){
        if(!segs[i][j].valid)continue;
        const double val=best[k-1][i]+segs[i][j].cost;
        if(val<best[k][j]-1e-12){best[k][j]=val;prev[k][j]=i;}
    }
    int k=1;for(int i=2;i<=budget;++i)if(best[i][n-1]<best[k][n-1]-1e-12)k=i;
    if(!std::isfinite(best[k][n-1]))throw std::runtime_error("no valid partition");
    std::vector<Tile> result;
    for(int end=n-1;k>0;--k){
        const int begin=prev[k][end];const auto& c=cuts[begin];const auto& d=cuts[end];
        const int top=std::max(0,c.y-c.overlap),bottom=std::min(r.height,d.y+d.overlap);
        result.push_back({Rect(r.x,r.y+top,r.width,bottom-top),column,0,2*c.overlap,c.ink,segs[begin][end].line_px});
        end=begin;
    }
    std::reverse(result.begin(),result.end());
    for(size_t i=0;i<result.size();++i)result[i].index=int(i);
    return result;
}
