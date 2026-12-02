// S6.2/3: conservative, annotation-free document layout for fixed 448px OCR.
// Analysis mask is NEVER fed to the model: crops retain the original RGB/BGR.
#include <opencv2/opencv.hpp>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
namespace fs = std::filesystem;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using cv::Rect;

static double ms(Clock::time_point t) { return std::chrono::duration<double,std::milli>(Clock::now()-t).count(); }
static json box(Rect r) { return {r.x,r.y,r.width,r.height}; }
static double median(std::vector<int> v) {
    if(v.empty()) return 0;
    std::sort(v.begin(),v.end());
    auto n=v.size(); return n%2?v[n/2]:0.5*(v[n/2-1]+v[n/2]);
}
static Rect expand(Rect r,int pad,Rect frame) {
    return (Rect(r.x-pad,r.y-pad,r.width+2*pad,r.height+2*pad)&frame);
}
static Rect to_orig(Rect r,cv::Size original,cv::Size analysis) {
    const double sx=double(original.width)/analysis.width,sy=double(original.height)/analysis.height;
    int x0=std::max(0,int(std::floor(r.x*sx))),y0=std::max(0,int(std::floor(r.y*sy)));
    int x1=std::min(original.width,int(std::ceil((r.x+r.width)*sx)));
    int y1=std::min(original.height,int(std::ceil((r.y+r.height)*sy)));
    return {x0,y0,x1-x0,y1-y0};
}
static std::vector<int> row_projection(const cv::Mat& m,Rect r) {
    std::vector<int> v(r.height);
    for(int y=0;y<r.height;++y)v[y]=cv::countNonZero(m(Rect(r.x,r.y+y,r.width,1)));
    return v;
}
static double line_height(const cv::Mat& text,Rect r,double fallback) {
    auto v=row_projection(text,r);std::vector<int> heights;
    int begin=-1,last=-1;const int threshold=std::max(2,int(r.width*0.004));
    for(int i=0;i<r.height;++i)if(v[i]>=threshold){
        if(begin<0)begin=i;
        else if(i-last>3){int h=last-begin+1;if(h>=3&&h<=80)heights.push_back(h);begin=i;}
        last=i;
    }
    if(begin>=0){int h=last-begin+1;if(h>=3&&h<=80)heights.push_back(h);}
    double med=median(heights);
    return med>0?med:std::max(4.0,fallback);
}
struct Analysis {
    cv::Mat gray,ink,text;
    Rect content;
    Rect paper;
    bool paper_detected=false;
    double line_h=0,ink_ratio=0;
    int text_components=0;
    double component_height=0;
};
static Rect detect_paper(const cv::Mat& gray,const cv::Mat& bgr) {
    Rect frame(0,0,gray.cols,gray.rows);
    cv::Mat bright,hsv,neutral,saturation;
    cv::threshold(gray,bright,0,255,cv::THRESH_BINARY|cv::THRESH_OTSU);
    cv::cvtColor(bgr,hsv,cv::COLOR_BGR2HSV);
    cv::inRange(hsv,cv::Scalar(0,0,80),cv::Scalar(180,50,255),neutral);
    cv::extractChannel(hsv,saturation,1);
    int k=std::max(5,(std::min(gray.cols,gray.rows)/55)|1);
    // A physical page can be distinguished by neutrality as well as brightness
    // (e.g. gray paper on a colored desk). Require contrast and geometry jointly.
    for(const auto& mask:{neutral,bright}){
        cv::Mat closed;
        cv::morphologyEx(mask,closed,cv::MORPH_CLOSE,cv::getStructuringElement(cv::MORPH_RECT,cv::Size(k,k)));
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(closed,contours,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE);
        if(contours.empty())continue;
        auto it=std::max_element(contours.begin(),contours.end(),[](const auto&x,const auto&y){return cv::contourArea(x)<cv::contourArea(y);});
        Rect r=cv::boundingRect(*it);
        double fraction=double(r.area())/frame.area(),rectangularity=cv::contourArea(*it)/r.area();
        if(fraction<.25||fraction>.94||rectangularity<.76||r.width<.30*frame.width||r.height<.43*frame.height||
           !r.contains(cv::Point(frame.width/2,frame.height/2)))continue;
        cv::Mat outside(gray.size(),CV_8U,cv::Scalar(255));outside(r).setTo(0);
        double in=cv::mean(gray(r))[0],out=cv::mean(gray,outside)[0];
        double chroma=cv::mean(saturation,outside)[0]-cv::mean(saturation(r))[0];
        double coverage=double(cv::countNonZero(mask(r)))/r.area();
        if((in-out<13&&chroma<25)||coverage<.70)continue;
        return expand(r,std::max(3,std::min(r.width,r.height)/60),frame);
    }
    return frame;
}
static Analysis analyze(const cv::Mat& image) {
    Analysis a;
    double scale=std::min(1.0,1500.0/std::max(image.cols,image.rows));
    cv::Mat small;
    cv::resize(image,small,cv::Size(std::max(1,int(std::round(image.cols*scale))),std::max(1,int(std::round(image.rows*scale)))),0,0,cv::INTER_AREA);
    cv::cvtColor(small,a.gray,cv::COLOR_BGR2GRAY);
    Rect frame(0,0,a.gray.cols,a.gray.rows);
    a.paper=detect_paper(a.gray,small);a.paper_detected=a.paper!=frame;
    cv::threshold(a.gray,a.ink,0,255,cv::THRESH_BINARY_INV|cv::THRESH_OTSU);
    if(double(cv::countNonZero(a.ink))/a.ink.total()>0.40)
        cv::adaptiveThreshold(a.gray,a.ink,255,cv::ADAPTIVE_THRESH_GAUSSIAN_C,cv::THRESH_BINARY_INV,31,15);
    if(a.paper_detected){
        cv::Mat only=cv::Mat::zeros(a.ink.size(),CV_8U);
        a.ink(a.paper).copyTo(only(a.paper));a.ink=only;
    }
    a.ink_ratio=double(cv::countNonZero(a.ink))/a.ink.total();
    cv::Mat labels,stats,centroids;
    const int n=cv::connectedComponentsWithStats(a.ink,labels,stats,centroids,8,CV_32S);
    a.text=cv::Mat::zeros(a.ink.size(),CV_8U);
    std::vector<unsigned char> good(n,0);
    std::vector<int> components;
    bool any=false;
    for(int i=1;i<n;++i) {
        int x=stats.at<int>(i,cv::CC_STAT_LEFT),y=stats.at<int>(i,cv::CC_STAT_TOP);
        int w=stats.at<int>(i,cv::CC_STAT_WIDTH),h=stats.at<int>(i,cv::CC_STAT_HEIGHT),area=stats.at<int>(i,cv::CC_STAT_AREA);
        Rect r(x,y,w,h);
        // Keep substantial drawings/tables in the content rectangle, not just
        // text; tiny noise alone never causes a crop. Border-touching large
        // components force conservative whole-frame handling via the union.
        if(area>=5){ a.content=any?(a.content|r):r;any=true; }
        if(area>=3&&w>=2&&h>=2&&h<=std::max(12,a.ink.rows/20)&&w<=std::max(15,a.ink.cols/7)
             &&double(w)/h<=12.0&&double(h)/w<=10.0) {
            good[i]=1;components.push_back(h);++a.text_components;
        }
    }
    for(int y=0;y<labels.rows;++y){
        const int* src=labels.ptr<int>(y);unsigned char* dst=a.text.ptr<unsigned char>(y);
        for(int x=0;x<labels.cols;++x)dst[x]=good[src[x]]?255:0;
    }
    if(!any || a.content.area()<frame.area()/12 || a.text_components<10)
        a.content=a.paper;
    else a.content=expand(a.content,std::max(4,int(std::min(frame.width,frame.height)*0.012)),a.paper);
    a.component_height=median(components);
    a.line_h=line_height(a.text,a.content,2*a.component_height);
    return a;
}
struct ColumnPlan { std::vector<Rect> regions; int gutter_x=-1,gutter_width=0; double gutter_score=0; };
static ColumnPlan columns(const Analysis&a) {
    Rect r=a.content; ColumnPlan p; p.regions={r};
    // Deliberately avoid splitting elongated receipts/table-like narrow
    // layouts. Only a sufficiently long, central whitespace gutter qualifies.
    if(double(r.width)/r.height<0.55||a.text_components<60)return p;
    Rect body(r.x,r.y+int(r.height*.08),r.width,std::max(1,int(r.height*.84)));
    std::vector<int> v(r.width);
    for(int x=0;x<r.width;++x)v[x]=cv::countNonZero(a.text(Rect(body.x+x,body.y,1,body.height)));
    std::vector<int> nonzero;for(int x:v)if(x>0)nonzero.push_back(x);
    const double med=median(nonzero);if(med<=0)return p;
    const int ink_threshold=std::max(2,int(med*.10));
    int best0=-1,best1=-1;
    for(int x=int(r.width*.27);x<int(r.width*.73);){
        if(v[x]>ink_threshold){++x;continue;}
        int begin=x;while(x<int(r.width*.73)&&v[x]<=ink_threshold)++x;
        if(x-begin>best1-best0){best0=begin;best1=x;}
    }
    if(best0<0||best1-best0<std::max(int(r.width*.025),int(a.line_h*.65)))return p;
    int cut=(best0+best1)/2;
    Rect left(r.x,r.y,cut,r.height),right(r.x+cut,r.y,r.width-cut,r.height);
    const int li=cv::countNonZero(a.text(left)),ri=cv::countNonZero(a.text(right));
    if(std::min(li,ri)<.25*(li+ri))return p;
    // Reject a divider with significant ink through it (e.g. a full-width title).
    Rect strip(r.x+best0,r.y,best1-best0,r.height);
    if(double(cv::countNonZero(a.text(strip)))/strip.area()>0.035)return p;
    p.gutter_x=r.x+cut;p.gutter_width=best1-best0;
    p.gutter_score=double(p.gutter_width)/r.width;
    // Trim each column's empty margin while retaining all ink content.
    for(auto& c:{&left,&right}){
        cv::Mat local=a.ink(*c);
        if(cv::countNonZero(local)){
            Rect b=cv::boundingRect(local);b.x+=c->x;b.y+=c->y;
            *c=expand(b,std::max(3,int(a.line_h*.25)),*c);
        }
    }
    p.regions={left,right};
    return p;
}
struct Tile {Rect rect;int column;int index;int overlap;int cut_ink;double estimated_line_px;};
#if defined(EDGEDOC_LAYOUT_BUDGET) || defined(EDGEDOC_LAYOUT_GUARDED)
#include "layout_budget_split.hpp"
#endif
#if !defined(EDGEDOC_LAYOUT_BUDGET) || defined(EDGEDOC_LAYOUT_GUARDED)
static std::vector<Tile> split_region_v3(const Analysis&a,Rect r,int column,int budget) {
    const double lh=line_height(a.text,r,a.line_h);
    const double predicted=448.0*lh/std::max(r.width,r.height);
    int count=1;
    if(predicted<12.0||double(r.height)/r.width>1.40) {
        // Target roughly square content blocks while respecting long text lines;
        // vertical division improves allocation of the fixed 14x14 vision grid.
        double max_h=std::max(.60*r.width,std::min(1.10*r.width,lh*448.0/12.0));
        count=std::min(budget,std::max(1,int(std::ceil(r.height/max_h))));
        if(predicted<10.5&&count==1&&r.height>3*lh&&budget>=2)count=2;
    }
    auto proj=row_projection(a.ink,r);
    std::vector<int> cuts={0},cut_ink={0},overlaps={0};
    for(int i=1;i<count;++i) {
        int target=r.height*i/count;
        int radius=std::max(4,std::min(int(r.height/double(count)*.18),int(3*lh)));
        int lo=std::max(cuts.back()+std::max(8,int(lh)),target-radius);
        int hi=std::min(r.height-std::max(8,int(lh)),target+radius);
        if(lo>hi){lo=hi=target;}
        int best=lo;
        auto score=[&](int y){return double(proj[std::min(y,r.height-1)])+0.04*std::abs(y-target);};
        for(int y=lo;y<=hi;++y)if(score(y)<score(best))best=y;
        cuts.push_back(best);cut_ink.push_back(proj[std::min(best,r.height-1)]);
        overlaps.push_back(cut_ink.back()>std::max(2,int(.005*r.width))?std::max(2,int(lh*.75)):0);
    }
    cuts.push_back(r.height);cut_ink.push_back(0);overlaps.push_back(0);
    std::vector<Tile> result;
    for(int i=0;i<count;++i) {
        int top=std::max(0,cuts[i]-overlaps[i]);
        int bottom=std::min(r.height,cuts[i+1]+overlaps[i+1]);
        Rect tile(r.x,r.y+top,r.width,bottom-top);
        result.push_back({tile,column,i,overlaps[i]*2,cut_ink[i],448.0*lh/std::max(tile.width,tile.height)});
    }
    return result;
}
#endif
#ifdef EDGEDOC_LAYOUT_GUARDED
// Check what changed on observed text-mask pixels; a lower request count is
// not worthwhile if its best containing crop shrinks text significantly.
static cv::Mat pixel_scale_map(const Analysis& a,Rect region,const std::vector<Tile>& plan){
    cv::Mat out=cv::Mat::zeros(region.size(),CV_32F);
    for(const auto& t:plan){
        Rect rect=t.rect;
        auto local=a.ink(rect);
        if(cv::countNonZero(local)){
            Rect b=cv::boundingRect(local);b.x+=rect.x;b.y+=rect.y;
            rect=expand(b,std::max(3,int(a.line_h*.35)),rect);
        }
        const float scale=float(448./(1.03*std::max(rect.width,rect.height)));
        Rect q(rect.x-region.x,rect.y-region.y,rect.width,rect.height);
        cv::Mat target=out(q);
        cv::max(target,scale,target);
    }
    return out;
}
static std::vector<Tile> split_region(const Analysis& a,Rect r,int column,int budget){
    auto base=split_region_v3(a,r,column,budget),candidate=split_region_budget(a,r,column,budget);
    if(candidate.size()>=base.size()){
        std::cerr<<"GUARD col="<<column<<" keep v3: no request savings\n";
        return base;
    }
    cv::Mat m0=pixel_scale_map(a,r,base),m1=pixel_scale_map(a,r,candidate);
    cv::Mat text=a.text(r);int count=0,degraded=0,missing=0;
    for(int y=0;y<r.height;++y){
        const auto* p=text.ptr<unsigned char>(y);const auto* s0=m0.ptr<float>(y);const auto* s1=m1.ptr<float>(y);
        for(int x=0;x<r.width;++x)if(p[x]&&s0[x]>0){++count;degraded+=s1[x]<.95f*s0[x];missing+=s1[x]<=0;}
    }
    const double fraction=count?double(degraded)/count:1.;
    // Predetermined conservative guard: all baseline-covered text pixels
    // stay covered, and at most 1% lose >5% of their projected scale.
    const bool pass=count>0&&missing==0&&fraction<=.01;
    std::cerr<<"GUARD col="<<column<<" v3="<<base.size()<<" candidate="<<candidate.size()
             <<" degraded_fraction="<<fraction<<" missing="<<missing<<" chosen="<<(pass?"v4":"v3")<<"\n";
    return pass?candidate:base;
}
#elif defined(EDGEDOC_LAYOUT_BUDGET)
static std::vector<Tile> split_region(const Analysis& a,Rect r,int column,int budget){return split_region_budget(a,r,column,budget);}
#else
static std::vector<Tile> split_region(const Analysis& a,Rect r,int column,int budget){return split_region_v3(a,r,column,budget);}
#endif
static json save_crop(const cv::Mat& image,Rect rect,const fs::path& dest) {
    cv::Mat roi=image(rect);int side=std::max(roi.cols,roi.rows)+std::max(8,int(.03*std::max(roi.cols,roi.rows)));
    cv::Mat canvas(side,side,CV_8UC3,cv::Scalar(255,255,255));
    roi.copyTo(canvas(Rect((side-roi.cols)/2,(side-roi.rows)/2,roi.cols,roi.rows)));
    if(!cv::imwrite(dest.string(),canvas))throw std::runtime_error("failed to write crop");
    return {{"file",dest.filename().string()},{"original_rect_xywh",box(rect)},{"canvas_size",side}};
}
static Rect trim_tile(const Analysis&a,Rect r){
    auto local=a.ink(r);
    if(cv::countNonZero(local)==0)return r; // keep even an empty candidate for audit
    Rect b=cv::boundingRect(local);b.x+=r.x;b.y+=r.y;
    return expand(b,std::max(3,int(a.line_h*.35)),r);
}
int main(int argc,char**argv){
    if(argc<3){std::cerr<<"usage: layout NEW_OUTPUT_DIR IMAGE...\n";return 2;}
    try {
        fs::path out=argv[1];if(!fs::create_directory(out))throw std::runtime_error("output must be new");
        json report={{"policy",
#ifdef EDGEDOC_LAYOUT_GUARDED
                     "v5 guarded budget planner: v3 fallback unless requests reduce with no substantial text-scale loss"
#elif defined(EDGEDOC_LAYOUT_BUDGET)
                     "paper candidate + conservative whitespace gutter + budget-aware safe-gap DP v4, max 6 tiles, RGB crops, square white padding"
#else
                     "paper candidate + conservative whitespace gutter + line-band adaptive vertical tiling, max 6 tiles, RGB crops, square white padding"
#endif
                     },
                     {"samples",json::array()}};
#if defined(EDGEDOC_LAYOUT_BUDGET) || defined(EDGEDOC_LAYOUT_GUARDED)
        report["partition_parameters"]={{"target_line_px",12.0},{"per_request_cost",.025},{"unsafe_cut_cost",.0125}};
#endif
#ifdef EDGEDOC_LAYOUT_GUARDED
        report["guard_parameters"]={{"minimum_pixel_scale_ratio",.95},{"maximum_degraded_text_pixel_fraction",.01},{"require_no_missing_text_pixels",true},{"require_request_saving",true}};
#endif
        cv::setNumThreads(1);
        for(int i=2;i<argc;++i){
            auto start=Clock::now();
            fs::path source=argv[i];cv::Mat im=cv::imread(source.string(),cv::IMREAD_COLOR);
            if(im.empty())throw std::runtime_error("cannot decode "+source.string());
            auto decoded=ms(start);auto astart=Clock::now();
            Analysis a=analyze(im);auto p=columns(a);std::vector<Tile> tiles;
            int colbudget=6/int(p.regions.size());
            for(size_t k=0;k<p.regions.size();++k){
                auto ts=split_region(a,p.regions[k],int(k),colbudget);
                tiles.insert(tiles.end(),ts.begin(),ts.end());
            }
            const auto analyze_ms=ms(astart);
            auto page=source.stem().string();
            json j={{"id",page},{"input",source.string()},{"original_size",{im.cols,im.rows}},
                    {"analysis_size",{a.gray.cols,a.gray.rows}},{"content_rect_analysis",box(a.content)},
                    {"paper_detected",a.paper_detected},{"paper_rect_analysis",box(a.paper)},
                    {"text_components",a.text_components},{"median_component_h",a.component_height},
                    {"line_height",a.line_h},{"ink_ratio",a.ink_ratio},{"column_count",p.regions.size()},
                    {"gutter_x",p.gutter_x},{"gutter_width",p.gutter_width},{"gutter_score",p.gutter_score},
                    {"estimated_whole_page_line_px",448.0*a.line_h/a.gray.rows},
                    {"decode_ms",decoded},{"analysis_ms",analyze_ms},{"tiles",json::array()}};
            auto gen=Clock::now();
            j["crop"]=save_crop(im,to_orig(a.content,im.size(),a.gray.size()),out/(page+"--crop.png"));
            for(size_t k=0;k<tiles.size();++k){
                auto t=tiles[k];auto planned=to_orig(t.rect,im.size(),a.gray.size());
                auto r=to_orig(trim_tile(a,t.rect),im.size(),a.gray.size());
                auto tj=save_crop(im,r,out/(page+"--tile-"+std::to_string(k+1)+".png"));
                tj["planned_original_rect_xywh"]=box(planned);
                tj["index"]=k+1;tj["column"]=t.column;tj["within_column_index"]=t.index;
                tj["overlap_above_analysis_px"]=t.overlap;tj["cut_ink_above"]=t.cut_ink;tj["estimated_line_px_at_448"]=t.estimated_line_px;
                j["tiles"].push_back(tj);
            }
            j["crop_write_ms"]=ms(gen);report["samples"].push_back(j);
            std::cout<<page<<" columns="<<p.regions.size()<<" tiles="<<tiles.size()<<" line_h="<<a.line_h<<" analysis_ms="<<analyze_ms<<"\n";
        }
        std::ofstream(out/"manifest.json")<<report.dump(2)<<"\n";
        return 0;
    } catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}
}
