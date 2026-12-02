// S6 final preprocessing ablations. The same v3 ROI coordinates and RGB source
// pixels are used for both methods. Neither annotations nor OCR output are read.
#include <opencv2/opencv.hpp>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
namespace fs=std::filesystem;
using json=nlohmann::json;
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}

static int quantile(const cv::Mat& y,double q){
    std::array<int,256> hist{};
    for(int row=0;row<y.rows;++row){const auto* p=y.ptr<unsigned char>(row);for(int x=0;x<y.cols;++x)++hist[p[x]];}
    const auto target=static_cast<long long>(std::ceil(q*y.total()));long long count=0;
    for(int i=0;i<256;++i)if((count+=hist[i])>=target)return i;
    return 255;
}

static cv::Mat place(const cv::Mat& roi,int w,int h){
    if(w<roi.cols||h<roi.rows)throw std::runtime_error("invalid canvas");
    cv::Mat canvas(h,w,CV_8UC3,cv::Scalar(255,255,255));
    roi.copyTo(canvas(cv::Rect((w-roi.cols)/2,(h-roi.rows)/2,roi.cols,roi.rows)));
    return canvas;
}

static void process(const fs::path& src,const fs::path& dest,json& tile,const std::string& policy){
    const int side=tile.at("canvas_size").get<int>();
    const auto rect=tile.at("original_rect_xywh").get<std::vector<int>>();
    const int w=rect.at(2),h=rect.at(3),pad=side-std::max(w,h);
    auto t=Clock::now();cv::Mat base=cv::imread(src.string(),cv::IMREAD_COLOR);const double decode_ms=ms(t);
    if(base.empty()||base.cols!=side||base.rows!=side||w<=0||h<=0||pad<0)throw std::runtime_error("bad v3 tile: "+src.string());
    const cv::Mat roi=base(cv::Rect((side-w)/2,(side-h)/2,w,h));
    t=Clock::now();bool changed=false;cv::Mat candidate;
    int cw=side,ch=side;
    json details={{"policy",policy},{"eligible",false},{"changed",false},{"baseline_canvas_size",side},
                  {"original_roi_aspect",double(w)/h}};
    if(policy=="bounded_aspect"){
        // Keep the horizontal sampling scale; increase vertical samples by at
        // most 30%. No intermediate image resize; the existing GPU kernel
        // samples this rectangular canvas directly to 448x448.
        const bool eligible=double(w)/h>=1.35&&w>=300&&h>=100;
        details["eligible"]=eligible;
        if(eligible){
            ch=std::max(h+pad,int(std::ceil(side/1.30)));
            if(ch<side){candidate=place(roi,cw,ch);changed=true;
                const auto restored=candidate(cv::Rect((cw-w)/2,(ch-h)/2,w,h));
                if(cv::norm(restored,roi,cv::NORM_INF)!=0)throw std::runtime_error("ROI modified during placement");
            }
        }
        details["relative_y_scale"]=double(side)/ch;
        details["source_roi_pixels_identical"]=true;
    }else if(policy=="conditional_contrast"){
        // Analyze only actual ROI, excluding white padding. Change luminance
        // conservatively, preserve chroma instead of thresholding away strokes.
        cv::Mat ycc;cv::cvtColor(roi,ycc,cv::COLOR_BGR2YCrCb);
        std::vector<cv::Mat> channels;cv::split(ycc,channels);
        int p05=quantile(channels[0],.05),p50=quantile(channels[0],.50),p95=quantile(channels[0],.95),range=p95-p05;
        const bool eligible=p95<=235&&p50<=215&&range>=12&&range<=100;
        details["p05"]=p05;details["p50"]=p50;details["p95"]=p95;details["luma_range"]=range;details["eligible"]=eligible;
        if(eligible){
            double gain=std::min(1.60,110.0/range);cv::Mat lut(1,256,CV_8U);
            for(int i=0;i<256;++i)lut.at<unsigned char>(i)=cv::saturate_cast<unsigned char>(225.+gain*(i-p95));
            cv::LUT(channels[0],lut,channels[0]);cv::merge(channels,ycc);
            cv::Mat bgr;cv::cvtColor(ycc,bgr,cv::COLOR_YCrCb2BGR);
            candidate=place(bgr,side,side);changed=true;details["gain"]=gain;details["target_p95"]=225;
            details["source_roi_pixels_identical"]=false;
        }
    }else if(policy!="identity")throw std::runtime_error("unknown policy: "+policy);
    const double transform_ms=ms(t);t=Clock::now();
    if(changed){if(!cv::imwrite(dest.string(),candidate))throw std::runtime_error("failed writing variant");}
    else fs::copy_file(src,dest);
    details["changed"]=changed;details["decode_ms"]=decode_ms;details["transform_ms"]=transform_ms;details["write_ms"]=ms(t);
    details["canvas_width"]=cw;details["canvas_height"]=ch;
    if(cw!=ch)tile["canvas_size"]=nullptr; // no misleading square size
    tile["variant"]=details;
}

int main(int argc,char**argv){
    if(argc!=4){std::cerr<<"usage: image_variant V3_CROPS POLICY_JSON NEW_OUTPUT_DIR\n";return 2;}
    try{
        cv::setNumThreads(1);
        fs::path base=argv[1],out=argv[3];
        if(!fs::create_directory(out))throw std::runtime_error("output must be new");
        json manifest,policy;std::ifstream(base/"manifest.json")>>manifest;std::ifstream(argv[2])>>policy;
        manifest["policy"]="V3 geometry fixed; independent bounded aspect or conditional luminance contrast ablation";
        manifest["variant_parameters"]={{"aspect_max_y_ratio",1.30},{"aspect_min_wh_ratio",1.35},{"aspect_min_width",300},
            {"aspect_min_height",100},{"contrast_max_gain",1.60},{"contrast_max_range",100},{"contrast_min_range",12},
            {"contrast_max_p95",235},{"contrast_max_p50",215},{"contrast_target_p95",225}};
        for(auto& sample:manifest["samples"]){
            const auto id=sample.at("id").get<std::string>();const auto mode=policy.at(id).get<std::string>();
            int changed=0;
            // The old full-content crop is preserved as a baseline artifact;
            // only the actual v3 tile PNGs are fed to the inference test.
            const auto crop=sample["crop"]["file"].get<std::string>();fs::copy_file(base/crop,out/crop);
            for(auto& tile:sample["tiles"]){
                const auto file=tile.at("file").get<std::string>();process(base/file,out/file,tile,mode);
                changed+=tile["variant"]["changed"].get<bool>();
            }
            sample["variant_policy"]=mode;sample["changed_tiles"]=changed;
            std::cout<<id<<" policy="<<mode<<" changed="<<changed<<"/"<<sample["tiles"].size()<<"\n";
        }
        std::ofstream(out/"manifest.json")<<manifest.dump(2)<<"\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
    return 0;
}
