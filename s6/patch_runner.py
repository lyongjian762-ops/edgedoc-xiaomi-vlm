"""S6-only runner change: represent empty natural EOG rather than aborting a page."""
import argparse
import difflib
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);original=a.source.read_text()
    text=original
    before='if (sink.text.empty() || (context->status != LlmStatus::NORMAL_FINISHED && context->status != LlmStatus::MAX_TOKENS_FINISHED))'
    after='if (context->status != LlmStatus::NORMAL_FINISHED && context->status != LlmStatus::MAX_TOKENS_FINISHED)'
    assert text.count(before)==1;text=text.replace(before,after)
    before='count <= 0 ||';after='count < 0 || (count == 0 && !sink.text.empty()) ||'
    assert text.count(before)==1;text=text.replace(before,after)
    before='return {std::move(sink.text), tokens_, json{{"status", ended ? "ok" : "limit"},'
    after='const bool empty_text = sink.text.empty();\n        return {std::move(sink.text), tokens_, json{{"status", ended ? (empty_text ? "empty_eog" : "ok") : "limit"},'
    assert text.count(before)==1;text=text.replace(before,after)
    (a.output/"main.cpp").write_text(text)
    (a.output/"empty-eog.diff").write_text("".join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile="R17/main.cpp",tofile="S6/main.cpp")))


if __name__=="__main__":main()
